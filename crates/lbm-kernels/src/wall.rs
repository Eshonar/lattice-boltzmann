//! Wall nodes on a regular level (`docs/spec/wall_kernel.md` W2, W3): safe handles of the
//! wall-node levels of [`crate::wall_ffi`] that run on the F and M buffers of a [`HostLevel`]
//! or a [`GpuLevel`] (two F buffers), or of an [`AaLevel`] or a [`GpuAaLevel`] (one F buffer,
//! AA pattern), and the wall-node bits of the regular phases.
//!
//! The regular level holds the first node of every cell (its patch slot); the wall level holds
//! the table, its node buffers and the secondary nodes (the second and later nodes of split
//! cells). Phase (b) of the regular level skips the cells whose bit is set in the level's
//! wall mask ([`HostLevel::set_wall_mask`], [`GpuLevel::set_wall_mask`]); the wall stages
//! collide and push them. F slots in fp64 or fx64 ("store only") storage with fp64
//! arithmetic, or the integer path ([`Arithmetic::Int64`] on [`Storage::Fx64`], spec section
//! 9).
//!
//! On a one-buffer level (spec section 7, the `aa_` calls) the wall level must be in AA mode
//! ([`CpuWall::set_aa`]): the F of every node, first nodes included, is then in two node
//! buffers of the wall level, the level's F carries at the first nodes' cells only the values
//! passed to and from regular cells, and both one-buffer phases skip the masked cells
//! ([`AaLevel::set_wall_mask`], [`GpuAaLevel::set_wall_mask`]).

use std::ptr::NonNull;

use crate::aa::{AaLevel, GpuAaLevel, Parity};
use crate::cpu::CpuStepper;
use crate::error::{KernelError, check};
use crate::ffi;
use crate::gpu::GpuLevel;
use crate::level::HostLevel;
use crate::params::{Arithmetic, FfiParams, Params, Storage};
use crate::wall_ffi::*;

/// The stages of one step, in order, after phase (a) and around phase (b) (see
/// [`CpuWall::step`]).
const BEFORE_COLLISION: [i32; 2] = [LBM_WALL_STAGE_MACRO, LBM_WALL_STAGE_WALL_FUNCTION];
const AFTER_COLLISION: [i32; 4] = [
    LBM_WALL_STAGE_COLLIDE,
    LBM_WALL_STAGE_REFLECT,
    LBM_WALL_STAGE_MASS,
    LBM_WALL_STAGE_GATHER,
];

/// Values per node of a buffer of `lbm_wall_*_set` / `_get`.
pub fn buf_width(buf: i32) -> Option<usize> {
    match buf {
        LBM_WALL_BUF_F | LBM_WALL_BUF_F_DST | LBM_WALL_BUF_POST | LBM_WALL_BUF_REFL => Some(27),
        LBM_WALL_BUF_M => Some(4),
        LBM_WALL_BUF_T_DIR | LBM_WALL_BUF_X | LBM_WALL_BUF_EXCHANGE | LBM_WALL_BUF_FRICTION => {
            Some(3)
        }
        LBM_WALL_BUF_U_TAU | LBM_WALL_BUF_DM | LBM_WALL_BUF_DRHO | LBM_WALL_BUF_NU_T
        | LBM_WALL_BUF_CARRY => Some(1),
        _ => None,
    }
}

/// The wall-node bits of a table: bit `slot & 63` of word `slot >> 6` for every node with a
/// patch slot (`node_slot >= 0`, the first node of its cell), for `n_patches` patches.
pub fn wall_mask(node_slot: &[i64], n_patches: usize) -> Result<Vec<u64>, KernelError> {
    let mut mask = vec![0u64; n_patches];
    for &s in node_slot.iter().filter(|&&s| s >= 0) {
        let p = (s >> 6) as usize;
        if p >= n_patches {
            return Err(KernelError::invalid(format!(
                "wall_mask: slot {s} outside {n_patches} patches"
            )));
        }
        mask[p] |= 1u64 << (s & 63);
    }
    Ok(mask)
}

/// The parameters of the wall stages for a level run with `params`, Spalding's constants
/// `kappa` and `b`. The storage fields (and the integer constants) are filled at each call
/// of [`CpuWall`] and [`GpuWall`] from the level and the arithmetic, and so is the parity of
/// a one-buffer step.
pub fn wall_params(params: &Params, kappa: f64, b: f64) -> LbmWallParams {
    let p = params.to_ffi_fp64(Storage::Fp64);
    LbmWallParams {
        nu: p.nu,
        r_zeta: p.r_zeta,
        omega2: p.omega2,
        sigma: p.sigma,
        c_wale: p.c_wale,
        force: p.force,
        use_grad: p.use_grad,
        kappa,
        b,
        ..LbmWallParams::default()
    }
}

/// `lbm_storage` and `frac` of a level's slots under `arithmetic`: the integer path is
/// `LBM_STORAGE_INT64` on fx64 slots.
fn storage_code(storage: Storage, arithmetic: Arithmetic, who: &str) -> Result<(i32, i32), KernelError> {
    match (arithmetic, storage) {
        (Arithmetic::Fp64, _) => Ok((storage.code(), storage.frac())),
        (Arithmetic::Int64 { .. }, Storage::Fx64 { frac }) => {
            Ok((ffi::LBM_STORAGE_INT64, i32::from(frac)))
        }
        (Arithmetic::Int64 { .. }, Storage::Fp64) => Err(KernelError::invalid(format!(
            "{who}: integer arithmetic needs a level with Storage::Fx64 slots"
        ))),
    }
}

/// `aa_step` of a step of a one-buffer level with the given parity.
fn aa_step_code(parity: Parity) -> i32 {
    match parity {
        Parity::Even => LBM_WALL_AA_EVEN,
        Parity::Odd => LBM_WALL_AA_ODD,
    }
}

/// The parameters of one call: `prm` with the storage of the level and, on the integer
/// path, the constants of `params` (kept alive here).
struct CallParams {
    prm: LbmWallParams,
    _ffi: Option<FfiParams>,
}

fn call_params(
    prm: &LbmWallParams,
    storage: Storage,
    params: Option<&Params>,
    who: &str,
) -> Result<CallParams, KernelError> {
    let arithmetic = params.map_or(Arithmetic::Fp64, |p| p.arithmetic);
    let (code, frac) = storage_code(storage, arithmetic, who)?;
    let mut p = LbmWallParams {
        storage: code,
        frac,
        aa_step: LBM_WALL_AA_NONE,
        int_consts: std::ptr::null(),
        overflow: std::ptr::null_mut(),
        ..*prm
    };
    let ffi = match params {
        Some(params) if code == ffi::LBM_STORAGE_INT64 => {
            let f = params.to_ffi(storage)?;
            p.int_consts = f.prm.int_consts;
            Some(f)
        }
        _ => None,
    };
    Ok(CallParams { prm: p, _ffi: ffi })
}

fn check_len(n_nodes: usize, buf: i32, len: usize, who: &str) -> Result<(), KernelError> {
    match buf_width(buf) {
        Some(w) if w * n_nodes == len => Ok(()),
        _ => Err(KernelError::invalid(format!(
            "{who}: buffer {buf} with {len} values for {n_nodes} nodes"
        ))),
    }
}

impl GpuLevel {
    /// The wall-node bits on the device ([`HostLevel::set_wall_mask`]); `None` removes them.
    pub fn set_wall_mask(&mut self, mask: Option<&[u64]>) -> Result<(), KernelError> {
        let ptr = match mask {
            Some(m) if m.len() != self.n_patches() => {
                return Err(KernelError::invalid(format!(
                    "GpuLevel::set_wall_mask: {} entries for {} patches",
                    m.len(),
                    self.n_patches()
                )));
            }
            Some(m) if m.iter().any(|&b| b != 0) => m.as_ptr(),
            _ => std::ptr::null(),
        };
        // SAFETY: live handle; the mask holds n_patches words or is null.
        check(unsafe { lbm_gpu_level_set_wall_mask(self.raw_handle(), ptr) })
    }
}

// ---------------------------------------------------------------------------------- CPU

/// The wall nodes of a [`HostLevel`], or in AA mode of an [`AaLevel`].
pub struct CpuWall {
    raw: NonNull<LbmWallCpu>,
    n_nodes: usize,
    n_patches: usize,
}

// SAFETY: the handle owns its memory; `&mut self` on all mutating calls.
unsafe impl Send for CpuWall {}

impl CpuWall {
    /// Checks and copies the table.
    ///
    /// # Safety
    /// Every array pointer of `table` must point at the number of elements
    /// `docs/spec/wall_kernel.md` section 3 gives it for the table's counts.
    pub unsafe fn new(table: &LbmWallTable) -> Result<Self, KernelError> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: the caller vouches for the table's arrays; the out pointer is valid.
        check(unsafe { lbm_wall_cpu_create(table, &mut raw) })?;
        let raw = NonNull::new(raw)
            .ok_or_else(|| KernelError::invalid("lbm_wall_cpu_create returned null"))?;
        Ok(CpuWall { raw, n_nodes: table.n_nodes as usize, n_patches: table.n_patches as usize })
    }

    pub fn n_nodes(&self) -> usize {
        self.n_nodes
    }

    fn check_patches(&self, n_patches: usize, who: &str) -> Result<(), KernelError> {
        if n_patches != self.n_patches {
            return Err(KernelError::invalid(format!(
                "{who}: a level of {n_patches} patches for a table of {}",
                self.n_patches
            )));
        }
        Ok(())
    }

    /// Writes buffer `buf` of every table node (table order; F, F_DST and M of first nodes
    /// go to the level, those of secondary nodes to the wall level).
    pub fn set(&mut self, level: &mut HostLevel, buf: i32, data: &[f64]) -> Result<(), KernelError> {
        self.set_with(level, buf, data, Arithmetic::Fp64)
    }

    /// As [`CpuWall::set`] for a level run with `arithmetic` (its M holds int64 on the
    /// integer path; F is the same either way).
    pub fn set_with(
        &mut self,
        level: &mut HostLevel,
        buf: i32,
        data: &[f64],
        arithmetic: Arithmetic,
    ) -> Result<(), KernelError> {
        self.check_patches(level.n_patches(), "CpuWall::set")?;
        let storage = level.storage();
        self.set_view(&level.view(), storage, buf, data, arithmetic, "CpuWall::set")
    }

    /// Reads buffer `buf` of every table node.
    pub fn get(&self, level: &mut HostLevel, buf: i32) -> Result<Vec<f64>, KernelError> {
        self.get_with(level, buf, Arithmetic::Fp64)
    }

    /// As [`CpuWall::get`] for a level run with `arithmetic`.
    pub fn get_with(
        &self,
        level: &mut HostLevel,
        buf: i32,
        arithmetic: Arithmetic,
    ) -> Result<Vec<f64>, KernelError> {
        self.check_patches(level.n_patches(), "CpuWall::get")?;
        let storage = level.storage();
        self.get_view(&level.view(), storage, buf, arithmetic, "CpuWall::get")
    }

    /// The stored words of buffer `buf` of every table node, unchanged: the bits of the fp64
    /// values, or the int64 of fx64 storage and of the integer path (for exact sums).
    pub fn get_bits(&self, level: &mut HostLevel, buf: i32) -> Result<Vec<u64>, KernelError> {
        self.check_patches(level.n_patches(), "CpuWall::get_bits")?;
        self.get_bits_view(&level.view(), buf, "CpuWall::get_bits")
    }

    /// One stage on all table nodes, on the calling thread, in fp64 arithmetic. The storage
    /// fields of `prm` are replaced by the level's.
    pub fn stage(&mut self, level: &mut HostLevel, stage: i32, prm: &LbmWallParams) -> Result<(), KernelError> {
        let call = call_params(prm, level.storage(), None, "CpuWall::stage")?;
        self.stage_raw(level, stage, call.prm)
    }

    /// As [`CpuWall::stage`] in the arithmetic of `params`; the range bits of the integer
    /// path go to the level's record ([`HostLevel::range_flags`]).
    pub fn stage_with(
        &mut self,
        level: &mut HostLevel,
        stage: i32,
        params: &Params,
        prm: &LbmWallParams,
    ) -> Result<(), KernelError> {
        let call = call_params(prm, level.storage(), Some(params), "CpuWall::stage")?;
        self.stage_raw(level, stage, call.prm)
    }

    fn stage_raw(&mut self, level: &mut HostLevel, stage: i32, prm: LbmWallParams) -> Result<(), KernelError> {
        self.check_patches(level.n_patches(), "CpuWall::stage")?;
        let range = self.stage_view(&level.view(), stage, prm)?;
        level.add_range_flags(range);
        Ok(())
    }

    /// One step of the level with its wall nodes (`docs/spec/wall_kernel.md` section 4):
    /// phase (a), wall macro and wall function, phase (b) (which skips the wall-node cells
    /// when the level's wall mask is set), wall collision, reflection, mass exchange and
    /// gather, and the swap of both, in the arithmetic of `params`.
    pub fn step(
        &mut self,
        stepper: &CpuStepper,
        level: &mut HostLevel,
        params: &Params,
        prm: &LbmWallParams,
    ) -> Result<(), KernelError> {
        let call = call_params(prm, level.storage(), Some(params), "CpuWall::step")?;
        stepper.macro_pass(level, params)?;
        for s in BEFORE_COLLISION {
            self.stage_raw(level, s, call.prm)?;
        }
        stepper.collide_push(level, params)?;
        for s in AFTER_COLLISION {
            self.stage_raw(level, s, call.prm)?;
        }
        level.swap();
        self.stage_raw(level, LBM_WALL_STAGE_SWAP, call.prm)
    }

    // ------------------------------------------------------------ one-buffer levels (W3b)

    /// AA mode on or off (`docs/spec/wall_kernel.md` section 7). On: the node F buffers are
    /// allocated, zeroed, and the wall level runs on an [`AaLevel`] through the `aa_` calls
    /// only; off: they are freed and it runs on a [`HostLevel`].
    pub fn set_aa(&mut self, on: bool) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { lbm_wall_cpu_set_aa(self.raw.as_ptr(), i32::from(on)) })
    }

    /// As [`CpuWall::set_with`] on a one-buffer level in AA mode: F and F_DST go to the node
    /// buffers (all nodes), M of first nodes to the level.
    pub fn aa_set(
        &mut self,
        level: &mut AaLevel,
        buf: i32,
        data: &[f64],
        arithmetic: Arithmetic,
    ) -> Result<(), KernelError> {
        self.check_patches(level.n_patches(), "CpuWall::aa_set")?;
        let storage = level.storage();
        self.set_view(&level.wall_view(), storage, buf, data, arithmetic, "CpuWall::aa_set")
    }

    /// As [`CpuWall::get_with`] on a one-buffer level in AA mode.
    pub fn aa_get(
        &self,
        level: &mut AaLevel,
        buf: i32,
        arithmetic: Arithmetic,
    ) -> Result<Vec<f64>, KernelError> {
        self.check_patches(level.n_patches(), "CpuWall::aa_get")?;
        let storage = level.storage();
        self.get_view(&level.wall_view(), storage, buf, arithmetic, "CpuWall::aa_get")
    }

    /// As [`CpuWall::get_bits`] on a one-buffer level in AA mode.
    pub fn aa_get_bits(&self, level: &mut AaLevel, buf: i32) -> Result<Vec<u64>, KernelError> {
        self.check_patches(level.n_patches(), "CpuWall::aa_get_bits")?;
        self.get_bits_view(&level.wall_view(), buf, "CpuWall::aa_get_bits")
    }

    /// One stage of the step of the level's parity, in the arithmetic of `params`; the
    /// range bits go to the level's record ([`AaLevel::range_flags`]).
    pub fn aa_stage(
        &mut self,
        level: &mut AaLevel,
        stage: i32,
        params: &Params,
        prm: &LbmWallParams,
    ) -> Result<(), KernelError> {
        let call = call_params(prm, level.storage(), Some(params), "CpuWall::aa_stage")?;
        let p = LbmWallParams { aa_step: aa_step_code(level.parity()), ..call.prm };
        self.aa_stage_raw(level, stage, p)
    }

    fn aa_stage_raw(&mut self, level: &mut AaLevel, stage: i32, prm: LbmWallParams) -> Result<(), KernelError> {
        self.check_patches(level.n_patches(), "CpuWall::aa_stage")?;
        let range = self.stage_view(&level.wall_view(), stage, prm)?;
        level.add_range_flags(range);
        Ok(())
    }

    /// One step of a one-buffer level with its wall nodes (`docs/spec/wall_kernel.md`
    /// section 7): phase (a) (skipping the wall-node cells), wall macro and wall function,
    /// phase (b) (skipping them), wall collision, reflection, mass exchange and gather, the
    /// level's parity and the swap of the node buffers, in the arithmetic of `params`. The
    /// wall level must be in AA mode and the level's wall mask set.
    pub fn aa_step(
        &mut self,
        stepper: &CpuStepper,
        level: &mut AaLevel,
        params: &Params,
        prm: &LbmWallParams,
    ) -> Result<(), KernelError> {
        let call = call_params(prm, level.storage(), Some(params), "CpuWall::aa_step")?;
        let p = LbmWallParams { aa_step: aa_step_code(level.parity()), ..call.prm };
        stepper.aa_macro_pass(level, params)?;
        for s in BEFORE_COLLISION {
            self.aa_stage_raw(level, s, p)?;
        }
        stepper.aa_collide_push(level, params)?;
        for s in AFTER_COLLISION {
            self.aa_stage_raw(level, s, p)?;
        }
        level.advance();
        self.aa_stage_raw(level, LBM_WALL_STAGE_SWAP, p)
    }

    // ------------------------------------------------------------ on a level view

    fn set_view(
        &mut self,
        view: &ffi::LbmLevelView,
        storage: Storage,
        buf: i32,
        data: &[f64],
        arithmetic: Arithmetic,
        who: &str,
    ) -> Result<(), KernelError> {
        check_len(self.n_nodes, buf, data.len(), who)?;
        let (code, frac) = storage_code(storage, arithmetic, who)?;
        // SAFETY: live handle; the view's buffers belong to a level of the table's size and
        // stay borrowed for the call; `data` has the length checked above.
        check(unsafe {
            lbm_wall_cpu_set_on(self.raw.as_ptr(), view, code, frac, buf, data.as_ptr(), data.len() as u64)
        })
    }

    fn get_view(
        &self,
        view: &ffi::LbmLevelView,
        storage: Storage,
        buf: i32,
        arithmetic: Arithmetic,
        who: &str,
    ) -> Result<Vec<f64>, KernelError> {
        let len = buf_width(buf).unwrap_or(0) * self.n_nodes;
        check_len(self.n_nodes, buf, len, who)?;
        let (code, frac) = storage_code(storage, arithmetic, who)?;
        let mut out = vec![0.0; len];
        // SAFETY: as in `set_view`; `out` has `len` values.
        check(unsafe {
            lbm_wall_cpu_get_on(self.raw.as_ptr(), view, code, frac, buf, out.as_mut_ptr(), len as u64)
        })?;
        Ok(out)
    }

    fn get_bits_view(&self, view: &ffi::LbmLevelView, buf: i32, who: &str) -> Result<Vec<u64>, KernelError> {
        let len = buf_width(buf).unwrap_or(0) * self.n_nodes;
        check_len(self.n_nodes, buf, len, who)?;
        let mut out = vec![0u64; len];
        // SAFETY: as in `set_view`; `out` has `len` 8-byte words, which the fp64 codec copies
        // without looking at them.
        check(unsafe {
            lbm_wall_cpu_get_on(
                self.raw.as_ptr(),
                view,
                ffi::LBM_STORAGE_FP64,
                0,
                buf,
                out.as_mut_ptr().cast::<f64>(),
                len as u64,
            )
        })?;
        Ok(out)
    }

    /// One stage with the buffers of `view`; returns the range bits of the integer path.
    fn stage_view(&mut self, view: &ffi::LbmLevelView, stage: i32, mut prm: LbmWallParams) -> Result<u32, KernelError> {
        let mut range = 0u32;
        prm.overflow = &mut range;
        // SAFETY: as in `set_view`; `prm` and the constants it points at outlive the call.
        check(unsafe {
            lbm_wall_cpu_stage_on(self.raw.as_ptr(), view, stage, &prm, 0, self.n_nodes as u64)
        })?;
        Ok(range)
    }
}

impl Drop for CpuWall {
    fn drop(&mut self) {
        // SAFETY: the handle came from lbm_wall_cpu_create and is not used again.
        let _ = unsafe { lbm_wall_cpu_destroy(self.raw.as_ptr()) };
    }
}

// ---------------------------------------------------------------------------------- GPU

/// The wall nodes of a [`GpuLevel`], or in AA mode of a [`GpuAaLevel`], on its device.
pub struct GpuWall {
    raw: NonNull<LbmWallGpu>,
    n_nodes: usize,
    n_patches: usize,
    device: i32,
}

// SAFETY: as for CpuWall; every library call selects the device.
unsafe impl Send for GpuWall {}

/// A two-buffer or a one-buffer GPU level, for the calls they share.
enum On {
    Two(*mut ffi::LbmGpuLevel),
    One(*mut ffi::LbmGpuAaLevel),
}

impl GpuWall {
    /// Checks the table and copies it to `device`.
    ///
    /// # Safety
    /// As [`CpuWall::new`].
    pub unsafe fn new(device: i32, table: &LbmWallTable) -> Result<Self, KernelError> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: the caller vouches for the table's arrays; the out pointer is valid.
        check(unsafe { lbm_wall_gpu_create(device, table, &mut raw) })?;
        let raw = NonNull::new(raw)
            .ok_or_else(|| KernelError::invalid("lbm_wall_gpu_create returned null"))?;
        Ok(GpuWall {
            raw,
            n_nodes: table.n_nodes as usize,
            n_patches: table.n_patches as usize,
            device,
        })
    }

    pub fn n_nodes(&self) -> usize {
        self.n_nodes
    }

    fn check_level(&self, n_patches: usize, device: i32, who: &str) -> Result<(), KernelError> {
        if n_patches != self.n_patches || device != self.device {
            return Err(KernelError::invalid(format!(
                "{who}: a level of {n_patches} patches on device {device} for a table of {} on \
                 device {}",
                self.n_patches, self.device
            )));
        }
        Ok(())
    }

    fn on(&self, level: &mut GpuLevel, who: &str) -> Result<On, KernelError> {
        self.check_level(level.n_patches(), level.device(), who)?;
        Ok(On::Two(level.raw_handle()))
    }

    fn on_aa(&self, level: &mut GpuAaLevel, who: &str) -> Result<On, KernelError> {
        self.check_level(level.n_patches(), level.device(), who)?;
        Ok(On::One(level.raw_handle()))
    }

    /// As [`CpuWall::set`]; waits for the level's stream.
    pub fn set(&mut self, level: &mut GpuLevel, buf: i32, data: &[f64]) -> Result<(), KernelError> {
        self.set_with(level, buf, data, Arithmetic::Fp64)
    }

    /// As [`CpuWall::set_with`]; waits for the level's stream.
    pub fn set_with(
        &mut self,
        level: &mut GpuLevel,
        buf: i32,
        data: &[f64],
        arithmetic: Arithmetic,
    ) -> Result<(), KernelError> {
        let on = self.on(level, "GpuWall::set")?;
        self.set_raw(on, level.storage(), buf, data, arithmetic, "GpuWall::set")
    }

    /// As [`CpuWall::get`]; waits for the level's stream.
    pub fn get(&mut self, level: &mut GpuLevel, buf: i32) -> Result<Vec<f64>, KernelError> {
        self.get_with(level, buf, Arithmetic::Fp64)
    }

    /// As [`CpuWall::get_with`]; waits for the level's stream.
    pub fn get_with(
        &mut self,
        level: &mut GpuLevel,
        buf: i32,
        arithmetic: Arithmetic,
    ) -> Result<Vec<f64>, KernelError> {
        let on = self.on(level, "GpuWall::get")?;
        self.get_raw(on, level.storage(), buf, arithmetic, "GpuWall::get")
    }

    /// As [`CpuWall::get_bits`]; waits for the level's stream.
    pub fn get_bits(&mut self, level: &mut GpuLevel, buf: i32) -> Result<Vec<u64>, KernelError> {
        let on = self.on(level, "GpuWall::get_bits")?;
        self.get_bits_raw(on, buf, "GpuWall::get_bits")
    }

    /// One stage on all table nodes, queued on the level's stream, in fp64 arithmetic. The
    /// storage fields of `prm` are replaced by the level's.
    pub fn stage(&mut self, level: &mut GpuLevel, stage: i32, prm: &LbmWallParams) -> Result<(), KernelError> {
        let call = call_params(prm, level.storage(), None, "GpuWall::stage")?;
        let on = self.on(level, "GpuWall::stage")?;
        self.stage_raw(on, stage, &call.prm)
    }

    /// As [`GpuWall::stage`] in the arithmetic of `params`; the range bits of the integer
    /// path go to the level's record on the device ([`GpuLevel::range_flags`]). The constants
    /// are passed by value: the call may return before the stage runs.
    pub fn stage_with(
        &mut self,
        level: &mut GpuLevel,
        stage: i32,
        params: &Params,
        prm: &LbmWallParams,
    ) -> Result<(), KernelError> {
        let call = call_params(prm, level.storage(), Some(params), "GpuWall::stage")?;
        let on = self.on(level, "GpuWall::stage")?;
        self.stage_raw(on, stage, &call.prm)
    }

    /// As [`CpuWall::step`], queued on the level's stream.
    pub fn step(&mut self, level: &mut GpuLevel, params: &Params, prm: &LbmWallParams) -> Result<(), KernelError> {
        let call = call_params(prm, level.storage(), Some(params), "GpuWall::step")?;
        level.macro_pass(params)?;
        for s in BEFORE_COLLISION {
            let on = self.on(level, "GpuWall::step")?;
            self.stage_raw(on, s, &call.prm)?;
        }
        level.collide_push(params)?;
        for s in AFTER_COLLISION {
            let on = self.on(level, "GpuWall::step")?;
            self.stage_raw(on, s, &call.prm)?;
        }
        level.swap()?;
        let on = self.on(level, "GpuWall::step")?;
        self.stage_raw(on, LBM_WALL_STAGE_SWAP, &call.prm)
    }

    // ------------------------------------------------------------ one-buffer levels (W3b)

    /// As [`CpuWall::set_aa`]; waits for the device.
    pub fn set_aa(&mut self, on: bool) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { lbm_wall_gpu_set_aa(self.raw.as_ptr(), i32::from(on)) })
    }

    /// As [`CpuWall::aa_set`]; waits for the level's stream.
    pub fn aa_set(
        &mut self,
        level: &mut GpuAaLevel,
        buf: i32,
        data: &[f64],
        arithmetic: Arithmetic,
    ) -> Result<(), KernelError> {
        let on = self.on_aa(level, "GpuWall::aa_set")?;
        self.set_raw(on, level.storage(), buf, data, arithmetic, "GpuWall::aa_set")
    }

    /// As [`CpuWall::aa_get`]; waits for the level's stream.
    pub fn aa_get(
        &mut self,
        level: &mut GpuAaLevel,
        buf: i32,
        arithmetic: Arithmetic,
    ) -> Result<Vec<f64>, KernelError> {
        let on = self.on_aa(level, "GpuWall::aa_get")?;
        self.get_raw(on, level.storage(), buf, arithmetic, "GpuWall::aa_get")
    }

    /// As [`CpuWall::aa_get_bits`]; waits for the level's stream.
    pub fn aa_get_bits(&mut self, level: &mut GpuAaLevel, buf: i32) -> Result<Vec<u64>, KernelError> {
        let on = self.on_aa(level, "GpuWall::aa_get_bits")?;
        self.get_bits_raw(on, buf, "GpuWall::aa_get_bits")
    }

    /// As [`CpuWall::aa_stage`], queued on the level's stream; the range bits go to the
    /// level's record on the device ([`GpuAaLevel::range_flags`]).
    pub fn aa_stage(
        &mut self,
        level: &mut GpuAaLevel,
        stage: i32,
        params: &Params,
        prm: &LbmWallParams,
    ) -> Result<(), KernelError> {
        let call = call_params(prm, level.storage(), Some(params), "GpuWall::aa_stage")?;
        let p = LbmWallParams { aa_step: aa_step_code(level.parity()), ..call.prm };
        let on = self.on_aa(level, "GpuWall::aa_stage")?;
        self.stage_raw(on, stage, &p)
    }

    /// As [`CpuWall::aa_step`], queued on the level's stream.
    pub fn aa_step(&mut self, level: &mut GpuAaLevel, params: &Params, prm: &LbmWallParams) -> Result<(), KernelError> {
        let call = call_params(prm, level.storage(), Some(params), "GpuWall::aa_step")?;
        let p = LbmWallParams { aa_step: aa_step_code(level.parity()), ..call.prm };
        level.macro_pass(params)?;
        for s in BEFORE_COLLISION {
            let on = self.on_aa(level, "GpuWall::aa_step")?;
            self.stage_raw(on, s, &p)?;
        }
        level.collide_push(params)?;
        for s in AFTER_COLLISION {
            let on = self.on_aa(level, "GpuWall::aa_step")?;
            self.stage_raw(on, s, &p)?;
        }
        level.advance();
        let on = self.on_aa(level, "GpuWall::aa_step")?;
        self.stage_raw(on, LBM_WALL_STAGE_SWAP, &p)
    }

    // ------------------------------------------------------------ on a level handle

    fn set_raw(
        &mut self,
        on: On,
        storage: Storage,
        buf: i32,
        data: &[f64],
        arithmetic: Arithmetic,
        who: &str,
    ) -> Result<(), KernelError> {
        check_len(self.n_nodes, buf, data.len(), who)?;
        let (code, frac) = storage_code(storage, arithmetic, who)?;
        let (src, n) = (data.as_ptr(), data.len() as u64);
        let w = self.raw.as_ptr();
        // SAFETY: live handles of one device and size; `data` has the length checked above.
        check(unsafe {
            match on {
                On::Two(l) => lbm_wall_gpu_set_on(w, l, code, frac, buf, src, n),
                On::One(l) => lbm_wall_gpu_set_on_aa(w, l, code, frac, buf, src, n),
            }
        })
    }

    /// `len` words of buffer `buf` into `out` through codec (`code`, `frac`).
    fn get_into(&mut self, on: On, code: i32, frac: i32, buf: i32, out: *mut f64, len: usize) -> Result<(), KernelError> {
        let w = self.raw.as_ptr();
        // SAFETY: live handles of one device and size; `out` holds `len` 8-byte words.
        check(unsafe {
            match on {
                On::Two(l) => lbm_wall_gpu_get_on(w, l, code, frac, buf, out, len as u64),
                On::One(l) => lbm_wall_gpu_get_on_aa(w, l, code, frac, buf, out, len as u64),
            }
        })
    }

    fn get_raw(
        &mut self,
        on: On,
        storage: Storage,
        buf: i32,
        arithmetic: Arithmetic,
        who: &str,
    ) -> Result<Vec<f64>, KernelError> {
        let len = buf_width(buf).unwrap_or(0) * self.n_nodes;
        check_len(self.n_nodes, buf, len, who)?;
        let (code, frac) = storage_code(storage, arithmetic, who)?;
        let mut out = vec![0.0; len];
        self.get_into(on, code, frac, buf, out.as_mut_ptr(), len)?;
        Ok(out)
    }

    fn get_bits_raw(&mut self, on: On, buf: i32, who: &str) -> Result<Vec<u64>, KernelError> {
        let len = buf_width(buf).unwrap_or(0) * self.n_nodes;
        check_len(self.n_nodes, buf, len, who)?;
        let mut out = vec![0u64; len];
        // the fp64 codec copies the words without looking at them
        self.get_into(on, ffi::LBM_STORAGE_FP64, 0, buf, out.as_mut_ptr().cast::<f64>(), len)?;
        Ok(out)
    }

    fn stage_raw(&mut self, on: On, stage: i32, prm: &LbmWallParams) -> Result<(), KernelError> {
        let w = self.raw.as_ptr();
        // SAFETY: live handles of one device and size; the library copies `prm` and the
        // constants into the launch.
        check(unsafe {
            match on {
                On::Two(l) => lbm_wall_gpu_stage_on(w, l, stage, prm),
                On::One(l) => lbm_wall_gpu_stage_on_aa(w, l, stage, prm),
            }
        })
    }
}

impl Drop for GpuWall {
    fn drop(&mut self) {
        // SAFETY: the handle came from lbm_wall_gpu_create and is not used again.
        let _ = unsafe { lbm_wall_gpu_destroy(self.raw.as_ptr()) };
    }
}
