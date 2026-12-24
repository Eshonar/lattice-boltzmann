//! The wall stages of the compressible kernels (`docs/spec/wall_kernel.md` 8.9, step W4b) on a
//! [`CompLevel`] or a [`GpuCompLevel`]: the C ABI of `cxx/include/lbm_wall.h` (section W4b),
//! [`CpuCompWall`] and [`GpuCompWall`].
//!
//! The table is `lbm_wall::sim::comp::CompWallSim::kernel_table`: the wall-node table of section
//! 3 ([`LbmWallTable`]) and its compressible part ([`LbmWallCompTable`]). The level's wall mask
//! must hold the first nodes of the table, the ring cells and the solid cells
//! (`CompKernelTable::mask`).

use std::ffi::c_void;
use std::ptr::NonNull;

use crate::comp::{CompLevel, CompParams, CompView, GpuCompLevel, RawGpuComp};
use crate::error::{KernelError, check};
use crate::wall_column::{CpuColumns, GpuColumns, Stream};
use crate::wall_ffi::LbmWallTable;

/// `lbm_wall_comp_table`: the compressible part of the table (host arrays; the create
/// functions copy them). `lbm_wall::sim::comp::CompKernelTable` holds the same arrays.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LbmWallCompTable {
    pub n_ring: i64,
    pub n_mixed: i64,
    pub n_links: i64,
    pub n_behind: i64,
    pub n_ahead: i64,
    pub n_slots: i64,
    pub n_items: i64,
    pub volume: *const f64,
    pub ring_slot: *const i64,
    pub ring_face: *const i64,
    pub mf_keep: *const f64,
    pub mf_excl: *const u8,
    pub lk_a: *const i64,
    pub lk_b: *const i64,
    pub lk_q: *const u8,
    pub lk_o: *const f64,
    pub lk_bh_start: *const i64,
    pub lk_bh_ref: *const i64,
    pub lk_bh_w: *const f64,
    pub lk_ah_start: *const i64,
    pub lk_ah_ref: *const i64,
    pub lk_ah_w: *const f64,
    pub mx_start: *const i64,
    pub mx_node: *const i64,
    pub sf_slot: *const i64,
    pub eg_start: *const i64,
    pub eg_item: *const i64,
    /// 1 with the four arrays of the Spalart-Allmaras model (`docs/spec/turbulence.md` 9.4), 2
    /// with those of the k-omega SST model (14.5), else 0 and the arrays are not read.
    pub sa: i64,
    pub sa_class: *const u8,
    pub sa_ring: *const u8,
    pub sa_dist: *const f64,
    pub sa_full: *const u32,
}

/// `lbm_wall_comp_params`: the compressible level's parameters and Spalding's constants.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LbmWallCompParams {
    pub comp: CompParams,
    pub kappa: f64,
    pub b: f64,
}

pub const LBM_WALL_COMP_STAGE_MACRO: i32 = 1;
pub const LBM_WALL_COMP_STAGE_WALL_FUNCTION: i32 = 2;
pub const LBM_WALL_COMP_STAGE_COLLIDE: i32 = 3;
pub const LBM_WALL_COMP_STAGE_REFLECT: i32 = 4;
pub const LBM_WALL_COMP_STAGE_GATHER: i32 = 5;
pub const LBM_WALL_COMP_STAGE_FLUX: i32 = 6;
pub const LBM_WALL_COMP_STAGE_ENERGY: i32 = 7;
pub const LBM_WALL_COMP_STAGE_SWAP: i32 = 8;

/// Buffers of [`CpuCompWall::get`] and `set` (`LBM_WALL_COMP_BUF_*`), per table node unless
/// noted; `E`, `LINK_FLUX` and `MIX_FLUX` are int64 ([`CpuCompWall::get_i64`]).
pub const LBM_WALL_COMP_BUF_F: i32 = 0;
pub const LBM_WALL_COMP_BUF_F_DST: i32 = 1;
pub const LBM_WALL_COMP_BUF_M: i32 = 2;
pub const LBM_WALL_COMP_BUF_A: i32 = 3;
pub const LBM_WALL_COMP_BUF_E: i32 = 4;
pub const LBM_WALL_COMP_BUF_POST: i32 = 5;
pub const LBM_WALL_COMP_BUF_REFL: i32 = 6;
pub const LBM_WALL_COMP_BUF_U_TAU: i32 = 7;
pub const LBM_WALL_COMP_BUF_T_DIR: i32 = 8;
pub const LBM_WALL_COMP_BUF_EXCHANGE: i32 = 9;
pub const LBM_WALL_COMP_BUF_FRICTION: i32 = 10;
pub const LBM_WALL_COMP_BUF_NU_T: i32 = 11;
pub const LBM_WALL_COMP_BUF_TAU_W: i32 = 12;
pub const LBM_WALL_COMP_BUF_RHO_W: i32 = 13;
pub const LBM_WALL_COMP_BUF_NU_W: i32 = 14;
pub const LBM_WALL_COMP_BUF_THETA_W: i32 = 15;
pub const LBM_WALL_COMP_BUF_U_S: i32 = 16;
/// Per ring cell.
pub const LBM_WALL_COMP_BUF_RING_NU_T: i32 = 17;
/// Per link, int64.
pub const LBM_WALL_COMP_BUF_LINK_FLUX: i32 = 18;
/// Two per mixing slot (`em`, `ew`), int64.
pub const LBM_WALL_COMP_BUF_MIX_FLUX: i32 = 19;
/// `nu~` of the Spalart-Allmaras model as stored (lattice units of level 0); the level needs
/// the model's fields.
pub const LBM_WALL_COMP_BUF_NT: i32 = 20;
/// `omega` of the k-omega SST model as stored (its `k` is buffer NT); the level needs the model's
/// fields.
pub const LBM_WALL_COMP_BUF_OMEGA: i32 = 22;
/// `S F2` of that model as stored.
pub const LBM_WALL_COMP_BUF_SF: i32 = 23;

/// The stages of one step before the collision pass, in order.
pub const BEFORE_COLLISION: [i32; 5] = [
    LBM_WALL_COMP_STAGE_MACRO,
    LBM_WALL_COMP_STAGE_WALL_FUNCTION,
    LBM_WALL_COMP_STAGE_COLLIDE,
    LBM_WALL_COMP_STAGE_REFLECT,
    LBM_WALL_COMP_STAGE_GATHER,
];

// ==================== wall level bytes: begin (amr_pool.md 14.49, C-D79)
/// Bytes of the arrays of a wall level made from the two tables: the copies of the tables'
/// arrays and the level's buffers (`aa` for a level with one F buffer). Only the counts of
/// the tables are read. A level on a device with memory of its own takes just this much of
/// it (`lbm_wall_comp_gpu_create` checks it).
pub fn comp_level_bytes(table: &LbmWallTable, comp: &LbmWallCompTable, aa: bool) -> Result<u64, KernelError> {
    let mut out = 0u64;
    // SAFETY: the function reads the counts of the two structs and writes `out`.
    check(unsafe { lbm_wall_comp_level_bytes(table, comp, i32::from(aa), &mut out) })?;
    Ok(out)
}
// ==================== wall level bytes: end

#[repr(C)]
pub struct LbmWallCompCpu {
    _private: [u8; 0],
}

#[repr(C)]
pub struct LbmWallCompGpu {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn lbm_wall_comp_level_bytes(table: *const LbmWallTable, comp: *const LbmWallCompTable, aa: i32, out: *mut u64) -> i32;
    pub fn lbm_wall_comp_cpu_create(
        table: *const LbmWallTable,
        comp: *const LbmWallCompTable,
        aa: i32,
        out: *mut *mut LbmWallCompCpu,
    ) -> i32;
    pub fn lbm_wall_comp_cpu_destroy(level: *mut LbmWallCompCpu) -> i32;
    fn lbm_wall_comp_cpu_set(
        level: *mut LbmWallCompCpu,
        on: *const CompView,
        buf: i32,
        src: *const c_void,
        values: u64,
    ) -> i32;
    fn lbm_wall_comp_cpu_get(
        level: *const LbmWallCompCpu,
        on: *const CompView,
        buf: i32,
        dst: *mut c_void,
        values: u64,
    ) -> i32;
    fn lbm_wall_comp_cpu_stage(
        level: *mut LbmWallCompCpu,
        on: *const CompView,
        stage: i32,
        params: *const LbmWallCompParams,
    ) -> i32;
    pub fn lbm_wall_comp_gpu_create(
        device: i32,
        table: *const LbmWallTable,
        comp: *const LbmWallCompTable,
        aa: i32,
        out: *mut *mut LbmWallCompGpu,
    ) -> i32;
    pub fn lbm_wall_comp_gpu_destroy(level: *mut LbmWallCompGpu) -> i32;
    fn lbm_wall_comp_gpu_set(
        level: *mut LbmWallCompGpu,
        on: *mut RawGpuComp,
        buf: i32,
        src: *const c_void,
        values: u64,
    ) -> i32;
    fn lbm_wall_comp_gpu_get(
        level: *mut LbmWallCompGpu,
        on: *mut RawGpuComp,
        buf: i32,
        dst: *mut c_void,
        values: u64,
    ) -> i32;
    fn lbm_wall_comp_gpu_stage(
        level: *mut LbmWallCompGpu,
        on: *mut RawGpuComp,
        stage: i32,
        params: *const LbmWallCompParams,
    ) -> i32;
}

/// Values per entry of a buffer, and whether they are int64.
fn buf_shape(buf: i32) -> Option<(usize, bool)> {
    Some(match buf {
        LBM_WALL_COMP_BUF_F | LBM_WALL_COMP_BUF_F_DST | LBM_WALL_COMP_BUF_POST | LBM_WALL_COMP_BUF_REFL => {
            (lbm_core::Q, false)
        }
        LBM_WALL_COMP_BUF_M => (crate::comp::COMP_M, false),
        LBM_WALL_COMP_BUF_T_DIR | LBM_WALL_COMP_BUF_EXCHANGE | LBM_WALL_COMP_BUF_FRICTION => (3, false),
        LBM_WALL_COMP_BUF_E | LBM_WALL_COMP_BUF_LINK_FLUX => (1, true),
        LBM_WALL_COMP_BUF_MIX_FLUX => (2, true),
        LBM_WALL_COMP_BUF_STRESS => (4, false),
        LBM_WALL_COMP_BUF_A
        | LBM_WALL_COMP_BUF_U_TAU
        | LBM_WALL_COMP_BUF_NU_T
        | LBM_WALL_COMP_BUF_TAU_W
        | LBM_WALL_COMP_BUF_RHO_W
        | LBM_WALL_COMP_BUF_NU_W
        | LBM_WALL_COMP_BUF_THETA_W
        | LBM_WALL_COMP_BUF_U_S
        | LBM_WALL_COMP_BUF_NT
        | LBM_WALL_COMP_BUF_OMEGA
        | LBM_WALL_COMP_BUF_SF
        | LBM_WALL_COMP_BUF_RING_NU_T => (1, false),
        _ => return None,
    })
}

/// Entries of the buffers of a wall level.
#[derive(Clone, Copy, Debug)]
struct Counts {
    n_nodes: usize,
    n_ring: usize,
    n_links: usize,
    n_slots: usize,
}

impl Counts {
    fn of(table: &LbmWallTable, comp: &LbmWallCompTable) -> Self {
        Counts {
            n_nodes: table.n_nodes as usize,
            n_ring: comp.n_ring as usize,
            n_links: comp.n_links as usize,
            n_slots: comp.n_slots as usize,
        }
    }

    /// Values of buffer `buf`, checked to be int64 (`int`) or f64.
    fn values(&self, buf: i32, int: bool, who: &str) -> Result<usize, KernelError> {
        let (width, is_int) =
            buf_shape(buf).ok_or_else(|| KernelError::invalid(format!("{who}: buffer {buf}")))?;
        if is_int != int {
            return Err(KernelError::invalid(format!(
                "{who}: buffer {buf} holds {}",
                if is_int { "int64 (use the _i64 call)" } else { "f64" }
            )));
        }
        let entries = match buf {
            LBM_WALL_COMP_BUF_RING_NU_T => self.n_ring,
            LBM_WALL_COMP_BUF_LINK_FLUX => self.n_links,
            LBM_WALL_COMP_BUF_MIX_FLUX => self.n_slots,
            _ => self.n_nodes,
        };
        Ok(entries * width)
    }
}

/// `buf` is `F` or `F_DST`, the buffers of raw slots.
fn slot_buffer(buf: i32, who: &str) -> Result<(), KernelError> {
    if buf == LBM_WALL_COMP_BUF_F || buf == LBM_WALL_COMP_BUF_F_DST {
        Ok(())
    } else {
        Err(KernelError::invalid(format!("{who}: buffer {buf} is not F or F_DST")))
    }
}

/// The wall nodes of a [`CompLevel`] on the CPU.
pub struct CpuCompWall {
    raw: NonNull<LbmWallCompCpu>,
    counts: Counts,
}

// SAFETY: the handle owns its memory; `&mut self` on all mutating calls.
unsafe impl Send for CpuCompWall {}

impl CpuCompWall {
    /// Checks and copies the tables; `aa` for a level with one F buffer
    /// ([`crate::comp::CompLayout::Aa`]).
    ///
    /// # Safety
    /// Every array pointer of both tables must point at the number of elements
    /// `docs/spec/wall_kernel.md` 3 and 8.9 give it for the tables' counts.
    pub unsafe fn new(table: &LbmWallTable, comp: &LbmWallCompTable, aa: bool) -> Result<Self, KernelError> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: the caller vouches for the tables' arrays; the out pointer is valid.
        check(unsafe { lbm_wall_comp_cpu_create(table, comp, i32::from(aa), &mut raw) })?;
        let raw = NonNull::new(raw)
            .ok_or_else(|| KernelError::invalid("lbm_wall_comp_cpu_create returned null"))?;
        Ok(CpuCompWall { raw, counts: Counts::of(table, comp) })
    }

    pub fn n_nodes(&self) -> usize {
        self.counts.n_nodes
    }

    pub fn n_ring(&self) -> usize {
        self.counts.n_ring
    }

    fn values(&self, buf: i32, int: bool, who: &str) -> Result<usize, KernelError> {
        self.counts.values(buf, int, who)
    }

    fn set_raw(
        &mut self,
        level: &mut CompLevel,
        prm: &LbmWallCompParams,
        buf: i32,
        src: *const c_void,
        len: usize,
        int: bool,
    ) -> Result<(), KernelError> {
        let n = self.values(buf, int, "CpuCompWall::set")?;
        if len != n {
            return Err(KernelError::invalid(format!("CpuCompWall::set: {len} values for {n}")));
        }
        let view = level.checked_view(&prm.comp)?;
        // SAFETY: live handle; the view's buffers belong to `level`, held mutably; src holds n
        // values.
        check(unsafe { lbm_wall_comp_cpu_set(self.raw.as_ptr(), &view, buf, src, n as u64) })
    }

    fn get_raw(
        &self,
        level: &mut CompLevel,
        prm: &LbmWallCompParams,
        buf: i32,
        dst: *mut c_void,
        len: usize,
        int: bool,
    ) -> Result<(), KernelError> {
        let n = self.values(buf, int, "CpuCompWall::get")?;
        if len != n {
            return Err(KernelError::invalid(format!("CpuCompWall::get: {len} values for {n}")));
        }
        let view = level.checked_view(&prm.comp)?;
        // SAFETY: live handle; dst holds n values.
        check(unsafe { lbm_wall_comp_cpu_get(self.raw.as_ptr(), &view, buf, dst, n as u64) })
    }

    /// Writes buffer `buf` (an f64 buffer) of every entry, in table order: F, F_DST, M, A of
    /// first nodes go to the level, of secondary nodes to the wall level (F and F_DST of every
    /// node to the node buffers on an AA level).
    pub fn set(&mut self, level: &mut CompLevel, prm: &LbmWallCompParams, buf: i32, data: &[f64]) -> Result<(), KernelError> {
        self.set_raw(level, prm, buf, data.as_ptr().cast(), data.len(), false)
    }

    /// As [`CpuCompWall::set`] for an int64 buffer (`E`: `V E` in units of `2^-60`).
    pub fn set_i64(&mut self, level: &mut CompLevel, prm: &LbmWallCompParams, buf: i32, data: &[i64]) -> Result<(), KernelError> {
        self.set_raw(level, prm, buf, data.as_ptr().cast(), data.len(), true)
    }

    /// Reads buffer `buf` (an f64 buffer) of every entry.
    pub fn get(&self, level: &mut CompLevel, prm: &LbmWallCompParams, buf: i32) -> Result<Vec<f64>, KernelError> {
        let mut out = vec![0.0; self.values(buf, false, "CpuCompWall::get")?];
        self.get_raw(level, prm, buf, out.as_mut_ptr().cast(), out.len(), false)?;
        Ok(out)
    }

    /// Reads an int64 buffer.
    pub fn get_i64(&self, level: &mut CompLevel, prm: &LbmWallCompParams, buf: i32) -> Result<Vec<i64>, KernelError> {
        let mut out = vec![0i64; self.values(buf, true, "CpuCompWall::get_i64")?];
        self.get_raw(level, prm, buf, out.as_mut_ptr().cast(), out.len(), true)?;
        Ok(out)
    }

    /// Reads the raw slots of `F` or `F_DST`, in the level's storage: the bits of fp64, or the
    /// int64 of Fx64 (`docs/spec/wall_kernel.md` 8.10; [`CpuCompWall::get`] gives the same bits
    /// as f64).
    pub fn get_slots(&self, level: &mut CompLevel, prm: &LbmWallCompParams, buf: i32) -> Result<Vec<u64>, KernelError> {
        slot_buffer(buf, "CpuCompWall::get_slots")?;
        let mut out = vec![0u64; self.values(buf, false, "CpuCompWall::get_slots")?];
        self.get_raw(level, prm, buf, out.as_mut_ptr().cast(), out.len(), false)?;
        Ok(out)
    }

    /// Writes the raw slots of `F` or `F_DST` (see [`CpuCompWall::get_slots`]).
    pub fn set_slots(&mut self, level: &mut CompLevel, prm: &LbmWallCompParams, buf: i32, data: &[u64]) -> Result<(), KernelError> {
        slot_buffer(buf, "CpuCompWall::set_slots")?;
        self.set_raw(level, prm, buf, data.as_ptr().cast(), data.len(), false)
    }

    /// One stage, on the calling thread.
    pub fn stage(&mut self, level: &mut CompLevel, stage: i32, prm: &LbmWallCompParams) -> Result<(), KernelError> {
        let view = level.checked_view(&prm.comp)?;
        // SAFETY: live handle; the view's buffers belong to `level`, held mutably.
        check(unsafe { lbm_wall_comp_cpu_stage(self.raw.as_ptr(), &view, stage, prm) })
    }

    /// One step of the level with its wall stages (`docs/spec/wall_kernel.md` 8.9): the
    /// macroscopic pass, stages MACRO to GATHER, the collision pass, FLUX, the flux pass,
    /// ENERGY and the energy pass, the swap of both. The level's passes run on `threads`
    /// threads.
    pub fn step(&mut self, level: &mut CompLevel, prm: &LbmWallCompParams, threads: usize) -> Result<(), KernelError> {
        let p = &prm.comp;
        level.macro_pass(p, threads, true)?;
        for s in BEFORE_COLLISION {
            self.stage(level, s, prm)?;
        }
        level.collide_pass(p, threads)?;
        self.stage(level, LBM_WALL_COMP_STAGE_FLUX, prm)?;
        level.flux_pass(p, threads)?;
        self.stage(level, LBM_WALL_COMP_STAGE_ENERGY, prm)?;
        level.energy_pass(p, threads)?;
        level.swap();
        self.stage(level, LBM_WALL_COMP_STAGE_SWAP, prm)
    }
}

impl Drop for CpuCompWall {
    fn drop(&mut self) {
        // SAFETY: the handle is live and dropped once.
        unsafe {
            lbm_wall_comp_cpu_destroy(self.raw.as_ptr());
        }
    }
}

/// The wall nodes of a [`GpuCompLevel`]: the tables on its device, the stages queued on its
/// stream.
pub struct GpuCompWall {
    raw: NonNull<LbmWallCompGpu>,
    counts: Counts,
}

// SAFETY: the handle owns its device memory; `&mut self` on all calls that use it.
unsafe impl Send for GpuCompWall {}

impl GpuCompWall {
    /// Checks the tables and copies them to `device`; `aa` for a level with one F buffer.
    ///
    /// # Safety
    /// As [`CpuCompWall::new`].
    pub unsafe fn new(
        device: i32,
        table: &LbmWallTable,
        comp: &LbmWallCompTable,
        aa: bool,
    ) -> Result<Self, KernelError> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: the caller vouches for the tables' arrays; the out pointer is valid.
        check(unsafe { lbm_wall_comp_gpu_create(device, table, comp, i32::from(aa), &mut raw) })?;
        let raw = NonNull::new(raw)
            .ok_or_else(|| KernelError::invalid("lbm_wall_comp_gpu_create returned null"))?;
        Ok(GpuCompWall { raw, counts: Counts::of(table, comp) })
    }

    pub fn n_nodes(&self) -> usize {
        self.counts.n_nodes
    }

    fn set_raw(
        &mut self,
        level: &mut GpuCompLevel,
        buf: i32,
        src: *const c_void,
        len: usize,
        int: bool,
    ) -> Result<(), KernelError> {
        let n = self.counts.values(buf, int, "GpuCompWall::set")?;
        if len != n {
            return Err(KernelError::invalid(format!("GpuCompWall::set: {len} values for {n}")));
        }
        // SAFETY: live handles; src holds n values.
        check(unsafe { lbm_wall_comp_gpu_set(self.raw.as_ptr(), level.raw(), buf, src, n as u64) })
    }

    fn get_raw(
        &mut self,
        level: &mut GpuCompLevel,
        buf: i32,
        dst: *mut c_void,
        len: usize,
        int: bool,
    ) -> Result<(), KernelError> {
        let n = self.counts.values(buf, int, "GpuCompWall::get")?;
        if len != n {
            return Err(KernelError::invalid(format!("GpuCompWall::get: {len} values for {n}")));
        }
        // SAFETY: live handles; dst holds n values.
        check(unsafe { lbm_wall_comp_gpu_get(self.raw.as_ptr(), level.raw(), buf, dst, n as u64) })
    }

    /// As [`CpuCompWall::set`] (waits for the level's stream).
    pub fn set(&mut self, level: &mut GpuCompLevel, buf: i32, data: &[f64]) -> Result<(), KernelError> {
        self.set_raw(level, buf, data.as_ptr().cast(), data.len(), false)
    }

    /// As [`CpuCompWall::set_i64`].
    pub fn set_i64(&mut self, level: &mut GpuCompLevel, buf: i32, data: &[i64]) -> Result<(), KernelError> {
        self.set_raw(level, buf, data.as_ptr().cast(), data.len(), true)
    }

    /// As [`CpuCompWall::get`] (waits for the level's stream).
    pub fn get(&mut self, level: &mut GpuCompLevel, buf: i32) -> Result<Vec<f64>, KernelError> {
        let mut out = vec![0.0; self.counts.values(buf, false, "GpuCompWall::get")?];
        self.get_raw(level, buf, out.as_mut_ptr().cast(), out.len(), false)?;
        Ok(out)
    }

    /// As [`CpuCompWall::get_i64`].
    pub fn get_i64(&mut self, level: &mut GpuCompLevel, buf: i32) -> Result<Vec<i64>, KernelError> {
        let mut out = vec![0i64; self.counts.values(buf, true, "GpuCompWall::get_i64")?];
        self.get_raw(level, buf, out.as_mut_ptr().cast(), out.len(), true)?;
        Ok(out)
    }

    /// As [`CpuCompWall::get_slots`].
    pub fn get_slots(&mut self, level: &mut GpuCompLevel, buf: i32) -> Result<Vec<u64>, KernelError> {
        slot_buffer(buf, "GpuCompWall::get_slots")?;
        let mut out = vec![0u64; self.counts.values(buf, false, "GpuCompWall::get_slots")?];
        self.get_raw(level, buf, out.as_mut_ptr().cast(), out.len(), false)?;
        Ok(out)
    }

    /// As [`CpuCompWall::set_slots`].
    pub fn set_slots(&mut self, level: &mut GpuCompLevel, buf: i32, data: &[u64]) -> Result<(), KernelError> {
        slot_buffer(buf, "GpuCompWall::set_slots")?;
        self.set_raw(level, buf, data.as_ptr().cast(), data.len(), false)
    }

    /// One stage, queued on the level's stream.
    pub fn stage(&mut self, level: &mut GpuCompLevel, stage: i32, prm: &LbmWallCompParams) -> Result<(), KernelError> {
        // SAFETY: live handles.
        check(unsafe { lbm_wall_comp_gpu_stage(self.raw.as_ptr(), level.raw(), stage, prm) })
    }

    /// One step of the level with its wall stages, in the order of [`CpuCompWall::step`]
    /// (queued).
    pub fn step(&mut self, level: &mut GpuCompLevel, prm: &LbmWallCompParams) -> Result<(), KernelError> {
        let p = &prm.comp;
        level.macro_pass(p, true)?;
        for s in BEFORE_COLLISION {
            self.stage(level, s, prm)?;
        }
        level.collide_pass(p)?;
        self.stage(level, LBM_WALL_COMP_STAGE_FLUX, prm)?;
        level.flux_pass(p)?;
        self.stage(level, LBM_WALL_COMP_STAGE_ENERGY, prm)?;
        level.energy_pass(p)?;
        level.swap()?;
        self.stage(level, LBM_WALL_COMP_STAGE_SWAP, prm)
    }
}

impl Drop for GpuCompWall {
    fn drop(&mut self) {
        // SAFETY: the handle is live and dropped once.
        unsafe {
            lbm_wall_comp_gpu_destroy(self.raw.as_ptr());
        }
    }
}

// BEGIN AMR pool block (docs/spec/amr_pool.md 14.21; coordinator approved 2026-12-08)
// The wall stages on buffers the caller keeps (the slots of the patch pool), given by a raw
// view of the layout of `lbm_comp_view` instead of a level: `crate::pool_wall` builds it.

unsafe extern "C" {
    fn lbm_wall_comp_gpu_set_view(
        level: *mut LbmWallCompGpu,
        on: *const CompView,
        device: i32,
        stream: *mut c_void,
        buf: i32,
        src: *const c_void,
        values: u64,
    ) -> i32;
    fn lbm_wall_comp_gpu_get_view(
        level: *mut LbmWallCompGpu,
        on: *const CompView,
        device: i32,
        stream: *mut c_void,
        buf: i32,
        dst: *mut c_void,
        values: u64,
    ) -> i32;
    fn lbm_wall_comp_gpu_stage_view(
        level: *mut LbmWallCompGpu,
        on: *const CompView,
        device: i32,
        stream: *mut c_void,
        stage: i32,
        params: *const LbmWallCompParams,
    ) -> i32;
}

impl CpuCompWall {
    /// Values of buffer `buf` (int64 when `int`), the length the `_view` calls take.
    pub(crate) fn view_values(&self, buf: i32, int: bool) -> Result<usize, KernelError> {
        self.values(buf, int, "CpuCompWall::view_values")
    }

    /// [`CpuCompWall::set`] (`int`: [`CpuCompWall::set_i64`]) on the buffers of `view`.
    ///
    /// # Safety
    /// `view` points at a view whose buffers are live, hold the slots of its `n_patches` and
    /// are not used elsewhere during the call; `src` holds `len` values.
    pub(crate) unsafe fn set_view(
        &mut self,
        view: *const CompView,
        buf: i32,
        src: *const c_void,
        len: usize,
        int: bool,
    ) -> Result<(), KernelError> {
        let n = self.values(buf, int, "CpuCompWall::set_view")?;
        if len != n {
            return Err(KernelError::invalid(format!("CpuCompWall::set_view: {len} values for {n}")));
        }
        // SAFETY: live handle; the caller vouches for the view and src.
        check(unsafe { lbm_wall_comp_cpu_set(self.raw.as_ptr(), view, buf, src, n as u64) })
    }

    /// [`CpuCompWall::get`] (`int`: [`CpuCompWall::get_i64`]) on the buffers of `view`.
    ///
    /// # Safety
    /// As [`CpuCompWall::set_view`]; `dst` holds `len` values.
    pub(crate) unsafe fn get_view(
        &self,
        view: *const CompView,
        buf: i32,
        dst: *mut c_void,
        len: usize,
        int: bool,
    ) -> Result<(), KernelError> {
        let n = self.values(buf, int, "CpuCompWall::get_view")?;
        if len != n {
            return Err(KernelError::invalid(format!("CpuCompWall::get_view: {len} values for {n}")));
        }
        // SAFETY: live handle; the caller vouches for the view and dst.
        check(unsafe { lbm_wall_comp_cpu_get(self.raw.as_ptr(), view, buf, dst, n as u64) })
    }

    /// [`CpuCompWall::stage`] on the buffers of `view`.
    ///
    /// # Safety
    /// As [`CpuCompWall::set_view`].
    pub(crate) unsafe fn stage_view(
        &mut self,
        view: *const CompView,
        stage: i32,
        prm: &LbmWallCompParams,
    ) -> Result<(), KernelError> {
        // SAFETY: live handle; the caller vouches for the view.
        check(unsafe { lbm_wall_comp_cpu_stage(self.raw.as_ptr(), view, stage, prm) })
    }
}

impl GpuCompWall {
    /// Values of buffer `buf` (int64 when `int`), the length the `_view` calls take.
    pub(crate) fn view_values(&self, buf: i32, int: bool) -> Result<usize, KernelError> {
        self.counts.values(buf, int, "GpuCompWall::view_values")
    }

    /// [`GpuCompWall::set`] (`int`: [`GpuCompWall::set_i64`]) on the device buffers of `view`
    /// on `device`, waiting for `stream` (a `cudaStream_t`).
    ///
    /// # Safety
    /// `view` points at a view of live device buffers on `device` that hold the slots of its
    /// `n_patches`; `stream` is a live stream there; `src` holds `len` values.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn set_view(
        &mut self,
        view: *const CompView,
        device: i32,
        stream: *mut c_void,
        buf: i32,
        src: *const c_void,
        len: usize,
        int: bool,
    ) -> Result<(), KernelError> {
        let n = self.counts.values(buf, int, "GpuCompWall::set_view")?;
        if len != n {
            return Err(KernelError::invalid(format!("GpuCompWall::set_view: {len} values for {n}")));
        }
        // SAFETY: live handle; the caller vouches for the view, the stream and src.
        check(unsafe { lbm_wall_comp_gpu_set_view(self.raw.as_ptr(), view, device, stream, buf, src, n as u64) })
    }

    /// [`GpuCompWall::get`] (`int`: [`GpuCompWall::get_i64`]) on the device buffers of `view`.
    ///
    /// # Safety
    /// As [`GpuCompWall::set_view`]; `dst` holds `len` values.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn get_view(
        &mut self,
        view: *const CompView,
        device: i32,
        stream: *mut c_void,
        buf: i32,
        dst: *mut c_void,
        len: usize,
        int: bool,
    ) -> Result<(), KernelError> {
        let n = self.counts.values(buf, int, "GpuCompWall::get_view")?;
        if len != n {
            return Err(KernelError::invalid(format!("GpuCompWall::get_view: {len} values for {n}")));
        }
        // SAFETY: live handle; the caller vouches for the view, the stream and dst.
        check(unsafe { lbm_wall_comp_gpu_get_view(self.raw.as_ptr(), view, device, stream, buf, dst, n as u64) })
    }

    /// [`GpuCompWall::stage`] on the device buffers of `view`, queued on `stream`.
    ///
    /// # Safety
    /// As [`GpuCompWall::set_view`].
    pub(crate) unsafe fn stage_view(
        &mut self,
        view: *const CompView,
        device: i32,
        stream: *mut c_void,
        stage: i32,
        prm: &LbmWallCompParams,
    ) -> Result<(), KernelError> {
        // SAFETY: live handle; the caller vouches for the view and the stream.
        check(unsafe { lbm_wall_comp_gpu_stage_view(self.raw.as_ptr(), view, device, stream, stage, prm) })
    }
}
// END AMR pool block

// ---------------------------------------------------------------- parts (wall_kernel.md 8.11)

/// The tiers of a device's part of the table (`lbm_wall::sim::comp::TablePart`): table nodes
/// `[0, n_own)` are the device's own and take every stage, `[n_own, n_col)` take MACRO,
/// WALL_FUNCTION and COLLIDE, the rest MACRO; ring cells `[0, ring_own)` and
/// `[ring_own, ring_col)` likewise. A wall level starts with every entry its own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WallTiers {
    pub n_own: usize,
    pub n_col: usize,
    pub ring_own: usize,
    pub ring_col: usize,
}

unsafe extern "C" {
    fn lbm_wall_comp_cpu_set_tiers(level: *mut LbmWallCompCpu, n_own: i64, n_col: i64, ring_own: i64, ring_col: i64) -> i32;
    fn lbm_wall_comp_gpu_set_tiers(level: *mut LbmWallCompGpu, n_own: i64, n_col: i64, ring_own: i64, ring_col: i64) -> i32;
    fn lbm_wall_comp_cpu_get_rows(
        level: *const LbmWallCompCpu,
        on: *const CompView,
        buf: i32,
        rows: *const i64,
        n_rows: u64,
        dst: *mut c_void,
        values: u64,
    ) -> i32;
    fn lbm_wall_comp_cpu_set_rows(
        level: *mut LbmWallCompCpu,
        on: *const CompView,
        buf: i32,
        rows: *const i64,
        n_rows: u64,
        src: *const c_void,
        values: u64,
    ) -> i32;
    fn lbm_wall_comp_gpu_get_rows(
        level: *mut LbmWallCompGpu,
        on: *mut RawGpuComp,
        buf: i32,
        rows: *const i64,
        n_rows: u64,
        dst: *mut c_void,
        values: u64,
    ) -> i32;
    fn lbm_wall_comp_gpu_set_rows(
        level: *mut LbmWallCompGpu,
        on: *mut RawGpuComp,
        buf: i32,
        rows: *const i64,
        n_rows: u64,
        src: *const c_void,
        values: u64,
    ) -> i32;
    fn lbm_wall_comp_gpu_get_rows_view(
        level: *mut LbmWallCompGpu,
        on: *const CompView,
        device: i32,
        stream: *mut c_void,
        buf: i32,
        rows: *const i64,
        n_rows: u64,
        dst: *mut c_void,
        values: u64,
    ) -> i32;
    fn lbm_wall_comp_gpu_set_rows_view(
        level: *mut LbmWallCompGpu,
        on: *const CompView,
        device: i32,
        stream: *mut c_void,
        buf: i32,
        rows: *const i64,
        n_rows: u64,
        src: *const c_void,
        values: u64,
    ) -> i32;
}

/// Words of a row transfer of `n_rows` rows: 27 for F (the raw slots), one for A (the bits of
/// f64), E (int64), `nu~` of the Spalart-Allmaras model (the bits of f64,
/// `docs/spec/turbulence.md` 9.4), and `omega` and `S F2` of the k-omega SST model (14.8).
fn row_words(buf: i32, n_rows: usize, who: &str) -> Result<usize, KernelError> {
    match buf {
        LBM_WALL_COMP_BUF_F => Ok(lbm_core::Q * n_rows),
        LBM_WALL_COMP_BUF_A | LBM_WALL_COMP_BUF_E | LBM_WALL_COMP_BUF_NT | LBM_WALL_COMP_BUF_OMEGA | LBM_WALL_COMP_BUF_SF => Ok(n_rows),
        _ => Err(KernelError::invalid(format!("{who}: buffer {buf} (rows of F, A, E or the turbulence model)"))),
    }
}

impl Counts {
    /// The tiers, checked against the counts.
    fn tiers(&self, t: WallTiers, who: &str) -> Result<[i64; 4], KernelError> {
        if t.n_own > t.n_col || t.n_col > self.n_nodes || t.ring_own > t.ring_col || t.ring_col > self.n_ring {
            return Err(KernelError::invalid(format!(
                "{who}: tiers {t:?} of {} table nodes and {} ring cells",
                self.n_nodes, self.n_ring
            )));
        }
        Ok([t.n_own, t.n_col, t.ring_own, t.ring_col].map(|v| v as i64))
    }
}

impl CpuCompWall {
    /// The tiers of a device's part ([`WallTiers`]).
    pub fn set_tiers(&mut self, t: WallTiers) -> Result<(), KernelError> {
        let [a, b, c, d] = self.counts.tiers(t, "CpuCompWall::set_tiers")?;
        // SAFETY: live handle.
        check(unsafe { lbm_wall_comp_cpu_set_tiers(self.raw.as_ptr(), a, b, c, d) })
    }

    /// Buffer `buf` (F, A or E) of the masked cells `rows` (table node `i` below
    /// [`CpuCompWall::n_nodes`], ring cell `i - n_nodes`; F of table nodes only), in the order
    /// of `rows`, as words: the raw slots of the source F (27 per table node), the bits of A, E.
    pub fn get_rows(&self, level: &mut CompLevel, prm: &LbmWallCompParams, buf: i32, rows: &[i64]) -> Result<Vec<u64>, KernelError> {
        let mut out = vec![0u64; row_words(buf, rows.len(), "CpuCompWall::get_rows")?];
        let view = level.checked_view(&prm.comp)?;
        // SAFETY: live handle; the view's buffers belong to `level`, held mutably; out holds the
        // words of the rows.
        check(unsafe {
            lbm_wall_comp_cpu_get_rows(self.raw.as_ptr(), &view, buf, rows.as_ptr(), rows.len() as u64, out.as_mut_ptr().cast(), out.len() as u64)
        })?;
        Ok(out)
    }

    /// Writes what [`CpuCompWall::get_rows`] reads.
    pub fn set_rows(&mut self, level: &mut CompLevel, prm: &LbmWallCompParams, buf: i32, rows: &[i64], data: &[u64]) -> Result<(), KernelError> {
        let n = row_words(buf, rows.len(), "CpuCompWall::set_rows")?;
        if data.len() != n {
            return Err(KernelError::invalid(format!("CpuCompWall::set_rows: {} words for {n}", data.len())));
        }
        let view = level.checked_view(&prm.comp)?;
        // SAFETY: as get_rows; data holds the words of the rows.
        check(unsafe {
            lbm_wall_comp_cpu_set_rows(self.raw.as_ptr(), &view, buf, rows.as_ptr(), rows.len() as u64, data.as_ptr().cast(), n as u64)
        })
    }

    /// [`CpuCompWall::get_rows`] on the buffers of `view`.
    ///
    /// # Safety
    /// As [`CpuCompWall::set_view`].
    pub(crate) unsafe fn get_rows_view(&self, view: *const CompView, buf: i32, rows: &[i64]) -> Result<Vec<u64>, KernelError> {
        let mut out = vec![0u64; row_words(buf, rows.len(), "CpuCompWall::get_rows_view")?];
        // SAFETY: live handle; the caller vouches for the view; out holds the words.
        check(unsafe {
            lbm_wall_comp_cpu_get_rows(self.raw.as_ptr(), view, buf, rows.as_ptr(), rows.len() as u64, out.as_mut_ptr().cast(), out.len() as u64)
        })?;
        Ok(out)
    }

    /// [`CpuCompWall::set_rows`] on the buffers of `view`.
    ///
    /// # Safety
    /// As [`CpuCompWall::set_view`].
    pub(crate) unsafe fn set_rows_view(&mut self, view: *const CompView, buf: i32, rows: &[i64], data: &[u64]) -> Result<(), KernelError> {
        let n = row_words(buf, rows.len(), "CpuCompWall::set_rows_view")?;
        if data.len() != n {
            return Err(KernelError::invalid(format!("CpuCompWall::set_rows_view: {} words for {n}", data.len())));
        }
        // SAFETY: live handle; the caller vouches for the view; data holds the words.
        check(unsafe {
            lbm_wall_comp_cpu_set_rows(self.raw.as_ptr(), view, buf, rows.as_ptr(), rows.len() as u64, data.as_ptr().cast(), n as u64)
        })
    }
}

impl GpuCompWall {
    pub fn n_ring(&self) -> usize {
        self.counts.n_ring
    }

    /// As [`CpuCompWall::set_tiers`].
    pub fn set_tiers(&mut self, t: WallTiers) -> Result<(), KernelError> {
        let [a, b, c, d] = self.counts.tiers(t, "GpuCompWall::set_tiers")?;
        // SAFETY: live handle.
        check(unsafe { lbm_wall_comp_gpu_set_tiers(self.raw.as_ptr(), a, b, c, d) })
    }

    /// As [`CpuCompWall::get_rows`] (waits for the level's stream).
    pub fn get_rows(&mut self, level: &mut GpuCompLevel, buf: i32, rows: &[i64]) -> Result<Vec<u64>, KernelError> {
        let mut out = vec![0u64; row_words(buf, rows.len(), "GpuCompWall::get_rows")?];
        // SAFETY: live handles; out holds the words of the rows.
        check(unsafe {
            lbm_wall_comp_gpu_get_rows(self.raw.as_ptr(), level.raw(), buf, rows.as_ptr(), rows.len() as u64, out.as_mut_ptr().cast(), out.len() as u64)
        })?;
        Ok(out)
    }

    /// As [`CpuCompWall::set_rows`].
    pub fn set_rows(&mut self, level: &mut GpuCompLevel, buf: i32, rows: &[i64], data: &[u64]) -> Result<(), KernelError> {
        let n = row_words(buf, rows.len(), "GpuCompWall::set_rows")?;
        if data.len() != n {
            return Err(KernelError::invalid(format!("GpuCompWall::set_rows: {} words for {n}", data.len())));
        }
        // SAFETY: live handles; data holds the words of the rows.
        check(unsafe {
            lbm_wall_comp_gpu_set_rows(self.raw.as_ptr(), level.raw(), buf, rows.as_ptr(), rows.len() as u64, data.as_ptr().cast(), n as u64)
        })
    }

    /// [`GpuCompWall::get_rows`] on the device buffers of `view`, waiting for `stream`.
    ///
    /// # Safety
    /// As [`GpuCompWall::set_view`].
    pub(crate) unsafe fn get_rows_view(
        &mut self,
        view: *const CompView,
        device: i32,
        stream: *mut c_void,
        buf: i32,
        rows: &[i64],
    ) -> Result<Vec<u64>, KernelError> {
        let mut out = vec![0u64; row_words(buf, rows.len(), "GpuCompWall::get_rows_view")?];
        // SAFETY: live handle; the caller vouches for the view and the stream; out holds the words.
        check(unsafe {
            lbm_wall_comp_gpu_get_rows_view(
                self.raw.as_ptr(),
                view,
                device,
                stream,
                buf,
                rows.as_ptr(),
                rows.len() as u64,
                out.as_mut_ptr().cast(),
                out.len() as u64,
            )
        })?;
        Ok(out)
    }

    /// [`GpuCompWall::set_rows`] on the device buffers of `view`, waiting for `stream`.
    ///
    /// # Safety
    /// As [`GpuCompWall::set_view`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn set_rows_view(
        &mut self,
        view: *const CompView,
        device: i32,
        stream: *mut c_void,
        buf: i32,
        rows: &[i64],
        data: &[u64],
    ) -> Result<(), KernelError> {
        let n = row_words(buf, rows.len(), "GpuCompWall::set_rows_view")?;
        if data.len() != n {
            return Err(KernelError::invalid(format!("GpuCompWall::set_rows_view: {} words for {n}", data.len())));
        }
        // SAFETY: live handle; the caller vouches for the view and the stream; data holds the
        // words.
        check(unsafe {
            lbm_wall_comp_gpu_set_rows_view(
                self.raw.as_ptr(),
                view,
                device,
                stream,
                buf,
                rows.as_ptr(),
                rows.len() as u64,
                data.as_ptr().cast(),
                n as u64,
            )
        })
    }
}

// ==================== ranges of a CPU stage (the host's threads): begin
/// The loops of a stage, in the order [`CpuCompWall::stage`] runs them: surfels (REFLECT),
/// table nodes, ring cells, links (FLUX).
pub const LBM_WALL_COMP_PARTS: i32 = 4;

unsafe extern "C" {
    fn lbm_wall_comp_cpu_stage_count(level: *const LbmWallCompCpu, stage: i32, part: i32, count: *mut i64) -> i32;
    fn lbm_wall_comp_cpu_stage_range(
        level: *mut LbmWallCompCpu,
        on: *const CompView,
        stage: i32,
        params: *const LbmWallCompParams,
        part: i32,
        begin: i64,
        end: i64,
    ) -> i32;
}

/// The handle of a [`CpuCompWall`] for the ranges of one loop on several threads.
#[derive(Clone, Copy)]
pub(crate) struct CpuCompWallRanges(*mut LbmWallCompCpu);
// SAFETY: the ranges of one loop of a stage write their own elements only (the GPU build runs
// the loop as one launch) and record the working range atomically; the loop ends before the
// level is used otherwise.
unsafe impl Send for CpuCompWallRanges {}
unsafe impl Sync for CpuCompWallRanges {}

impl CpuCompWallRanges {
    /// Elements `[begin, end)` of loop `part` of `stage` on the buffers of `view`.
    ///
    /// # Safety
    /// As [`CpuCompWall::set_view`]; no other loop of the level runs at the same time, and the
    /// ranges of this loop that run at the same time do not overlap.
    pub(crate) unsafe fn run(self, view: *const CompView, stage: i32, prm: &LbmWallCompParams, part: i32, begin: u64, end: u64) -> Result<(), KernelError> {
        // SAFETY: live handle (the wall outlives the loop); the caller vouches for the rest.
        check(unsafe { lbm_wall_comp_cpu_stage_range(self.0, view, stage, prm, part, begin as i64, end as i64) })
    }
}

impl CpuCompWall {
    /// The elements of loop `part` (below [`LBM_WALL_COMP_PARTS`]) of `stage`: 0 when the
    /// stage has no such loop.
    pub(crate) fn stage_count(&self, stage: i32, part: i32) -> Result<u64, KernelError> {
        let mut n = 0i64;
        // SAFETY: live handle, valid out pointer.
        check(unsafe { lbm_wall_comp_cpu_stage_count(self.raw.as_ptr(), stage, part, &mut n) })?;
        u64::try_from(n).map_err(|_| KernelError::invalid(format!("CpuCompWall::stage_count: {n}")))
    }

    /// The handle for the ranges of a loop; the wall is held mutably while they run.
    pub(crate) fn ranges(&mut self) -> CpuCompWallRanges {
        CpuCompWallRanges(self.raw.as_ptr())
    }
}
// ==================== ranges of a CPU stage: end

// ==================== wall columns: begin (docs/spec/wall_column.md)
/// What the columns read of a cell: `drho`, `u`, `theta` and `nu~` in lattice units of the
/// level (`LBM_WALL_COMP_CELL_VALUES`).
pub const CELL_VALUES: usize = 7;
/// What they give back: the change of `u`, the new `nu~` and how much of the cell is of the
/// layer (`LBM_WALL_COMP_CELL_BACK`).
pub const CELL_BACK: usize = 6;
/// Four per table node: the wall stress given to it (`tau`, direction) in lattice units;
/// `tau < 0`, as a level is made, leaves the node to the wall law.
pub const LBM_WALL_COMP_BUF_STRESS: i32 = 21;

/// A cell of the list that the level does not hold (`LBM_WALL_COMP_CELL_AWAY`).
pub const CELL_AWAY: i64 = i64::MIN;

unsafe extern "C" {
    fn lbm_wall_comp_cpu_set_cells(level: *mut LbmWallCompCpu, refs: *const i64, n: u64) -> i32;
    fn lbm_wall_comp_gpu_set_cells(level: *mut LbmWallCompGpu, refs: *const i64, n: u64) -> i32;
    fn lbm_wall_comp_cpu_get_cells(
        level: *const LbmWallCompCpu,
        on: *const CompView,
        params: *const LbmWallCompParams,
        begin: u64,
        end: u64,
        values: *mut f64,
    ) -> i32;
    fn lbm_wall_comp_cpu_put_cells(
        level: *mut LbmWallCompCpu,
        on: *const CompView,
        params: *const LbmWallCompParams,
        begin: u64,
        end: u64,
        with_f: i32,
        back: *const f64,
    ) -> i32;
    fn lbm_wall_comp_gpu_get_cells(
        level: *mut LbmWallCompGpu,
        on: *mut RawGpuComp,
        params: *const LbmWallCompParams,
        begin: u64,
        end: u64,
        values: *mut f64,
    ) -> i32;
    fn lbm_wall_comp_gpu_put_cells(
        level: *mut LbmWallCompGpu,
        on: *mut RawGpuComp,
        params: *const LbmWallCompParams,
        begin: u64,
        end: u64,
        with_f: i32,
        back: *const f64,
    ) -> i32;
    fn lbm_wall_comp_gpu_get_cells_view(
        level: *mut LbmWallCompGpu,
        on: *const CompView,
        device: i32,
        stream: *mut c_void,
        params: *const LbmWallCompParams,
        begin: u64,
        end: u64,
        values: *mut f64,
    ) -> i32;
    fn lbm_wall_comp_gpu_put_cells_view(
        level: *mut LbmWallCompGpu,
        on: *const CompView,
        device: i32,
        stream: *mut c_void,
        params: *const LbmWallCompParams,
        begin: u64,
        end: u64,
        with_f: i32,
        back: *const f64,
    ) -> i32;
    fn lbm_wall_comp_cpu_put_stress(level: *mut LbmWallCompCpu, nodes: *const u32, stress: *const f64, n: u64) -> i32;
    fn lbm_wall_comp_gpu_put_stress(
        level: *mut LbmWallCompGpu,
        stream: *mut c_void,
        nodes: *const u32,
        stress: *const f64,
        n: u64,
    ) -> i32;
}

/// `range` lies in the first `n` entries of the list.
fn cell_range(range: &std::ops::Range<u64>, n: usize, who: &str) -> Result<(), KernelError> {
    if range.start > range.end || range.end > n as u64 {
        return Err(KernelError::invalid(format!("{who}: the cells {range:?} of {n}")));
    }
    Ok(())
}

impl CpuCompWall {
    /// The cells that the columns know, in place of the list before: `refs[k] >= 0` is a patch
    /// slot of the level (patch * 64 + cell) that holds no table node, [`CELL_AWAY`] a cell the
    /// level does not hold, any other `refs[k] < 0` table node `-1 - refs[k]`.
    pub fn set_cells(&mut self, refs: &[i64]) -> Result<(), KernelError> {
        // SAFETY: live handle; refs holds its length of values.
        check(unsafe { lbm_wall_comp_cpu_set_cells(self.raw.as_ptr(), refs.as_ptr(), refs.len() as u64) })
    }

    /// What the columns read of the entries `range` of the list, after stage MACRO.
    pub fn get_cells(
        &self,
        level: &mut CompLevel,
        prm: &LbmWallCompParams,
        range: std::ops::Range<u64>,
        columns: &mut CpuColumns,
    ) -> Result<(), KernelError> {
        cell_range(&range, columns.counts().cells, "CpuCompWall::get_cells")?;
        let view = level.checked_view(&prm.comp)?;
        // SAFETY: live handles; the view's buffers belong to `level`; the columns hold the
        // values of the range.
        check(unsafe { lbm_wall_comp_cpu_get_cells(self.raw.as_ptr(), &view, prm, range.start, range.end, columns.ports.values) })
    }

    /// The changes of the columns into the entries `range`, before stage WALL_FUNCTION: `M`,
    /// `A`, `nu~` and with `with_f` the populations. Without it the entries are copies of
    /// another device's cells.
    pub fn put_cells(
        &mut self,
        level: &mut CompLevel,
        prm: &LbmWallCompParams,
        range: std::ops::Range<u64>,
        with_f: bool,
        columns: &CpuColumns,
    ) -> Result<(), KernelError> {
        cell_range(&range, columns.counts().under, "CpuCompWall::put_cells")?;
        let view = level.checked_view(&prm.comp)?;
        // SAFETY: live handles; the view's buffers belong to `level`, held mutably; the columns
        // hold the changes of the range.
        check(unsafe {
            let back = columns.ports.back;
            lbm_wall_comp_cpu_put_cells(self.raw.as_ptr(), &view, prm, range.start, range.end, i32::from(with_f), back)
        })
    }

    /// The wall stress of the columns into their table nodes, before stage WALL_FUNCTION.
    pub fn put_stress(&mut self, columns: &CpuColumns) -> Result<(), KernelError> {
        let p = &columns.ports;
        // SAFETY: live handles; the columns hold a stress for each of their nodes.
        check(unsafe { lbm_wall_comp_cpu_put_stress(self.raw.as_ptr(), p.nodes, p.stress, columns.counts().walls as u64) })
    }
}

/// A wall level and the arrays of its columns for the ranges of a loop over the cells.
#[derive(Clone, Copy)]
pub(crate) struct CellRanges {
    wall: *mut LbmWallCompCpu,
    values: *mut f64,
    back: *const f64,
}
// SAFETY: the ranges of one loop read and write the entries of their own cells only.
unsafe impl Send for CellRanges {}
unsafe impl Sync for CellRanges {}

impl CellRanges {
    /// [`CpuCompWall::get_cells`] on the buffers of `view`.
    ///
    /// # Safety
    /// As [`CpuCompWall::set_view`]; the range lies in the list; nothing writes `M` at the same
    /// time, and the ranges that run at the same time do not overlap.
    pub(crate) unsafe fn get(
        self,
        view: *const CompView,
        prm: &LbmWallCompParams,
        begin: u64,
        end: u64,
    ) -> Result<(), KernelError> {
        // SAFETY: live handles; the caller vouches for the view and the range.
        check(unsafe { lbm_wall_comp_cpu_get_cells(self.wall, view, prm, begin, end, self.values) })
    }

    /// [`CpuCompWall::put_cells`] on the buffers of `view`.
    ///
    /// # Safety
    /// As [`CellRanges::get`].
    pub(crate) unsafe fn put(
        self,
        view: *const CompView,
        prm: &LbmWallCompParams,
        begin: u64,
        end: u64,
        with_f: bool,
    ) -> Result<(), KernelError> {
        // SAFETY: as get.
        check(unsafe { lbm_wall_comp_cpu_put_cells(self.wall, view, prm, begin, end, i32::from(with_f), self.back) })
    }
}

impl CpuCompWall {
    /// The handles for the ranges of a loop over the cells; wall and columns are held mutably
    /// while they run.
    pub(crate) fn cell_ranges(&mut self, columns: &mut CpuColumns) -> CellRanges {
        CellRanges { wall: self.raw.as_ptr(), values: columns.ports.values, back: columns.ports.back }
    }
}

impl GpuCompWall {
    /// As [`CpuCompWall::set_cells`]; takes 8 bytes of the device for each.
    pub fn set_cells(&mut self, refs: &[i64]) -> Result<(), KernelError> {
        // SAFETY: live handle; refs holds its length of values.
        check(unsafe { lbm_wall_comp_gpu_set_cells(self.raw.as_ptr(), refs.as_ptr(), refs.len() as u64) })
    }

    /// As [`CpuCompWall::get_cells`], queued on the level's stream.
    pub fn get_cells(
        &mut self,
        level: &mut GpuCompLevel,
        prm: &LbmWallCompParams,
        range: std::ops::Range<u64>,
        columns: &mut GpuColumns,
    ) -> Result<(), KernelError> {
        cell_range(&range, columns.counts().cells, "GpuCompWall::get_cells")?;
        // SAFETY: live handles; the columns hold the values of the range.
        check(unsafe { lbm_wall_comp_gpu_get_cells(self.raw.as_ptr(), level.raw(), prm, range.start, range.end, columns.ports.values) })
    }

    /// As [`CpuCompWall::put_cells`], queued on the level's stream.
    pub fn put_cells(
        &mut self,
        level: &mut GpuCompLevel,
        prm: &LbmWallCompParams,
        range: std::ops::Range<u64>,
        with_f: bool,
        columns: &GpuColumns,
    ) -> Result<(), KernelError> {
        cell_range(&range, columns.counts().under, "GpuCompWall::put_cells")?;
        // SAFETY: live handles; the columns hold the changes of the range.
        check(unsafe {
            let back = columns.ports.back;
            lbm_wall_comp_gpu_put_cells(self.raw.as_ptr(), level.raw(), prm, range.start, range.end, i32::from(with_f), back)
        })
    }

    /// As [`CpuCompWall::put_stress`], queued on `stream`.
    pub fn put_stress(&mut self, stream: Stream, columns: &GpuColumns) -> Result<(), KernelError> {
        let p = &columns.ports;
        // SAFETY: live handles; the columns hold a stress for each of their nodes.
        check(unsafe { lbm_wall_comp_gpu_put_stress(self.raw.as_ptr(), stream.0, p.nodes, p.stress, columns.counts().walls as u64) })
    }

    /// [`GpuCompWall::get_cells`] on the device buffers of `view`, queued on `stream`.
    ///
    /// # Safety
    /// As [`GpuCompWall::set_view`]; the columns are on `device`.
    pub(crate) unsafe fn get_cells_view(
        &mut self,
        view: *const CompView,
        device: i32,
        stream: *mut c_void,
        prm: &LbmWallCompParams,
        range: std::ops::Range<u64>,
        columns: &mut GpuColumns,
    ) -> Result<(), KernelError> {
        cell_range(&range, columns.counts().cells, "GpuCompWall::get_cells_view")?;
        // SAFETY: live handles; the caller vouches for the view and the stream; the columns hold
        // the values of the range.
        check(unsafe {
            let values = columns.ports.values;
            lbm_wall_comp_gpu_get_cells_view(self.raw.as_ptr(), view, device, stream, prm, range.start, range.end, values)
        })
    }

    /// [`GpuCompWall::put_cells`] on the device buffers of `view`, queued on `stream`.
    ///
    /// # Safety
    /// As [`GpuCompWall::get_cells_view`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn put_cells_view(
        &mut self,
        view: *const CompView,
        device: i32,
        stream: *mut c_void,
        prm: &LbmWallCompParams,
        range: std::ops::Range<u64>,
        with_f: bool,
        columns: &GpuColumns,
    ) -> Result<(), KernelError> {
        cell_range(&range, columns.counts().under, "GpuCompWall::put_cells_view")?;
        // SAFETY: live handles; the caller vouches for the view and the stream; the columns hold
        // the changes of the range.
        check(unsafe {
            let (back, with_f) = (columns.ports.back, i32::from(with_f));
            lbm_wall_comp_gpu_put_cells_view(self.raw.as_ptr(), view, device, stream, prm, range.start, range.end, with_f, back)
        })
    }
}
// ==================== wall columns: end
