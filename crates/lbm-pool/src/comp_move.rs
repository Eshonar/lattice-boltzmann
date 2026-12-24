//! The compressible part of the data move of a regrid (`docs/spec/amr_pool.md` 6.9,
//! `docs/spec/compressible.md` 13.8): the total energy E, its remainder r and the entropy
//! variable A of every real patch that the change made. A child of a refined leaf takes the
//! limited linear reconstruction of its parent cell's E (the children sum to it exactly) and
//! the parent's A; a merged patch takes the exact sum of its eight old children's E and their
//! mass-weighted A. The sum of `E * N_l + r` over the real fluid cells does not change.
//!
//! It runs at step 6 of [`data_move`](crate::data_move), next to
//! [`move_data`](crate::data_move::move_data), on the same saved kernel rows and lists. The
//! distribution of the compressible model between levels (the compressible form of
//! `reconstruct.md`) is not defined yet (`compressible.md` 13.10, 2), so F of a compressible
//! run has no move yet.

use lbm_kernels::ffi::NbrIx;
use lbm_kernels::pool_move_comp_ffi as ffi;
use lbm_kernels::KernelError;

use crate::data_move::MoveExec;
use crate::devbuf::DeviceBuf;
use crate::tree::{Derived, List};

const CELLS: usize = 64;
const NBR: usize = 27;

/// The finest level a run may have above level 0: `N = 8^10 = 2^30` fits the remainder.
pub const MAX_LEVELS_BELOW: u8 = 10;

/// Slot-indexed compressible state of the data pool in host memory (`compressible.md` 13.3):
/// `e` `[slots][64]` (`ENERGY_NONE` = none), `r` `[slots][64]` (the remainder of E in `1/N_l`
/// of its unit; every slot has one, since a slot may hold any level), `a` `[slots][64]`, `m`
/// `[slots][n_macro][64]` (drho in entry 0) and `flags` `[slots][64]`. With the
/// Spalart-Allmaras model ([`CompSlotFields::enable_sa`], `docs/spec/turbulence.md` 9.5) also
/// `nt` and `dist`, and with the k-omega SST model ([`CompSlotFields::enable_sst`], 14.8)
/// `sst` and `mt` too.
#[derive(Clone, Debug, PartialEq)]
pub struct CompSlotFields {
    pub e: Vec<i64>,
    pub r: Vec<u32>,
    pub a: Vec<f64>,
    pub m: Vec<f64>,
    pub flags: Vec<u8>,
    pub n_macro: usize,
    /// The stored `nu~` of the Spalart-Allmaras model, `[slots][64]` in the lattice units of
    /// level 0 (the same on every level); empty without the model.
    pub nt: Vec<f64>,
    /// The wall distance of the model, `[slots][64]` in cells of the slot's level: the
    /// caller's, also for the slots a regrid fills (as the cell flags); empty without the
    /// model.
    pub dist: Vec<f32>,
    /// The fields hold `nt` and `dist`.
    pub(crate) sa: bool,
    /// `omega` and `S F2` of the k-omega SST model, `[slots][2][64]` in the lattice units of
    /// level 0 (`docs/spec/turbulence.md` 14.8; the model's `k` is `nt`); empty without the
    /// model.
    pub sst: Vec<f64>,
    /// What the macroscopic pass writes with the SST model, `[slots][2][64]`: `omega` and the
    /// eddy viscosity of the step; empty without the model.
    pub mt: Vec<f64>,
    /// The fields hold `sst` and `mt` (and `nt` and `dist`).
    pub(crate) sst_on: bool,
}

/// `omega` and `S F2` of a slot nobody has written (stored units): above zero, so that the eddy
/// viscosity `a1 k / max(a1 omega, S F2)` of its cells is zero and never 0 / 0.
pub const SST_FILL: f64 = 1.0;

/// The wall distance of a slot the caller gave none (in cells): so far that the wall terms of
/// the model vanish to rounding, as a slot's cells are fluid until the caller says otherwise.
pub const SA_DIST_FAR: f32 = 1.0e30;

impl CompSlotFields {
    /// `slots` slots of zeros, all cells fluid; `n_macro` 6, 7 or 8.
    pub fn new(slots: u64, n_macro: usize) -> Self {
        let s = slots as usize;
        CompSlotFields {
            e: vec![0; s * CELLS],
            r: vec![0; s * CELLS],
            a: vec![0.0; s * CELLS],
            m: vec![0.0; s * n_macro * CELLS],
            flags: vec![0; s * CELLS],
            n_macro,
            nt: Vec::new(),
            dist: Vec::new(),
            sa: false,
            sst: Vec::new(),
            mt: Vec::new(),
            sst_on: false,
        }
    }

    pub fn slots(&self) -> u64 {
        (self.flags.len() / CELLS) as u64
    }

    /// Adds the fields of the Spalart-Allmaras model (`docs/spec/turbulence.md` 9.5): `nu~`
    /// zero and the wall distance [`SA_DIST_FAR`] in every slot, and in the slots a later
    /// [`CompSlotFields::grow`] adds. Fields that have them stay as they are.
    pub fn enable_sa(&mut self) {
        let n = self.flags.len();
        self.sa = true;
        self.nt.resize(n, 0.0);
        self.dist.resize(n, SA_DIST_FAR);
    }

    /// Whether the fields hold `nu~` and the wall distance of the Spalart-Allmaras model.
    pub fn sa(&self) -> bool {
        self.sa
    }

    /// Adds the fields of the k-omega SST model (`docs/spec/turbulence.md` 14.8) to those of
    /// [`CompSlotFields::enable_sa`], whose `nt` holds `k`: `omega` and `S F2` [`SST_FILL`] and
    /// the copies zero in every slot, and in the slots a later [`CompSlotFields::grow`] adds.
    /// Fields that have them stay as they are.
    pub fn enable_sst(&mut self) {
        self.enable_sa();
        let n = 2 * self.flags.len();
        self.sst_on = true;
        self.sst.resize(n, SST_FILL);
        self.mt.resize(n, 0.0);
    }

    /// Whether the fields hold those of the k-omega SST model.
    pub fn sst(&self) -> bool {
        self.sst_on
    }

    /// Raises the slots to `slots` (never lowers them); new slots hold zeros, fluid.
    pub fn grow(&mut self, slots: u64) {
        let s = slots as usize;
        if s * CELLS <= self.flags.len() {
            return;
        }
        self.e.resize(s * CELLS, 0);
        self.r.resize(s * CELLS, 0);
        self.a.resize(s * CELLS, 0.0);
        self.m.resize(s * self.n_macro * CELLS, 0.0);
        self.flags.resize(s * CELLS, 0);
        if self.sa {
            self.nt.resize(s * CELLS, 0.0);
            self.dist.resize(s * CELLS, SA_DIST_FAR);
        }
        if self.sst_on {
            self.sst.resize(2 * s * CELLS, SST_FILL);
            self.mt.resize(2 * s * CELLS, 0.0);
        }
    }

    pub(crate) fn check(&self, who: &str) -> Result<u64, KernelError> {
        let s = self.slots() as usize;
        if !matches!(self.n_macro, 6..=8) {
            return Err(KernelError::invalid(format!("{who}: n_macro {} (6, 7 or 8)", self.n_macro)));
        }
        if [self.e.len(), self.r.len(), self.a.len(), self.flags.len()].iter().any(|&n| n != s * CELLS)
            || self.m.len() != s * self.n_macro * CELLS
        {
            return Err(KernelError::invalid(format!(
                "{who}: buffers of {} E, {} r, {} A, {} M and {} flag entries are no slot fields",
                self.e.len(),
                self.r.len(),
                self.a.len(),
                self.m.len(),
                self.flags.len()
            )));
        }
        let want = if self.sa { s * CELLS } else { 0 };
        if self.nt.len() != want || self.dist.len() != want {
            return Err(KernelError::invalid(format!(
                "{who}: {} values of nu~ and {} wall distances for {s} slots {} the Spalart-Allmaras model",
                self.nt.len(),
                self.dist.len(),
                if self.sa { "with" } else { "without" }
            )));
        }
        let want = if self.sst_on { 2 * s * CELLS } else { 0 };
        if self.sst.len() != want || self.mt.len() != want || (self.sst_on && !self.sa) {
            return Err(KernelError::invalid(format!(
                "{who}: {} values of omega and S F2 and {} copies for {s} slots {} the k-omega SST model",
                self.sst.len(),
                self.mt.len(),
                if self.sst_on { "with" } else { "without" }
            )));
        }
        Ok(s as u64)
    }

    pub(crate) fn raw(
        &mut self,
        nbr_old: &[i64],
        levels_below: i32,
        who: &str,
    ) -> Result<ffi::LbmPoolCompMoveFields, KernelError> {
        let n = self.check(who)?;
        if (nbr_old.len() as u64) < n * NBR as u64 {
            return Err(KernelError::invalid(format!(
                "{who}: {n} slots of fields, saved rows for {}",
                nbr_old.len() / NBR
            )));
        }
        Ok(ffi::LbmPoolCompMoveFields {
            e: self.e.as_mut_ptr(),
            r: self.r.as_mut_ptr(),
            a: self.a.as_mut_ptr(),
            m: self.m.as_ptr(),
            flags: self.flags.as_ptr(),
            nbr_old: nbr_old.as_ptr() as *const NbrIx,
            n_slots: n,
            n_macro: self.n_macro as i32,
            levels_below,
        })
    }
}

/// [`CompSlotFields`] in the memory of one CUDA device.
pub struct GpuCompSlotFields {
    device: i32,
    slots: u64,
    pub(crate) n_macro: usize,
    pub(crate) e: DeviceBuf,
    pub(crate) r: DeviceBuf,
    pub(crate) a: DeviceBuf,
    pub(crate) m: DeviceBuf,
    pub(crate) flags: DeviceBuf,
    /// `nt` and `dist` of the Spalart-Allmaras model ([`CompSlotFields::enable_sa`]).
    pub(crate) sa: Option<(DeviceBuf, DeviceBuf)>,
    /// `sst` and `mt` of the k-omega SST model ([`CompSlotFields::enable_sst`]).
    pub(crate) sst: Option<(DeviceBuf, DeviceBuf)>,
}

impl GpuCompSlotFields {
    /// The host fields copied to `device`.
    pub fn upload(device: i32, host: &CompSlotFields) -> Result<Self, KernelError> {
        let slots = host.check("GpuCompSlotFields::upload")?;
        Ok(GpuCompSlotFields {
            device,
            slots,
            n_macro: host.n_macro,
            e: DeviceBuf::with(device, &host.e)?,
            r: DeviceBuf::with(device, &host.r)?,
            a: DeviceBuf::with(device, &host.a)?,
            m: DeviceBuf::with(device, &host.m)?,
            flags: DeviceBuf::with(device, &host.flags)?,
            sa: if host.sa {
                Some((DeviceBuf::with(device, &host.nt)?, DeviceBuf::with(device, &host.dist)?))
            } else {
                None
            },
            sst: if host.sst_on {
                Some((DeviceBuf::with(device, &host.sst)?, DeviceBuf::with(device, &host.mt)?))
            } else {
                None
            },
        })
    }

    // ==================== fixed pools: begin (amr_pool.md 14.39, C-D49)
    /// `slots` slots of zeros, all cells fluid, E none, made on the device.
    pub fn new(device: i32, slots: u64, n_macro: usize) -> Result<Self, KernelError> {
        let n = slots as usize * 64;
        Ok(GpuCompSlotFields {
            device,
            slots,
            n_macro,
            e: DeviceBuf::filled(device, n, lbm_kernels::comp::ENERGY_NONE)?,
            r: DeviceBuf::filled(device, n, 0u32)?,
            a: DeviceBuf::filled(device, n, 0f64)?,
            m: DeviceBuf::filled(device, n * n_macro, 0f64)?,
            flags: DeviceBuf::filled(device, n, 0u8)?,
            sa: None,
            sst: None,
        })
    }
    // ==================== fixed pools: end

    /// [`CompSlotFields::enable_sa`] on the device.
    pub fn enable_sa(&mut self) -> Result<(), KernelError> {
        if self.sa.is_none() {
            let n = self.slots as usize * 64;
            self.sa = Some((
                DeviceBuf::filled(self.device, n, 0f64)?,
                DeviceBuf::filled(self.device, n, SA_DIST_FAR)?,
            ));
        }
        Ok(())
    }

    /// Whether the fields hold `nu~` and the wall distance of the Spalart-Allmaras model.
    pub fn sa(&self) -> bool {
        self.sa.is_some()
    }

    /// [`CompSlotFields::enable_sst`] on the device.
    pub fn enable_sst(&mut self) -> Result<(), KernelError> {
        self.enable_sa()?;
        if self.sst.is_none() {
            let n = 2 * self.slots as usize * 64;
            self.sst = Some((DeviceBuf::filled(self.device, n, SST_FILL)?, DeviceBuf::filled(self.device, n, 0f64)?));
        }
        Ok(())
    }

    /// Whether the fields hold those of the k-omega SST model.
    pub fn sst(&self) -> bool {
        self.sst.is_some()
    }

    pub fn device(&self) -> i32 {
        self.device
    }

    pub fn slots(&self) -> u64 {
        self.slots
    }

    /// The fields copied back to the host.
    pub fn download(&self) -> Result<CompSlotFields, KernelError> {
        let mut h = CompSlotFields::new(self.slots, self.n_macro);
        self.e.read(&mut h.e)?;
        self.r.read(&mut h.r)?;
        self.a.read(&mut h.a)?;
        self.m.read(&mut h.m)?;
        self.flags.read(&mut h.flags)?;
        if let Some((nt, dist)) = &self.sa {
            h.enable_sa();
            nt.read(&mut h.nt)?;
            dist.read(&mut h.dist)?;
        }
        if let Some((sst, mt)) = &self.sst {
            h.enable_sst();
            sst.read(&mut h.sst)?;
            mt.read(&mut h.mt)?;
        }
        Ok(h)
    }

    /// Replaces the device fields by `host` (any number of slots).
    pub fn replace(&mut self, host: &CompSlotFields) -> Result<(), KernelError> {
        *self = GpuCompSlotFields::upload(self.device, host)?;
        Ok(())
    }

    pub(crate) fn raw(&self, levels_below: i32) -> ffi::LbmPoolCompMoveFields {
        ffi::LbmPoolCompMoveFields {
            e: self.e.ptr() as *mut i64,
            r: self.r.ptr() as *mut u32,
            a: self.a.ptr() as *mut f64,
            m: self.m.ptr() as *const f64,
            flags: self.flags.ptr() as *const u8,
            nbr_old: std::ptr::null(),
            n_slots: self.slots,
            n_macro: self.n_macro as i32,
            levels_below,
        }
    }
}

/// A node pool that can move the compressible state: [`CpuTree`](crate::CpuTree) with
/// [`CompSlotFields`], [`GpuTree`](crate::GpuTree) with [`GpuCompSlotFields`].
pub trait CompMoveExec: MoveExec {
    type CompFields;

    /// The moves of `List::Moves[0 .. n)`, all nodes of one level `levels_below` levels above
    /// the finest level of the run.
    fn move_comp_list(&mut self, fields: &mut Self::CompFields, n: u64, levels_below: i32) -> Result<(), KernelError>;
}

/// E, r and A of every real patch the change made, at step 6 of a regrid (after
/// [`MoveExec::save_rows`], the restructure and the derive). `finest` is L, the finest level of
/// the run (the configured max level), so level `l` has `N_l = 8^(L - l)`. The levels go from
/// the finest to the coarsest: a new child reads E around its parent on the level above, where
/// that level's own moves may write (a ghost slot becoming a new child), so every read sees the
/// tree before the change. Returns the moved patches.
pub fn move_comp<E: CompMoveExec>(
    ex: &mut E,
    derived: &Derived,
    fields: &mut E::CompFields,
    finest: u8,
) -> Result<u64, KernelError> {
    let nl = derived.n_levels();
    if finest > MAX_LEVELS_BELOW || nl > finest as usize + 1 {
        return Err(KernelError::invalid(format!(
            "move_comp: {nl} levels under the finest level {finest} (at most {MAX_LEVELS_BELOW})"
        )));
    }
    let mut moved = 0;
    for l in (0..nl).rev() {
        let r = derived.ranges[l];
        let n = ex.select(
            lbm_kernels::pool_ffi::LBM_POOL_SEL_MOVED,
            List::Patches,
            r[0],
            r[1] - r[0],
            List::Moves,
            0,
        )?;
        if n == 0 {
            continue;
        }
        ex.move_comp_list(fields, n, (finest as usize - l) as i32)?;
        moved += n;
    }
    Ok(moved)
}

// ==================== rows between devices (amr_pool.md 8.4)

/// The slot rows that move between devices are E, r, A, M and the flags: fields with the
/// Spalart-Allmaras model do not move this way yet (`docs/spec/turbulence.md` 9.9, stage K5).
fn sa_rows_refused(sa: bool, who: &str) -> Result<(), KernelError> {
    if sa {
        return Err(KernelError::invalid(format!(
            "{who}: slot fields with the Spalart-Allmaras model do not move between devices yet \
             (turbulence.md 9.9, K5)"
        )));
    }
    Ok(())
}

impl CompSlotFields {
    fn rows(&mut self) -> [crate::multi::HostRows; 5] {
        use std::ffi::c_void;
        let n = self.slots();
        let row = |base: *mut c_void, bytes: usize| crate::multi::HostRows {
            base,
            row_bytes: bytes as u64,
            n_rows: n,
        };
        [
            row(self.e.as_mut_ptr() as *mut c_void, CELLS * 8),
            row(self.r.as_mut_ptr() as *mut c_void, CELLS * 4),
            row(self.a.as_mut_ptr() as *mut c_void, CELLS * 8),
            row(self.m.as_mut_ptr() as *mut c_void, self.n_macro * CELLS * 8),
            row(self.flags.as_mut_ptr() as *mut c_void, CELLS),
        ]
    }
}

impl crate::multi::SlotRows for CompSlotFields {
    fn gather(&mut self, slots: &[u64]) -> Result<Vec<u8>, KernelError> {
        self.check("CompSlotFields::gather")?;
        sa_rows_refused(self.sa, "CompSlotFields::gather")?;
        crate::multi::host_gather(&self.rows(), slots, crate::Split::serial())
    }

    fn scatter(&mut self, slots: &[u64], packed: &[u8]) -> Result<(), KernelError> {
        self.check("CompSlotFields::scatter")?;
        sa_rows_refused(self.sa, "CompSlotFields::scatter")?;
        crate::multi::host_scatter(&self.rows(), slots, packed, crate::Split::serial())
    }
}

impl GpuCompSlotFields {
    fn rows(&self) -> [crate::multi::DevRows; 5] {
        let row = |b: &DeviceBuf, bytes: usize| crate::multi::DevRows {
            base: b.ptr(),
            row_bytes: bytes as u64,
            n_rows: self.slots,
        };
        [
            row(&self.e, CELLS * 8),
            row(&self.r, CELLS * 4),
            row(&self.a, CELLS * 8),
            row(&self.m, self.n_macro * CELLS * 8),
            row(&self.flags, CELLS),
        ]
    }
}

impl crate::multi::SlotRows for GpuCompSlotFields {
    fn gather(&mut self, slots: &[u64]) -> Result<Vec<u8>, KernelError> {
        sa_rows_refused(self.sa.is_some(), "GpuCompSlotFields::gather")?;
        crate::multi::dev_gather(self.device, &self.rows(), slots)
    }

    fn scatter(&mut self, slots: &[u64], packed: &[u8]) -> Result<(), KernelError> {
        sa_rows_refused(self.sa.is_some(), "GpuCompSlotFields::scatter")?;
        crate::multi::dev_scatter(self.device, &self.rows(), slots, packed)
    }
}
