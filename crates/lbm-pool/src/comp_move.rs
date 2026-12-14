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
use crate::memory::{Field, Host, Visible};
use crate::tree::{Derived, List};

const CELLS: usize = 64;
const NBR: usize = 27;

/// The finest level a run may have above level 0: `N = 8^10 = 2^30` fits the remainder.
pub const MAX_LEVELS_BELOW: u8 = 10;

pub(crate) fn cells(slots: u64) -> Result<usize, KernelError> {
    usize::try_from(slots)
        .ok()
        .and_then(|n| n.checked_mul(CELLS))
        .filter(|&n| n <= usize::MAX / 27)
        .ok_or_else(|| KernelError::invalid("slot count overflow"))
}

fn macro_len(n: usize, rows: usize) -> Result<usize, KernelError> {
    n.checked_mul(rows)
        .ok_or_else(|| KernelError::invalid("macro size overflow"))
}

/// Slot-indexed compressible state of the data pool in host memory (`compressible.md` 13.3):
/// `e` `[slots][64]` (`ENERGY_NONE` = none), `r` `[slots][64]` (the remainder of E in `1/N_l`
/// of its unit; every slot has one, since a slot may hold any level), `a` `[slots][64]`, `m`
/// `[slots][n_macro][64]` (drho in entry 0) and `flags` `[slots][64]`.
#[derive(Clone, Debug, PartialEq)]
pub struct CompSlotFields {
    pub e: Field<i64>,
    pub r: Field<u32>,
    pub a: Field<f64>,
    pub m: Field<f64>,
    pub flags: Field<u8>,
    pub n_macro: usize,
}

impl CompSlotFields {
    /// `slots` slots of zeros, all cells fluid; `n_macro` 6 or 7.
    pub fn new(slots: u64, n_macro: usize) -> Self {
        let memory: Visible = std::sync::Arc::new(Host::default());
        Self::in_memory(slots, n_macro, &memory).expect("host slot fields")
    }

    pub(crate) fn in_memory(
        slots: u64,
        n_macro: usize,
        memory: &Visible,
    ) -> Result<Self, KernelError> {
        let n = cells(slots)?;
        Ok(Self {
            e: Field::new(memory, n)?,
            r: Field::new(memory, n)?,
            a: Field::new(memory, n)?,
            m: Field::new(memory, macro_len(n, n_macro)?)?,
            flags: Field::new(memory, n)?,
            n_macro,
        })
    }

    pub fn slots(&self) -> u64 {
        (self.flags.len() / CELLS) as u64
    }

    /// Raises the slots to `slots` (never lowers them); new slots hold zeros, fluid.
    pub fn grow(&mut self, slots: u64) {
        if slots > self.slots() {
            *self = self.grown(slots).expect("host slot growth");
        }
    }

    pub(crate) fn grown(&self, slots: u64) -> Result<Self, KernelError> {
        let n = cells(slots)?;
        Ok(Self {
            e: self.e.grown(n)?,
            r: self.r.grown(n)?,
            a: self.a.grown(n)?,
            m: self.m.grown(macro_len(n, self.n_macro)?)?,
            flags: self.flags.grown(n)?,
            n_macro: self.n_macro,
        })
    }

    pub(crate) fn check(&self, who: &str) -> Result<u64, KernelError> {
        let s = self.slots() as usize;
        if !matches!(self.n_macro, 6 | 7) {
            return Err(KernelError::invalid(format!("{who}: n_macro {} (6 or 7)", self.n_macro)));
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
        })
    }

    // ==================== fixed pools: begin (amr_pool.md 14.39, C-D49)
    /// `slots` slots of zeros, all cells fluid, E none, made on the device.
    pub fn new(device: i32, slots: u64, n_macro: usize) -> Result<Self, KernelError> {
        let n = cells(slots)?;
        Ok(GpuCompSlotFields {
            device,
            slots,
            n_macro,
            e: DeviceBuf::filled(device, n, lbm_kernels::comp::ENERGY_NONE)?,
            r: DeviceBuf::filled(device, n, 0u32)?,
            a: DeviceBuf::filled(device, n, 0f64)?,
            m: DeviceBuf::filled(device, macro_len(n, n_macro)?, 0f64)?,
            flags: DeviceBuf::filled(device, n, 0u8)?,
        })
    }
    // ==================== fixed pools: end

    pub(crate) fn grown(&self, slots: u64) -> Result<Self, KernelError> {
        let n = cells(slots)?;
        Ok(Self {
            device: self.device,
            slots,
            n_macro: self.n_macro,
            e: self.e.grown(n, lbm_kernels::comp::ENERGY_NONE)?,
            r: self.r.grown(n, 0u32)?,
            a: self.a.grown(n, 0f64)?,
            m: self.m.grown(macro_len(n, self.n_macro)?, 0f64)?,
            flags: self.flags.grown(n, 0u8)?,
        })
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
        crate::multi::host_gather(&self.rows(), slots)
    }

    fn scatter(&mut self, slots: &[u64], packed: &[u8]) -> Result<(), KernelError> {
        self.check("CompSlotFields::scatter")?;
        crate::multi::host_scatter(&self.rows(), slots, packed)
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
        crate::multi::dev_gather(self.device, &self.rows(), slots)
    }

    fn scatter(&mut self, slots: &[u64], packed: &[u8]) -> Result<(), KernelError> {
        crate::multi::dev_scatter(self.device, &self.rows(), slots, packed)
    }
}
