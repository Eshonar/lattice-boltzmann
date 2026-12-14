//! The data move of a regrid (`docs/spec/amr_pool.md` section 6.3, step 5 of section 10):
//! after [`tree::derive`](crate::tree::derive) every real patch that the change made gets its
//! distribution from the old tree, with the operators of the level coupling
//! (`lbm/coupling.h`): a child of a refined leaf from its parent (coarse to fine), a merged
//! patch from its eight old children (fine to coarse). Patches that kept their slot are not
//! touched.
//!
//! One regrid with data, in this order:
//!
//! 1. the macro phase on every level, so that M holds the moments of F (the coarse-to-fine
//!    operator reads M);
//! 2. [`tree::decide`](crate::tree::decide) (or marks from elsewhere);
//! 3. [`MoveExec::save_rows`]: the kernel rows as they are, which the move reads;
//! 4. [`tree::restructure`](crate::tree::restructure) and [`tree::derive`](crate::tree::derive);
//! 5. the fields grown to the slot capacity and the flags of the new slots set (geometry);
//! 6. [`move_data`];
//! 7. [`tree::finish`](crate::tree::finish), which releases the old slots.
//!
//! Every move writes F of its own patch only and reads F of slots no move writes (old
//! children of merged patches) and M (which no move writes), so the moves run in any order:
//! the CPU with any split and the GPU give the same bits.

use std::ffi::c_void;

use lbm_kernels::ffi::{LbmParams, NbrIx};
use lbm_kernels::pool_move_ffi as ffi;
use lbm_kernels::{KernelError, Params, Storage};

use crate::devbuf::DeviceBuf;
use crate::tree::{Derived, List, TreeExec};

pub use ffi::move_params;

/// Cells per patch, entries of M per cell, F values per cell.
const CELLS: usize = 64;
const MACRO: usize = 4;
const Q: usize = 27;

/// Slot-indexed field buffers of the data pool in host memory (`layout.md` 3 with slots for
/// patches): `f` `[slots][27][64]` 8-byte values (fp64 bits or fixed point, as the storage
/// says), `m` `[slots][4][64]`, `flags` `[slots][64]`.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotFields {
    pub f: Vec<u64>,
    pub m: Vec<f64>,
    pub flags: Vec<u8>,
}

impl SlotFields {
    /// `slots` slots of zeros, all cells fluid.
    pub fn new(slots: u64) -> Self {
        let s = slots as usize;
        SlotFields {
            f: vec![0; s * Q * CELLS],
            m: vec![0.0; s * MACRO * CELLS],
            flags: vec![0; s * CELLS],
        }
    }

    pub fn slots(&self) -> u64 {
        (self.flags.len() / CELLS) as u64
    }

    /// Raises the slots to `slots` (never lowers them); new slots hold zeros, fluid.
    pub fn grow(&mut self, slots: u64) {
        let s = slots as usize;
        if s * CELLS <= self.flags.len() {
            return;
        }
        self.f.resize(s * Q * CELLS, 0);
        self.m.resize(s * MACRO * CELLS, 0.0);
        self.flags.resize(s * CELLS, 0);
    }

    fn check(&self, who: &str) -> Result<u64, KernelError> {
        let s = self.slots() as usize;
        if self.flags.len() != s * CELLS || self.f.len() != s * Q * CELLS || self.m.len() != s * MACRO * CELLS {
            return Err(KernelError::invalid(format!(
                "{who}: buffers of {} F, {} M and {} flag entries are no slot fields",
                self.f.len(),
                self.m.len(),
                self.flags.len()
            )));
        }
        Ok(s as u64)
    }

    /// The kernels' view of the fields with the saved kernel rows `nbr_old` and the slot
    /// origins `origin` ([`Table::Origin`](crate::tree::Table::Origin) entries: the new slots'
    /// written by the derive, the old slots' kept).
    pub(crate) fn raw(&mut self, nbr_old: &[i64], origin: &[i64], who: &str) -> Result<ffi::LbmPoolMoveFields, KernelError> {
        let n = self.check(who)?;
        if (nbr_old.len() as u64) < n * Q as u64 {
            return Err(KernelError::invalid(format!(
                "{who}: {n} slots of fields, saved rows for {}",
                nbr_old.len() / Q
            )));
        }
        if (origin.len() as u64) * 2 < n * 3 {
            return Err(KernelError::invalid(format!(
                "{who}: {n} slots of fields, origins for {}",
                origin.len() * 2 / 3
            )));
        }

        Ok(ffi::LbmPoolMoveFields {
            f: self.f.as_mut_ptr() as *mut c_void,
            m: self.m.as_ptr(),
            flags: self.flags.as_ptr(),
            nbr_old: nbr_old.as_ptr() as *const NbrIx,
            n_slots: n,
            origin: origin.as_ptr() as *const i32,
        })
    }
}

/// [`SlotFields`] in the memory of one CUDA device.
pub struct GpuSlotFields {
    device: i32,
    slots: u64,
    f: DeviceBuf,
    m: DeviceBuf,
    flags: DeviceBuf,
}

impl GpuSlotFields {
    /// The host fields copied to `device`.
    pub fn upload(device: i32, host: &SlotFields) -> Result<Self, KernelError> {
        let slots = host.check("GpuSlotFields::upload")?;
        Ok(GpuSlotFields {
            device,
            slots,
            f: DeviceBuf::with(device, &host.f)?,
            m: DeviceBuf::with(device, &host.m)?,
            flags: DeviceBuf::with(device, &host.flags)?,
        })
    }

    pub fn device(&self) -> i32 {
        self.device
    }

    pub fn slots(&self) -> u64 {
        self.slots
    }

    /// The fields copied back to the host.
    pub fn download(&self) -> Result<SlotFields, KernelError> {
        let mut h = SlotFields::new(self.slots);
        self.f.read(&mut h.f)?;
        self.m.read(&mut h.m)?;
        self.flags.read(&mut h.flags)?;
        Ok(h)
    }

    /// Replaces the device fields by `host` (any number of slots).
    pub fn replace(&mut self, host: &SlotFields) -> Result<(), KernelError> {
        *self = GpuSlotFields::upload(self.device, host)?;
        Ok(())
    }

    pub(crate) fn raw(&self) -> ffi::LbmPoolMoveFields {
        ffi::LbmPoolMoveFields {
            f: self.f.ptr(),
            m: self.m.ptr() as *const f64,
            flags: self.flags.ptr() as *const u8,
            nbr_old: std::ptr::null(),
            n_slots: self.slots,
            // the GPU entry takes the tree's slot origins
            origin: std::ptr::null(),
        }
    }
}

/// A node pool that can move data: [`CpuTree`](crate::CpuTree) with [`SlotFields`],
/// [`GpuTree`](crate::GpuTree) with [`GpuSlotFields`].
pub trait MoveExec: TreeExec {
    type Fields;

    /// Keeps the kernel rows of the slots below the slot allocator's mark for the move
    /// (`Table::NbrOld`). Call it before the derive.
    fn save_rows(&mut self) -> Result<(), KernelError>;

    /// The moves of `List::Moves[0 .. n)`, all nodes of one level whose parameters are `own`
    /// (`coarse`: the level above's, read by new children; `finer`: the next level's, read by
    /// merged patches). Returns the fallback cells.
    fn move_list(
        &mut self,
        fields: &mut Self::Fields,
        n: u64,
        own: &LbmParams,
        coarse: &LbmParams,
        finer: &LbmParams,
    ) -> Result<u64, KernelError>;
}

/// What [`move_data`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Moved {
    /// Real patches that got data: new children and merged patches.
    pub patches: u64,
    /// Cells of new children whose coarse stencil was incomplete and that took the value of
    /// the coarse cell holding them (`coupling.md` 3.3).
    pub fallback_cells: u64,
}

/// Moves the data of every real patch the change made, level by level (step 6 above).
/// `params[l]` are the parameters of level `l`; levels past the end of `params` take its
/// last entry. `storage` is the slots' storage (fp64 or fixed point).
pub fn move_data<E: MoveExec>(
    ex: &mut E,
    derived: &Derived,
    fields: &mut E::Fields,
    params: &[Params],
    storage: Storage,
) -> Result<Moved, KernelError> {
    let nl = derived.n_levels();
    if nl > 0 && params.is_empty() {
        return Err(KernelError::invalid("move_data: no parameters"));
    }
    let prm: Vec<LbmParams> = (0..=nl)
        .map(|l| move_params(&params[l.min(params.len() - 1)], storage))
        .collect::<Result<_, _>>()?;
    let mut out = Moved::default();
    for l in 0..nl {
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
        out.fallback_cells += ex.move_list(fields, n, &prm[l], &prm[l.saturating_sub(1)], &prm[l + 1])?;
        out.patches += n;
    }
    Ok(out)
}

// ==================== rows between devices (amr_pool.md 8.4)

impl SlotFields {
    fn rows(&mut self) -> [crate::multi::HostRows; 3] {
        let n = self.slots();
        [
            crate::multi::HostRows {
                base: self.f.as_mut_ptr() as *mut c_void,
                row_bytes: (Q * CELLS * 8) as u64,
                n_rows: n,
            },
            crate::multi::HostRows {
                base: self.m.as_mut_ptr() as *mut c_void,
                row_bytes: (MACRO * CELLS * 8) as u64,
                n_rows: n,
            },
            crate::multi::HostRows {
                base: self.flags.as_mut_ptr() as *mut c_void,
                row_bytes: CELLS as u64,
                n_rows: n,
            },
        ]
    }
}

impl crate::multi::SlotRows for SlotFields {
    fn gather(&mut self, slots: &[u64]) -> Result<Vec<u8>, KernelError> {
        self.check("SlotFields::gather")?;
        crate::multi::host_gather(&self.rows(), slots, crate::Split::serial())
    }

    fn scatter(&mut self, slots: &[u64], packed: &[u8]) -> Result<(), KernelError> {
        self.check("SlotFields::scatter")?;
        crate::multi::host_scatter(&self.rows(), slots, packed, crate::Split::serial())
    }
}

impl GpuSlotFields {
    fn rows(&self) -> [crate::multi::DevRows; 3] {
        [
            crate::multi::DevRows {
                base: self.f.ptr(),
                row_bytes: (Q * CELLS * 8) as u64,
                n_rows: self.slots,
            },
            crate::multi::DevRows {
                base: self.m.ptr(),
                row_bytes: (MACRO * CELLS * 8) as u64,
                n_rows: self.slots,
            },
            crate::multi::DevRows {
                base: self.flags.ptr(),
                row_bytes: CELLS as u64,
                n_rows: self.slots,
            },
        ]
    }
}

impl crate::multi::SlotRows for GpuSlotFields {
    fn gather(&mut self, slots: &[u64]) -> Result<Vec<u8>, KernelError> {
        crate::multi::dev_gather(self.device, &self.rows(), slots)
    }

    fn scatter(&mut self, slots: &[u64], packed: &[u8]) -> Result<(), KernelError> {
        crate::multi::dev_scatter(self.device, &self.rows(), slots, packed)
    }
}
