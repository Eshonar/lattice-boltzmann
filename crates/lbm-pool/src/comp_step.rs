//! The compressible multi-level time step on the slots of a node pool (`docs/spec/amr_pool.md`
//! section 14): the total-energy model of `lbm_kernels::comp` (macro, collision, face fluxes,
//! energy) on every level, ghosts rebuilt from the coarse M and covered patches from their
//! children with the operators of `compressible.md` 15, and the refluxing of mass, momentum and
//! total energy. The step order is that of the isothermal step ([`crate::step`]) with the flux
//! and energy passes after phase (b) of each level (14.3).
//!
//! - [`CompStepFields`] (CPU) and [`GpuCompStepFields`] hold the two F buffers, the
//!   compressible state ([`CompSlotFields`]: E, r, A, M with seven rows, flags), the face
//!   fluxes, the slot roles and the accumulators.
//! - [`CompMultiStep`] keeps the level structure, the parameters of every level, the finest
//!   level of the run (the unit of the remainders r), the parities and the interface offsets,
//!   and drives a [`CompStepExec`] ([`CpuTree`](crate::CpuTree), [`GpuTree`](crate::GpuTree)).
//!
//! Stage C1 (14.1): one device, two buffers, fp64 arithmetic on `Fp64` or `Fx64` slots, a box
//! that is periodic on every axis without holes (the passes have no missing neighbours yet).
//! Stage C2 (14.12): regrids between steps ([`CompMultiStep::regrid_begin`],
//! [`CompMultiStep::regrid_move`], [`CompMultiStep::regrid_end`]): F of new children rebuilt
//! from the coarse state, merged patches from their children, E, r and A moved by
//! [`crate::comp_move`], mass and momentum of new children conserved. Stage C3 (14.14):
//! several devices, each on the patches it owns, with the exchanges of
//! [`crate::comp_devices`] between the passes. Stage C4 (14.16): the AA layout, one F buffer
//! ([`CompStepFields::new_aa`]). Stage C5 (14.18): the integer path
//! ([`CompParams::with_int_arithmetic`]) with its range record
//! ([`CompMultiStep::range_record`]). Stage W4 (14.21): the wall stages of one level,
//! [`crate::comp_wall`]; the fields carry its wall mask and the passes skip those cells.
//! Stage O (14.23): the open boundaries of the box on level 0, [`crate::comp_open`]; its
//! boundary patches are masked real patches without outer neighbours. Both run as
//! [`CompHook`]s of [`CompMultiStep::step_hooks`].

use lbm_kernels::comp::CompParams;
use lbm_kernels::force::{Force, ForceStep};
use lbm_kernels::ffi::NbrIx;
use lbm_kernels::pool_comp_step_ffi as ffi;
use lbm_kernels::pool_step_ffi::{LBM_POOL_REFLUX_APPLY, LBM_POOL_REFLUX_COARSE, LBM_POOL_REFLUX_FINE};
use lbm_kernels::KernelError;
use lbm_kernels::ffi::{LBM_STORAGE_FP64, LBM_STORAGE_FX64, LBM_STORAGE_INT64};

use crate::comp_move::{CompMoveExec, CompSlotFields, GpuCompSlotFields, MAX_LEVELS_BELOW};
use crate::data_move::Moved;
use crate::devbuf::DeviceBuf;
use crate::step::{REFLUX_K, Reflux, StepOp};
use crate::tree::{Derived, List, Pool, Table, TreeExec};

pub(crate) const CELLS: usize = 64;
const Q: usize = 27;
/// Rows of M of the compressible model (`lbm_comp.h`): drho, u, theta, A, rho^(gamma-1) and
/// the working variable of the turbulence model (`docs/spec/turbulence.md` 9.1).
pub const M_ROWS: usize = lbm_kernels::comp::COMP_M;
/// Energy accumulators per interface cell (A_c, A_f).
pub const EACC: usize = ffi::LBM_POOL_COMP_EACC;
pub use lbm_kernels::comp::{ENERGY_NONE, FLUX_NONE};

pub use ffi::{LBM_POOL_COMP_COLLIDE, LBM_POOL_COMP_COPY, LBM_POOL_COMP_ENERGY, LBM_POOL_COMP_FLUX, LBM_POOL_COMP_MACRO};

/// Rows of the compressible fields that devices exchange (14.14); a list of them is packed
/// buffer after buffer ([`crate::multi::SlotRows`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompRows {
    /// M, `[M_ROWS][64]` values.
    M,
    /// `F[parity]`, `[27][64]` values.
    F(u8),
    /// The face fluxes, `[3][64]` i64.
    Flux,
    /// E (`[64]` i64), A (`[64]` f64) and r (`[64]` u32): three buffers.
    State,
    // ==================== single state rows: begin (amr_pool.md 14.39, C-D53)
    /// E alone, `[64]` i64 (the sections of a checkpoint are written and read one by one).
    E,
    /// A alone, `[64]` f64.
    A,
    /// r alone, `[64]` u32.
    R,
    /// The cell flags, `[64]` bytes: a patch that changes its owner takes them along (8.7).
    Flags,
    // ==================== single state rows: end
    /// The stored `nu~` of the Spalart-Allmaras model, `[64]` f64 (`docs/spec/turbulence.md`
    /// 9.5); refused by fields without the model ([`CompSlotFields::enable_sa`]).
    Nt,
    /// The wall distance of the model, `[64]` f32 in cells of the slot's level: the caller
    /// writes it for the slots a regrid fills. Refused as `Nt`.
    Dist,
    /// `omega` and `S F2` of the k-omega SST model, `[2][64]` f64 (`docs/spec/turbulence.md`
    /// 14.8; its `k` is `Nt`); refused by fields without the model
    /// ([`CompSlotFields::enable_sst`]).
    Sst,
    /// What the macroscopic pass writes with the SST model, `[2][64]` f64: `omega` and the
    /// eddy viscosity of the step. Refused as `Sst`.
    Mt,
}

impl CompRows {
    /// The bytes of one slot.
    pub fn bytes(self) -> usize {
        match self {
            CompRows::M => M_ROWS * CELLS * 8,
            CompRows::F(_) => Q * CELLS * 8,
            CompRows::Flux => 3 * CELLS * 8,
            CompRows::State => CELLS * (8 + 8 + 4),
            CompRows::E | CompRows::A | CompRows::Nt => CELLS * 8,
            CompRows::R | CompRows::Dist => CELLS * 4,
            CompRows::Flags => CELLS,
            CompRows::Sst | CompRows::Mt => 2 * CELLS * 8,
        }
    }
}

/// The parameters of level `l` from those of level 0 (`coupling.md` 1, amr_pool.md 14.2): the
/// viscosity doubles and the body force halves with each level, everything else is the same
/// (the temperature ratio, Mach numbers and the other constants are dimensionless); the force
/// descriptor is made anew at the level (`force.md` 5.2). A bulk rate
/// given directly (`omega2 > 0`) does not carry over and is refused. The factor of the
/// Spalart-Allmaras model from the stored `nu~` to that of the level's lattice units doubles
/// as the viscosity does (`docs/spec/turbulence.md` 9.5).
pub fn comp_level_params(p0: &CompParams, l: usize) -> Result<CompParams, KernelError> {
    if p0.omega2 > 0.0 {
        return Err(KernelError::invalid(
            "comp_level_params: omega2 given directly does not scale between levels",
        ));
    }
    let s = (1u64 << l) as f64;
    let mut p = *p0;
    p.nu = p0.nu * s;
    p.sa_scale = p0.sa_scale * s;
    // the stream of the k-omega SST model (turbulence.md 14.8): a rate of level l is that of
    // level 0 over 2^l; k is a velocity squared, the same on every level
    p.sst_omega = p0.sst_omega / s;
    p.sst_cd = p0.sst_cd / (s * s);
    p.force = p0.force.at_level(l)?;
    Ok(p)
}

// ==================== fields

/// The fields of the step in host memory: `f[0]`, `f[1]` `[slots][27][64]`, the compressible
/// state `comp` (M with [`M_ROWS`] rows), the face fluxes `[slots][3][64]`. With the AA layout
/// ([`CompStepFields::new_aa`], 14.16) `f[1]` is empty and `f[0]` holds the state of every
/// parity: natural at parity 0, swapped at parity 1.
#[derive(Clone, Debug, PartialEq)]
pub struct CompStepFields {
    pub f: [Vec<u64>; 2],
    /// One F buffer, the AA layout (14.16).
    pub(crate) aa: bool,
    pub comp: CompSlotFields,
    pub flux: Vec<i64>,
    pub(crate) role: Vec<u8>,
    /// The device that owns each slot's patch (several devices, 14.14).
    pub(crate) owner: Vec<u8>,
    pub(crate) acc: Vec<Vec<f64>>,
    pub(crate) eacc: Vec<Vec<i64>>,
    pub(crate) count: u64,
    /// The range record of the integer path (14.18): the bits the passes and the level coupling
    /// OR into it, kept until cleared.
    pub(crate) range: u32,
    /// The wall mask of the wall stages (14.21), one word per slot; empty for none.
    pub(crate) wall_mask: Vec<u64>,
    // ==================== load movement: begin (amr_pool.md 14.40)
    /// The windows of load movement by level. Dropped by every prepare.
    pub(crate) windows: Windows<HostWindow>,
    // ==================== load movement: end
}

// ==================== load movement: begin (amr_pool.md 14.40, load_queue.md Q-D7)
/// The windows of load movement of a device's fields: one per level that has a plan.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Windows<W> {
    by_level: Vec<Option<W>>,
    /// The level whose window is open: the passes take its roles.
    open: Option<usize>,
    /// Bit l: the sums of the interface patches of level l's plan were made in the buffer since
    /// its last window began, so the refluxing passes of the home leave these patches out.
    sums: u64,
}

impl<W> Windows<W> {
    pub(crate) const fn none() -> Self {
        Windows {
            by_level: Vec::new(),
            open: None,
            sums: 0,
        }
    }

    pub(crate) fn set(&mut self, level: usize, w: Option<W>) {
        if self.by_level.len() <= level {
            self.by_level.resize_with(level + 1, || None);
        }
        self.by_level[level] = w;
        self.sums &= !(1 << level);
        if self.open == Some(level) {
            self.open = None;
        }
    }

    /// The windows of `level`, open or not.
    pub(crate) fn of(&self, level: usize) -> Option<&W> {
        self.by_level.get(level)?.as_ref()
    }

    /// The window that is open.
    pub(crate) fn open(&mut self) -> Option<&mut W> {
        self.by_level.get_mut(self.open?)?.as_mut()
    }

    /// The window whose buffer makes sums the refluxing pass `pass` of pair `pair` would make:
    /// the fine pass belongs to the finer level of the pair, the coarse pass to the coarser.
    pub(crate) fn of_sums(&self, pass: i32, pair: usize) -> Option<&W> {
        let level = match pass {
            lbm_kernels::pool_step_ffi::LBM_POOL_REFLUX_FINE => pair + 1,
            lbm_kernels::pool_step_ffi::LBM_POOL_REFLUX_COARSE => pair,
            _ => return None,
        };
        self.ran(level)
    }

    /// The windows of `level`, when the buffer ran them since the step began.
    pub(crate) fn ran(&self, level: usize) -> Option<&W> {
        if self.sums >> level & 1 == 0 {
            return None;
        }
        self.by_level.get(level)?.as_ref()
    }

    pub(crate) fn at(&mut self, at: WindowAt, who: &str) -> Result<(), KernelError> {
        match at {
            WindowAt::Open(l) => {
                if self.by_level.get(l).is_none_or(|w| w.is_none()) {
                    return Err(KernelError::invalid(format!(
                        "{who}: no roles of a window of level {l} (a prepare dropped them)"
                    )));
                }
                self.open = Some(l);
                self.sums |= 1 << l;
            }
            WindowAt::Shut => self.open = None,
            WindowAt::Done => (self.open, self.sums) = (None, 0),
        }
        Ok(())
    }
}

/// What the windows of one level change in the passes of a home in host memory.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HostWindow {
    /// The slot roles the passes take in place of `role`: the moved patches are
    /// `LBM_POOL_SLOT_RING` or `LBM_POOL_SLOT_AWAY`.
    pub(crate) role: Vec<u8>,
    /// The slots of a pass without those that are away, by the span of the patch list the pass
    /// was asked for (made at its first pass): the ranges of the threads are those of the
    /// patches that stay.
    pub(crate) lists: std::collections::HashMap<(u64, u64), Vec<u64>>,
    /// The interface patches whose fine refluxing passes, and those whose coarse passes, stay at
    /// home, in ascending order (`docs/spec/load_queue.md` Q-D2, Q-D7); None: all of them.
    pub(crate) fine: Option<Vec<u64>>,
    pub(crate) coarse: Option<Vec<u64>>,
    /// What the restriction of the level above still does (Q-D13); None: all of it.
    pub(crate) covered: Option<CoveredKept>,
    /// The ghosts of the level in the order the window wants them (Q-D22); None: all at once.
    pub(crate) fill: Option<crate::transit::GhostFill>,
}

/// The covered patches of a level without the children a transit buffer restricts.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CoveredKept {
    /// The rows of the covered table this was made from, `(first, number)`: those of the whole
    /// restriction of the level.
    pub(crate) table: (u64, u64),
    pub(crate) slots: Vec<u64>,
    /// The children, `[n][8]`: -1 where the buffer restricts the octant or there is none.
    pub(crate) kids: Vec<i64>,
}

impl Windows<HostWindow> {
    /// What is left of the restriction of the covered table's rows `(first, number)`, when the
    /// buffer made a part of it in windows of this step.
    pub(crate) fn covered_of(&self, table: (u64, u64)) -> Option<&CoveredKept> {
        (0..self.by_level.len()).filter_map(|l| self.ran(l)?.covered.as_ref()).find(|c| c.table == table)
    }
}

/// [`HostWindow`] on a device; the interface patches with their number.
pub(crate) struct DevWindow {
    pub(crate) role: DeviceBuf,
    pub(crate) fine: Option<(DeviceBuf, u64)>,
    pub(crate) coarse: Option<(DeviceBuf, u64)>,
}

/// What the filling of the ghosts of a level takes besides the fields, as it was at the pass of
/// the schedule ([`StepOp::Prolong`]): the level above flips before the last part is filled.
#[derive(Clone, Copy, Debug)]
pub struct FillWith {
    pub parity: u8,
    pub fine: CompParams,
    pub coarse: CompParams,
}

/// A point in the windows of a step ([`CompStepExec::comp_window`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowAt {
    /// A window of this level opens.
    Open(usize),
    /// The open window closes: the passes take the roles of the patch list again. The sums the
    /// buffer made in the windows of every level so far stay out of the refluxing passes.
    Shut,
    /// The step is done: every refluxing pass is the home's again.
    Done,
}
// ==================== load movement: end

impl CompStepFields {
    /// `slots` slots of zeros, all cells fluid, E none.
    pub fn new(slots: u64) -> Self {
        Self::made(slots, false)
    }

    /// [`CompStepFields::new`] with two F buffers, or with `aa` one: the second buffer of a
    /// large pool is never allocated (amr_pool.md 14.39, C-D49).
    fn made(slots: u64, aa: bool) -> Self {
        let n = slots as usize;
        let mut comp = CompSlotFields::new(slots, M_ROWS);
        comp.e.iter_mut().for_each(|e| *e = ENERGY_NONE);
        CompStepFields {
            f: [vec![0; n * Q * CELLS], if aa { Vec::new() } else { vec![0; n * Q * CELLS] }],
            aa,
            comp,
            flux: vec![0; n * 3 * CELLS],
            role: vec![0; n],
            owner: vec![0; n],
            acc: Vec::new(),
            eacc: Vec::new(),
            count: 0,
            range: 0,
            wall_mask: Vec::new(),
            windows: Windows::none(),
        }
    }

    /// `slots` slots as [`CompStepFields::new`] makes them, with one F buffer: the AA layout
    /// (14.16).
    pub fn new_aa(slots: u64) -> Self {
        Self::made(slots, true)
    }

    /// Whether the fields have one F buffer (the AA layout).
    pub fn aa(&self) -> bool {
        self.aa
    }

    pub fn n_slots(&self) -> u64 {
        self.comp.slots()
    }

    /// The buffer of F at `parity`: `f[parity]`, or with the AA layout `f[0]`, whose layout
    /// the parity gives (14.16).
    pub fn f(&self, parity: u8) -> &[u64] {
        &self.f[self.f_index(parity)]
    }

    fn f_index(&self, parity: u8) -> usize {
        if self.aa { 0 } else { parity as usize & 1 }
    }

    /// Whether every F buffer has `n` slots (the AA layout: `f[1]` empty).
    fn f_fits(&self, n: u64) -> bool {
        let len = n as usize * Q * CELLS;
        self.f[0].len() == len && self.f[1].len() == if self.aa { 0 } else { len }
    }

    /// The range record of the integer path (`LBM_RANGE_*`, `comp::RANGE_THERMAL`); 0 on the
    /// other paths.
    pub fn range_record(&self) -> u32 {
        self.range
    }

    /// The slot roles of the last prepare (`LBM_POOL_SLOT_*`).
    pub fn roles(&self) -> &[u8] {
        &self.role
    }

    /// The wall mask of the wall stages (14.21): one word per slot, empty for none.
    pub fn wall_mask(&self) -> &[u64] {
        &self.wall_mask
    }

    /// The owner table of the last prepare: the device that owns each slot's patch.
    pub fn owners(&self) -> &[u8] {
        &self.owner
    }

    /// Asks that the pages of every buffer live on NUMA node `node`, moving those that are
    /// elsewhere ([`crate::numa::prefer_node`], amr_pool.md 14.53). The first refusal of the
    /// system ends it.
    pub fn prefer_node(&self, node: u32) -> std::io::Result<()> {
        use crate::numa::prefer_node;
        for f in &self.f {
            prefer_node(f, node)?;
        }
        prefer_node(&self.flux, node)?;
        prefer_node(&self.role, node)?;
        prefer_node(&self.owner, node)?;
        prefer_node(&self.wall_mask, node)?;
        let c = &self.comp;
        prefer_node(&c.e, node)?;
        prefer_node(&c.r, node)?;
        prefer_node(&c.a, node)?;
        prefer_node(&c.m, node)?;
        // the fields of the Spalart-Allmaras model (empty without it, turbulence.md 9.1)
        prefer_node(&c.nt, node)?;
        prefer_node(&c.dist, node)?;
        prefer_node(&c.sst, node)?;
        prefer_node(&c.mt, node)?;
        prefer_node(&c.flags, node)
    }

    /// Raises every buffer to `slots` slots (new slots hold zeros, fluid, E none).
    pub fn grow(&mut self, slots: u64) {
        let old = self.n_slots() as usize;
        if slots as usize <= old {
            return;
        }
        let n = slots as usize;
        self.comp.grow(slots);
        self.comp.e[old * CELLS..].iter_mut().for_each(|e| *e = ENERGY_NONE);
        let nf = if self.aa { 1 } else { 2 };
        for f in &mut self.f[..nf] {
            f.resize(n * Q * CELLS, 0);
        }
        self.flux.resize(n * 3 * CELLS, 0);
        self.role.resize(n, 0);
        self.owner.resize(n, 0);
        if !self.wall_mask.is_empty() {
            self.wall_mask.resize(n, 0);
        }
        // the roles of a window were made for the old slots (14.40)
        self.windows = Windows::none();
    }

    /// The kernels' view of the fields with the tree's kernel rows `nbr` and slot origins
    /// `origin` ([`Table::Origin`](crate::tree::Table::Origin) entries).
    pub(crate) fn raw(&mut self, nbr: &[NbrIx], origin: &[i64], who: &str) -> Result<ffi::LbmPoolCompFields, KernelError> {
        let n = self.comp.check(who)?;
        if self.comp.n_macro != M_ROWS
            || !self.f_fits(n)
            || self.flux.len() != n as usize * 3 * CELLS
            || self.role.len() != n as usize
            || !(self.wall_mask.is_empty() || self.wall_mask.len() == n as usize)
        {
            return Err(KernelError::invalid(format!("{who}: the step fields do not match {n} slots")));
        }
        if (nbr.len() as u64) < n * Q as u64 {
            return Err(KernelError::invalid(format!(
                "{who}: {n} slots of fields, {} table rows",
                nbr.len() / Q
            )));
        }
        if (origin.len() as u64) * 2 < n * 3 {
            return Err(KernelError::invalid(format!(
                "{who}: {n} slots of fields, origins for {}",
                origin.len() * 2 / 3
            )));
        }
        let aa = self.aa;
        let [f0, f1] = &mut self.f;
        let f1 = if aa { std::ptr::null_mut() } else { f1.as_mut_ptr() as *mut _ };
        Ok(ffi::LbmPoolCompFields {
            f: [f0.as_mut_ptr() as *mut _, f1],
            m: self.comp.m.as_mut_ptr(),
            a: self.comp.a.as_mut_ptr(),
            e: self.comp.e.as_mut_ptr(),
            r: self.comp.r.as_mut_ptr(),
            flux: self.flux.as_mut_ptr(),
            flags: self.comp.flags.as_ptr(),
            nbr: nbr.as_ptr(),
            slot_role: self.role.as_ptr(),
            n_slots: n,
            range: &mut self.range,
            wall_mask: if self.wall_mask.is_empty() { std::ptr::null() } else { self.wall_mask.as_ptr() },
            // the slot origins of a force with a position part (force.md 2.4)
            origin: origin.as_ptr() as *const i32,
            // the Spalart-Allmaras model (turbulence.md 9.5)
            nt: if self.comp.sa { self.comp.nt.as_mut_ptr() } else { std::ptr::null_mut() },
            dist: if self.comp.sa { self.comp.dist.as_ptr() } else { std::ptr::null() },
            // the k-omega SST model (turbulence.md 14.8)
            sst: if self.comp.sst_on { self.comp.sst.as_mut_ptr() } else { std::ptr::null_mut() },
            mt: if self.comp.sst_on { self.comp.mt.as_mut_ptr() } else { std::ptr::null_mut() },
        })
    }

    /// The host buffers of `rows`, in order.
    pub(crate) fn host_rows(&mut self, rows: &[CompRows], who: &str) -> Result<Vec<crate::multi::HostRows>, KernelError> {
        use std::ffi::c_void;
        let n = self.comp.check(who)?;
        if self.comp.n_macro != M_ROWS || !self.f_fits(n) || self.flux.len() != n as usize * 3 * CELLS {
            return Err(KernelError::invalid(format!("{who}: the step fields do not match {n} slots")));
        }
        let row = |base: *mut c_void, bytes: usize| crate::multi::HostRows {
            base,
            row_bytes: bytes as u64,
            n_rows: n,
        };
        let mut out = Vec::new();
        for &r in rows {
            match r {
                CompRows::M => out.push(row(self.comp.m.as_mut_ptr() as *mut c_void, M_ROWS * CELLS * 8)),
                CompRows::F(p) => {
                    let k = self.f_index(p);
                    out.push(row(self.f[k].as_mut_ptr() as *mut c_void, Q * CELLS * 8))
                }
                CompRows::Flux => out.push(row(self.flux.as_mut_ptr() as *mut c_void, 3 * CELLS * 8)),
                CompRows::State => {
                    out.push(row(self.comp.e.as_mut_ptr() as *mut c_void, CELLS * 8));
                    out.push(row(self.comp.a.as_mut_ptr() as *mut c_void, CELLS * 8));
                    out.push(row(self.comp.r.as_mut_ptr() as *mut c_void, CELLS * 4));
                }
                CompRows::E => out.push(row(self.comp.e.as_mut_ptr() as *mut c_void, CELLS * 8)),
                CompRows::A => out.push(row(self.comp.a.as_mut_ptr() as *mut c_void, CELLS * 8)),
                CompRows::R => out.push(row(self.comp.r.as_mut_ptr() as *mut c_void, CELLS * 4)),
                CompRows::Flags => out.push(row(self.comp.flags.as_mut_ptr() as *mut c_void, CELLS)),
                CompRows::Nt | CompRows::Dist if !self.comp.sa => return Err(no_sa_rows(who)),
                CompRows::Nt => out.push(row(self.comp.nt.as_mut_ptr() as *mut c_void, CELLS * 8)),
                CompRows::Dist => out.push(row(self.comp.dist.as_mut_ptr() as *mut c_void, CELLS * 4)),
                CompRows::Sst | CompRows::Mt if !self.comp.sst_on => return Err(no_sst_rows(who)),
                CompRows::Sst => out.push(row(self.comp.sst.as_mut_ptr() as *mut c_void, 2 * CELLS * 8)),
                CompRows::Mt => out.push(row(self.comp.mt.as_mut_ptr() as *mut c_void, 2 * CELLS * 8)),
            }
        }
        Ok(out)
    }

    // ==================== rows of host fields: begin (amr_pool.md 14.39, C-D53)
    /// The rows `rows` of the slots `slots`, packed as [`CompStepExec::comp_gather`] packs them
    /// (a piece of the patch list in host memory on its way to a device).
    pub fn take_rows(&mut self, rows: &[CompRows], slots: &[u64]) -> Result<Vec<u8>, KernelError> {
        let b = self.host_rows(rows, "CompStepFields::take_rows")?;
        crate::multi::host_gather(&b, slots, crate::Split::serial())
    }

    /// Writes rows packed by a gather of `rows` into the slots `slots`.
    pub fn put_rows(&mut self, rows: &[CompRows], slots: &[u64], packed: &[u8]) -> Result<(), KernelError> {
        let b = self.host_rows(rows, "CompStepFields::put_rows")?;
        crate::multi::host_scatter(&b, slots, packed, crate::Split::serial())
    }
    // ==================== rows of host fields: end

    /// The isothermal step's view of F, M and the flags, for its merge of pushed rows into
    /// `F[parity]` (C-D14), with the flags `all_fluid` ([`merge_view`]).
    pub(crate) fn merge_view(&mut self, nbr: &[NbrIx], origin: &[i64], parity: u8, all_fluid: &[u8], who: &str) -> Result<lbm_kernels::pool_step_ffi::LbmPoolStepFields, KernelError> {
        let r = self.raw(nbr, origin, who)?;
        if self.owner.len() as u64 != r.n_slots {
            return Err(KernelError::invalid(format!("{who}: the owner table does not match the slots")));
        }
        // one zero per cell: the caller keeps the buffer and nothing writes it (a look at every
        // byte at every merge costs as much as the merge of a whole pool)
        if all_fluid.len() as u64 != r.n_slots * CELLS as u64 {
            return Err(KernelError::invalid(format!(
                "{who}: the merge's flags are not one zero per cell"
            )));
        }
        debug_assert!(
            all_fluid.iter().all(|&v| v == 0),
            "{who}: the merge's flags are not zero"
        );
        merge_view(&r, parity, all_fluid.as_ptr(), who)
    }
}

/// The error of rows of the Spalart-Allmaras model asked of fields without it.
fn no_sa_rows(who: &str) -> KernelError {
    KernelError::invalid(format!(
        "{who}: rows of nu~ or the wall distance of fields without the Spalart-Allmaras model"
    ))
}

fn no_sst_rows(who: &str) -> KernelError {
    KernelError::invalid(format!("{who}: rows of omega or of its copies of fields without the k-omega SST model"))
}

/// A non-null address that is not an F buffer: the `F1` of the merge's view with the AA
/// layout. The merge writes only `F[parity]` (lbm/pool_step.h `merge_cell`), and the AA merge
/// has parity 0, so it never reads or writes this address; the isothermal entries want two
/// distinct non-null buffers (C-D17).
fn aa_f1() -> *mut std::ffi::c_void {
    std::ptr::NonNull::<u64>::dangling().as_ptr() as *mut std::ffi::c_void
}

/// The isothermal step fields over the compressible buffers (F, M, neighbours): what the merge
/// of pushed rows into `F[parity]` reads and writes. With the AA layout (F1 null) the parity
/// must be 0: the merge writes the one buffer, and `F1` is a placeholder (C-D17).
///
/// The flags are `all_fluid`, one zero byte per cell of the slots (the fields' own flags stay
/// as they are): the isothermal merge takes an entry when its cell and its source cell are
/// fluid and the sender owns the source; with every cell fluid the compressible merge takes
/// every entry whose source cell the sender owns (amr_pool.md 14.29). The boundary cells of the
/// open boundaries are no fluid cells, but their owner writes the post-collision values they
/// send into the box, and the values the box cells send into the boundary layer are read
/// there (the boundary cells' own values, the face fluxes).
pub(crate) fn merge_view(
    r: &ffi::LbmPoolCompFields,
    parity: u8,
    all_fluid: *const u8,
    who: &str,
) -> Result<lbm_kernels::pool_step_ffi::LbmPoolStepFields, KernelError> {
    let mut f = r.f;
    if f[1].is_null() {
        if parity != 0 {
            return Err(KernelError::invalid(format!("{who}: the AA layout merges into F0 only (parity {parity})")));
        }
        f[1] = aa_f1();
    }
    Ok(lbm_kernels::pool_step_ffi::LbmPoolStepFields {
        f,
        m: r.m,
        flags: all_fluid,
        nbr: r.nbr,
        slot_role: r.slot_role,
        interior: std::ptr::null(),
        wall_u: std::ptr::null(),
        n_wall: 0,
        kernels: 0,
        n_slots: r.n_slots,
        origin: r.origin,
    })
}

/// [`CompStepFields`] in the memory of one CUDA device.
pub struct GpuCompStepFields {
    pub comp: GpuCompSlotFields,
    /// `F0`, `F1`; with the AA layout `F0` only.
    pub(crate) f: Vec<DeviceBuf>,
    pub(crate) flux: DeviceBuf,
    pub(crate) role: DeviceBuf,
    pub(crate) owner: DeviceBuf,
    pub(crate) acc: Vec<DeviceBuf>,
    pub(crate) eacc: Vec<DeviceBuf>,
    pub(crate) counter: DeviceBuf,
    /// Fallback cells a sync inside a pass found, for the next [`CompStepExec::comp_sync`].
    pub(crate) carry: u64,
    /// The range record of the integer path, one device word (14.18).
    pub(crate) range: DeviceBuf,
    /// The wall mask of the wall stages (14.21), one word per slot.
    pub(crate) wall_mask: Option<DeviceBuf>,
    /// One zero byte per cell: the flags of the merge's view ([`merge_view`], 14.29), made
    /// at the first merge and again when the slots grow.
    pub(crate) all_fluid: Option<DeviceBuf>,
    // ==================== load movement: begin (amr_pool.md 14.40)
    /// [`CompStepFields::windows`].
    pub(crate) windows: Windows<DevWindow>,
    // ==================== load movement: end
}

impl GpuCompStepFields {
    /// The host fields copied to `device` (roles and accumulators are made by the prepare).
    pub fn upload(device: i32, host: &CompStepFields) -> Result<Self, KernelError> {
        let n = host.n_slots();
        Ok(GpuCompStepFields {
            comp: GpuCompSlotFields::upload(device, &host.comp)?,
            f: if host.aa {
                vec![DeviceBuf::with(device, &host.f[0])?]
            } else {
                vec![DeviceBuf::with(device, &host.f[0])?, DeviceBuf::with(device, &host.f[1])?]
            },
            flux: DeviceBuf::with(device, &host.flux)?,
            role: DeviceBuf::with(device, &vec![0u8; n.max(1) as usize])?,
            owner: DeviceBuf::with(device, &vec![0u8; n.max(1) as usize])?,
            acc: Vec::new(),
            eacc: Vec::new(),
            counter: DeviceBuf::with(device, &[0u64])?,
            carry: 0,
            range: DeviceBuf::with(device, &[host.range])?,
            wall_mask: if host.wall_mask.is_empty() {
                None
            } else {
                Some(DeviceBuf::with(device, &host.wall_mask)?)
            },
            all_fluid: None,
            windows: Windows::none(),
        })
    }

    // ==================== fixed pools: begin (amr_pool.md 14.39, C-D49)
    /// `slots` slots on `device` as [`CompStepFields::new_aa`] makes them (zeros, all cells
    /// fluid, E none, one F buffer), made on the device: no host copy of the fields exists.
    pub fn new_aa(device: i32, slots: u64) -> Result<Self, KernelError> {
        let n = slots as usize;
        Ok(GpuCompStepFields {
            comp: GpuCompSlotFields::new(device, slots, M_ROWS)?,
            f: vec![DeviceBuf::filled(device, n * Q * CELLS, 0u64)?],
            flux: DeviceBuf::filled(device, n * 3 * CELLS, 0i64)?,
            role: DeviceBuf::filled(device, n.max(1), 0u8)?,
            owner: DeviceBuf::filled(device, n.max(1), 0u8)?,
            acc: Vec::new(),
            eacc: Vec::new(),
            counter: DeviceBuf::with(device, &[0u64])?,
            carry: 0,
            range: DeviceBuf::with(device, &[0u32])?,
            wall_mask: None,
            all_fluid: None,
            windows: Windows::none(),
        })
    }
    // ==================== fixed pools: end

    pub fn device(&self) -> i32 {
        self.comp.device()
    }

    pub fn n_slots(&self) -> u64 {
        self.comp.slots()
    }

    /// Adds the fields of the Spalart-Allmaras model ([`CompSlotFields::enable_sa`]).
    pub fn enable_sa(&mut self) -> Result<(), KernelError> {
        self.comp.enable_sa()
    }

    /// Adds the fields of the k-omega SST model ([`CompSlotFields::enable_sst`]).
    pub fn enable_sst(&mut self) -> Result<(), KernelError> {
        self.comp.enable_sst()
    }

    /// Whether the fields have one F buffer (the AA layout).
    pub fn aa(&self) -> bool {
        self.f.len() == 1
    }

    fn f_buf(&self, parity: u8) -> &DeviceBuf {
        &self.f[if self.aa() { 0 } else { parity as usize & 1 }]
    }

    /// Everything copied back (the caller syncs the tree first, as [`CompMultiStep::step`] does
    /// at its end); the roles of the last prepare too, the accumulators not.
    pub fn download(&self) -> Result<CompStepFields, KernelError> {
        let n = self.n_slots();
        let mut h = if self.aa() { CompStepFields::new_aa(n) } else { CompStepFields::new(n) };
        h.comp = self.comp.download()?;
        for (d, b) in self.f.iter().enumerate() {
            b.read(&mut h.f[d])?;
        }
        let mut range = [0u32];
        self.range.read(&mut range)?;
        h.range = range[0];
        self.flux.read(&mut h.flux)?;
        if n > 0 {
            self.role.read(&mut h.role)?;
            self.owner.read(&mut h.owner)?;
        }
        if let Some(w) = &self.wall_mask {
            h.wall_mask = vec![0; n as usize];
            w.read(&mut h.wall_mask)?;
        }
        Ok(h)
    }

    /// The owner table of the last prepare.
    pub fn owners(&self) -> Result<Vec<u8>, KernelError> {
        let mut o = vec![0u8; self.n_slots() as usize];
        if !o.is_empty() {
            self.owner.read(&mut o)?;
        }
        Ok(o)
    }

    /// The device buffers of `rows`, in order.
    pub(crate) fn dev_rows(&self, rows: &[CompRows]) -> Result<Vec<crate::multi::DevRows>, KernelError> {
        let n = self.n_slots();
        let row = |b: &DeviceBuf, bytes: usize| crate::multi::DevRows {
            base: b.ptr(),
            row_bytes: bytes as u64,
            n_rows: n,
        };
        let mut out = Vec::new();
        for &r in rows {
            match r {
                CompRows::M => out.push(row(&self.comp.m, M_ROWS * CELLS * 8)),
                CompRows::F(p) => out.push(row(self.f_buf(p), Q * CELLS * 8)),
                CompRows::Flux => out.push(row(&self.flux, 3 * CELLS * 8)),
                CompRows::State => {
                    out.push(row(&self.comp.e, CELLS * 8));
                    out.push(row(&self.comp.a, CELLS * 8));
                    out.push(row(&self.comp.r, CELLS * 4));
                }
                CompRows::E => out.push(row(&self.comp.e, CELLS * 8)),
                CompRows::A => out.push(row(&self.comp.a, CELLS * 8)),
                CompRows::R => out.push(row(&self.comp.r, CELLS * 4)),
                CompRows::Flags => out.push(row(&self.comp.flags, CELLS)),
                CompRows::Nt | CompRows::Dist => match &self.comp.sa {
                    Some((nt, _)) if r == CompRows::Nt => out.push(row(nt, CELLS * 8)),
                    Some((_, dist)) => out.push(row(dist, CELLS * 4)),
                    None => return Err(no_sa_rows("GpuCompStepFields")),
                },
                CompRows::Sst | CompRows::Mt => match &self.comp.sst {
                    Some((sst, _)) if r == CompRows::Sst => out.push(row(sst, 2 * CELLS * 8)),
                    Some((_, mt)) => out.push(row(mt, 2 * CELLS * 8)),
                    None => return Err(no_sst_rows("GpuCompStepFields")),
                },
            }
        }
        Ok(out)
    }

    /// Raises the fields to `slots` slots (a copy through the host; new slots as
    /// [`CompStepFields::grow`] makes them). The roles and owners of the last prepare stay, as
    /// they do on the host (14.40.7: a pool that grows for the rows of a window is not
    /// prepared again).
    pub(crate) fn fit(&mut self, slots: u64) -> Result<(), KernelError> {
        if slots <= self.n_slots() {
            return Ok(());
        }
        let mut h = self.download()?;
        h.grow(slots);
        let dev = self.device();
        let up = GpuCompStepFields::upload(dev, &h)?;
        self.comp = up.comp;
        self.f = up.f;
        self.flux = up.flux;
        self.role = DeviceBuf::with(dev, &h.role)?;
        self.owner = DeviceBuf::with(dev, &h.owner)?;
        self.range = up.range;
        self.wall_mask = up.wall_mask;
        // the roles of a window were made for the old slots (14.40)
        self.windows = Windows::none();
        Ok(())
    }

    pub(crate) fn raw(&self) -> ffi::LbmPoolCompFields {
        let c = &self.comp;
        ffi::LbmPoolCompFields {
            f: [self.f[0].ptr(), if self.aa() { std::ptr::null_mut() } else { self.f[1].ptr() }],
            m: c.m.ptr() as *mut f64,
            a: c.a.ptr() as *mut f64,
            e: c.e.ptr() as *mut i64,
            r: c.r.ptr() as *mut u32,
            flux: self.flux.ptr() as *mut i64,
            flags: c.flags.ptr() as *const u8,
            nbr: std::ptr::null(),
            slot_role: self.role.ptr() as *const u8,
            n_slots: c.slots(),
            range: self.range.ptr() as *mut u32,
            wall_mask: self.wall_mask.as_ref().map_or(std::ptr::null(), |w| w.ptr() as *const u64),
            // the GPU entries take the tree's slot origins
            origin: std::ptr::null(),
            // the Spalart-Allmaras model (turbulence.md 9.5)
            nt: c.sa.as_ref().map_or(std::ptr::null_mut(), |(nt, _)| nt.ptr() as *mut f64),
            dist: c.sa.as_ref().map_or(std::ptr::null(), |(_, d)| d.ptr() as *const f32),
            // the k-omega SST model (turbulence.md 14.8)
            sst: c.sst.as_ref().map_or(std::ptr::null_mut(), |(s, _)| s.ptr() as *mut f64),
            mt: c.sst.as_ref().map_or(std::ptr::null_mut(), |(_, m)| m.ptr() as *mut f64),
        }
    }
}

// ==================== passes

/// A node pool that can take the compressible step: [`CpuTree`](crate::CpuTree) with
/// [`CompStepFields`], [`GpuTree`](crate::GpuTree) with [`GpuCompStepFields`]. Lists are
/// positions in the tree's lists (`List::PatchSlots`, `List::Patches`, `List::Reflux`,
/// `List::Moves`); GPU calls may only queue the work until [`CompStepExec::comp_sync`].
pub trait CompStepExec: CompMoveExec {
    type CompStepFields;

    /// The NUMA node of this device, if it has one (amr_pool.md 14.53).
    fn numa_node(&self) -> Option<u32> {
        None
    }

    /// Whether `f` has one F buffer, the AA layout (14.16).
    fn comp_aa(f: &Self::CompStepFields) -> bool;

    /// The range record of the integer path after the queued passes (14.18).
    fn comp_range(&mut self, f: &mut Self::CompStepFields) -> Result<u32, KernelError>;
    /// Clears the range record (after the queued passes).
    fn comp_clear_range(&mut self, f: &mut Self::CompStepFields) -> Result<(), KernelError>;

    /// The wall mask of the fields, one word per slot (empty when there is none), after the
    /// queued passes (14.21, 14.23).
    fn comp_mask(&mut self, f: &mut Self::CompStepFields) -> Result<Vec<u64>, KernelError>;
    /// After the queued passes: `bits` (one word per slot, at most the fields' slots) OR-ed
    /// into the wall mask of the fields (made of zeros when there is none), and the flag
    /// `FLAG_INACTIVE` on the cells `inactive` (`slot * 64 + cell`) (C-D23, C-D28).
    fn comp_mask_or(&mut self, f: &mut Self::CompStepFields, bits: &[u64], inactive: &[u64]) -> Result<(), KernelError>;
    /// After the queued passes: the bits of the wall mask outside `keep` (one word per slot, at
    /// most the fields' slots) cleared, and every cell outside `keep` that is `FLAG_INACTIVE`
    /// fluid again, with or without a bit of the mask (14.32, C-D41: the walls of several
    /// devices are made anew after a regrid, `keep` is the open boundaries' mask; 14.39: a
    /// patch that changed its owner brought its flags without the mask).
    fn comp_mask_clear(&mut self, f: &mut Self::CompStepFields, keep: &[u64]) -> Result<(), KernelError>;

    /// After a derive: the fields raised to the slot capacity, the slot roles of the patch list
    /// (`derived.ranges`), and accumulators for `interfaces[k]` interface patches of pair `k`.
    fn comp_prepare(&mut self, f: &mut Self::CompStepFields, derived: &Derived, interfaces: &[u64]) -> Result<(), KernelError>;
    /// Pass `pass` (`LBM_POOL_COMP_*`, `arg` the sync of the macro pass) on the slots
    /// `PatchSlots[begin, begin + n)`, `F_src = F[parity]`.
    #[allow(clippy::too_many_arguments)]
    fn comp_pass(
        &mut self,
        f: &mut Self::CompStepFields,
        pass: i32,
        arg: i32,
        begin: u64,
        n: u64,
        parity: u8,
        prm: &CompParams,
    ) -> Result<(), KernelError>;
    /// The ghosts at patch positions `[begin, begin + n)`, sources `Table::Ghost[table ..]`;
    /// `fine` and `coarse` the parameters of the ghosts' level and of the level above with
    /// their forces at that time (`force.md` 4).
    #[allow(clippy::too_many_arguments)]
    fn comp_prolong(
        &mut self,
        f: &mut Self::CompStepFields,
        begin: u64,
        n: u64,
        table: u64,
        fine_parity: u8,
        fine: &CompParams,
        coarse: &CompParams,
    ) -> Result<(), KernelError>;
    /// The covered patches at patch positions `[begin, begin + n)`, children
    /// `Table::Covered[8 table ..]`; `n_child` the sub-units of the fine level.
    #[allow(clippy::too_many_arguments)]
    fn comp_restrict(
        &mut self,
        f: &mut Self::CompStepFields,
        begin: u64,
        n: u64,
        table: u64,
        fine_parity: u8,
        coarse_parity: u8,
        fine: &CompParams,
        coarse: &CompParams,
        n_child: u32,
    ) -> Result<(), KernelError>;
    /// Refluxing pass `pass` (`LBM_POOL_REFLUX_*`) of pair `pair` over `List::Reflux[begin,
    /// begin + n)`.
    #[allow(clippy::too_many_arguments)]
    fn comp_reflux(
        &mut self,
        f: &mut Self::CompStepFields,
        pair: usize,
        begin: u64,
        n: u64,
        pass: i32,
        arg: i32,
        coarse_parity: u8,
        fine_parity: u8,
        prm: &CompParams,
        n_child: u32,
    ) -> Result<(), KernelError>;
    /// Waits for the queued passes; returns the fallback cells of the ghosts (and of the new
    /// children of a regrid) since the last call.
    fn comp_sync(&mut self, f: &mut Self::CompStepFields) -> Result<u64, KernelError>;

    /// The fields raised to the slot capacity (new slots: zeros, fluid, E none).
    fn comp_fit(&mut self, f: &mut Self::CompStepFields) -> Result<(), KernelError>;
    /// E, r, A and M of the fields, for [`CompMoveExec::move_comp_list`].
    fn comp_move_fields(f: &mut Self::CompStepFields) -> &mut Self::CompFields;
    /// F of the moves `List::Moves[0, n)` of one level (14.12): new children rebuilt from the
    /// old coarse rows around their parents (their M rows take the state, for
    /// [`CompStepExec::comp_conserve`]), merged patches from their children, into `F0`. `own`
    /// the parameters of the level, `coarse` those of the level above (the parents of new
    /// children; `own` at level 0), `finer` and `n_child` those and the sub-units of the level
    /// below. E and A of the moves must be moved before (with a body force E moves on as
    /// E + h here, `force.md` 3). The fallback cells come with the next
    /// [`CompStepExec::comp_sync`].
    fn comp_move(
        &mut self,
        f: &mut Self::CompStepFields,
        n: u64,
        own: &CompParams,
        coarse: &CompParams,
        finer: &CompParams,
        n_child: u32,
    ) -> Result<(), KernelError>;
    /// The conservation after refinement (14.12) over `List::Moves[0, n)` right after
    /// [`CompStepExec::comp_move`] of the same level: every 2x2x2 block of a new child takes
    /// the mass and momentum of its parent cell; `fine` the level's parameters, `coarse` those
    /// of the level above.
    fn comp_conserve(&mut self, f: &mut Self::CompStepFields, n: u64, fine: &CompParams, coarse: &CompParams) -> Result<(), KernelError>;

    /// Several devices (14.14): the rows `rows` of `slots`, packed buffer after buffer. The
    /// queued passes are done first.
    fn comp_gather(&mut self, f: &mut Self::CompStepFields, rows: &[CompRows], slots: &[u64]) -> Result<Vec<u8>, KernelError>;
    /// The packed rows `rows` (as [`CompStepExec::comp_gather`] gives them) into `slots`.
    fn comp_scatter(&mut self, f: &mut Self::CompStepFields, rows: &[CompRows], slots: &[u64], packed: &[u8]) -> Result<(), KernelError>;
    /// The `F[parity]` rows of `slots` that device `sender` pushed into its copies: each slot
    /// takes the entries the sender wrote (the isothermal merge, C-D14).
    fn comp_merge(
        &mut self,
        f: &mut Self::CompStepFields,
        parity: u8,
        sender: u32,
        slots: &[u64],
        packed: &[u8],
    ) -> Result<(), KernelError>;

    // ==================== load movement: begin (amr_pool.md 14.40)
    /// The roles of the windows of load movement of one level, after the queued passes: the
    /// roles of the last prepare with the slots `ring` as `LBM_POOL_SLOT_RING` and the slots
    /// `away` as `LBM_POOL_SLOT_AWAY`. No slots: none. A prepare drops those of every level.
    /// `ifaces`, `coarse`: the interface patches whose refluxing passes run elsewhere in a window
    /// ([`crate::transit::WindowRoles`]). `roles` None: no windows of any level.
    fn comp_window_roles(&mut self, f: &mut Self::CompStepFields, roles: Option<&crate::transit::WindowRoles>) -> Result<(), KernelError>;
    /// Opens or closes a window: while it is open [`CompStepExec::comp_pass`] takes the roles
    /// of [`CompStepExec::comp_window_roles`], and from its start to the end of the step the fine
    /// and the coarse pass of [`CompStepExec::comp_reflux`] leave out its interface patches.
    /// Opening without roles is an error.
    fn comp_window(&mut self, f: &mut Self::CompStepFields, at: WindowAt) -> Result<(), KernelError>;
    /// After the queued passes: the accumulators of the refluxing passes of pair `pair` for the
    /// transfer thread of a window. Two buffers, mass and momentum (4 x 64 fp64) and energy (64
    /// int64); of interface patch `i` row `2 i` is that of the coarse pass, row `2 i + 1` that of
    /// the fine passes ([`crate::transit::ACC_BYTES`]).
    fn comp_iface_access(&mut self, f: &mut Self::CompStepFields, pair: usize) -> Result<crate::transit::RowsAccess, KernelError>;
    /// After the queued passes: the buffers of `rows` for the transfer thread of a window,
    /// which reads and writes the rows of slots no pass of the window touches
    /// ([`crate::transit::RowsAccess`]). Valid until the fields change their size.
    fn comp_rows_access(&mut self, f: &mut Self::CompStepFields, rows: &[CompRows]) -> Result<crate::transit::RowsAccess, KernelError>;
    /// The slots of the fields that hold no patch (the slots of the pool that are not live),
    /// in ascending order. Nothing uses them until the next derive: the rows of a window of
    /// load movement wait there (14.40.7).
    fn comp_free_slots(&mut self, f: &mut Self::CompStepFields) -> Result<Vec<u64>, KernelError>;
    /// Whether a transit buffer may make a part of the restriction of these fields
    /// ([`CompStepExec::comp_cover_access`], `docs/spec/load_queue.md` Q-D13).
    const COVERS: bool = false;
    /// [`CompStepExec::comp_prolong`] on a part of the ghosts of `level`, whose windows have
    /// roles ([`CompStepExec::comp_window_roles`], `docs/spec/load_queue.md` Q-D22): without
    /// `done` those the home's passes read, with it all others in the order the chunks of the
    /// buffer load them, and `done(k)` once for every chunk `k`, in order, as soon as the ghosts
    /// it loads are filled. Both together are the whole pass. False, and nothing done: the
    /// filling of this level has no parts.
    fn comp_prolong_part(
        &mut self,
        _f: &mut Self::CompStepFields,
        _level: usize,
        _with: &FillWith,
        _done: Option<&mut (dyn FnMut(usize) + Send)>,
    ) -> Result<bool, KernelError> {
        Ok(false)
    }
    /// After the queued passes: the fields for the covered cells a transit buffer restricts in
    /// the windows of `level`; None: every restriction is the home's ([`CompStepExec::COVERS`]).
    fn comp_cover_access(
        &mut self,
        _f: &mut Self::CompStepFields,
        _parity: u8,
        _prm: &CompParams,
    ) -> Result<Option<crate::transit::CoverAccess>, KernelError> {
        Ok(None)
    }
    /// After the queued passes: `bits` OR-ed into the range record (what the patches computed
    /// elsewhere recorded).
    fn comp_range_or(&mut self, f: &mut Self::CompStepFields, bits: u32) -> Result<(), KernelError>;
    // ==================== load movement: end
}

// ==================== driver

/// The compressible step state of the levels of a node pool.
#[derive(Clone, Debug)]
pub struct CompMultiStep {
    derived: Derived,
    params: Vec<CompParams>,
    /// L, the finest level of the run: level `l` has `N_l = 8^(L - l)` sub-units.
    finest: u8,
    reflux: Reflux,
    /// `List::Reflux[iface[k] .. iface[k + 1])` are the interface patches of pair `(k, k + 1)`.
    iface: Vec<u64>,
    device: u32,
    own: Vec<[[u64; 2]; 3]>,
    parity: Vec<u8>,
    steps: u64,
    fallback: u64,
}

impl CompMultiStep {
    /// The step of the levels `derived` describes (the last derive of `ex`). The integer path
    /// (`params` with [`CompParams::with_int_arithmetic`], 14.18) needs `Fx64 { frac: 60 }`
    /// slots; its range record is [`CompMultiStep::range_record`]. `params[l]` are
    /// the parameters of level `l` ([`comp_level_params`]); levels past the end take the last
    /// entry with the force of `params[0]` made at their level (`force.md` 5.2). Each level's
    /// `force` is its state from here on: the force of its next step after the one its stored
    /// distributions carry (`force.md` 4; a new run starts with `prev` zero, a resumed one with
    /// the checkpoint's). [`CompMultiStep::set_force`] gives the force of the coming level-0
    /// steps. `finest` is L, the finest level the run may have (the unit of the remainders,
    /// `comp_move`'s `finest`). Every parity starts at 0; refluxing [`Reflux::MassMomentum`].
    pub fn new<E: CompStepExec>(
        ex: &mut E,
        f: &mut E::CompStepFields,
        derived: &Derived,
        params: &[CompParams],
        finest: u8,
    ) -> Result<Self, KernelError> {
        let Some(p0) = params.first() else {
            return Err(KernelError::invalid("CompMultiStep::new: no parameters"));
        };
        if params.iter().any(|p| p.storage != p0.storage || p.frac != p0.frac) {
            return Err(KernelError::invalid("CompMultiStep::new: the levels store differently"));
        }
        if p0.storage != LBM_STORAGE_FP64 && p0.storage != LBM_STORAGE_FX64 && p0.storage != LBM_STORAGE_INT64 {
            return Err(KernelError::invalid(
                "CompMultiStep::new: Fp64 or Fx64 slots with fp64 arithmetic, or the integer path (amr_pool.md 14.1, 14.18)",
            ));
        }
        if finest > MAX_LEVELS_BELOW {
            return Err(KernelError::invalid(format!(
                "CompMultiStep::new: finest level {finest} (at most {MAX_LEVELS_BELOW})"
            )));
        }
        // the Spalart-Allmaras model (turbulence.md 9.5): every level or none, and the stored
        // nu~ is in the lattice units of level 0 on every level
        for (l, p) in params.iter().enumerate() {
            if p.sa != p0.sa || p.sa_far != p0.sa_far {
                return Err(KernelError::invalid(format!(
                    "CompMultiStep::new: level {l} differs from level 0 in the Spalart-Allmaras model"
                )));
            }
            if p.sa != lbm_kernels::comp::SA_OFF && p.sa_scale != p0.sa_scale * (1u64 << l) as f64 {
                return Err(KernelError::invalid(format!(
                    "CompMultiStep::new: sa_scale {} of level {l} is not 2^{l} times that of level 0, {} \
                     (comp_level_params)",
                    p.sa_scale, p0.sa_scale
                )));
            }
            // the stream of the k-omega SST model (14.8): k as it is, the rates at the level's scale
            let s = (1u64 << l) as f64;
            if p.sst_k != p0.sst_k || p.sst_omega * s != p0.sst_omega || p.sst_cd * (s * s) != p0.sst_cd {
                return Err(KernelError::invalid(format!(
                    "CompMultiStep::new: the stream of the k-omega SST model of level {l} (k {}, omega {}, CD {}) is not that of \
                     level 0 at the level's scale (comp_level_params)",
                    p.sst_k, p.sst_omega, p.sst_cd
                )));
            }
        }
        // one entry per level (force.md 4): each level keeps the force its stored
        // distributions carry
        let mut params = params.to_vec();
        while params.len() < finest as usize + 1 {
            let l = params.len();
            let mut p = *params.last().unwrap_or(p0);
            p.force = p0.force.at_level(l)?;
            params.push(p);
        }
        let mut ms = CompMultiStep {
            derived: Derived::default(),
            params,
            finest,
            reflux: Reflux::default(),
            iface: Vec::new(),
            device: 0,
            own: Vec::new(),
            parity: Vec::new(),
            steps: 0,
            fallback: 0,
        };
        ms.prepare(ex, f, derived)?;
        Ok(ms)
    }

    /// Takes the level structure of a new derive: parities of new levels are 0, the interface
    /// lists, roles, owners and accumulators are rebuilt, and the patches this device owns
    /// (several devices: [`crate::multi::owned_ranges`]).
    pub fn prepare<E: CompStepExec>(&mut self, ex: &mut E, f: &mut E::CompStepFields, derived: &Derived) -> Result<(), KernelError> {
        let nl = derived.n_levels();
        if nl > self.finest as usize + 1 {
            return Err(KernelError::invalid(format!(
                "CompMultiStep::prepare: {nl} levels under the finest level {}",
                self.finest
            )));
        }
        if self.parity.iter().any(|&p| p != 0) && self.derived.n_levels() > 0 && derived != &self.derived {
            return Err(KernelError::invalid(
                "CompMultiStep::prepare: a level has parity 1; align before a regrid",
            ));
        }
        let (device, several) = {
            let p = ex.placement();
            (p.device, p.cuts.n_devices() > 1)
        };
        let own = if several {
            crate::multi::owned_ranges(ex, derived, device)?
        } else {
            derived.ranges.iter().map(|r| [[r[0], r[1]], [r[1], r[2]], [r[2], r[3]]]).collect()
        };
        let mask = ex.comp_mask(f)?;
        check_neighbours(ex, &own, &mask)?;
        self.parity.resize(nl, 0);
        let mut iface = vec![0u64];
        let mut counts = Vec::new();
        for l in 0..nl.saturating_sub(1) {
            let r = derived.ranges[l];
            let at = *iface.last().unwrap();
            let n = ex.select(
                lbm_kernels::pool_ffi::LBM_POOL_SEL_INTERFACE,
                List::Patches,
                r[0],
                r[1] - r[0],
                List::Reflux,
                at,
            )?;
            counts.push(n);
            iface.push(at + n);
        }
        ex.comp_prepare(f, derived, &counts)?;
        self.own = own;
        self.device = device;
        self.iface = iface;
        self.derived = derived.clone();
        Ok(())
    }

    pub fn set_reflux(&mut self, reflux: Reflux) {
        self.reflux = reflux;
    }

    pub fn reflux(&self) -> Reflux {
        self.reflux
    }

    pub fn derived(&self) -> &Derived {
        &self.derived
    }

    /// The buffer of level `l` that holds its current F.
    pub fn parity(&self, l: usize) -> u8 {
        self.parity[l]
    }

    /// Level-0 steps done.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    // ==================== compressible run: begin (docs/spec/compressible.md 18.7)
    /// The parities of a state taken from a checkpoint (`lbm-sim`'s compressible run): one
    /// entry per level of the present structure, 0 or 1, levels above 0 at 0 (C-D16; their
    /// F is read in the plain layout at every coarse step boundary). The fields must hold
    /// each level's F in the layout of its parity.
    pub fn restore_parities(&mut self, parity: &[u8]) -> Result<(), KernelError> {
        let who = "CompMultiStep::restore_parities";
        if parity.len() != self.parity.len() {
            return Err(KernelError::invalid(format!(
                "{who}: {} parities for {} levels",
                parity.len(),
                self.parity.len()
            )));
        }
        if parity.iter().any(|&p| p > 1) || parity.iter().skip(1).any(|&p| p != 0) {
            return Err(KernelError::invalid(format!(
                "{who}: parities {parity:?}; each is 0 or 1 and the levels above 0 are at 0 between level-0 steps"
            )));
        }
        self.parity.copy_from_slice(parity);
        Ok(())
    }

    /// The body force of the coming level-0 steps (`lbm-sim`'s start-up ramp, `compressible.md`
    /// 19.2, `docs/spec/force.md` 4): level `l` takes `now0` made at its level
    /// ([`Force::at_level`]) after the force its stored distributions carry, which each step
    /// of the level then moves on (`prev <- now` at the end of every step of the level).
    pub fn set_force(&mut self, now0: &Force) -> Result<(), KernelError> {
        for (l, p) in self.params.iter_mut().enumerate() {
            p.force = ForceStep::new(&now0.at_level(l), &p.force.prev, l)?;
        }
        Ok(())
    }

    /// The force the stored distributions of each level carry (a resumed run: the
    /// checkpoint's, `force.md` 3): `prev[l]` in the units of level `l`; levels past the end
    /// take `prev[0]` made at their level. The coming step's force stays.
    pub fn set_force_prev(&mut self, prev: &[Force]) -> Result<(), KernelError> {
        let Some(p0) = prev.first() else {
            return Err(KernelError::invalid("CompMultiStep::set_force_prev: no force"));
        };
        for (l, p) in self.params.iter_mut().enumerate() {
            let at = prev.get(l).copied().unwrap_or_else(|| p0.at_level(l));
            p.force = ForceStep::new(&p.force.now, &at, l)?;
        }
        Ok(())
    }

    /// The force state of level `l`: `now` of its next step, `prev` the half step its stored
    /// distributions carry.
    pub fn force(&self, l: usize) -> &ForceStep {
        &self.params(l).force
    }

    /// The end of a step of level `l`: its stored distributions now carry the step's force.
    fn force_done(&mut self, l: usize) -> Result<(), KernelError> {
        if let Some(p) = self.params.get_mut(l) {
            p.force = p.force.then(&p.force.now)?;
        }
        Ok(())
    }
    // ==================== compressible run: end

    // ==================== load movement: begin (amr_pool.md 14.40)
    /// The parameters of the next two steps of level `l` (a window of load movement): those of
    /// its coming step, and those after it, when its stored distributions carry that step's
    /// force (`force.md` 4, as [`StepOp::Flip`] leaves them).
    pub fn window_params(&self, l: usize) -> Result<[CompParams; 2], KernelError> {
        let first = *self.params(l);
        let mut second = first;
        second.force = first.force.then(&first.force.now)?;
        Ok([first, second])
    }
    // ==================== load movement: end

    /// The covered patches of level `l` this device restricts: their range `(begin, number)` in
    /// the patch list and the first of their rows in the covered table.
    pub(crate) fn covered_span(&self, l: usize) -> Option<(u64, u64, u64)> {
        let [b, e] = self.own.get(l)?[2];
        (e > b).then(|| (b, e - b, self.derived.cov_off[l] + (b - self.derived.ranges[l][2])))
    }

    /// The ghosts of level `l` this device fills, as [`CompMultiStep::covered_span`]: their rows
    /// are those of the ghost table.
    pub(crate) fn ghost_span(&self, l: usize) -> Option<(u64, u64, u64)> {
        let [b, e] = self.own.get(l)?[1];
        (e > b).then(|| (b, e - b, self.derived.ghost_off[l] + (b - self.derived.ranges[l][1])))
    }

    /// What the filling of the ghosts of level `l > 0` takes now.
    pub(crate) fn fill_with(&self, l: usize) -> FillWith {
        FillWith {
            parity: self.parity[l],
            fine: *self.params(l),
            coarse: *self.params(l - 1),
        }
    }

    /// The patches this device owns, per level `[[begin, end); 3]` in the patch list (real,
    /// ghost, covered), of the last prepare.
    pub fn own_ranges(&self) -> &[[[u64; 2]; 3]] {
        &self.own
    }

    /// The finest level of the run.
    pub fn finest(&self) -> u8 {
        self.finest
    }

    /// This device's number in the cuts (0 on one device).
    pub fn device(&self) -> u32 {
        self.device
    }

    /// `N_l = 8^(L - l)`, the sub-units of the remainders of level `l`.
    pub fn subunits(&self, l: usize) -> u32 {
        8u32.pow((self.finest as usize - l) as u32)
    }

    /// Whether the levels step a turbulence model, the Spalart-Allmaras model
    /// (`docs/spec/turbulence.md` 9.5) or the k-omega SST model: the fields have the rows of
    /// `nu~` (or `k`) and of the wall distance.
    pub fn sa(&self) -> bool {
        self.params[0].sa != lbm_kernels::comp::SA_OFF
    }

    /// Whether that model is the k-omega SST model (14.8): the fields have the rows of `omega`
    /// and `S F2` and of the copies too.
    pub fn sst(&self) -> bool {
        lbm_kernels::comp::is_sst(self.params[0].sa)
    }

    /// Interface patches of every level pair.
    pub fn interfaces(&self) -> Vec<u64> {
        self.iface.windows(2).map(|w| w[1] - w[0]).collect()
    }

    /// Ghost cells rebuilt so far that took the holder cell's values (`compressible.md` 15.3).
    pub fn fallback_cells(&self) -> u64 {
        self.fallback
    }

    /// The parameters of level `l`.
    pub fn params(&self, l: usize) -> &CompParams {
        &self.params[l.min(self.params.len() - 1)]
    }

    /// The patches of level `l` as `(begin, n)` spans of the patch list (one span: real,
    /// ghost and covered patches are adjacent).
    fn spans(&self, l: usize) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = Vec::new();
        for [b, e] in self.own[l] {
            if e <= b {
                continue;
            }
            match out.last_mut() {
                Some(last) if last.0 + last.1 == b => last.1 += e - b,
                _ => out.push((b, e - b)),
            }
        }
        out
    }

    /// The interface patches of the pair of levels `k` and `k + 1` that this device owns, as
    /// `(begin, n)` in [`List::Reflux`](crate::tree::List::Reflux).
    pub(crate) fn iface_span(&self, k: usize) -> (u64, u64) {
        (self.iface[k], self.iface[k + 1] - self.iface[k])
    }

    /// The passes of one level-0 step in order (14.3).
    pub fn schedule(&self) -> Vec<StepOp> {
        crate::step::schedule_ops(self.derived.n_levels(), self.reflux != Reflux::Off, true)
    }

    /// Queues one pass of the schedule (an exchange does nothing on one device).
    pub fn run<E: CompStepExec>(&mut self, ex: &mut E, f: &mut E::CompStepFields, op: StepOp) -> Result<(), KernelError> {
        match op {
            StepOp::Macro(l) => {
                // real and covered cells synchronise A and E, ghosts not (14.3, C-D2)
                let prm = *self.params(l);
                for (k, sync) in [(0usize, 1i32), (1, 0), (2, 1)] {
                    let [b, e] = self.own[l][k];
                    if e > b {
                        ex.comp_pass(f, LBM_POOL_COMP_MACRO, sync, b, e - b, self.parity[l], &prm)?;
                    }
                }
            }
            StepOp::Collide(l) | StepOp::Flux(l) => {
                let pass = if matches!(op, StepOp::Collide(_)) { LBM_POOL_COMP_COLLIDE } else { LBM_POOL_COMP_FLUX };
                let prm = *self.params(l);
                for (b, n) in self.spans(l) {
                    ex.comp_pass(f, pass, 0, b, n, self.parity[l], &prm)?;
                }
            }
            StepOp::Energy(l) => {
                let prm = *self.params(l);
                let [b, e] = self.own[l][0];
                if e > b {
                    ex.comp_pass(f, LBM_POOL_COMP_ENERGY, 0, b, e - b, self.parity[l], &prm)?;
                }
            }
            StepOp::Prolong(l) => {
                if let Some((b, n, table)) = self.ghost_span(l) {
                    let w = self.fill_with(l);
                    ex.comp_prolong(f, b, n, table, w.parity, &w.fine, &w.coarse)?;
                }
            }
            StepOp::Flip(l) => {
                self.parity[l] ^= 1;
                // the step of the level is done (force.md 4): the passes after it (refluxing,
                // the covered cells, the ghosts of the next step) see prev = now
                self.force_done(l)?;
            }
            StepOp::Fine(l, sub) => {
                let (b, n) = self.iface_span(l - 1);
                let (cp, fp) = (self.parity[l - 1], self.parity[l]);
                let prm = *self.params(l);
                ex.comp_reflux(f, l - 1, b, n, LBM_POOL_REFLUX_FINE, sub, cp, fp, &prm, self.subunits(l))?;
            }
            StepOp::Coarse(l) => {
                let (b, n) = self.iface_span(l);
                let (cp, fp) = (self.parity[l], self.parity[l + 1]);
                let prm = *self.params(l);
                ex.comp_reflux(f, l, b, n, LBM_POOL_REFLUX_COARSE, 0, cp, fp, &prm, self.subunits(l + 1))?;
            }
            StepOp::Restrict(l) => self.restrict_level(ex, f, l)?,
            StepOp::Apply(l) => {
                let (b, n) = self.iface_span(l);
                let (cp, fp) = (self.parity[l], self.parity[l + 1]);
                let momentum = (self.reflux == Reflux::MassMomentum) as i32;
                let prm = *self.params(l);
                ex.comp_reflux(f, l, b, n, LBM_POOL_REFLUX_APPLY, momentum, cp, fp, &prm, self.subunits(l + 1))?;
            }
            StepOp::Exchange(_) => {}
        }
        Ok(())
    }

    /// Queues the covered patches of level `l` from their children.
    pub fn restrict_level<E: CompStepExec>(&mut self, ex: &mut E, f: &mut E::CompStepFields, l: usize) -> Result<(), KernelError> {
        if let Some((b, n, table)) = self.covered_span(l) {
            let (cp, fp) = (self.parity[l], self.parity[l + 1]);
            let (pf, pc) = (*self.params(l + 1), *self.params(l));
            ex.comp_restrict(f, b, n, table, fp, cp, &pf, &pc, self.subunits(l + 1))?;
        }
        Ok(())
    }

    /// Waits for the queued passes (the fallback cells are counted).
    pub fn sync<E: CompStepExec>(&mut self, ex: &mut E, f: &mut E::CompStepFields) -> Result<(), KernelError> {
        self.fallback += ex.comp_sync(f)?;
        Ok(())
    }

    /// Ends a level-0 step whose passes were run one by one ([`CompMultiStep::run`]). The
    /// levels the step did not have take prev = now too (a regrid writes new cells with that
    /// force, `force.md` 4).
    pub fn end_step<E: CompStepExec>(&mut self, ex: &mut E, f: &mut E::CompStepFields) -> Result<(), KernelError> {
        self.sync(ex, f)?;
        for l in self.derived.n_levels()..self.params.len() {
            self.force_done(l)?;
        }
        self.steps += 1;
        Ok(())
    }

    /// One step of level 0 with two steps of level 1 inside it, and so on; complete (synced)
    /// when it returns.
    pub fn step<E: CompStepExec>(&mut self, ex: &mut E, f: &mut E::CompStepFields) -> Result<(), KernelError> {
        for op in self.schedule() {
            self.run(ex, f, op)?;
        }
        self.end_step(ex, f)
    }

    /// The macroscopic pass without synchronisation on the real and covered patches of every
    /// level: M of the current F (to read the state between steps). The ghosts are left out
    /// (14.31): a ghost slot may hold no state (a new slot after a regrid, or a tree built with
    /// its levels before the first step: A = 0, no E), and its pass would record R6 on the
    /// integer path. [`CompMultiStep::refresh_ghosts`] makes their M from the coarse M; every
    /// caller that reads ghost M calls it next, so their bits do not change.
    pub fn macro_all<E: CompStepExec>(&mut self, ex: &mut E, f: &mut E::CompStepFields) -> Result<(), KernelError> {
        for l in 0..self.derived.n_levels() {
            let prm = *self.params(l);
            for k in [0usize, 2] {
                let [b, e] = self.own[l][k];
                if e > b {
                    ex.comp_pass(f, LBM_POOL_COMP_MACRO, 0, b, e - b, self.parity[l], &prm)?;
                }
            }
        }
        self.sync(ex, f)
    }

    /// The covered patches of every level from their children, finest pair first (the start
    /// of a run, the end of a regrid).
    pub fn restrict_all<E: CompStepExec>(&mut self, ex: &mut E, f: &mut E::CompStepFields) -> Result<(), KernelError> {
        let nl = self.derived.n_levels();
        for l in (0..nl.saturating_sub(1)).rev() {
            self.restrict_level(ex, f, l)?;
        }
        self.sync(ex, f)
    }

    /// The range record of the integer path after the queued passes (14.18): nonzero once a
    /// value left the range (`fixedpoint.md` 9: the run is invalid from that step on). Kept
    /// until [`CompMultiStep::clear_range_record`]; 0 on the other paths.
    pub fn range_record<E: CompStepExec>(&self, ex: &mut E, f: &mut E::CompStepFields) -> Result<u32, KernelError> {
        ex.comp_range(f)
    }

    /// Clears the range record.
    pub fn clear_range_record<E: CompStepExec>(&self, ex: &mut E, f: &mut E::CompStepFields) -> Result<(), KernelError> {
        ex.comp_clear_range(f)
    }

    // -------------------------------------------------------------- regrids (C2, 14.12)

    /// Every level whose current F is `F1` copies it to `F0`, so that every level holds its
    /// state in `F0` (only level 0 after an odd number of steps has one). Complete when it
    /// returns. The AA layout has no copy: a regrid comes after an even number of steps, when
    /// every level holds its natural state (C-D16), and otherwise this refuses.
    pub fn align<E: CompStepExec>(&mut self, ex: &mut E, f: &mut E::CompStepFields) -> Result<(), KernelError> {
        if E::comp_aa(f) {
            if let Some(l) = self.parity.iter().position(|&p| p != 0) {
                return Err(KernelError::invalid(format!(
                    "CompMultiStep::align: level {l} has parity 1 and the AA layout no copy; regrid after an even number of steps (C-D16)"
                )));
            }
            return self.sync(ex, f);
        }
        for l in 0..self.derived.n_levels() {
            if self.parity[l] == 1 {
                let prm = *self.params(l);
                for (b, n) in self.spans(l) {
                    ex.comp_pass(f, LBM_POOL_COMP_COPY, 0, b, n, 1, &prm)?;
                }
                self.parity[l] = 0;
            }
        }
        self.sync(ex, f)
    }

    /// The ghosts of every level rebuilt from the coarse M of the present state, then their M
    /// (C-D9): the moves read M around the parents of new children, ghosts included, and a
    /// ghost's F has taken two sub-steps since its last rebuild. Coarse levels first (a ghost
    /// of level `l + 1` reads ghosts of level `l`). Needs M of every patch
    /// ([`CompMultiStep::macro_all`]); complete when it returns. The next step rebuilds the
    /// ghosts again before any real cell reads them, so the step's bits do not change.
    pub fn refresh_ghosts<E: CompStepExec>(&mut self, ex: &mut E, f: &mut E::CompStepFields) -> Result<(), KernelError> {
        for l in 1..self.derived.n_levels() {
            self.refresh_level(ex, f, l)?;
        }
        self.sync(ex, f)
    }

    /// Queues the ghosts of level `l` (that this device owns) rebuilt from the coarse M, then
    /// their M: one level of [`CompMultiStep::refresh_ghosts`] (several devices exchange M
    /// between the levels, [`crate::comp_devices::regrid_begin`]).
    pub fn refresh_level<E: CompStepExec>(&mut self, ex: &mut E, f: &mut E::CompStepFields, l: usize) -> Result<(), KernelError> {
        self.run(ex, f, StepOp::Prolong(l))?;
        let [b, e] = self.own[l][1];
        if e > b {
            let prm = *self.params(l);
            ex.comp_pass(f, LBM_POOL_COMP_MACRO, 0, b, e - b, self.parity[l], &prm)?;
        }
        Ok(())
    }

    /// The start of a regrid between steps: [`CompMultiStep::align`], M of every patch (what an
    /// indicator reads), [`CompMultiStep::refresh_ghosts`]. Then the decision, `save_rows`,
    /// `restructure` and `derive`, then [`CompMultiStep::regrid_move`].
    pub fn regrid_begin<E: CompStepExec>(&mut self, ex: &mut E, f: &mut E::CompStepFields) -> Result<(), KernelError> {
        self.align(ex, f)?;
        self.macro_all(ex, f)?;
        self.refresh_ghosts(ex, f)
    }

    /// The data move of a regrid (14.12), after [`CompMultiStep::regrid_begin`], the decision,
    /// `save_rows`, `restructure` and `derive` (whose result is `derived`). The fields are raised
    /// to the slot capacity (new slots fluid). The levels go from the finest to the coarsest
    /// (C-D10): on each, E, r and A of the moved patches ([`CompMoveExec::move_comp_list`]),
    /// then their F ([`CompStepExec::comp_move`]), then, when `conserve`, the conservation of
    /// its new children. Every read sees the tree before the change: a new child reads around
    /// its parent on the level above, whose own moves come later. Then `finish`, then
    /// [`CompMultiStep::regrid_end`].
    pub fn regrid_move<E: CompStepExec>(
        &mut self,
        ex: &mut E,
        f: &mut E::CompStepFields,
        derived: &Derived,
        conserve: bool,
    ) -> Result<Moved, KernelError> {
        if self.parity.iter().any(|&p| p != 0) {
            return Err(KernelError::invalid("CompMultiStep::regrid_move: a level has parity 1; align first"));
        }
        let nl = derived.n_levels();
        let finest = self.finest as usize;
        if nl > finest + 1 {
            return Err(KernelError::invalid(format!(
                "CompMultiStep::regrid_move: {nl} levels under the finest level {finest}"
            )));
        }
        ex.comp_fit(f)?;
        let mut out = Moved::default();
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
            ex.move_comp_list(E::comp_move_fields(f), n, (finest - l) as i32)?;
            let n_child = if l < finest { self.subunits(l + 1) } else { 1 };
            let (own, finer) = (*self.params(l), *self.params(l + 1));
            let coarse = *self.params(l.saturating_sub(1));
            ex.comp_move(f, n, &own, &coarse, &finer, n_child)?;
            if conserve && l > 0 {
                let coarse = *self.params(l - 1);
                ex.comp_conserve(f, n, &own, &coarse)?;
            }
            out.patches += n;
        }
        out.fallback_cells = ex.comp_sync(f)?;
        Ok(out)
    }

    /// Ends a regrid after `finish`: the level structure of `derived`
    /// ([`CompMultiStep::prepare`]), then every covered patch from its children.
    pub fn regrid_end<E: CompStepExec>(&mut self, ex: &mut E, f: &mut E::CompStepFields, derived: &Derived) -> Result<(), KernelError> {
        self.prepare(ex, f, derived)?;
        self.restrict_all(ex, f)
    }
}

/// C1 (14.1): the passes have no missing neighbours, so every real patch this device owns
/// (`own[l][0]`) must have all 26 (a box periodic on every axis, without holes), unless all
/// its cells are in the wall `mask` (the boundary patches of the open boundaries, C-D28: the
/// passes skip them). Ghost and covered patches may lack outer neighbours; the passes do not
/// read past distance 4 of a real cell (14.4).
fn check_neighbours<E: TreeExec>(ex: &mut E, own: &[[[u64; 2]; 3]], mask: &[u64]) -> Result<(), KernelError> {
    let slots = ex.hwm(Pool::Slots)?;
    let nbr = ex.get_table(Table::Nbr, 0, slots * Q as u64)?;
    for (l, o) in own.iter().enumerate() {
        let [b, e] = o[0];
        let real = ex.get_list(List::PatchSlots, b, e - b)?;
        for s in real {
            if mask.get(s as usize) == Some(&u64::MAX) {
                continue;
            }
            let row = &nbr[s as usize * Q..(s as usize + 1) * Q];
            if row.iter().any(|&n| n < 0) {
                return Err(KernelError::invalid(format!(
                    "CompMultiStep: a real patch of level {l} (slot {s}) lacks a neighbour: a box with open \
                     faces needs its boundary patches masked by CompOpen::new first (only a patch whose cells are all masked may lack \
                     one, amr_pool.md 14.23 C-D28), other boxes are periodic on every axis, without holes (14.1)"
                )));
            }
        }
    }
    Ok(())
}

/// Accumulator sizes of the prepare: mass and momentum, energy.
pub(crate) fn acc_len(k: u64) -> (usize, usize) {
    (k as usize * REFLUX_K * CELLS, k as usize * EACC * CELLS)
}

/// The interface patches whose mass and momentum accumulators are `len` values
/// ([`acc_len`]).
pub(crate) fn acc_patches(len: usize) -> u64 {
    (len / (REFLUX_K * CELLS)) as u64
}

/// Stages a step runs after passes of its schedule (amr_pool.md 14.23, C-D30): the wall
/// stages ([`crate::comp_wall::CompWalls`]) and the open boundaries
/// ([`crate::comp_open::CompOpen`]).
pub trait CompHook<E: CompStepExec> {
    /// Refuses a step that does not fit the hook's state (`who` names the caller).
    fn check_step(&self, ms: &CompMultiStep, who: &str) -> Result<(), KernelError>;
    /// The stages after pass `op`, which `ms` has just run.
    fn after(&mut self, ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep, op: StepOp) -> Result<(), KernelError>;
}

impl CompMultiStep {
    /// One level-0 step ([`CompMultiStep::step`]) with the stages of `hooks` after the passes,
    /// hook after hook in the given order at each pass (the open boundaries before the walls,
    /// as `lbm-sim`'s single-level step); complete (synced) when it returns.
    pub fn step_hooks<E: CompStepExec>(&mut self, ex: &mut E, f: &mut E::CompStepFields, hooks: &mut [&mut dyn CompHook<E>]) -> Result<(), KernelError> {
        for h in hooks.iter() {
            h.check_step(self, "CompMultiStep::step_hooks")?;
        }
        for op in self.schedule() {
            self.run(ex, f, op)?;
            for h in hooks.iter_mut() {
                h.after(ex, f, self, op)?;
            }
        }
        self.end_step(ex, f)
    }
}
