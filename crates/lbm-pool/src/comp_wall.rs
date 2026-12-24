//! The wall stages of the compressible kernels (`docs/spec/wall_kernel.md` 8.9) on one level of
//! the compressible step on the pool (`docs/spec/amr_pool.md` 14.21, stage W4). The stages are
//! the wall kernels' (`lbm_kernels::pool_wall`); this module places them in the step and keeps
//! the level structure around them as they need it.
//!
//! - [`CompWallExec`]: a node pool that can run them ([`CpuTree`](crate::CpuTree),
//!   [`GpuTree`](crate::GpuTree)).
//! - [`CompWalls`]: the wall level of one level ℓ_w (the table of `lbm_wall`'s
//!   `CompWallSim::kernel_table` on the pool's slots), Spalding's constants, and the patches it
//!   needs to stay as they are.
//! - [`CompMultiStep::step_walls`]: one level-0 step with the stages after the passes of ℓ_w.
//!
//! The decisions (14.21): one level, one device, total energy, two buffers or AA (C-D21); every
//! slot format and both arithmetics (the stages' own integer path, `wall_kernel.md` 8.10 and
//! 9.0; amr_pool.md 14.30); the fields carry the table's wall mask, the pool's passes skip its cells, and the
//! masked cells that are not ring cells are [`FLAG_INACTIVE`] for the level coupling (C-D23);
//! every wall patch and its 26 neighbours are real patches of ℓ_w (C-D24); the stages after
//! `Macro`, `Collide`, `Flux` and `Flip` of ℓ_w (C-D25); regrids keep the wall patches and
//! their neighbours ([`CompWalls::lock_band`]) and start at parity 0 (C-D26).
//!
//! With the Spalart-Allmaras model (`docs/spec/turbulence.md` 9.4) the table carries the model's
//! classes and the stages step `nu~` of the masked cells: the fields have the model
//! ([`CompSlotFields::enable_sa`](crate::comp_move::CompSlotFields::enable_sa)), the table nodes
//! get their `nu~` with [`CompWalls::set`] (`LBM_WALL_COMP_BUF_NT`), and on several devices the
//! wall exchange carries `nu~` beside A and E.
//!
//! With wall columns (`docs/spec/wall_column.md`) a device solves the fluid beside the walls in
//! its own memory after stage MACRO ([`ColumnPart`]): every column over a cell it holds, so that
//! two devices solve those along their border twice and exchange only what these read at the
//! start of a step.

use std::collections::{BTreeMap, HashSet};
use std::time::Instant;

use lbm_kernels::KernelError;
pub use lbm_kernels::wall_comp::{
    BEFORE_COLLISION, LBM_WALL_COMP_BUF_A, LBM_WALL_COMP_BUF_E, LBM_WALL_COMP_BUF_F, LBM_WALL_COMP_BUF_F_DST,
    LBM_WALL_COMP_BUF_M, LBM_WALL_COMP_BUF_NT, LBM_WALL_COMP_BUF_OMEGA, LBM_WALL_COMP_BUF_SF, LBM_WALL_COMP_STAGE_ENERGY,
    LBM_WALL_COMP_STAGE_FLUX,
    LBM_WALL_COMP_STAGE_SWAP, LbmWallCompParams, LbmWallCompTable,
};
pub use lbm_kernels::wall_column::ColumnTable;
pub use lbm_kernels::wall_comp::{CELL_AWAY, CELL_VALUES};
pub use lbm_kernels::wall_ffi::LbmWallTable;

use crate::comp_step::{CompHook, CompMultiStep, CompStepExec};
use crate::step::StepOp;
use crate::tree::{self, Derived, List, Pool, Table, TreeExec};

/// The flag of a cell that is no fluid and no wall of the isothermal kernels
/// (`lbm_core::FLAG_INACTIVE`): the level coupling does not take it.
pub const FLAG_INACTIVE: u8 = 255;

/// [`CompStepExec::comp_mask_clear`] on host copies: the bits of `mask` outside `keep` cleared
/// (a mask shorter than the slots counts as zeros), and every cell of `flags` outside `keep`
/// that is [`FLAG_INACTIVE`] made fluid (0), whether its bit was set or not: a patch that came
/// from another device brought its flags without the mask (`amr_pool.md` 14.39). Whether a
/// flag changed.
pub(crate) fn mask_clear(mask: &mut [u64], flags: &mut [u8], keep: &[u64]) -> bool {
    let mut changed = false;
    for (s, cells) in flags.chunks_exact_mut(CELLS as usize).enumerate() {
        let k = keep.get(s).copied().unwrap_or(0);
        if let Some(w) = mask.get_mut(s) {
            *w &= k;
        }
        if k == u64::MAX || !cells.contains(&FLAG_INACTIVE) {
            continue;
        }
        for (c, flag) in cells.iter_mut().enumerate() {
            if *flag == FLAG_INACTIVE && (k >> c) & 1 == 0 {
                *flag = 0;
                changed = true;
            }
        }
    }
    changed
}

const Q: usize = 27;
const CELLS: u64 = 64;

/// A node pool that can run the compressible wall stages on its step fields.
pub trait CompWallExec: CompStepExec {
    type CompWall;

    /// The wall level of the tables on this pool's device; `aa` for fields with one F buffer.
    ///
    /// # Safety
    /// Every array pointer of both tables points at the number of elements
    /// `docs/spec/wall_kernel.md` 3 and 8.9 give it for the tables' counts.
    unsafe fn comp_wall_new(
        &mut self,
        table: &LbmWallTable,
        comp: &LbmWallCompTable,
        aa: bool,
    ) -> Result<Self::CompWall, KernelError>;

    /// Stage `stage` (`LBM_WALL_COMP_STAGE_*`) on the level whose F is at `parity`.
    fn comp_wall_stage(
        &mut self,
        w: &mut Self::CompWall,
        f: &mut Self::CompStepFields,
        parity: u8,
        stage: i32,
        prm: &LbmWallCompParams,
    ) -> Result<(), KernelError>;

    /// Buffer `buf` (f64) of every table node, in table order (after the queued passes).
    fn comp_wall_set(&mut self, w: &mut Self::CompWall, f: &mut Self::CompStepFields, parity: u8, buf: i32, data: &[f64]) -> Result<(), KernelError>;
    /// An int64 buffer (`E`: `V E` in units of `2^-60`).
    fn comp_wall_set_i64(&mut self, w: &mut Self::CompWall, f: &mut Self::CompStepFields, parity: u8, buf: i32, data: &[i64]) -> Result<(), KernelError>;
    fn comp_wall_get(&mut self, w: &mut Self::CompWall, f: &mut Self::CompStepFields, parity: u8, buf: i32) -> Result<Vec<f64>, KernelError>;
    fn comp_wall_get_i64(&mut self, w: &mut Self::CompWall, f: &mut Self::CompStepFields, parity: u8, buf: i32) -> Result<Vec<i64>, KernelError>;

    // ==================== wall columns: begin (docs/spec/wall_column.md)
    /// The wall columns of `table` on the level, in place of those before, with rows of zero.
    /// `refs`: where each of their cells lies: a pool slot of the level (`slot * 64 + cell`), a
    /// table node (`-1 - i`) or not on the device ([`CELL_AWAY`]).
    fn comp_wall_set_columns(&mut self, w: &mut Self::CompWall, table: &ColumnTable, refs: &[i64]) -> Result<(), KernelError>;
    /// What the columns read of the level's cells, after stage MACRO.
    fn comp_wall_read_columns(
        &mut self,
        w: &mut Self::CompWall,
        f: &mut Self::CompStepFields,
        parity: u8,
        prm: &LbmWallCompParams,
    ) -> Result<(), KernelError>;
    /// Their step; the first one of the columns (`first`) gives them the stream and gives the
    /// cells nothing.
    fn comp_wall_step_columns(&mut self, w: &mut Self::CompWall, f: &mut Self::CompStepFields, parity: u8, first: bool) -> Result<(), KernelError>;
    /// What they give back: the first `cells[0]` cells with their populations, the `cells[1]`
    /// after them, copies of other devices' cells, without; and the stress of the table nodes.
    fn comp_wall_write_columns(
        &mut self,
        w: &mut Self::CompWall,
        f: &mut Self::CompStepFields,
        parity: u8,
        prm: &LbmWallCompParams,
        cells: [u64; 2],
    ) -> Result<(), KernelError>;
    /// The rows of the columns `sites` ([`ColumnTable::row_len`] each) and the values of the
    /// cells `cells` ([`CELL_VALUES`] each), after the queued passes.
    fn comp_wall_get_columns(
        &mut self,
        w: &mut Self::CompWall,
        f: &mut Self::CompStepFields,
        parity: u8,
        sites: &[u32],
        cells: &[u32],
    ) -> Result<(Vec<f64>, Vec<f64>), KernelError>;
    #[allow(clippy::too_many_arguments)]
    fn comp_wall_put_columns(
        &mut self,
        w: &mut Self::CompWall,
        f: &mut Self::CompStepFields,
        parity: u8,
        sites: &[u32],
        rows: &[f64],
        cells: &[u32],
        values: &[f64],
    ) -> Result<(), KernelError>;
    // ==================== wall columns: end
}

// ==================== wall columns: begin (docs/spec/wall_column.md)
/// The wall columns of a device: their table in the device's numbers and where their cells lie
/// ([`CompWallExec::comp_wall_set_columns`]).
#[derive(Clone, Debug, Default)]
pub struct ColumnPart {
    pub table: ColumnTable,
    pub refs: Vec<i64>,
    /// The first `with_f` cells get populations, the `copies` after them do not.
    pub with_f: usize,
    pub copies: usize,
}

/// The columns of a device in its step.
struct DeviceColumns {
    cells: [u64; 2],
    /// Numbers of a column's state.
    row_len: usize,
    /// They have had their first step.
    started: bool,
    /// The slots with cells they read or change, ascending.
    slots: Vec<u64>,
}
// ==================== wall columns: end

/// The wall stages of level ℓ_w of a compressible step on the pool.
pub struct CompWalls<W> {
    wall: W,
    level: usize,
    kappa: f64,
    b: f64,
    mask: Vec<u64>,
    /// The wall patches and their 26 neighbours: slot -> (node, node key) (C-D24, C-D26).
    guard: BTreeMap<u64, (u64, u64)>,
    /// The level structure the walls were checked against.
    derived: Derived,
    /// The F buffer of the wall stages: the parity of ℓ_w they expect (C-D25).
    cur: u8,
    in_regrid: bool,
    // ==================== wall columns: begin (docs/spec/wall_column.md)
    columns: Option<DeviceColumns>,
    // ==================== wall columns: end
    /// Wall-clock seconds since [`CompWalls::take_seconds`]: in the kernels of the wall columns,
    /// and in the other stages. A device whose kernels run in the background counts the seconds
    /// to start them.
    seconds: [f64; 2],
}

impl<W> CompWalls<W> {
    /// The wall stages of level `level` of `ms` from the tables of `CompWallSim::kernel_table`
    /// (slots: `slot * 64 + cell` of the pool slots of the level; `table.n_patches` at most the
    /// fields' slots) and its wall mask `mask` (one word per slot); `kappa` and `b` are
    /// Spalding's constants of the table. The fields take the mask and the flags (C-D23); the
    /// state of the table nodes comes next ([`CompWalls::set`]; F and F_DST move raw slots in
    /// the level's format, `wall_kernel.md` 8.10). Refuses what 14.21 leaves out: several
    /// devices, a wall patch whose 26 neighbours are not all real patches of the level, the
    /// level at parity 1.
    ///
    /// # Safety
    /// As [`CompWallExec::comp_wall_new`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new<E: CompWallExec<CompWall = W>>(
        ex: &mut E,
        f: &mut E::CompStepFields,
        ms: &CompMultiStep,
        level: usize,
        table: &LbmWallTable,
        comp: &LbmWallCompTable,
        mask: &[u64],
        kappa: f64,
        b: f64,
    ) -> Result<Self, KernelError> {
        let who = "CompWalls::new";
        let d = ms.derived();
        if level >= d.n_levels() {
            return Err(KernelError::invalid(format!("{who}: level {level} of {} levels", d.n_levels())));
        }
        if ex.placement().cuts.n_devices() > 1 {
            return Err(KernelError::invalid(format!(
                "{who}: the wall stages of one device; on several devices CompWallDevice::new (C-D21, wall_kernel.md 8.11)"
            )));
        }
        if ms.parity(level) != 0 {
            return Err(KernelError::invalid(format!(
                "{who}: level {level} at parity 1; make the walls at parity 0 (C-D25)"
            )));
        }
        let cap = ex.capacity(Pool::Slots)?;
        if mask.len() as u64 > cap {
            return Err(KernelError::invalid(format!("{who}: a mask of {} slots, {cap} slots", mask.len())));
        }
        if table.n_patches < 0 || table.n_patches as u64 > cap {
            return Err(KernelError::invalid(format!("{who}: a table of {} patches, {cap} slots", table.n_patches)));
        }
        let guard = guard_of(ex, d, level, mask, who)?;
        let n_ring = usize::try_from(comp.n_ring).map_err(|_| KernelError::invalid(format!("{who}: n_ring {}", comp.n_ring)))?;
        // SAFETY: the caller vouches for the table's arrays: n_ring ring slots.
        let inactive = unsafe { inactive_of(mask, comp, n_ring, who) }?;
        // SAFETY: the caller vouches for the tables.
        let wall = unsafe { ex.comp_wall_new(table, comp, E::comp_aa(f)) }?;
        ex.comp_mask_or(f, mask, &inactive)?;
        Ok(CompWalls {
            wall,
            level,
            kappa,
            b,
            mask: mask.to_vec(),
            guard,
            derived: d.clone(),
            cur: 0,
            in_regrid: false,
            columns: None,
            seconds: [0.0; 2],
        })
    }

    /// The seconds the stages took since the last call: the kernels of the wall columns, the other
    /// stages (for the log; a device whose kernels run in the background counts the seconds to
    /// start them).
    pub fn take_seconds(&mut self) -> [f64; 2] {
        std::mem::take(&mut self.seconds)
    }

    /// ℓ_w.
    pub fn level(&self) -> usize {
        self.level
    }

    /// The wall mask, one word per slot.
    pub fn mask(&self) -> &[u64] {
        &self.mask
    }

    /// The slots of the wall patches and their 26 neighbours (C-D24).
    pub fn guarded_slots(&self) -> Vec<u64> {
        self.guard.keys().copied().collect()
    }

    /// The parameters of the stages: those of ℓ_w and Spalding's constants.
    pub fn params(&self, ms: &CompMultiStep) -> LbmWallCompParams {
        LbmWallCompParams {
            comp: *ms.params(self.level),
            kappa: self.kappa,
            b: self.b,
        }
    }

    /// Writes buffer `buf` of every table node (F, F_DST, M, A of first nodes into the level's
    /// slots, at the present parity of ℓ_w).
    pub fn set<E: CompWallExec<CompWall = W>>(&mut self, ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep, buf: i32, data: &[f64]) -> Result<(), KernelError> {
        ex.comp_wall_set(&mut self.wall, f, ms.parity(self.level), buf, data)
    }

    pub fn set_i64<E: CompWallExec<CompWall = W>>(&mut self, ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep, buf: i32, data: &[i64]) -> Result<(), KernelError> {
        ex.comp_wall_set_i64(&mut self.wall, f, ms.parity(self.level), buf, data)
    }

    /// Reads buffer `buf` of every table node.
    pub fn get<E: CompWallExec<CompWall = W>>(&mut self, ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep, buf: i32) -> Result<Vec<f64>, KernelError> {
        ex.comp_wall_get(&mut self.wall, f, ms.parity(self.level), buf)
    }

    pub fn get_i64<E: CompWallExec<CompWall = W>>(&mut self, ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep, buf: i32) -> Result<Vec<i64>, KernelError> {
        ex.comp_wall_get_i64(&mut self.wall, f, ms.parity(self.level), buf)
    }

    /// Whether `ms` is the step the walls were made for, between two of its passes.
    fn check_step(&self, ms: &CompMultiStep, who: &str) -> Result<(), KernelError> {
        if self.in_regrid {
            return Err(KernelError::invalid(format!("{who}: a regrid is open (CompWalls::regrid_end)")));
        }
        if ms.derived() != &self.derived {
            return Err(KernelError::invalid(format!(
                "{who}: the level structure changed without CompWalls::regrid_begin and regrid_end"
            )));
        }
        if ms.parity(self.level) != self.cur {
            return Err(KernelError::invalid(format!(
                "{who}: level {} at parity {}, the wall stages at {} (C-D25)",
                self.level,
                ms.parity(self.level),
                self.cur
            )));
        }
        Ok(())
    }

    /// The stages that follow pass `op` of the schedule (C-D25): MACRO to GATHER after the
    /// macroscopic pass of ℓ_w, FLUX after its collision, ENERGY after its face fluxes, SWAP
    /// after its swap. `ms` has just run `op`.
    pub fn after<E: CompWallExec<CompWall = W>>(&mut self, ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep, op: StepOp) -> Result<(), KernelError> {
        let l = self.level;
        let stages: &[i32] = match op {
            StepOp::Macro(k) if k == l => &BEFORE_COLLISION,
            StepOp::Collide(k) if k == l => &[LBM_WALL_COMP_STAGE_FLUX],
            StepOp::Flux(k) if k == l => &[LBM_WALL_COMP_STAGE_ENERGY],
            StepOp::Flip(k) if k == l => &[LBM_WALL_COMP_STAGE_SWAP],
            _ => return Ok(()),
        };
        // ==================== wall columns: begin (docs/spec/wall_column.md)
        if self.columns.is_some() && matches!(op, StepOp::Macro(_)) {
            self.read_columns(ex, f, ms)?;
            return self.step_columns(ex, f, ms);
        }
        // ==================== wall columns: end
        self.stages(ex, f, ms, stages)
    }

    /// Runs `stages` of the level at its present parity.
    fn stages<E: CompWallExec<CompWall = W>>(
        &mut self,
        ex: &mut E,
        f: &mut E::CompStepFields,
        ms: &CompMultiStep,
        stages: &[i32],
    ) -> Result<(), KernelError> {
        let prm = self.params(ms);
        let parity = ms.parity(self.level);
        let clock = Instant::now();
        for &s in stages {
            ex.comp_wall_stage(&mut self.wall, f, parity, s, &prm)?;
            if s == LBM_WALL_COMP_STAGE_SWAP {
                self.cur ^= 1;
            }
        }
        self.seconds[1] += clock.elapsed().as_secs_f64();
        Ok(())
    }

    // ==================== wall columns: begin (docs/spec/wall_column.md)
    /// The wall columns of the device: from now on the stages before the collision take their
    /// step after MACRO. They start anew ([`CompWalls::set_column_rows`] gives them a state).
    /// Refuses parameters without the columns' height
    /// ([`lbm_kernels::comp::CompParams::sigma_dist`]).
    pub fn set_columns<E: CompWallExec<CompWall = W>>(&mut self, ex: &mut E, ms: &CompMultiStep, part: &ColumnPart) -> Result<(), KernelError> {
        let who = "CompWalls::set_columns";
        if ms.params(self.level).sigma_dist <= 0.0 {
            return Err(KernelError::invalid(format!("{who}: level {} has no height of the columns (sigma_dist)", self.level)));
        }
        if part.with_f + part.copies > part.table.n_under() {
            return Err(KernelError::invalid(format!(
                "{who}: {} + {} cells get something, {} lie under the columns",
                part.with_f,
                part.copies,
                part.table.n_under()
            )));
        }
        ex.comp_wall_set_columns(&mut self.wall, &part.table, &part.refs)?;
        let mut slots: Vec<u64> = part.refs.iter().filter(|&&x| x >= 0).map(|&x| x as u64 / CELLS).collect();
        slots.sort_unstable();
        slots.dedup();
        self.columns = Some(DeviceColumns {
            cells: [part.with_f as u64, part.copies as u64],
            row_len: part.table.row_len(),
            started: false,
            slots,
        });
        Ok(())
    }

    /// The rows of the columns `sites` of the device between steps, and whether the columns have
    /// had their first step (`None` without columns).
    pub fn column_rows<E: CompWallExec<CompWall = W>>(
        &mut self,
        ex: &mut E,
        f: &mut E::CompStepFields,
        sites: &[u32],
    ) -> Result<Option<(Vec<f64>, bool)>, KernelError> {
        let Some(c) = &self.columns else {
            return Ok(None);
        };
        let rows = ex.comp_wall_get_columns(&mut self.wall, f, self.cur, sites, &[])?.0;
        Ok(Some((rows, c.started)))
    }

    /// Replaces them; `started`: the columns have had their first step.
    pub fn set_column_rows<E: CompWallExec<CompWall = W>>(
        &mut self,
        ex: &mut E,
        f: &mut E::CompStepFields,
        sites: &[u32],
        rows: &[f64],
        started: bool,
    ) -> Result<(), KernelError> {
        let Some(c) = &mut self.columns else {
            return Err(KernelError::invalid("CompWalls::set_column_rows: no wall columns"));
        };
        ex.comp_wall_put_columns(&mut self.wall, f, self.cur, sites, rows, &[], &[])?;
        c.started = started;
        Ok(())
    }

    /// Stage MACRO, and what the columns read of the device's cells.
    fn read_columns<E: CompWallExec<CompWall = W>>(&mut self, ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep) -> Result<(), KernelError> {
        self.stages(ex, f, ms, &BEFORE_COLLISION[..1])?;
        let prm = self.params(ms);
        let clock = Instant::now();
        ex.comp_wall_read_columns(&mut self.wall, f, ms.parity(self.level), &prm)?;
        self.seconds[0] += clock.elapsed().as_secs_f64();
        Ok(())
    }

    /// The columns' step, what the device's cells get and the stress of its table nodes; then
    /// the stages from WALL_FUNCTION to the collision.
    fn step_columns<E: CompWallExec<CompWall = W>>(&mut self, ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep) -> Result<(), KernelError> {
        let prm = self.params(ms);
        let parity = ms.parity(self.level);
        if let Some(c) = &mut self.columns {
            let first = !std::mem::replace(&mut c.started, true);
            let clock = Instant::now();
            ex.comp_wall_step_columns(&mut self.wall, f, parity, first)?;
            let cells = if first { [0, 0] } else { c.cells };
            ex.comp_wall_write_columns(&mut self.wall, f, parity, &prm, cells)?;
            self.seconds[0] += clock.elapsed().as_secs_f64();
        }
        self.stages(ex, f, ms, &BEFORE_COLLISION[1..])
    }
    // ==================== wall columns: end

    /// Sets [`tree::LOCK_BAND`] on the nodes of the wall patches and their neighbours (the
    /// other lock bytes are left as they are): call it after the requests and before
    /// `decide` with `DecideOptions::locked` (C-D26).
    pub fn lock_band<E: TreeExec>(&self, ex: &mut E) -> Result<(), KernelError> {
        let nodes: Vec<u64> = self.guard.values().map(|&(node, _)| node).collect();
        tree::lock_nodes(ex, &nodes, tree::LOCK_BAND)
    }

    /// The start of a regrid, before [`CompMultiStep::regrid_begin`]: ℓ_w must be at parity 0
    /// (C-D26: the align would move the level's F and not the wall stages' second nodes).
    pub fn regrid_begin(&mut self, ms: &CompMultiStep) -> Result<(), KernelError> {
        let who = "CompWalls::regrid_begin";
        self.check_step(ms, who)?;
        if ms.parity(self.level) != 0 {
            return Err(KernelError::invalid(format!(
                "{who}: level {} at parity 1; regrid after an even number of its steps (C-D26)",
                self.level
            )));
        }
        self.in_regrid = true;
        Ok(())
    }

    /// The end of a regrid, after [`CompMultiStep::regrid_end`]: the wall patches and their
    /// neighbours are the same nodes in the same slots, still real patches of ℓ_w (C-D24,
    /// C-D26), and the fields still carry the mask.
    pub fn regrid_end<E: CompWallExec<CompWall = W>>(&mut self, ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep) -> Result<(), KernelError> {
        let who = "CompWalls::regrid_end";
        if !self.in_regrid {
            return Err(KernelError::invalid(format!("{who}: no regrid is open")));
        }
        let d = ms.derived();
        if self.level >= d.n_levels() {
            return Err(KernelError::invalid(format!("{who}: level {} is gone", self.level)));
        }
        let guard = guard_of(ex, d, self.level, &self.mask, who)?;
        if guard.len() != self.guard.len()
            || guard.iter().zip(&self.guard).any(|((sa, (_, ka)), (sb, (_, kb)))| sa != sb || ka != kb)
        {
            return Err(KernelError::invalid(format!(
                "{who}: the wall patches or their neighbours moved; lock them (CompWalls::lock_band, C-D26)"
            )));
        }
        // the fields grew with zeros past the old slots and keep the mask of the slots they had
        let have = ex.comp_mask(f)?;
        for (s, &m) in self.mask.iter().enumerate() {
            if m != 0 && have.get(s).is_none_or(|&h| h & m != m) {
                return Err(KernelError::invalid(format!("{who}: the fields lost the wall mask of slot {s}")));
            }
        }
        self.guard = guard;
        self.derived = d.clone();
        self.in_regrid = false;
        Ok(())
    }
}

/// `mask` on the slots of the patches of level `l` the device owns by its placement, zero on
/// the others (the copies it holds for other devices).
fn own_mask<E: TreeExec>(ex: &mut E, d: &Derived, l: usize, mask: &[u64]) -> Result<Vec<u64>, KernelError> {
    let pl = ex.placement().clone();
    let me = pl.device;
    let r = d.ranges[l];
    let nodes = ex.get_list(List::Patches, r[0], r[1] - r[0])?;
    let slots = ex.get_list(List::PatchSlots, r[0], r[1] - r[0])?;
    let keys = tree::keys_of(ex, &nodes)?;
    let own: HashSet<u64> = slots
        .iter()
        .zip(&keys)
        .filter(|&(&s, &key)| s != u64::MAX && pl.cuts.owner(l, key) == me)
        .map(|(&s, _)| s)
        .collect();
    Ok(mask
        .iter()
        .enumerate()
        .map(|(s, &m)| if own.contains(&(s as u64)) { m } else { 0 })
        .collect())
}

/// The wall patches (slots of `mask` with a bit) and their 26 neighbours with their nodes and
/// keys, each checked to be a real patch of level `l` (C-D24) or no patch at all (a hole inside
/// the bodies, C-D70).
fn guard_of<E: TreeExec>(ex: &mut E, d: &Derived, l: usize, mask: &[u64], who: &str) -> Result<BTreeMap<u64, (u64, u64)>, KernelError> {
    let r = d.ranges[l];
    let nodes = ex.get_list(List::Patches, r[0], r[1] - r[0])?;
    let slots = ex.get_list(List::PatchSlots, r[0], r[1] - r[0])?;
    let keys = tree::keys_of(ex, &nodes)?;
    let hwm = ex.hwm(Pool::Slots)?;
    // ==================== fast split: begin (amr_pool.md 14.44, C-D73)
    // the real patches of the level by slot, and the slots found
    let len = slots.iter().filter(|&&s| s != u64::MAX).map(|&s| s + 1).max().unwrap_or(0).max(hwm) as usize;
    let mut real: Vec<Option<(u64, u64)>> = vec![None; len];
    for ((&s, &n), &key) in slots.iter().zip(&nodes).zip(&keys) {
        if let Some(v) = real.get_mut(s as usize) {
            *v = Some((n, key));
        }
    }
    let mut found = vec![false; len];
    // ==================== fast split: end
    let nbr = ex.get_table(Table::Nbr, 0, hwm * Q as u64)?;
    for (s, &m) in mask.iter().enumerate() {
        if m == 0 {
            continue;
        }
        let s = s as u64;
        if s >= hwm {
            return Err(KernelError::invalid(format!("{who}: masked slot {s} past the slots in use ({hwm})")));
        }
        for q in 0..Q {
            let n = nbr[s as usize * Q + q];
            // ==================== solid ring: begin (amr_pool.md 14.43, C-D70)
            // no patch at all: a hole inside the bodies (C-D46). It has no cells, so no ghost and
            // no refluxing face touches the wall stages there; the patches beside holes are
            // checked to be all masked (C1)
            if n < 0 {
                continue;
            }
            // ==================== solid ring: end
            if !matches!(real.get(n as usize), Some(Some(_))) {
                return Err(KernelError::invalid(format!(
                    "{who}: wall patch in slot {s}: neighbour {q} is not a real patch of level {l} (amr_pool.md 14.21, C-D24)"
                )));
            }
            found[n as usize] = true;
        }
    }
    Ok(found
        .iter()
        .enumerate()
        .filter_map(|(n, &f)| f.then(|| (n as u64, real[n].expect("a real patch"))))
        .collect())
}

// ==================== fast split: begin (amr_pool.md 14.44, C-D73)
/// The masked cells of `mask` that are not ring cells of `comp` (its `n_ring` ring slots), in
/// order; refuses a ring cell outside the mask.
///
/// # Safety
/// `comp.ring_slot` holds `n_ring` slots.
unsafe fn inactive_of(mask: &[u64], comp: &LbmWallCompTable, n_ring: usize, who: &str) -> Result<Vec<u64>, KernelError> {
    let mut ring = vec![0u64; mask.len()];
    for i in 0..n_ring {
        // SAFETY: the caller vouches for n_ring ring slots.
        let x = unsafe { *comp.ring_slot.add(i) } as u64;
        let (s, c) = ((x / CELLS) as usize, x % CELLS);
        if (mask.get(s).copied().unwrap_or(0) >> c) & 1 == 0 {
            return Err(KernelError::invalid(format!("{who}: ring cell {x} outside the mask")));
        }
        ring[s] |= 1 << c;
    }
    let mut inactive = Vec::new();
    for (s, (&m, &r)) in mask.iter().zip(&ring).enumerate() {
        let mut w = m & !r;
        while w != 0 {
            let c = u64::from(w.trailing_zeros());
            w &= w - 1;
            inactive.push(s as u64 * CELLS + c);
        }
    }
    Ok(inactive)
}
// ==================== fast split: end

impl<E: CompWallExec> CompHook<E> for CompWalls<E::CompWall> {
    fn check_step(&self, ms: &CompMultiStep, who: &str) -> Result<(), KernelError> {
        CompWalls::check_step(self, ms, who)
    }

    fn after(&mut self, ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep, op: StepOp) -> Result<(), KernelError> {
        CompWalls::after(self, ex, f, ms, op)
    }
}

impl CompMultiStep {
    /// One level-0 step ([`CompMultiStep::step`]) with the wall stages of `walls` after the
    /// passes of their level (C-D25); complete (synced) when it returns. With the open
    /// boundaries too: [`CompMultiStep::step_hooks`].
    pub fn step_walls<E: CompWallExec>(&mut self, ex: &mut E, f: &mut E::CompStepFields, walls: &mut CompWalls<E::CompWall>) -> Result<(), KernelError> {
        self.step_hooks(ex, f, &mut [walls as &mut dyn CompHook<E>])
    }
}

// ==================== compressible walls on devices: begin (wall_kernel.md 8.11)
//
// Several devices step one wall level: each device runs the stages on its part of the table
// (`lbm_wall::CompWallSim::kernel_table_split`: its own table nodes and ring cells, and those
// of other devices whose values its own ones read within a step), at the points of the step on
// several devices that follow the passes of one device ([`CompWalls::after`]), and at the end
// of every step of ℓ_w the owners send F, A and E of those entries to the devices that hold
// them again (the wall exchange).

pub use lbm_kernels::wall_comp::WallTiers;

use crate::comp_devices::{CompDeviceHook, HookExchange, HookPoint};
use crate::step::Exchange;

/// A node pool that can run a device's part of a wall table.
pub trait CompWallPartExec: CompWallExec {
    /// The tiers of the part ([`WallTiers`]).
    fn comp_wall_set_tiers(&mut self, w: &mut Self::CompWall, t: WallTiers) -> Result<(), KernelError>;
    /// Buffer `buf` (`LBM_WALL_COMP_BUF_F`, `_A`, `_E` or `_NT`) of the masked cells `rows` of
    /// the table (table node `i`, ring cell `n_nodes + r`; F of table nodes only) at `parity`,
    /// as words: the 27 raw slots of a row of F, the bits of A, E and `nu~` (after the queued
    /// passes).
    fn comp_wall_get_rows(&mut self, w: &mut Self::CompWall, f: &mut Self::CompStepFields, parity: u8, buf: i32, rows: &[i64]) -> Result<Vec<u64>, KernelError>;
    /// Writes what [`CompWallPartExec::comp_wall_get_rows`] reads.
    fn comp_wall_set_rows(
        &mut self,
        w: &mut Self::CompWall,
        f: &mut Self::CompStepFields,
        parity: u8,
        buf: i32,
        rows: &[i64],
        data: &[u64],
    ) -> Result<(), KernelError>;
}

// ==================== wall columns: begin (docs/spec/wall_column.md)
/// The walls' own exchange between stage MACRO and the columns' step: the values of the cells
/// and the rows that a device's columns read of other devices.
const COLUMNS: u32 = 1;

/// What goes to or comes from another device there, in this device's numbers and in the order of
/// the other side.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ColumnRows {
    pub peer: u32,
    /// Cells of the table whose values move.
    pub cells: Vec<u32>,
    /// Columns whose rows move.
    pub sites: Vec<u32>,
}
// ==================== wall columns: end

/// The rows of the wall exchange with one other device (`lbm_wall::WallLink` seen from one
/// side).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WallRows {
    /// The other device.
    pub peer: u32,
    /// The first `nodes` rows are table nodes: their F moves too.
    pub nodes: usize,
    /// Masked cells of this device's table (table node `i`, ring cell `n_nodes + r`), in the
    /// order of the other side's rows.
    pub rows: Vec<i64>,
}

/// A device's part of a wall table: its tiers, the rows it sends (entries it owns that other
/// devices hold again) and the rows it receives.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WallPart {
    pub tiers: WallTiers,
    pub send: Vec<WallRows>,
    pub recv: Vec<WallRows>,
    // ==================== wall columns: begin (docs/spec/wall_column.md)
    pub columns_send: Vec<ColumnRows>,
    pub columns_recv: Vec<ColumnRows>,
    /// The columns whose rows are the state between steps: every column on one device.
    pub columns_own: Vec<u32>,
    // ==================== wall columns: end
}

/// The wall stages of one device of a compressible step on several devices
/// ([`crate::comp_devices::step`]).
pub struct CompWallDevice<W> {
    walls: CompWalls<W>,
    part: WallPart,
    /// The step has the Spalart-Allmaras model: the wall exchange carries `nu~`.
    sa: bool,
    /// The step has the k-omega SST model: the wall exchange carries `k` (as `nu~`), `omega`
    /// and `S F2` (`docs/spec/turbulence.md` 14.8).
    sst: bool,
}

/// Words of a wall exchange of `rows`: F of the table nodes, then A and E of all, with the
/// Spalart-Allmaras model `nu~` of all, and with the k-omega SST model `k`, `omega` and `S F2`
/// of all.
fn wall_words(r: &WallRows, sa: bool, sst: bool) -> usize {
    Q * r.nodes + (2 + usize::from(sa) + 2 * usize::from(sst)) * r.rows.len()
}

impl<W> CompWallDevice<W> {
    /// As [`CompWalls::new`] with a device's part of the table (`table`, `comp`, its wall mask
    /// `mask`) and `part`, on one device of several (or one). The device's own wall patches
    /// need their 26 neighbours as real patches of ℓ_w (it holds them); the wall patches it
    /// holds for another device do not. Refuses two buffers (8.11: the AA layout only), rows
    /// past the table and the device itself as a peer.
    ///
    /// # Safety
    /// As [`CompWallExec::comp_wall_new`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new<E: CompWallPartExec<CompWall = W>>(
        ex: &mut E,
        f: &mut E::CompStepFields,
        ms: &CompMultiStep,
        level: usize,
        table: &LbmWallTable,
        comp: &LbmWallCompTable,
        mask: &[u64],
        kappa: f64,
        b: f64,
        part: WallPart,
    ) -> Result<Self, KernelError> {
        let who = "CompWallDevice::new";
        let d = ms.derived();
        if level >= d.n_levels() {
            return Err(KernelError::invalid(format!("{who}: level {level} of {} levels", d.n_levels())));
        }
        if !E::comp_aa(f) {
            return Err(KernelError::invalid(format!(
                "{who}: two F buffers; the walls on several devices take the AA layout (wall_kernel.md 8.11)"
            )));
        }
        if ms.parity(level) != 0 {
            return Err(KernelError::invalid(format!(
                "{who}: level {level} at parity 1; make the walls at parity 0 (C-D25)"
            )));
        }
        let cap = ex.capacity(Pool::Slots)?;
        if mask.len() as u64 > cap {
            return Err(KernelError::invalid(format!("{who}: a mask of {} slots, {cap} slots", mask.len())));
        }
        if table.n_patches < 0 || table.n_patches as u64 > cap {
            return Err(KernelError::invalid(format!("{who}: a table of {} patches, {cap} slots", table.n_patches)));
        }
        let pl = ex.placement().clone();
        let me = pl.device;
        let rows_in = (table.n_nodes.max(0) + comp.n_ring.max(0)) as i64;
        for (side, list) in [("send", &part.send), ("receive", &part.recv)] {
            for r in list {
                if r.peer == me || r.peer >= pl.cuts.n_devices().max(1) {
                    return Err(KernelError::invalid(format!("{who}: {side} rows with device {}", r.peer)));
                }
                if r.nodes > r.rows.len()
                    || r.rows.iter().any(|&x| x < 0 || x >= rows_in)
                    || r.rows[..r.nodes].iter().any(|&x| x >= table.n_nodes)
                {
                    return Err(KernelError::invalid(format!(
                        "{who}: {side} rows with device {}: {} rows, {} table nodes first, of {} table nodes and {} ring cells",
                        r.peer,
                        r.rows.len(),
                        r.nodes,
                        table.n_nodes,
                        comp.n_ring
                    )));
                }
            }
        }
        // the device's own wall patches and their neighbours stay (C-D24)
        let own_mask = own_mask(ex, d, level, mask)?;
        let guard = guard_of(ex, d, level, &own_mask, who)?;
        let n_ring = usize::try_from(comp.n_ring).map_err(|_| KernelError::invalid(format!("{who}: n_ring {}", comp.n_ring)))?;
        // SAFETY: the caller vouches for the table's arrays: n_ring ring slots.
        let inactive = unsafe { inactive_of(mask, comp, n_ring, who) }?;
        // SAFETY: the caller vouches for the tables.
        let mut wall = unsafe { ex.comp_wall_new(table, comp, true) }?;
        ex.comp_wall_set_tiers(&mut wall, part.tiers)?;
        ex.comp_mask_or(f, mask, &inactive)?;
        Ok(CompWallDevice {
            walls: CompWalls {
                wall,
                level,
                kappa,
                b,
                mask: mask.to_vec(),
                guard,
                derived: d.clone(),
                cur: 0,
                in_regrid: false,
                columns: None,
                seconds: [0.0; 2],
            },
            part,
            sa: ms.sa(),
            sst: ms.sst(),
        })
    }

    /// The wall stages of the part (the values of its table nodes: [`CompWalls::get`]).
    pub fn walls(&mut self) -> &mut CompWalls<W> {
        &mut self.walls
    }

    // ==================== kept walls: begin (amr_pool.md 14.44, C-D72)
    /// The start of a regrid that may keep the part (C-D72), before
    /// [`CompMultiStep::regrid_begin`]: as [`CompWalls::regrid_begin`].
    pub fn regrid_begin(&mut self, ms: &CompMultiStep) -> Result<(), KernelError> {
        self.walls.regrid_begin(ms)
    }

    /// The end of a regrid that kept the part (C-D72), after the moves: the device's own wall
    /// patches and their neighbours are the same nodes in the same slots, still real patches
    /// of ℓ_w or holes (C-D24, C-D70), and the fields still carry the part's mask. The caller
    /// keeps the part only when the cuts and the slots it was split from are those of the new
    /// tree.
    pub fn regrid_end<E: CompWallExec<CompWall = W>>(&mut self, ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep) -> Result<(), KernelError> {
        let who = "CompWallDevice::regrid_end";
        let w = &mut self.walls;
        if !w.in_regrid {
            return Err(KernelError::invalid(format!("{who}: no regrid is open")));
        }
        let d = ms.derived();
        if w.level >= d.n_levels() {
            return Err(KernelError::invalid(format!("{who}: level {} is gone", w.level)));
        }
        let own_mask = own_mask(ex, d, w.level, &w.mask)?;
        let guard = guard_of(ex, d, w.level, &own_mask, who)?;
        if guard != w.guard {
            return Err(KernelError::invalid(format!(
                "{who}: the own wall patches or their neighbours moved; lock them (C-D24, C-D72)"
            )));
        }
        let have = ex.comp_mask(f)?;
        for (s, &m) in w.mask.iter().enumerate() {
            if m != 0 && have.get(s).is_none_or(|&h| h & m != m) {
                return Err(KernelError::invalid(format!("{who}: the fields lost the wall mask of slot {s}")));
            }
        }
        w.derived = d.clone();
        w.in_regrid = false;
        Ok(())
    }
    // ==================== kept walls: end

    pub fn part(&self) -> &WallPart {
        &self.part
    }

    /// The pass whose stages follow point `at` of a step on several devices: the stages
    /// before the collision after M of ℓ_w is exchanged, FLUX after the merged post-collision
    /// values, ENERGY after the face fluxes, SWAP after the swap of ℓ_w (8.11).
    fn op_at(&self, at: HookPoint) -> Option<StepOp> {
        let l = self.walls.level;
        match at {
            HookPoint::Exchanged(Exchange::Macro(k)) if k == l => Some(StepOp::Macro(l)),
            HookPoint::Exchanged(Exchange::Post(k)) if k == l => Some(StepOp::Collide(l)),
            HookPoint::Exchanged(Exchange::Faces(k)) if k == l => Some(StepOp::Flux(l)),
            HookPoint::Pass(StepOp::Flip(k)) if k == l => Some(StepOp::Flip(l)),
            _ => None,
        }
    }
}

// ==================== wall columns: begin (docs/spec/wall_column.md)
impl<W> CompWallDevice<W> {
    /// What the columns of device `to` read of this one: the rows (not before their first step,
    /// which takes none), then the values of the cells.
    fn send_columns<E: CompWallPartExec<CompWall = W>>(&mut self, ex: &mut E, f: &mut E::CompStepFields, to: u32) -> Result<Vec<u8>, KernelError> {
        let (Some(r), Some(c)) = (self.part.columns_send.iter().find(|r| r.peer == to), &self.walls.columns) else {
            return Ok(Vec::new());
        };
        let sites: &[u32] = if c.started { &r.sites } else { &[] };
        let (rows, values) = ex.comp_wall_get_columns(&mut self.walls.wall, f, self.walls.cur, sites, &r.cells)?;
        let mut out = Vec::with_capacity(8 * (rows.len() + values.len()));
        out.extend(rows.iter().chain(&values).flat_map(|v| v.to_le_bytes()));
        Ok(out)
    }

    fn receive_columns<E: CompWallPartExec<CompWall = W>>(&mut self, ex: &mut E, f: &mut E::CompStepFields, from: u32, packed: &[u8]) -> Result<(), KernelError> {
        let (Some(r), Some(c)) = (self.part.columns_recv.iter().find(|r| r.peer == from), &self.walls.columns) else {
            return Err(KernelError::invalid(format!("CompWallDevice: wall columns from device {from}, which sends none")));
        };
        let sites: &[u32] = if c.started { &r.sites } else { &[] };
        let n = sites.len() * c.row_len;
        if packed.len() != 8 * (n + CELL_VALUES * r.cells.len()) {
            return Err(KernelError::invalid(format!(
                "CompWallDevice: {} bytes from device {from} for {} columns and {} cells",
                packed.len(),
                sites.len(),
                r.cells.len()
            )));
        }
        let numbers: Vec<f64> = packed.as_chunks().0.iter().map(|c| f64::from_le_bytes(*c)).collect();
        let (rows, values) = numbers.split_at(n);
        ex.comp_wall_put_columns(&mut self.walls.wall, f, self.walls.cur, sites, rows, &r.cells, values)
    }
}
// ==================== wall columns: end

/// The walls on several devices (8.11): the stages of [`CompWalls::after`] one round at each
/// of their points, and after SWAP the wall exchange (own exchange 0). One device through
/// [`crate::comp_devices::step`] gives the bits of [`CompMultiStep::step_walls`].
impl<E: CompWallPartExec> CompDeviceHook<E> for CompWallDevice<E::CompWall> {
    fn check_step(&self, ms: &CompMultiStep, who: &str) -> Result<(), KernelError> {
        self.walls.check_step(ms, who)
    }

    fn rounds(&self, _ms: &CompMultiStep, at: HookPoint) -> u32 {
        match self.op_at(at) {
            // the columns' step waits for what they read of other devices
            Some(StepOp::Macro(_)) if self.walls.columns.is_some() => 2,
            op => u32::from(op.is_some()),
        }
    }

    fn round(&mut self, ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep, at: HookPoint, round: u32) -> Result<Vec<HookExchange>, KernelError> {
        // ==================== wall columns: begin (docs/spec/wall_column.md)
        if self.walls.columns.is_some() && matches!(self.op_at(at), Some(StepOp::Macro(_))) && round < 2 {
            return if round == 0 {
                self.walls.read_columns(ex, f, ms)?;
                Ok(vec![HookExchange::Own(COLUMNS)])
            } else {
                self.walls.step_columns(ex, f, ms)?;
                Ok(Vec::new())
            };
        }
        // ==================== wall columns: end
        let Some(op) = self.op_at(at).filter(|_| round == 0) else {
            return Err(KernelError::invalid(format!("CompWallDevice: no round {round} at {at:?}")));
        };
        self.walls.after(ex, f, ms, op)?;
        Ok(if matches!(op, StepOp::Flip(_)) { vec![HookExchange::Own(0)] } else { Vec::new() })
    }

    fn send(&mut self, ex: &mut E, f: &mut E::CompStepFields, tag: u32, to: u32) -> Result<Vec<u8>, KernelError> {
        if tag == COLUMNS {
            return self.send_columns(ex, f, to);
        }
        if tag != 0 {
            return Err(KernelError::invalid(format!("CompWallDevice: own exchange {tag}")));
        }
        let Some(r) = self.part.send.iter().find(|r| r.peer == to && !r.rows.is_empty()) else {
            return Ok(Vec::new());
        };
        // after SWAP: the F the next step reads (the parity of ℓ_w, C-D25)
        let p = self.walls.cur;
        let w = &mut self.walls.wall;
        let mut words = Vec::with_capacity(wall_words(r, self.sa, self.sst));
        words.extend(ex.comp_wall_get_rows(w, f, p, LBM_WALL_COMP_BUF_F, &r.rows[..r.nodes])?);
        words.extend(ex.comp_wall_get_rows(w, f, p, LBM_WALL_COMP_BUF_A, &r.rows)?);
        words.extend(ex.comp_wall_get_rows(w, f, p, LBM_WALL_COMP_BUF_E, &r.rows)?);
        if self.sa {
            // the owner's nu~ after its step (the other devices do not step it, turbulence.md 9.4)
            words.extend(ex.comp_wall_get_rows(w, f, p, LBM_WALL_COMP_BUF_NT, &r.rows)?);
        }
        if self.sst {
            // omega and S F2 of the owner too: the others have the values a node keeps (14.8)
            words.extend(ex.comp_wall_get_rows(w, f, p, LBM_WALL_COMP_BUF_OMEGA, &r.rows)?);
            words.extend(ex.comp_wall_get_rows(w, f, p, LBM_WALL_COMP_BUF_SF, &r.rows)?);
        }
        Ok(words.iter().flat_map(|v| v.to_le_bytes()).collect())
    }

    fn receive(&mut self, ex: &mut E, f: &mut E::CompStepFields, tag: u32, from: u32, packed: &[u8]) -> Result<(), KernelError> {
        if tag == COLUMNS {
            return self.receive_columns(ex, f, from, packed);
        }
        if tag != 0 {
            return Err(KernelError::invalid(format!("CompWallDevice: own exchange {tag}")));
        }
        let Some(r) = self.part.recv.iter().find(|r| r.peer == from) else {
            return Err(KernelError::invalid(format!("CompWallDevice: wall rows from device {from}, which sends none")));
        };
        let n = wall_words(r, self.sa, self.sst);
        if packed.len() != 8 * n {
            return Err(KernelError::invalid(format!(
                "CompWallDevice: {} bytes from device {from} for {n} words",
                packed.len()
            )));
        }
        let words: Vec<u64> = packed.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().expect("8 bytes"))).collect();
        let (fw, rest) = words.split_at(Q * r.nodes);
        let (aw, rest) = rest.split_at(r.rows.len());
        let (ew, nw) = rest.split_at(r.rows.len());
        let p = self.walls.cur;
        let w = &mut self.walls.wall;
        ex.comp_wall_set_rows(w, f, p, LBM_WALL_COMP_BUF_F, &r.rows[..r.nodes], fw)?;
        ex.comp_wall_set_rows(w, f, p, LBM_WALL_COMP_BUF_A, &r.rows, aw)?;
        ex.comp_wall_set_rows(w, f, p, LBM_WALL_COMP_BUF_E, &r.rows, ew)?;
        let (nw, rest) = nw.split_at(if self.sa { r.rows.len() } else { 0 });
        if self.sa {
            ex.comp_wall_set_rows(w, f, p, LBM_WALL_COMP_BUF_NT, &r.rows, nw)?;
        }
        if self.sst {
            let (ww, sw) = rest.split_at(r.rows.len());
            ex.comp_wall_set_rows(w, f, p, LBM_WALL_COMP_BUF_OMEGA, &r.rows, ww)?;
            ex.comp_wall_set_rows(w, f, p, LBM_WALL_COMP_BUF_SF, &r.rows, sw)?;
        }
        Ok(())
    }

    // ==================== own exchange peers: begin (amr_pool.md 14.45, C-D75)
    /// The devices that read table nodes this one owns (the lists of the part: they change
    /// only when the part is made anew).
    fn sends_to(&self, to: u32) -> bool {
        self.part.send.iter().any(|r| r.peer == to && !r.rows.is_empty())
            || self.part.columns_send.iter().any(|r| r.peer == to)
    }
    // ==================== own exchange peers: end

    // ==================== wall columns: begin (docs/spec/wall_column.md)
    /// The patches with cells of the columns: their values change between MACRO and the
    /// collision.
    fn touched(&self, l: usize) -> Vec<u64> {
        let c = self.walls.columns.as_ref().filter(|_| l == self.walls.level);
        c.map_or_else(Vec::new, |c| c.slots.clone())
    }
    // ==================== wall columns: end
}

// ==================== compressible walls on devices: end
