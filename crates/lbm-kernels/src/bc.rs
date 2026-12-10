//! The boundary passes of a level on either device: open faces, symmetry planes, the
//! absorbing layer and the counters of what crosses the boundaries
//! (`docs/spec/boundary.md`, C ABI `cxx/include/lbm_boundary.h`).
//!
//! The numerical code is one C++ header compiled for the CPU and for the GPU, so a pass gives
//! the same bits on either device. The caller builds [`BcTables`] for each device in that
//! device's patch numbering and runs, per step:
//!
//! * [`CpuBc::macro_items`] / [`GpuBc::macro_items`] after phase (a): M of the boundary cells
//!   of the faces;
//! * [`CpuBc::pml_d`] / [`GpuBc::pml_d`] once M of the step is complete on the device: the
//!   change `d` of the cells of the matched layers (spec 8.1);
//! * [`CpuBc::sponge`] / [`GpuBc::sponge`] after phase (b), on `F_dst`, before the values
//!   leave the device: the absorbing layer, in a matched layer with its `d`;
//! * [`CpuBc::pml_update`] / [`GpuBc::pml_update`] after the `d` pass: the time integrals of
//!   the matched layers, whose rows near the cut then cross to the other device;
//! * [`CpuBc::finish`] / [`GpuBc::finish`] after the swap and the exchange, on `F_src`: the
//!   values entering through open faces and symmetry planes, the links into solids, the
//!   boundary cells back to rest, and per group (patch) the counters of the step.
//!
//! Every item writes only its own slots and its own output entries, so the result does not
//! depend on the number of threads or on the order in which items run.

use std::ops::Range;
use std::ptr::NonNull;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::cpu::CpuStepper;
use crate::error::{KernelError, check};
use crate::ffi;
use crate::ffi::{CellIx, PatchIx};
use crate::gpu::GpuLevel;
use crate::level::HostLevel;
use crate::params::Storage;

/// Rules of a face (`lbm_bc_rule`).
pub const RULE_NONE: i32 = 0;
pub const RULE_VELOCITY_INLET: i32 = 1;
pub const RULE_PRESSURE_OUTLET: i32 = 2;
pub const RULE_OUTFLOW: i32 = 3;
pub const RULE_FAR_FIELD: i32 = 4;
pub const RULE_SYMMETRY: i32 = 5;

/// [`BcInflow::kind`]: the value a fold cell sent is in a slot.
pub const SENT_SLOT: u8 = 0;
/// [`BcInflow::kind`]: it bounced back from a solid or a missing patch into the fold cell.
pub const SENT_BOUNCED: u8 = 1;
/// The wall row of a bounce from a missing patch (a solid at rest). Wall rows stay 32-bit,
/// as the level's wall table counts them (`lbm_level_view.n_wall`).
pub const NO_ROW: u32 = u32::MAX;
/// [`BcWall::counter`] of the solids inside the domain; 0..5 name a face.
pub const COUNTER_SOLIDS: u8 = 6;
/// Doubles per group in the counters of a step: per face `8 k ..8 k + 8` mass and momentum
/// as double-length sums `(hi, lo)`, the solids at 48, the absorbing layer at 56 as plain
/// sums of mass and momentum.
pub const TALLY: usize = 60;
pub const TALLY_SOLIDS: usize = 48;
pub const TALLY_SPONGE: usize = 56;

/// [`BcCell::pml`] of a cell in no matched layer, and [`BcPmlCell::nbr`] where there is
/// nothing to take a difference with (a wall, a solid, a missing patch, a cell the table does
/// not hold).
pub const PML_NONE: i64 = -1;
/// [`BcPmlCell::nbr`]: the mirror image of the cell behind a symmetry plane.
pub const PML_MIRROR: i64 = -2;
/// [`BcPmlCell::nbr`]: beyond an open face. As [`PML_NONE`], except that the tangential flow
/// brings in zero from there (spec 8.1, step 1).
pub const PML_OPEN: i64 = -3;
/// Doubles per row of the integrals: `[axis][rho', u'_x, u'_y, u'_z]`.
pub const PML_VALUES: usize = 12;
/// Passes of the update of the integrals (`lbm_bc_pml_pass`).
const PML_PASSES: i32 = 11;

/// The values of one face for one step (`lbm_bc_face`), lattice units, frame of the domain.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BcFace {
    pub velocity: [f64; 3],
    pub drho: f64,
    pub drho_step: f64,
    pub velocity_step: [f64; 3],
    pub target_drho: f64,
    pub target_velocity: [f64; 3],
    /// One of the `RULE_*` constants.
    pub rule: i32,
    pub reserved: i32,
}

/// What a step of the passes reads besides the tables (`lbm_bc_step`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BcStep {
    pub face: [BcFace; 6],
    pub storage: i32,
    pub frac: i32,
}

impl BcStep {
    /// The step for slots in `storage` (fp64 or fx64). The passes read no body force
    /// (`docs/spec/force.md` 2.4).
    pub fn new(storage: Storage, face: [BcFace; 6]) -> BcStep {
        BcStep {
            face,
            storage: storage.code(),
            frac: storage.frac(),
        }
    }
}

/// A boundary cell `b` of face `face`, whose M comes from the fluid cell `c` next to the
/// face and the one behind it, `m` (cell ids `patch * 64 + cell`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BcMacroItem {
    pub b: CellIx,
    pub c: CellIx,
    pub m: CellIx,
    pub face: u32,
    pub reserved: u32,
}

/// A fluid cell and the absorbing layers it lies in: `sigma[k]` indexes
/// [`BcTables::sigma`] for the layer of face `k`, 0 when it is not in it. A matched layer
/// counts as one: its first term is that of the absorbing layer.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BcCell {
    pub cell: CellIx,
    /// Its row in [`BcTables::pml`] when it lies in a matched layer, else [`PML_NONE`].
    pub pml: i64,
    pub sigma: [u16; 6],
    pub reserved: u32,
}

/// A row of the matched layers (`lbm_bc_pml_cell`, spec 8.1): a fluid cell in the matched
/// layer of at least one axis.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BcPmlCell {
    pub cell: CellIx,
    /// The neighbours x-, x+, y-, y+, z-, z+: a row, [`PML_NONE`], [`PML_MIRROR`] or
    /// [`PML_OPEN`].
    pub nbr: [i64; 6],
    /// Per axis: index into [`BcTables::sigma`] of the matched layer of that axis, 0 when
    /// the cell is not in it.
    pub sigma: [u16; 3],
    /// Per axis with `sigma != 0`: the face of that layer, `2 axis + upper`.
    pub face: [u8; 3],
    pub reserved: [u8; 7],
}

/// A value that enters fluid cell `dst` in direction `q` from a boundary cell
/// (`lbm_bc_inflow`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BcInflow {
    pub dst: CellIx,
    /// The cell whose slot `sent_q` holds what the fold cell sent.
    pub sent: CellIx,
    /// The boundary cell; its slot `opp(q)` holds what `dst` sent out.
    pub out: CellIx,
    /// Index into [`BcTables::folds`].
    pub fold: u64,
    /// [`SENT_BOUNCED`]: wall row of the solid, [`NO_ROW`] for a missing patch.
    pub row: u32,
    pub q: u8,
    pub sent_q: u8,
    /// [`SENT_BOUNCED`]: the direction the fold cell sent the value in.
    pub sent_dir: u8,
    /// [`SENT_SLOT`] or [`SENT_BOUNCED`].
    pub kind: u8,
    pub face: u8,
    /// `RULE_*` of the face, as a byte.
    pub rule: u8,
    /// Bit `a`: the boundary cell lies behind a symmetry plane along axis `a`.
    pub mirror: u8,
    pub reserved: u8,
    pub reserved2: u32,
}

/// A value bounced back into fluid cell `cell` in direction `q` from a solid or a missing
/// patch: counted, not changed (`lbm_bc_wall`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BcWall {
    pub cell: CellIx,
    /// Wall row of the solid, [`NO_ROW`] for a missing patch.
    pub row: u32,
    pub q: u8,
    /// The face 0..5 or [`COUNTER_SOLIDS`].
    pub counter: u8,
    pub reserved: [u8; 2],
}

/// The items of one patch, for its counters: ranges of the inflow, wall and layer tables.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BcGroup {
    /// The patch in the numbering of the level, not of the device.
    pub patch: PatchIx,
    pub inflow_begin: u64,
    pub inflow_end: u64,
    pub wall_begin: u64,
    pub wall_end: u64,
    pub layer_begin: u64,
    pub layer_end: u64,
}

const _: () = {
    assert!(std::mem::size_of::<BcFace>() == 104);
    assert!(std::mem::size_of::<BcStep>() == 632);
    assert!(std::mem::size_of::<BcMacroItem>() == 32);
    assert!(std::mem::size_of::<BcCell>() == 32);
    assert!(std::mem::size_of::<BcPmlCell>() == 72);
    assert!(std::mem::size_of::<BcInflow>() == 48);
    assert!(std::mem::size_of::<BcWall>() == 16);
    assert!(std::mem::size_of::<BcGroup>() == 56);
    assert!(std::mem::size_of::<RawTables>() == 240);
};

/// The tables of one device, in its patch numbering.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BcTables {
    pub macro_items: Vec<BcMacroItem>,
    /// The fluid cells of absorbing layers, which the sponge pass runs on.
    pub layer: Vec<BcCell>,
    /// The cells `j` the inflows read.
    pub folds: Vec<BcCell>,
    pub inflows: Vec<BcInflow>,
    pub walls: Vec<BcWall>,
    /// The boundary cells, set to rest at the end of a step.
    pub reset: Vec<CellIx>,
    /// Layer strengths; entry 0 is 0 and means "no layer".
    pub sigma: Vec<f64>,
    pub groups: Vec<BcGroup>,
    /// The rows of the matched layers: `0..pml_own` are cells of the device, the rest copies
    /// of cells of the other device that the passes of the own rows read.
    pub pml: Vec<BcPmlCell>,
    pub pml_own: usize,
    /// Own rows whose integrals the other device copies after each update.
    pub pml_send: Vec<u64>,
    /// Copied rows, in the order of the other device's `pml_send`.
    pub pml_recv: Vec<u64>,
}

impl BcTables {
    fn check(&self) -> Result<(), KernelError> {
        if self.pml_own > self.pml.len() {
            return Err(KernelError::invalid(
                "boundary tables: more own matched-layer rows than rows",
            ));
        }
        if self.sigma.first() != Some(&0.0) || self.sigma.len() > usize::from(u16::MAX) + 1 {
            return Err(KernelError::invalid(
                "boundary tables: the sigma table needs entry 0 = 0 and at most 65536 entries",
            ));
        }
        Ok(())
    }

    /// The C view with the output buffers `out` (null when `None`).
    fn raw(&self, mut out: Option<&mut Outputs>) -> RawTables {
        let null = std::ptr::null_mut();
        let (layer_sums, inflow_values, wall_values, tally) = match &mut out {
            Some(o) => (
                o.layer_sums.as_mut_ptr(),
                o.inflow_values.as_mut_ptr(),
                o.wall_values.as_mut_ptr(),
                o.tally.as_mut_ptr(),
            ),
            None => (null, null, null, null),
        };
        let (pml_integrals, pml_scratch, pml_d) = match out {
            Some(o) => (
                o.pml_integrals.as_mut_ptr(),
                o.pml_scratch.as_mut_ptr(),
                o.pml_d.as_mut_ptr(),
            ),
            None => (null, null, null),
        };
        RawTables {
            macro_items: self.macro_items.as_ptr(),
            layer: self.layer.as_ptr(),
            folds: self.folds.as_ptr(),
            inflows: self.inflows.as_ptr(),
            walls: self.walls.as_ptr(),
            reset: self.reset.as_ptr(),
            sigma: self.sigma.as_ptr(),
            groups: self.groups.as_ptr(),
            layer_sums,
            inflow_values,
            wall_values,
            tally,
            n_macro: self.macro_items.len() as u64,
            n_layer: self.layer.len() as u64,
            n_folds: self.folds.len() as u64,
            n_inflows: self.inflows.len() as u64,
            n_walls: self.walls.len() as u64,
            n_reset: self.reset.len() as u64,
            n_sigma: self.sigma.len() as u64,
            n_groups: self.groups.len() as u64,
            pml: self.pml.as_ptr(),
            pml_send: self.pml_send.as_ptr(),
            pml_recv: self.pml_recv.as_ptr(),
            pml_integrals,
            pml_scratch,
            pml_d,
            n_pml: self.pml.len() as u64,
            n_pml_own: self.pml_own as u64,
            n_pml_send: self.pml_send.len() as u64,
            n_pml_recv: self.pml_recv.len() as u64,
        }
    }
}

/// `lbm_bc_tables`.
#[repr(C)]
#[derive(Clone, Copy)]
struct RawTables {
    macro_items: *const BcMacroItem,
    layer: *const BcCell,
    folds: *const BcCell,
    inflows: *const BcInflow,
    walls: *const BcWall,
    reset: *const CellIx,
    sigma: *const f64,
    groups: *const BcGroup,
    layer_sums: *mut f64,
    inflow_values: *mut f64,
    wall_values: *mut f64,
    tally: *mut f64,
    n_macro: u64,
    n_layer: u64,
    n_folds: u64,
    n_inflows: u64,
    n_walls: u64,
    n_reset: u64,
    n_sigma: u64,
    n_groups: u64,
    pml: *const BcPmlCell,
    pml_send: *const u64,
    pml_recv: *const u64,
    pml_integrals: *mut f64,
    pml_scratch: *mut f64,
    pml_d: *mut f64,
    n_pml: u64,
    n_pml_own: u64,
    n_pml_send: u64,
    n_pml_recv: u64,
}

/// Opaque `lbm_gpu_bc`.
#[repr(C)]
struct LbmGpuBc {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn lbm_cpu_bc_macro(
        level: *const ffi::LbmLevelView,
        step: *const BcStep,
        tables: *const RawTables,
        begin: u64,
        end: u64,
    ) -> i32;
    fn lbm_cpu_bc_sponge(
        level: *const ffi::LbmLevelView,
        step: *const BcStep,
        tables: *const RawTables,
        begin: u64,
        end: u64,
    ) -> i32;
    fn lbm_cpu_bc_inflow(
        level: *const ffi::LbmLevelView,
        step: *const BcStep,
        tables: *const RawTables,
        begin: u64,
        end: u64,
    ) -> i32;
    fn lbm_cpu_bc_walls(
        level: *const ffi::LbmLevelView,
        step: *const BcStep,
        tables: *const RawTables,
        begin: u64,
        end: u64,
    ) -> i32;
    fn lbm_cpu_bc_reset(
        level: *const ffi::LbmLevelView,
        step: *const BcStep,
        tables: *const RawTables,
        begin: u64,
        end: u64,
    ) -> i32;
    fn lbm_cpu_bc_tally(tables: *const RawTables, begin: u64, end: u64) -> i32;
    fn lbm_cpu_bc_pml_d(
        level: *const ffi::LbmLevelView,
        step: *const BcStep,
        tables: *const RawTables,
        begin: u64,
        end: u64,
    ) -> i32;
    fn lbm_cpu_bc_pml_update(
        level: *const ffi::LbmLevelView,
        step: *const BcStep,
        tables: *const RawTables,
        pass: i32,
        begin: u64,
        end: u64,
    ) -> i32;

    fn lbm_gpu_bc_create(
        level: *mut ffi::LbmGpuLevel,
        tables: *const RawTables,
        out_bc: *mut *mut LbmGpuBc,
    ) -> i32;
    fn lbm_gpu_bc_destroy(level: *mut ffi::LbmGpuLevel, bc: *mut LbmGpuBc) -> i32;
    fn lbm_gpu_bc_macro(
        level: *mut ffi::LbmGpuLevel,
        bc: *mut LbmGpuBc,
        step: *const BcStep,
        begin: u64,
        end: u64,
    ) -> i32;
    fn lbm_gpu_bc_sponge(
        level: *mut ffi::LbmGpuLevel,
        bc: *mut LbmGpuBc,
        step: *const BcStep,
        begin: u64,
        end: u64,
    ) -> i32;
    fn lbm_gpu_bc_finish(
        level: *mut ffi::LbmGpuLevel,
        bc: *mut LbmGpuBc,
        step: *const BcStep,
    ) -> i32;
    fn lbm_gpu_bc_tally(
        level: *mut ffi::LbmGpuLevel,
        bc: *mut LbmGpuBc,
        out_tally: *mut *const f64,
        out_groups: *mut u64,
    ) -> i32;
    fn lbm_gpu_bc_pml_d(level: *mut ffi::LbmGpuLevel, bc: *mut LbmGpuBc, step: *const BcStep)
    -> i32;
    fn lbm_gpu_bc_pml_update(
        level: *mut ffi::LbmGpuLevel,
        bc: *mut LbmGpuBc,
        step: *const BcStep,
    ) -> i32;
    fn lbm_gpu_bc_pml_sent(bc: *mut LbmGpuBc, out: *mut *const f64) -> i32;
    fn lbm_gpu_bc_pml_receive(
        level: *mut ffi::LbmGpuLevel,
        bc: *mut LbmGpuBc,
        values: *const f64,
    ) -> i32;
    fn lbm_gpu_bc_pml_load(
        level: *mut ffi::LbmGpuLevel,
        bc: *mut LbmGpuBc,
        values: *const f64,
        begin: u64,
        end: u64,
    ) -> i32;
    fn lbm_gpu_bc_pml_store(
        level: *mut ffi::LbmGpuLevel,
        bc: *mut LbmGpuBc,
        values: *mut f64,
        begin: u64,
        end: u64,
    ) -> i32;
}

/// What the passes write besides F and M.
#[derive(Clone, Debug, Default)]
struct Outputs {
    layer_sums: Vec<f64>,
    inflow_values: Vec<f64>,
    wall_values: Vec<f64>,
    tally: Vec<f64>,
    /// The integrals of the matched layers at the start of a step, and the update's scratch.
    pml_integrals: Vec<f64>,
    pml_scratch: Vec<f64>,
    pml_d: Vec<f64>,
}

/// The level view and the tables cross threads; every item writes only its own slots and
/// output entries, which makes that sound.
#[derive(Clone, Copy)]
struct Shared {
    view: ffi::LbmLevelView,
    tables: RawTables,
}
// SAFETY: see above. The buffers outlive the call: the caller holds `&mut HostLevel` and
// `&mut CpuBc` for its duration.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

/// Items per piece of work handed to a thread; a table shorter than two pieces runs on the
/// calling thread.
const ITEMS_PER_PIECE: usize = 1024;

/// Runs `call` on the pieces of `items`, on the threads of `stepper` when there are enough.
fn run_items(
    stepper: &CpuStepper,
    items: Range<usize>,
    call: impl Fn(Range<usize>) -> Result<(), KernelError> + Sync,
) -> Result<(), KernelError> {
    let n = items.len();
    let pool = match stepper.aa_pool() {
        Some(pool) if n >= 2 * ITEMS_PER_PIECE => pool,
        _ => return call(items),
    };
    let pieces = n.div_ceil(ITEMS_PER_PIECE);
    let next = AtomicUsize::new(0);
    let failed: Mutex<Option<KernelError>> = Mutex::new(None);
    pool.run(&|_| {
        loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= pieces {
                break;
            }
            let start = items.start + k * ITEMS_PER_PIECE;
            let end = (start + ITEMS_PER_PIECE).min(items.end);
            if let Err(e) = call(start..end) {
                // the first error is kept; the other threads finish their work
                failed
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .get_or_insert(e);
                break;
            }
        }
    });
    match failed.into_inner().unwrap_or_else(|p| p.into_inner()) {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn check_items(items: &Range<usize>, n: usize, what: &str) -> Result<(), KernelError> {
    if items.start > items.end || items.end > n {
        return Err(KernelError::invalid(format!(
            "{what} {}..{} outside the {n} of the table",
            items.start, items.end
        )));
    }
    Ok(())
}

type CpuPass = unsafe extern "C" fn(
    *const ffi::LbmLevelView,
    *const BcStep,
    *const RawTables,
    u64,
    u64,
) -> i32;

/// The passes on the host buffers of a level ([`HostLevel`]), on the threads of a
/// [`CpuStepper`].
#[derive(Clone, Debug)]
pub struct CpuBc {
    tables: BcTables,
    out: Outputs,
}

impl CpuBc {
    /// The passes with `tables`, in the patch numbering of the host level. The entries are
    /// checked against the level by every pass.
    pub fn new(tables: BcTables) -> Result<CpuBc, KernelError> {
        tables.check()?;
        let out = Outputs {
            layer_sums: vec![0.0; 4 * tables.layer.len()],
            inflow_values: vec![0.0; 2 * tables.inflows.len()],
            wall_values: vec![0.0; 2 * tables.walls.len()],
            tally: vec![0.0; TALLY * tables.groups.len()],
            pml_integrals: vec![0.0; PML_VALUES * tables.pml.len()],
            pml_scratch: vec![0.0; 2 * PML_VALUES * tables.pml.len()],
            pml_d: vec![0.0; 4 * tables.pml.len()],
        };
        Ok(CpuBc { tables, out })
    }

    pub fn tables(&self) -> &BcTables {
        &self.tables
    }

    /// The counters of the last [`CpuBc::finish`], `[groups][TALLY]`.
    pub fn tally(&self) -> &[f64] {
        &self.out.tally
    }

    fn pass(
        &mut self,
        stepper: &CpuStepper,
        level: &mut HostLevel,
        step: &BcStep,
        items: Range<usize>,
        pass: CpuPass,
    ) -> Result<(), KernelError> {
        level.validate()?;
        let shared = Shared {
            view: level.view_writing_src(),
            tables: self.tables.raw(Some(&mut self.out)),
        };
        run_items(stepper, items, |r: Range<usize>| {
            let s = shared;
            // SAFETY: the view and the tables point at buffers borrowed mutably for this
            // call; the C side checks every entry it reads; items write disjoint memory.
            check(unsafe { pass(&s.view, step, &s.tables, r.start as u64, r.end as u64) })
        })
    }

    /// Macro items `items`, after phase (a).
    pub fn macro_items(
        &mut self,
        stepper: &CpuStepper,
        level: &mut HostLevel,
        step: &BcStep,
        items: Range<usize>,
    ) -> Result<(), KernelError> {
        check_items(&items, self.tables.macro_items.len(), "macro items")?;
        self.pass(stepper, level, step, items, lbm_cpu_bc_macro)
    }

    /// Layer cells `items`, on `F_dst` after phase (b).
    pub fn sponge(
        &mut self,
        stepper: &CpuStepper,
        level: &mut HostLevel,
        step: &BcStep,
        items: Range<usize>,
    ) -> Result<(), KernelError> {
        check_items(&items, self.tables.layer.len(), "layer cells")?;
        self.pass(stepper, level, step, items, lbm_cpu_bc_sponge)
    }

    /// All inflow, wall and reset items and the counters of all groups, on `F_src` after the
    /// swap and the exchange. Returns the counters, `[groups][TALLY]`.
    pub fn finish(
        &mut self,
        stepper: &CpuStepper,
        level: &mut HostLevel,
        step: &BcStep,
    ) -> Result<&[f64], KernelError> {
        let t = &self.tables;
        let (n_in, n_walls, n_reset) = (t.inflows.len(), t.walls.len(), t.reset.len());
        // the inflows read the slots of the boundary cells that the reset clears
        self.pass(stepper, level, step, 0..n_in, lbm_cpu_bc_inflow)?;
        self.pass(stepper, level, step, 0..n_walls, lbm_cpu_bc_walls)?;
        self.pass(stepper, level, step, 0..n_reset, lbm_cpu_bc_reset)?;
        let tables = self.tables.raw(Some(&mut self.out));
        let n_groups = self.tables.groups.len();
        let shared = Shared {
            view: level.view_writing_src(),
            tables,
        };
        run_items(stepper, 0..n_groups, |r: Range<usize>| {
            let s = shared;
            // SAFETY: as in `pass`; a group writes only its own counters.
            check(unsafe { lbm_cpu_bc_tally(&s.tables, r.start as u64, r.end as u64) })
        })?;
        Ok(&self.out.tally)
    }

    /// The `d` pass of all rows of the matched layers, once M of the step is complete for
    /// them (the copies included), before the sponge pass.
    pub fn pml_d(
        &mut self,
        stepper: &CpuStepper,
        level: &mut HostLevel,
        step: &BcStep,
    ) -> Result<(), KernelError> {
        let n = self.tables.pml.len();
        self.pass(stepper, level, step, 0..n, lbm_cpu_bc_pml_d)
    }

    /// The update of the integrals of all rows, after [`CpuBc::pml_d`]: the passes one
    /// after the other, each on every row.
    pub fn pml_update(
        &mut self,
        stepper: &CpuStepper,
        level: &mut HostLevel,
        step: &BcStep,
    ) -> Result<(), KernelError> {
        let n = self.tables.pml.len();
        if n == 0 {
            return Ok(());
        }
        level.validate()?;
        let shared = Shared {
            view: level.view_writing_src(),
            tables: self.tables.raw(Some(&mut self.out)),
        };
        for pass in 0..PML_PASSES {
            run_items(stepper, 0..n, |r: Range<usize>| {
                let s = shared;
                // SAFETY: as in `pass`; a row writes only its own entries of the integrals.
                check(unsafe {
                    lbm_cpu_bc_pml_update(&s.view, step, &s.tables, pass, r.start as u64, r.end as u64)
                })
            })?;
        }
        Ok(())
    }

    /// The integrals of the rows, `[rows][PML_VALUES]`.
    pub fn pml_integrals(&self) -> &[f64] {
        &self.out.pml_integrals
    }

    pub fn pml_integrals_mut(&mut self) -> &mut [f64] {
        &mut self.out.pml_integrals
    }
}

/// The tables on the device of a [`GpuLevel`] and the passes queued on its stream.
///
/// Free it with [`GpuBc::destroy`] on the level it was made for, before the level goes.
pub struct GpuBc {
    raw: NonNull<LbmGpuBc>,
    n_macro: usize,
    n_layer: usize,
    n_pml: usize,
    n_pml_send: usize,
    n_pml_recv: usize,
}

// SAFETY: the handle is used only through `&mut self` with the level it belongs to.
unsafe impl Send for GpuBc {}

impl GpuBc {
    /// Copies `tables`, in the patch numbering of `gpu`, to its device. Blocking.
    pub fn new(gpu: &mut GpuLevel, tables: &BcTables) -> Result<GpuBc, KernelError> {
        tables.check()?;
        let raw_tables = tables.raw(None);
        let mut raw = std::ptr::null_mut();
        // SAFETY: the level handle is live, the tables point at live vectors for the call.
        check(unsafe { lbm_gpu_bc_create(gpu.raw_handle(), &raw_tables, &mut raw) })?;
        let raw = NonNull::new(raw)
            .ok_or_else(|| KernelError::invalid("lbm_gpu_bc_create returned no tables"))?;
        Ok(GpuBc {
            raw,
            n_macro: tables.macro_items.len(),
            n_layer: tables.layer.len(),
            n_pml: tables.pml.len(),
            n_pml_send: tables.pml_send.len(),
            n_pml_recv: tables.pml_recv.len(),
        })
    }

    /// Waits for the level's stream and frees the device tables.
    pub fn destroy(self, gpu: &mut GpuLevel) -> Result<(), KernelError> {
        // SAFETY: the handle came from lbm_gpu_bc_create for this level and is not used again.
        check(unsafe { lbm_gpu_bc_destroy(gpu.raw_handle(), self.raw.as_ptr()) })
    }

    /// Queues macro items `items`, after phase (a).
    pub fn macro_items(
        &mut self,
        gpu: &mut GpuLevel,
        step: &BcStep,
        items: Range<usize>,
    ) -> Result<(), KernelError> {
        check_items(&items, self.n_macro, "macro items")?;
        // SAFETY: live handles; the step is copied into the launch.
        check(unsafe {
            lbm_gpu_bc_macro(
                gpu.raw_handle(),
                self.raw.as_ptr(),
                step,
                items.start as u64,
                items.end as u64,
            )
        })
    }

    /// Queues layer cells `items`, on `F_dst` after phase (b).
    pub fn sponge(
        &mut self,
        gpu: &mut GpuLevel,
        step: &BcStep,
        items: Range<usize>,
    ) -> Result<(), KernelError> {
        check_items(&items, self.n_layer, "layer cells")?;
        // SAFETY: as in macro_items.
        check(unsafe {
            lbm_gpu_bc_sponge(
                gpu.raw_handle(),
                self.raw.as_ptr(),
                step,
                items.start as u64,
                items.end as u64,
            )
        })
    }

    /// Queues the inflow, wall and reset items and the counters, on `F_src` after the swap
    /// and the exchange, and the copy of the counters to the host.
    pub fn finish(&mut self, gpu: &mut GpuLevel, step: &BcStep) -> Result<(), KernelError> {
        // SAFETY: as in macro_items.
        check(unsafe { lbm_gpu_bc_finish(gpu.raw_handle(), self.raw.as_ptr(), step) })
    }

    /// Waits for the counters of the last [`GpuBc::finish`]: `[groups][TALLY]`, valid until
    /// the next one.
    pub fn tally(&mut self, gpu: &mut GpuLevel) -> Result<&[f64], KernelError> {
        let mut data: *const f64 = std::ptr::null();
        let mut groups = 0u64;
        // SAFETY: live handles and valid out pointers.
        check(unsafe {
            lbm_gpu_bc_tally(gpu.raw_handle(), self.raw.as_ptr(), &mut data, &mut groups)
        })?;
        let len = groups as usize * TALLY;
        if len == 0 {
            return Ok(&[]);
        }
        // SAFETY: the pinned buffer of the handle holds `groups * TALLY` doubles, written by
        // the copy that the call waited for, and lives as long as the handle; `&mut self`
        // keeps the next finish from overwriting it while the slice is borrowed.
        Ok(unsafe { std::slice::from_raw_parts(data, len) })
    }

    /// Queues the `d` pass of all rows of the matched layers, once M of the step is complete
    /// on the device.
    pub fn pml_d(&mut self, gpu: &mut GpuLevel, step: &BcStep) -> Result<(), KernelError> {
        // SAFETY: as in macro_items.
        check(unsafe { lbm_gpu_bc_pml_d(gpu.raw_handle(), self.raw.as_ptr(), step) })
    }

    /// Queues the update of the integrals, after [`GpuBc::pml_d`], and the copy of the
    /// `pml_send` rows to the host.
    pub fn pml_update(&mut self, gpu: &mut GpuLevel, step: &BcStep) -> Result<(), KernelError> {
        // SAFETY: as in macro_items.
        check(unsafe { lbm_gpu_bc_pml_update(gpu.raw_handle(), self.raw.as_ptr(), step) })
    }

    /// Waits for the copy the last [`GpuBc::pml_update`] queued: the integrals of the
    /// `pml_send` rows, `[rows][PML_VALUES]`, valid until the next update.
    pub fn pml_sent(&mut self) -> Result<&[f64], KernelError> {
        let len = self.n_pml_send * PML_VALUES;
        if len == 0 {
            return Ok(&[]);
        }
        let mut data: *const f64 = std::ptr::null();
        // SAFETY: a live handle and a valid out pointer.
        check(unsafe { lbm_gpu_bc_pml_sent(self.raw.as_ptr(), &mut data) })?;
        // SAFETY: the pinned buffer of the handle holds `len` doubles, written by the copy
        // the call waited for; `&mut self` keeps the next update from being queued while the
        // slice is borrowed.
        Ok(unsafe { std::slice::from_raw_parts(data, len) })
    }

    /// Queues the integrals of the `pml_recv` rows, `[rows][PML_VALUES]`.
    pub fn pml_receive(&mut self, gpu: &mut GpuLevel, values: &[f64]) -> Result<(), KernelError> {
        if values.len() != self.n_pml_recv * PML_VALUES {
            return Err(KernelError::invalid(format!(
                "{} values for {} received matched-layer rows",
                values.len(),
                self.n_pml_recv
            )));
        }
        // SAFETY: live handles; the values are copied before the call returns.
        check(unsafe { lbm_gpu_bc_pml_receive(gpu.raw_handle(), self.raw.as_ptr(), values.as_ptr()) })
    }

    /// The integrals of all rows, `[rows][PML_VALUES]`, to the device. Waits for the stream.
    pub fn pml_load(&mut self, gpu: &mut GpuLevel, values: &[f64]) -> Result<(), KernelError> {
        if values.len() != self.n_pml * PML_VALUES {
            return Err(KernelError::invalid(format!(
                "{} values for {} matched-layer rows",
                values.len(),
                self.n_pml
            )));
        }
        // SAFETY: live handles; `values` holds the rows the call copies.
        check(unsafe {
            lbm_gpu_bc_pml_load(
                gpu.raw_handle(),
                self.raw.as_ptr(),
                values.as_ptr(),
                0,
                self.n_pml as u64,
            )
        })
    }

    /// The integrals of rows `rows` from the device. Waits for the stream.
    pub fn pml_store(
        &mut self,
        gpu: &mut GpuLevel,
        rows: Range<usize>,
    ) -> Result<Vec<f64>, KernelError> {
        check_items(&rows, self.n_pml, "matched-layer rows")?;
        let mut values = vec![0.0; rows.len() * PML_VALUES];
        // SAFETY: live handles; `values` has room for the rows.
        check(unsafe {
            lbm_gpu_bc_pml_store(
                gpu.raw_handle(),
                self.raw.as_ptr(),
                values.as_mut_ptr(),
                rows.start as u64,
                rows.end as u64,
            )
        })?;
        Ok(values)
    }
}
