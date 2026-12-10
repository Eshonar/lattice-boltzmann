//! The open boundaries and layers of the compressible kernels (`docs/spec/compressible.md` 14,
//! kernel form 16.2) on level 0 of the slots of a node pool (`docs/spec/amr_pool.md` 14.23,
//! stage O): the tables of [`OpenTables`] renumbered to pool slots ([`PoolOpenTables`]), and the
//! stages on the level view of the pool fields ([`crate::pool_wall::PoolCompView`], filled by
//! the pool's entry points) in host memory ([`PoolCpuOpen`]) or on a CUDA device
//! ([`PoolGpuOpen`]).
//!
//! The pool's level 0 is the patch grid of a [`PaddedBox`]: a patch of the box keeps its patch
//! coordinates, the boundary patches are masked real patches of the pool (C-D28). The safe
//! driver is in the `lbm-pool` crate.
//!
//! On several devices each device holds a part of the tables, the items of the patches it owns
//! ([`PoolOpenTables::new_part`], 14.29): the counters of a part are rows of the whole tables'
//! ([`join_snapshots`], [`PoolOpenTables::part_of`]).

use std::ffi::c_void;

use crate::comp::{CompParams, CompView};
use crate::comp_open::{
    BoundaryCell, BoundaryFace, Counters, OpenParams, OpenSnapshot, OpenTables, StageList, counters_of,
};
use crate::error::{KernelError, check};
use crate::ffi::PatchIx;
use crate::pool_comp_step_ffi::LbmPoolCompFields;
use crate::pool_ffi::LbmPoolTreeGpu;
use crate::pool_wall::{PoolCompView, lbm_pool_cpu_comp_wall_view, lbm_pool_tree_gpu_comp_wall_view};

const CELLS: usize = 64;
/// Values of the counters of an edge patch, `lbm_comp.h`'s `LBM_COMP_EDGE_TALLY`.
const EDGE_TALLY: usize = 48;
/// int64 values of the energy counters of an edge patch: 6 faces x int128.
const EDGE_ENERGY: usize = 12;
/// Values of the counters of a band patch, `LBM_COMP_BAND_TALLY`.
const BAND_TALLY: usize = 8;

// lbm_comp_open_buffer
const BUF_EDGE_TALLY: i32 = 0;
const BUF_EDGE_ENERGY: i32 = 1;
const BUF_BAND_TALLY: i32 = 2;
const BUF_BAND_ENERGY: i32 = 3;
const BUF_INTEGRAL: i32 = 4;

/// `lbm_comp_open_view`: the tables and state of the open boundaries of a level.
#[repr(C)]
#[derive(Clone, Copy)]
struct PoolOpenView {
    ghosts: *const BoundaryCell,
    n_ghosts: u64,
    gfaces: *const BoundaryFace,
    n_gfaces: u64,
    edge: *const PatchIx,
    edge_touch: *const u8,
    n_edge: u64,
    edge_tally: *mut f64,
    edge_energy: *mut i64,
    band: *const PatchIx,
    band_touch: *const u8,
    n_band: u64,
    band_slot: *const i64,
    absorb: *const f64,
    matched: *const f64,
    integral: *mut f64,
    scratch: *mut f64,
    aux: *mut f64,
    change: *mut f64,
    absorb_e: *mut i64,
    status: *mut u8,
    band_tally: *mut f64,
    band_energy: *mut i64,
}

#[repr(C)]
struct RawGpuOpen {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn lbm_cpu_comp_open_stage(
        level: *const CompView,
        open: *const PoolOpenView,
        params: *const CompParams,
        oparams: *const OpenParams,
        stage: i32,
        arg: i32,
        begin: u64,
        end: u64,
    ) -> i32;
    fn lbm_gpu_comp_open_create_view(
        on: *const CompView,
        device: i32,
        stream: *mut c_void,
        open: *const PoolOpenView,
        out_open: *mut *mut RawGpuOpen,
    ) -> i32;
    fn lbm_gpu_comp_open_destroy(open: *mut RawGpuOpen) -> i32;
    fn lbm_gpu_comp_open_stage_view(
        on: *const CompView,
        device: i32,
        stream: *mut c_void,
        open: *mut RawGpuOpen,
        params: *const CompParams,
        oparams: *const OpenParams,
        stage: i32,
        arg: i32,
    ) -> i32;
    fn lbm_gpu_comp_open_download_view(open: *mut RawGpuOpen, device: i32, stream: *mut c_void, buffer: i32, host: *mut c_void) -> i32;
    fn lbm_gpu_comp_open_upload_view(open: *mut RawGpuOpen, device: i32, stream: *mut c_void, buffer: i32, host: *const c_void) -> i32;
}

fn ptr_or_null<T>(v: &[T]) -> *const T {
    if v.is_empty() { std::ptr::null() } else { v.as_ptr() }
}

fn mut_or_null<T>(v: &mut [T]) -> *mut T {
    if v.is_empty() { std::ptr::null_mut() } else { v.as_mut_ptr() }
}

// ==================== tables

/// The tables of [`OpenTables`] with every patch number replaced by its pool slot, and
/// `band_slot` indexed by slot (C-D28). Values per band patch (strengths) keep their order.
/// A part ([`PoolOpenTables::new_part`]) keeps the items of some patches, in the tables'
/// order, with their positions in the tables' lists.
#[derive(Clone, Debug)]
pub struct PoolOpenTables {
    tables: OpenTables,
    n_patches: u64,
    ghosts: Vec<BoundaryCell>,
    gfaces: Vec<BoundaryFace>,
    edge: Vec<PatchIx>,
    edge_touch: Vec<u8>,
    /// Position of every edge patch in the tables' list.
    edge_ix: Vec<usize>,
    band: Vec<PatchIx>,
    band_touch: Vec<u8>,
    /// Position of every band patch in the tables' list.
    band_ix: Vec<usize>,
    band_slot: Vec<i64>,
    /// `[B][64]` of the band patches kept.
    absorb: Option<Vec<f64>>,
    /// `[B][3][64]` of the band patches kept (whole tables only).
    matched: Option<Vec<f64>>,
}

impl PoolOpenTables {
    /// `tables` built on a [`PaddedBox`](crate::comp_open::PaddedBox) whose patch `p` is the
    /// pool slot `slot_of(p)` (None: the pool has no slot for it, refused); `n_patches` the
    /// patches of the view the stages take, above every slot of the tables.
    pub fn new(tables: &OpenTables, slot_of: impl Fn(usize) -> Option<u64>, n_patches: u64) -> Result<Self, KernelError> {
        Self::new_part(tables, slot_of, n_patches, |_| true)
    }

    /// The part of `tables` a device runs (amr_pool.md 14.29): the boundary cells and faces
    /// whose patch is `mine`, the edge and band patches that are `mine` (box patch numbers).
    /// Their patches and the images of the boundary cells need slots; the patches of the other
    /// items need none. A matched layer runs on whole tables only (C-D27): a part that leaves
    /// out a band patch of one is refused.
    pub fn new_part(
        tables: &OpenTables,
        slot_of: impl Fn(usize) -> Option<u64>,
        n_patches: u64,
        mine: impl Fn(usize) -> bool,
    ) -> Result<Self, KernelError> {
        let who = "PoolOpenTables::new";
        let slot = |p: PatchIx| -> Result<PatchIx, KernelError> {
            let s = usize::try_from(p).ok().and_then(&slot_of).ok_or_else(|| {
                KernelError::invalid(format!("{who}: patch {p} of the box has no pool slot"))
            })?;
            if s >= n_patches {
                return Err(KernelError::invalid(format!("{who}: slot {s} of patch {p} past {n_patches} patches")));
            }
            Ok(s as PatchIx)
        };
        let kept = |p: PatchIx| usize::try_from(p).is_ok_and(&mine);
        let mut ghosts = Vec::new();
        for g in tables.ghosts() {
            if kept(g.patch) {
                let mut g = *g;
                g.patch = slot(g.patch)?;
                g.image_patch = slot(g.image_patch)?;
                ghosts.push(g);
            }
        }
        let mut gfaces = Vec::new();
        for g in tables.ghost_faces() {
            if kept(g.patch) {
                let mut g = *g;
                g.patch = slot(g.patch)?;
                gfaces.push(g);
            }
        }
        let (mut edge, mut edge_touch, mut edge_ix) = (Vec::new(), Vec::new(), Vec::new());
        for (i, &p) in tables.edge_patches().iter().enumerate() {
            if kept(p) {
                edge.push(slot(p)?);
                edge_touch.push(tables.edge_touch()[i]);
                edge_ix.push(i);
            }
        }
        let (mut band, mut band_touch, mut band_ix) = (Vec::new(), Vec::new(), Vec::new());
        for (i, &p) in tables.band_patches().iter().enumerate() {
            if kept(p) {
                band.push(slot(p)?);
                band_touch.push(tables.band_touch()[i]);
                band_ix.push(i);
            }
        }
        if tables.has_matched() && band.len() != tables.band_patches().len() {
            return Err(KernelError::invalid(format!(
                "{who}: the matched layer runs on whole tables, on one device (amr_pool.md 14.29, C-D27)"
            )));
        }
        let rows = |v: &[f64], per: usize| -> Vec<f64> { band_ix.iter().flat_map(|&i| v[i * per..(i + 1) * per].iter().copied()).collect() };
        let absorb = tables.absorb().map(|v| rows(v, CELLS));
        let matched = tables.matched().map(|v| rows(v, 3 * CELLS));
        let mut band_slot = vec![-1i64; n_patches as usize];
        for (i, &s) in band.iter().enumerate() {
            band_slot[s as usize] = i as i64;
        }
        Ok(PoolOpenTables {
            tables: tables.clone(),
            n_patches,
            ghosts,
            gfaces,
            edge,
            edge_touch,
            edge_ix,
            band,
            band_touch,
            band_ix,
            band_slot,
            absorb,
            matched,
        })
    }

    /// Positions of the edge patches of this part in the tables' list.
    pub fn edge_index(&self) -> &[usize] {
        &self.edge_ix
    }

    /// Positions of the band patches of this part in the tables' list.
    pub fn band_index(&self) -> &[usize] {
        &self.band_ix
    }

    /// The rows of this part of a snapshot of the whole tables (the restore of a part).
    pub fn part_of(&self, whole: &OpenSnapshot) -> Result<OpenSnapshot, KernelError> {
        let who = "PoolOpenTables::part_of";
        let t = &self.tables;
        let (ne, nb) = (t.edge_patches().len(), t.band_patches().len());
        let ok = whole.integral.len() == t.integral_len()
            && whole.edge_tally.len() == ne * EDGE_TALLY
            && whole.edge_energy.len() == ne * EDGE_ENERGY
            && whole.band_tally.len() == nb * BAND_TALLY
            && whole.band_energy.len() == nb * 2;
        if !ok {
            return Err(KernelError::invalid(format!("{who}: a snapshot of other tables")));
        }
        fn pick<T: Copy>(v: &[T], ix: &[usize], per: usize) -> Vec<T> {
            ix.iter().flat_map(|&i| v[i * per..(i + 1) * per].iter().copied()).collect()
        }
        Ok(OpenSnapshot {
            // a part with the matched layer is the whole tables
            integral: whole.integral.clone(),
            edge_tally: pick(&whole.edge_tally, &self.edge_ix, EDGE_TALLY),
            edge_energy: pick(&whole.edge_energy, &self.edge_ix, EDGE_ENERGY),
            band_tally: pick(&whole.band_tally, &self.band_ix, BAND_TALLY),
            band_energy: pick(&whole.band_energy, &self.band_ix, 2),
        })
    }

    /// The tables on the box's patches.
    pub fn tables(&self) -> &OpenTables {
        &self.tables
    }

    /// Patches of the view the stages take.
    pub fn n_patches(&self) -> u64 {
        self.n_patches
    }

    /// Slots of the boundary cells' patches, of the edge patches and of the band patches.
    pub fn slots(&self) -> Vec<u64> {
        let mut v: Vec<u64> = self.ghosts.iter().map(|g| g.patch as u64).collect();
        v.extend(self.edge.iter().map(|&s| s as u64));
        v.extend(self.band.iter().map(|&s| s as u64));
        v.sort_unstable();
        v.dedup();
        v
    }

    pub fn ghosts(&self) -> &[BoundaryCell] {
        &self.ghosts
    }

    pub fn edge_slots(&self) -> &[PatchIx] {
        &self.edge
    }

    pub fn band_slots(&self) -> &[PatchIx] {
        &self.band
    }

    fn cells(&self) -> usize {
        self.band.len() * CELLS
    }

    /// Units of the list of `stage` in this part.
    fn units(&self, stage: i32) -> usize {
        match OpenTables::stage_list(stage) {
            StageList::Ghosts => self.ghosts.len(),
            StageList::GhostFaces => self.gfaces.len(),
            StageList::Edge => self.edge.len(),
            StageList::Band => self.band.len(),
        }
    }

    /// The host view of the tables with the state buffers `st`.
    fn view(&self, st: &mut State) -> PoolOpenView {
        PoolOpenView {
            ghosts: ptr_or_null(&self.ghosts),
            n_ghosts: self.ghosts.len() as u64,
            gfaces: ptr_or_null(&self.gfaces),
            n_gfaces: self.gfaces.len() as u64,
            edge: ptr_or_null(&self.edge),
            edge_touch: ptr_or_null(&self.edge_touch),
            n_edge: self.edge.len() as u64,
            edge_tally: mut_or_null(&mut st.edge_tally),
            edge_energy: mut_or_null(&mut st.edge_energy),
            band: ptr_or_null(&self.band),
            band_touch: ptr_or_null(&self.band_touch),
            n_band: self.band.len() as u64,
            band_slot: ptr_or_null(&self.band_slot),
            absorb: self.absorb.as_deref().map_or(std::ptr::null(), ptr_or_null),
            matched: self.matched.as_deref().map_or(std::ptr::null(), ptr_or_null),
            integral: mut_or_null(&mut st.integral),
            scratch: mut_or_null(&mut st.scratch),
            aux: mut_or_null(&mut st.aux),
            change: mut_or_null(&mut st.change),
            absorb_e: mut_or_null(&mut st.absorb_e),
            status: mut_or_null(&mut st.status),
            band_tally: mut_or_null(&mut st.band_tally),
            band_energy: mut_or_null(&mut st.band_energy),
        }
    }

    /// Refuses face values whose kinds are not the tables'.
    pub fn check_params(&self, op: &OpenParams) -> Result<(), KernelError> {
        self.tables.check_open_params(op)
    }
}

/// The state of the open boundaries: what [`crate::comp_open::CompOpen`] keeps.
#[derive(Clone, Debug, Default)]
struct State {
    edge_tally: Vec<f64>,
    edge_energy: Vec<i64>,
    integral: Vec<f64>,
    scratch: Vec<f64>,
    aux: Vec<f64>,
    change: Vec<f64>,
    absorb_e: Vec<i64>,
    status: Vec<u8>,
    band_tally: Vec<f64>,
    band_energy: Vec<i64>,
}

impl State {
    /// Zero integrals and counters (as `CompOpen::new`).
    fn new(t: &PoolOpenTables) -> Self {
        let ne = t.edge.len();
        let nb = t.band.len();
        let cells = t.cells();
        let pml = t.tables.integral_len();
        let with_match = t.tables.has_matched();
        State {
            edge_tally: vec![0.0; ne * EDGE_TALLY],
            edge_energy: vec![0; ne * EDGE_ENERGY],
            integral: vec![0.0; pml],
            scratch: vec![0.0; pml],
            aux: vec![0.0; pml],
            change: vec![0.0; if with_match { 2 * cells } else { 0 }],
            absorb_e: vec![0; if t.tables.has_absorbing() { cells } else { 0 }],
            status: vec![0; cells],
            band_tally: vec![0.0; nb * BAND_TALLY],
            band_energy: vec![0; nb * 2],
        }
    }

    fn snapshot(&self) -> OpenSnapshot {
        OpenSnapshot {
            integral: self.integral.clone(),
            edge_tally: self.edge_tally.clone(),
            edge_energy: self.edge_energy.clone(),
            band_tally: self.band_tally.clone(),
            band_energy: self.band_energy.clone(),
        }
    }
}

/// Refuses a snapshot whose lengths are not those of tables `t`.
fn check_snapshot(t: &PoolOpenTables, s: &OpenSnapshot, who: &str) -> Result<(), KernelError> {
    let ne = t.edge.len();
    let nb = t.band.len();
    let ok = s.integral.len() == t.tables.integral_len()
        && s.edge_tally.len() == ne * EDGE_TALLY
        && s.edge_energy.len() == ne * EDGE_ENERGY
        && s.band_tally.len() == nb * BAND_TALLY
        && s.band_energy.len() == nb * 2;
    if !ok {
        return Err(KernelError::invalid(format!("{who}: a snapshot of other tables")));
    }
    Ok(())
}

/// The snapshot of whole tables `tables` from those of its parts on the devices (amr_pool.md
/// 14.29): every row at its place in the tables' lists, so that [`counters_of`] sums them in
/// the order of one device. Every edge and band patch must be in exactly one part.
pub fn join_snapshots(tables: &OpenTables, parts: &[(&PoolOpenTables, &OpenSnapshot)]) -> Result<OpenSnapshot, KernelError> {
    let who = "pool_open::join_snapshots";
    let (ne, nb) = (tables.edge_patches().len(), tables.band_patches().len());
    let mut out = OpenSnapshot {
        integral: vec![0.0; tables.integral_len()],
        edge_tally: vec![0.0; ne * EDGE_TALLY],
        edge_energy: vec![0; ne * EDGE_ENERGY],
        band_tally: vec![0.0; nb * BAND_TALLY],
        band_energy: vec![0; nb * 2],
    };
    let (mut edge_seen, mut band_seen) = (vec![false; ne], vec![false; nb]);
    let mut integral = tables.integral_len() == 0;
    for (t, s) in parts {
        if t.tables.edge_patches() != tables.edge_patches() || t.tables.band_patches() != tables.band_patches() {
            return Err(KernelError::invalid(format!("{who}: a part of other tables")));
        }
        check_snapshot(t, s, who)?;
        for (k, &i) in t.edge_ix.iter().enumerate() {
            if std::mem::replace(&mut edge_seen[i], true) {
                return Err(KernelError::invalid(format!("{who}: edge patch {i} in two parts")));
            }
            out.edge_tally[i * EDGE_TALLY..(i + 1) * EDGE_TALLY].copy_from_slice(&s.edge_tally[k * EDGE_TALLY..(k + 1) * EDGE_TALLY]);
            out.edge_energy[i * EDGE_ENERGY..(i + 1) * EDGE_ENERGY].copy_from_slice(&s.edge_energy[k * EDGE_ENERGY..(k + 1) * EDGE_ENERGY]);
        }
        for (k, &i) in t.band_ix.iter().enumerate() {
            if std::mem::replace(&mut band_seen[i], true) {
                return Err(KernelError::invalid(format!("{who}: band patch {i} in two parts")));
            }
            out.band_tally[i * BAND_TALLY..(i + 1) * BAND_TALLY].copy_from_slice(&s.band_tally[k * BAND_TALLY..(k + 1) * BAND_TALLY]);
            out.band_energy[i * 2..(i + 1) * 2].copy_from_slice(&s.band_energy[k * 2..(k + 1) * 2]);
        }
        if !s.integral.is_empty() {
            // only whole tables hold the matched layer
            out.integral.copy_from_slice(&s.integral);
            integral = true;
        }
    }
    if edge_seen.contains(&false) || band_seen.contains(&false) || !integral {
        return Err(KernelError::invalid(format!("{who}: the parts leave out an edge or band patch")));
    }
    Ok(out)
}

/// The views cross threads: within one stage the ranges of different threads write disjoint
/// memory (as `comp_open`'s CPU stages).
#[derive(Clone, Copy)]
struct SharedViews(PoolCompView, PoolOpenView);
// SAFETY: see above; the buffers outlive the stage because the caller holds them.
unsafe impl Send for SharedViews {}
unsafe impl Sync for SharedViews {}

// ==================== CPU

/// The open boundaries of level 0 of a pool's fields in host memory.
pub struct PoolCpuOpen {
    t: PoolOpenTables,
    st: State,
}

impl PoolCpuOpen {
    /// The tables with zero integrals and counters.
    pub fn new(t: PoolOpenTables) -> Self {
        let st = State::new(&t);
        PoolCpuOpen { t, st }
    }

    pub fn tables(&self) -> &PoolOpenTables {
        &self.t
    }

    /// Stages `stages` (`(stage, arg)`, `lbm_comp_open_stage`) in order on the level of `f` at
    /// `parity`, each split over `threads` threads (the result does not depend on it).
    ///
    /// # Safety
    /// `f` holds host buffers of `n_slots` slots (at least the tables' `n_patches`) whose
    /// neighbour table is the tree's, alive and not used elsewhere during the call.
    pub unsafe fn stages(
        &mut self,
        f: &LbmPoolCompFields,
        parity: u8,
        params: &CompParams,
        op: &OpenParams,
        threads: usize,
        stages: &[(i32, i32)],
    ) -> Result<(), KernelError> {
        self.t.check_params(op)?;
        let mut v = PoolCompView::empty();
        // SAFETY: f and the out view are valid; the entry checks the fields' pointers.
        check(unsafe { lbm_pool_cpu_comp_wall_view(f, i32::from(parity), self.t.n_patches, &mut v) })?;
        let views = SharedViews(v, self.t.view(&mut self.st));
        for &(stage, arg) in stages {
            let n = self.t.units(stage);
            if n == 0 {
                continue;
            }
            let call = |w: SharedViews, begin: usize, end: usize| -> Result<(), KernelError> {
                // SAFETY: the views name the fields (the caller) and this object's tables and
                // state; ranges of different threads write disjoint memory.
                check(unsafe { lbm_cpu_comp_open_stage(w.0.raw(), &w.1, params, op, stage, arg, begin as u64, end as u64) })
            };
            let threads = threads.clamp(1, n);
            if threads == 1 {
                call(views, 0, n)?;
                continue;
            }
            let chunk = n.div_ceil(threads);
            let results: Vec<Result<(), KernelError>> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..threads)
                    .map(|k| {
                        let (begin, end) = ((k * chunk).min(n), ((k + 1) * chunk).min(n));
                        s.spawn(move || call(views, begin, end))
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().expect("PoolCpuOpen thread")).collect()
            });
            results.into_iter().collect::<Result<(), _>>()?;
        }
        Ok(())
    }

    /// The counters since the start (face counters and what the layers put in).
    pub fn counters(&self) -> Counters {
        counters_of(&self.st.snapshot())
    }

    /// The matched layer's integrals and the counters.
    pub fn snapshot(&self) -> OpenSnapshot {
        self.st.snapshot()
    }

    /// Takes the integrals and counters of a snapshot of the same tables.
    pub fn restore(&mut self, s: &OpenSnapshot) -> Result<(), KernelError> {
        check_snapshot(&self.t, s, "PoolCpuOpen::restore")?;
        self.st.integral.copy_from_slice(&s.integral);
        self.st.edge_tally.copy_from_slice(&s.edge_tally);
        self.st.edge_energy.copy_from_slice(&s.edge_energy);
        self.st.band_tally.copy_from_slice(&s.band_tally);
        self.st.band_energy.copy_from_slice(&s.band_energy);
        Ok(())
    }
}

// ==================== GPU

/// The open boundaries of level 0 of a pool's fields on a CUDA device, queued on the tree's
/// stream after the pool's passes.
pub struct PoolGpuOpen {
    raw: *mut RawGpuOpen,
    t: PoolOpenTables,
    device: i32,
}

// SAFETY: the device object is used through &mut self only.
unsafe impl Send for PoolGpuOpen {}

/// The view, device and stream of tree `t`'s fields `f` at `parity` for `n_patches` patches.
///
/// # Safety
/// `t` is a live tree.
unsafe fn gpu_view(t: *mut LbmPoolTreeGpu, f: &LbmPoolCompFields, parity: u8, n_patches: u64) -> Result<(PoolCompView, i32, *mut c_void), KernelError> {
    let mut v = PoolCompView::empty();
    let (mut device, mut stream) = (-1i32, std::ptr::null_mut());
    // SAFETY: live tree (the caller); valid out pointers.
    check(unsafe { lbm_pool_tree_gpu_comp_wall_view(t, f, i32::from(parity), n_patches, &mut v, &mut device, &mut stream) })?;
    Ok((v, device, stream))
}

impl PoolGpuOpen {
    /// The tables and the state of `start` (zero integrals and counters when None) on the device
    /// of tree `t` (blocking copies).
    ///
    /// # Safety
    /// `t` is a live tree; `f` holds device buffers of `n_slots` slots on its device.
    pub unsafe fn new(t: *mut LbmPoolTreeGpu, f: &LbmPoolCompFields, tables: PoolOpenTables, start: Option<&OpenSnapshot>) -> Result<Self, KernelError> {
        let mut st = State::new(&tables);
        if let Some(s) = start {
            check_snapshot(&tables, s, "PoolGpuOpen::new")?;
            st.integral.copy_from_slice(&s.integral);
            st.edge_tally.copy_from_slice(&s.edge_tally);
            st.edge_energy.copy_from_slice(&s.edge_energy);
            st.band_tally.copy_from_slice(&s.band_tally);
            st.band_energy.copy_from_slice(&s.band_energy);
        }
        // SAFETY: the caller vouches for t and f.
        let (v, device, stream) = unsafe { gpu_view(t, f, 0, tables.n_patches) }?;
        let hv = tables.view(&mut st);
        let mut raw = std::ptr::null_mut();
        // SAFETY: the host view names the tables and st, alive for the call (blocking copies).
        check(unsafe { lbm_gpu_comp_open_create_view(v.raw(), device, stream, &hv, &mut raw) })?;
        Ok(PoolGpuOpen { raw, t: tables, device })
    }

    pub fn tables(&self) -> &PoolOpenTables {
        &self.t
    }

    pub fn device(&self) -> i32 {
        self.device
    }

    /// As [`PoolCpuOpen::stages`], queued on the tree's stream.
    ///
    /// # Safety
    /// As [`PoolGpuOpen::new`].
    pub unsafe fn stages(
        &mut self,
        t: *mut LbmPoolTreeGpu,
        f: &LbmPoolCompFields,
        parity: u8,
        params: &CompParams,
        op: &OpenParams,
        stages: &[(i32, i32)],
    ) -> Result<(), KernelError> {
        self.t.check_params(op)?;
        // SAFETY: the caller vouches for t and f.
        let (v, device, stream) = unsafe { gpu_view(t, f, parity, self.t.n_patches) }?;
        for &(stage, arg) in stages {
            // SAFETY: the view of t's device, its stream; the object made for these tables.
            check(unsafe { lbm_gpu_comp_open_stage_view(v.raw(), device, stream, self.raw, params, op, stage, arg) })?;
        }
        Ok(())
    }

    /// Blocking copy of buffer `buffer` (`len` values) after the tree's queued work.
    ///
    /// # Safety
    /// As [`PoolGpuOpen::new`].
    unsafe fn download<T: Copy + Default>(&mut self, t: *mut LbmPoolTreeGpu, f: &LbmPoolCompFields, buffer: i32, len: usize) -> Result<Vec<T>, KernelError> {
        let mut out = vec![T::default(); len];
        if len == 0 {
            return Ok(out);
        }
        // SAFETY: the caller vouches for t and f.
        let (_, device, stream) = unsafe { gpu_view(t, f, 0, self.t.n_patches) }?;
        // SAFETY: out holds the buffer's values.
        check(unsafe { lbm_gpu_comp_open_download_view(self.raw, device, stream, buffer, out.as_mut_ptr().cast()) })?;
        Ok(out)
    }

    /// # Safety
    /// As [`PoolGpuOpen::new`].
    unsafe fn upload<T>(&mut self, t: *mut LbmPoolTreeGpu, f: &LbmPoolCompFields, buffer: i32, data: &[T]) -> Result<(), KernelError> {
        if data.is_empty() {
            return Ok(());
        }
        // SAFETY: the caller vouches for t and f.
        let (_, device, stream) = unsafe { gpu_view(t, f, 0, self.t.n_patches) }?;
        // SAFETY: data holds the buffer's values.
        check(unsafe { lbm_gpu_comp_open_upload_view(self.raw, device, stream, buffer, data.as_ptr().cast()) })
    }

    /// The matched layer's integrals and the counters (after the tree's queued work).
    ///
    /// # Safety
    /// As [`PoolGpuOpen::new`].
    pub unsafe fn snapshot(&mut self, t: *mut LbmPoolTreeGpu, f: &LbmPoolCompFields) -> Result<OpenSnapshot, KernelError> {
        let ne = self.t.edge.len();
        let nb = self.t.band.len();
        let pml = self.t.tables.integral_len();
        // SAFETY: the caller vouches for t and f.
        unsafe {
            Ok(OpenSnapshot {
                integral: self.download(t, f, BUF_INTEGRAL, pml)?,
                edge_tally: self.download(t, f, BUF_EDGE_TALLY, ne * EDGE_TALLY)?,
                edge_energy: self.download(t, f, BUF_EDGE_ENERGY, ne * EDGE_ENERGY)?,
                band_tally: self.download(t, f, BUF_BAND_TALLY, nb * BAND_TALLY)?,
                band_energy: self.download(t, f, BUF_BAND_ENERGY, nb * 2)?,
            })
        }
    }

    /// Takes the integrals and counters of a snapshot of the same tables.
    ///
    /// # Safety
    /// As [`PoolGpuOpen::new`].
    pub unsafe fn restore(&mut self, t: *mut LbmPoolTreeGpu, f: &LbmPoolCompFields, s: &OpenSnapshot) -> Result<(), KernelError> {
        check_snapshot(&self.t, s, "PoolGpuOpen::restore")?;
        // SAFETY: the caller vouches for t and f.
        unsafe {
            self.upload(t, f, BUF_INTEGRAL, &s.integral)?;
            self.upload(t, f, BUF_EDGE_TALLY, &s.edge_tally)?;
            self.upload(t, f, BUF_EDGE_ENERGY, &s.edge_energy)?;
            self.upload(t, f, BUF_BAND_TALLY, &s.band_tally)?;
            self.upload(t, f, BUF_BAND_ENERGY, &s.band_energy)
        }
    }

    /// The counters since the start (after the tree's queued work).
    ///
    /// # Safety
    /// As [`PoolGpuOpen::new`].
    pub unsafe fn counters(&mut self, t: *mut LbmPoolTreeGpu, f: &LbmPoolCompFields) -> Result<Counters, KernelError> {
        // SAFETY: the caller vouches for t and f.
        Ok(counters_of(&unsafe { self.snapshot(t, f) }?))
    }
}

impl Drop for PoolGpuOpen {
    fn drop(&mut self) {
        // SAFETY: made by lbm_gpu_comp_open_create_view, destroyed once.
        unsafe { lbm_gpu_comp_open_destroy(self.raw) };
    }
}
