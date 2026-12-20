//! The threshold search of a regrid on the node pool (`docs/spec/amr_pool.md` 6.8 and 12.5):
//! from the refinement indicator of every real patch ([`indicator`](crate::indicator)) to the
//! marks of one change that fits the cell budget. The budget is shared in the order of 12.5:
//!
//! 1. the wall bands (the locks of the decision), fixed;
//! 2. the acoustic demand: all of it at N cells per wavelength when that fits, otherwise the
//!    largest N_eff that fits, as the acoustic threshold a = (N / N_eff)^2 on d2 (a patch is
//!    refined when d2 > a and keeps its level when 4 d2 > a);
//! 3. the flow indicator eta, the shock band included, in what remains: the threshold that
//!    `lbm_mesh::regrid` picks (log histogram, regula falsi, the previous threshold held while
//!    it fits).
//!
//! Every candidate is counted exactly as the mesh it leads to (real, ghost and covered cells):
//! the nodes are copied into a trial tree ([`PlanExec::copy_nodes_from`]), the requests set,
//! the decision and the change made there and the patches of the result summed
//! ([`tree::count_patches`]). The search is host logic over those integer counts and over the
//! indicator values read back once, so the CPU with any split and the GPU choose the same
//! thresholds and the same marks.
//!
//! One regrid: the macro phase, [`PlanExec::indicate`] (or values from elsewhere), [`plan`],
//! then the change with data of [`data_move`](crate::data_move) (save the rows, restructure,
//! derive, fields, move, finish).

use std::io::Write as _;
use std::path::Path;

use lbm_kernels::KernelError;
use lbm_kernels::pool_plan_ffi as ffi;

use crate::data_move::MoveExec;
use crate::devbuf::DeviceBuf;
use crate::indicator::{IndicatorParams, PatchIndicator};
use crate::tree::{self, Decided, DecideOptions, Derived, TreeBox};

pub use ffi::{LBM_POOL_PLAN_BAND as BAND, LbmPoolPlanArgs as PlanArgs};

/// Cells per patch.
const PATCH_CELLS: u64 = 64;

/// A value that asks for nothing (no flow indicator, no acoustic demand).
pub fn no_request() -> PatchIndicator {
    PatchIndicator {
        eta: 0.0,
        d2: 0.0,
        amp2: 0.0,
        j: -1,
        shock: 0,
    }
}

/// Indicator values in the memory of one CUDA device: the values of
/// [`GpuTree`](crate::GpuTree).
pub struct GpuValues {
    pub(crate) device: i32,
    pub(crate) n: u64,
    pub(crate) buf: DeviceBuf,
}

impl GpuValues {
    pub fn device(&self) -> i32 {
        self.device
    }

    pub fn len(&self) -> u64 {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}

/// A node pool the threshold search runs on: [`CpuTree`](crate::CpuTree) with values in host
/// memory, [`GpuTree`](crate::GpuTree) with values in device memory.
pub trait PlanExec: MoveExec + Sized {
    /// Indicator values aligned with `List::Patches`: entry `k` belongs to the patch at list
    /// position `k`. Only the entries of real patches are read.
    type Values;

    /// `n` entries that ask for nothing (eta 0, d2 0, j -1).
    fn new_values(&self, n: u64) -> Result<Self::Values, KernelError>;
    /// Entries of `v`.
    fn values_len(&self, v: &Self::Values) -> u64;
    /// All entries, to the host.
    fn read_values(&self, v: &Self::Values) -> Result<Vec<PatchIndicator>, KernelError>;
    /// Writes `src` to entries `at ..`.
    fn write_values(&self, v: &mut Self::Values, at: u64, src: &[PatchIndicator]) -> Result<(), KernelError>;
    /// The indicator of every patch of the derived tree from the slot fields (the isothermal
    /// layout of [`SlotFields`](crate::data_move::SlotFields): n_macro 4) and the tree's
    /// kernel table, into `v[0 .. n_patches)`. M must hold the moments of F (the macro phase).
    fn indicate(
        &mut self,
        fields: &Self::Fields,
        derived: &Derived,
        params: &IndicatorParams,
        v: &mut Self::Values,
    ) -> Result<(), KernelError>;
    /// The band mask over `List::Patches[begin, +n)`: band patches ask for nothing. Returns
    /// their number.
    fn plan_mask(&mut self, v: &mut Self::Values, begin: u64, n: u64) -> Result<u64, KernelError>;
    /// The requests of the real nodes of `List::Patches[begin, +n)` for the thresholds `a`.
    fn plan_seed(&mut self, v: &Self::Values, begin: u64, n: u64, a: &PlanArgs) -> Result<(), KernelError>;
    /// Makes this tree a trial copy of `src`: its nodes, group allocator and lists (not the
    /// slot allocator or the kernel tables). A decision, its change and
    /// [`tree::count_patches`] can run on it.
    fn copy_nodes_from(&mut self, src: &Self) -> Result<(), KernelError>;
}

/// The settings of the search (those of `lbm_mesh::RegridConfig`, without forced rules: the
/// wall bands are the forced regions of the pool).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanConfig {
    /// Max level, min level, buffer and whether bands lock nodes.
    pub decide: DecideOptions,
    /// Cells of all roles that fit the memory (`lbm_mesh::Limits::budget_cells`).
    pub budget_cells: u64,
    /// Fraction of the budget the search tries to fill.
    pub target_fraction: f64,
    /// Coarsen threshold over refine threshold.
    pub coarsen_ratio: f64,
    /// Flow indicator values below this never trigger refinement.
    pub refine_floor: f64,
    /// Finest level the indicator refines to, flow and acoustic (amr_pool.md 14.60, C-D92). Finer
    /// patches, up to `decide.max_level`, are there for the wall bands alone: they merge whatever
    /// their values where the bands' locks, the 2:1 closure and the buffer let them.
    pub flow_level: u8,
    /// The flow search stops when the cells lie within this fraction below the target.
    pub tolerance: f64,
    /// The previous flow threshold is kept while its cells lie within this fraction below the
    /// target.
    pub hold_band: f64,
    /// Exact counts each stage (acoustic, flow) may spend.
    pub max_evaluations: u32,
    /// Candidate thresholds over the indicator range.
    pub histogram_bins: u32,
}

impl PlanConfig {
    /// The defaults of `lbm_mesh::RegridConfig::new` with the balanced tuning (0.7 of the
    /// budget, coarsen ratio 0.2).
    pub fn new(decide: DecideOptions, budget_cells: u64) -> Self {
        PlanConfig {
            decide,
            budget_cells,
            target_fraction: 0.7,
            coarsen_ratio: 0.2,
            refine_floor: 0.0,
            flow_level: decide.max_level,
            tolerance: 0.03,
            hold_band: 0.10,
            max_evaluations: 12,
            histogram_bins: 256,
        }
    }

    fn validate(&self) -> Result<(), KernelError> {
        let bad = |what: &str| Err(KernelError::invalid(format!("plan: {what}")));
        if self.decide.min_level == 0 || self.decide.buffer == u8::MAX {
            return bad("min_level must be at least 1 and buffer at most 254");
        }
        if !(self.target_fraction > 0.0 && self.target_fraction <= 1.0) {
            return bad("target_fraction must lie in (0, 1]");
        }
        if !(self.coarsen_ratio >= 0.0 && self.coarsen_ratio < 1.0) {
            return bad("coarsen_ratio must lie in [0, 1)");
        }
        if !(self.refine_floor >= 0.0 && self.refine_floor.is_finite()) {
            return bad("refine_floor must be finite and not negative");
        }
        if !(self.tolerance >= 0.0 && self.tolerance < 1.0) || !(self.hold_band >= 0.0 && self.hold_band < 1.0) {
            return bad("tolerance and hold_band must lie in [0, 1)");
        }
        if self.histogram_bins < 2 || self.max_evaluations < 2 {
            return bad("histogram_bins and max_evaluations must be at least 2");
        }
        Ok(())
    }

    /// The level the indicator refines to.
    fn flow_level(&self) -> u8 {
        self.flow_level.min(self.decide.max_level)
    }

    /// Whether the thresholds decide the refinement of a patch of `level`.
    fn can_refine(&self, level: usize) -> bool {
        level < self.flow_level() as usize && level + 1 >= self.decide.min_level as usize
    }

    /// Whether the thresholds decide the merging of a patch of `level`.
    fn can_coarsen(&self, level: usize) -> bool {
        level >= 1
            && level >= self.decide.min_level as usize
            && level <= self.flow_level() as usize
            && self.coarsen_ratio > 0.0
    }

    /// The thresholds of one evaluation as the requests read them.
    fn args(&self, theta: f64, acoustic: f64) -> PlanArgs {
        PlanArgs {
            theta,
            ratio: self.coarsen_ratio,
            acoustic,
            flow_level: i32::from(self.flow_level()),
            reserved: 0,
        }
    }
}

/// The thresholds of one regrid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanThresholds {
    /// Real patches whose flow indicator reaches this are refined.
    pub refine: f64,
    /// Groups whose flow indicators lie below this may merge (`refine * coarsen_ratio`).
    pub coarsen: f64,
    /// The acoustic threshold a = (N / N_eff)^2 on d2: 1 is the demand at N cells per
    /// wavelength.
    pub acoustic: f64,
}

impl PlanThresholds {
    /// N_eff for the demand at `cells_per_wave`.
    pub fn cells_per_wave(&self, cells_per_wave: f64) -> f64 {
        cells_per_wave / self.acoustic.sqrt()
    }
}

/// Distribution of the flow indicator over the real patches (as `lbm_mesh::Histogram`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Histogram {
    pub edges: Vec<f64>,
    pub counts: Vec<u64>,
}

/// One exact count of the search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evaluation {
    pub refine: f64,
    pub acoustic: f64,
    pub cells: u64,
}

/// What [`plan`] chose and did.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub thresholds: PlanThresholds,
    /// The marks it left on the tree.
    pub decided: Decided,
    pub budget_cells: u64,
    pub target_cells: u64,
    pub cells_before: u64,
    /// Cells of the mesh the marks lead to, counted exactly.
    pub cells_after: u64,
    /// Every count in order: the acoustic stage (refine threshold infinite), then the flow
    /// stage.
    pub trace: Vec<Evaluation>,
    /// Counts of the acoustic stage (the first entries of the trace).
    pub acoustic_evaluations: u32,
    /// The acoustic demand did not fit at N: a > 1.
    pub acoustic_reduced: bool,
    /// The previous flow threshold was kept.
    pub held_previous: bool,
    /// The result exceeds the budget: the old mesh already did and one regrid could not shrink
    /// it enough.
    pub over_budget: bool,
    /// Band patches (masked out of the search).
    pub band_patches: u64,
    pub histogram: Histogram,
    /// The values the search read (band patches masked), aligned with the patch list.
    pub values: Vec<PatchIndicator>,
    /// The thresholds the marks were seeded with ([`PlanExec::plan_seed`]): the other devices
    /// of a run seed their trees with them and the same values (14.32, C-D41).
    pub args: PlanArgs,
}

impl Plan {
    /// Nothing changes.
    pub fn unchanged(&self) -> bool {
        self.decided.refined == 0 && self.decided.merged == 0
    }
}

/// The search state of one regrid.
struct Search<'a, E: PlanExec> {
    main: &'a E,
    trial: &'a mut E,
    tbox: &'a TreeBox,
    derived: &'a Derived,
    values: &'a E::Values,
    cfg: &'a PlanConfig,
    n_patches: u64,
    /// Level and flow indicator of every real patch, level by level in list order.
    real: Vec<(usize, f64)>,
    /// Level and d2 of every real patch.
    real_d2: Vec<(usize, f64)>,
    /// Counts of the current stage.
    evaluations: u32,
    trace: Vec<Evaluation>,
    /// Lowest count of the flow stage: `(refine threshold, cells)`.
    best_small: Option<(f64, u64)>,
}

/// Candidate thresholds and, for each, the predicted change in real patches.
struct Candidates {
    edges: Vec<f64>,
    /// Non-increasing: `7 * (1 + buffer) * refined(edge) - 7/8 * mergeable(edge)`.
    s: Vec<f64>,
}

impl<E: PlanExec> Search<'_, E> {
    /// Cells of the mesh that the thresholds lead to, counted on the trial tree.
    fn count(&mut self, theta: f64, acoustic: f64) -> Result<u64, KernelError> {
        self.trial.copy_nodes_from(self.main)?;
        let a = self.cfg.args(theta, acoustic);
        self.trial.plan_seed(self.values, 0, self.n_patches, &a)?;
        tree::decide(&mut *self.trial, self.derived, &self.cfg.decide)?;
        // a mesh whose nodes a trial tree of fixed size cannot hold (amr_pool.md 14.39, C-D49)
        // is larger than every budget the trees were sized for: it counts as more cells than
        // any target
        let cells = match tree::restructure(&mut *self.trial) {
            Ok(_) => tree::count_patches(&mut *self.trial, self.tbox)? * PATCH_CELLS,
            Err(e) if tree::groups_full(&e).is_some() => u64::MAX,
            Err(e) => return Err(e),
        };
        self.evaluations += 1;
        self.trace.push(Evaluation {
            refine: theta,
            acoustic,
            cells,
        });
        Ok(cells)
    }

    /// A count of the flow stage.
    fn eval(&mut self, theta: f64, acoustic: f64) -> Result<u64, KernelError> {
        let cells = self.count(theta, acoustic)?;
        if self.best_small.is_none_or(|b| cells < b.1) {
            self.best_small = Some((theta, cells));
        }
        Ok(cells)
    }

    // ------------------------------------------------------------ acoustic stage (12.5, 2)

    /// The thresholds strictly between `lo` and `hi` at which an acoustic request flips: d2
    /// (refinement) and 4 d2 (the level kept), sorted.
    fn acoustic_flips(&self, lo: f64, hi: f64) -> Vec<f64> {
        let mut out = Vec::new();
        for &(l, d2) in &self.real_d2 {
            if self.cfg.can_refine(l) && d2 > lo && d2 < hi {
                out.push(d2);
            }
            let k = 4.0 * d2;
            if self.cfg.can_coarsen(l) && k > lo && k < hi {
                out.push(k);
            }
        }
        out.sort_by(|a, b| a.total_cmp(b));
        out.dedup();
        out
    }

    /// The smallest acoustic threshold whose mesh, with no flow refinement, fits `target`:
    /// `cand[lo]` is known to exceed it and `cand[hi]` to fit. Bisection over the candidates,
    /// then over the exact flips between the last two; with the counts spent, the fitting end.
    fn acoustic_search(
        &mut self,
        mut cand: Vec<f64>,
        mut lo: usize,
        mut hi: (usize, u64),
        target: u64,
    ) -> Result<(f64, u64), KernelError> {
        loop {
            while hi.0 > lo + 1 && self.evaluations < self.cfg.max_evaluations {
                let j = lo + (hi.0 - lo) / 2;
                let cells = self.count(f64::INFINITY, cand[j])?;
                if cells <= target {
                    hi = (j, cells);
                } else {
                    lo = j;
                }
            }
            if hi.0 != lo + 1 || self.evaluations >= self.cfg.max_evaluations {
                break;
            }
            let inner = self.acoustic_flips(cand[lo], cand[hi.0]);
            if inner.is_empty() {
                break;
            }
            let mut fine = Vec::with_capacity(inner.len() + 2);
            fine.push(cand[lo]);
            fine.extend(inner);
            fine.push(cand[hi.0]);
            hi = (fine.len() - 1, hi.1);
            lo = 0;
            cand = fine;
        }
        Ok((cand[hi.0], hi.1))
    }

    // ---------------------------------------------- flow stage (12.5, 3; lbm-mesh regrid.rs)

    fn candidates(&self, edges: Vec<f64>) -> Candidates {
        let ratio = self.cfg.coarsen_ratio;
        let n = edges.len();
        let mut up = vec![0u64; n + 1];
        let mut down = vec![0u64; n + 1];
        for &(l, v) in &self.real {
            if self.cfg.can_refine(l) {
                up[edges.partition_point(|&e| e <= v)] += 1;
            }
            if self.cfg.can_coarsen(l) {
                down[edges.partition_point(|&e| e <= v / ratio)] += 1;
            }
        }
        let gain = 7.0 * (1.0 + self.cfg.decide.buffer as f64);
        let mut s = vec![0.0f64; n];
        let mut refined = 0u64;
        for j in (0..n).rev() {
            refined += up[j + 1];
            s[j] = gain * refined as f64;
        }
        let mut mergeable = 0u64;
        for j in 0..n {
            mergeable += down[j];
            s[j] -= 0.875 * mergeable as f64;
        }
        Candidates { edges, s }
    }

    /// Index of the candidate the linear model `cells = before + gamma * s` predicts to meet
    /// the target, calibrated on one exact count when there is one.
    fn predict(&self, cand: &Candidates, target: u64, known: Option<(usize, u64)>) -> usize {
        let before = (self.n_patches * PATCH_CELLS) as f64;
        let real = self.real.len() as u64;
        let mut gamma = PATCH_CELLS as f64 * self.n_patches as f64 / real.max(1) as f64;
        if let Some((j, cells)) = known {
            let g = (cells as f64 - before) / cand.s[j];
            if g.is_finite() && g > 0.0 {
                gamma = g;
            }
        }
        let want = (target as f64 - before) / gamma;
        cand.s.partition_point(|&v| v > want).min(cand.edges.len() - 1)
    }

    /// Narrows the bracket `lo` (highest candidate known to exceed the target) / `hi` (lowest
    /// known to fit) by exact counts (lbm-mesh `Planner::search`).
    #[allow(clippy::type_complexity)]
    fn search(
        &mut self,
        cand: &Candidates,
        target: u64,
        acoustic: f64,
        mut lo: Option<(usize, u64)>,
        mut hi: Option<(usize, u64)>,
    ) -> Result<(Option<(usize, u64)>, Option<(usize, u64)>), KernelError> {
        let last = cand.edges.len() - 1;
        let close = ((1.0 - self.cfg.tolerance) * target as f64) as u64;
        let mut last_side = 0i32;
        let mut repeats = 0u32;
        loop {
            if let Some((hj, hn)) = hi
                && (hn >= close || hj == 0)
            {
                break;
            }
            if let Some((lj, _)) = lo
                && lj == last
            {
                break;
            }
            if let (Some((lj, _)), Some((hj, _))) = (lo, hi)
                && hj <= lj + 1
            {
                break;
            }
            if self.evaluations >= self.cfg.max_evaluations {
                break;
            }
            let j = match (lo, hi) {
                (Some((lj, ln)), Some((hj, hn))) => {
                    let frac = if repeats >= 1 {
                        0.5
                    } else {
                        (ln - target) as f64 / (ln - hn).max(1) as f64
                    };
                    let want = cand.s[lj] + frac * (cand.s[hj] - cand.s[lj]);
                    let k = lj + 1 + cand.s[lj + 1..hj].partition_point(|&v| v > want);
                    k.clamp(lj + 1, hj - 1)
                }
                (None, Some((hj, hn))) => {
                    let k = self.predict(cand, target, Some((hj, hn)));
                    if k < hj && repeats == 0 { k } else { hj / 2 }
                }
                (Some((lj, ln)), None) => {
                    let k = self.predict(cand, target, Some((lj, ln)));
                    if k > lj && repeats == 0 {
                        k
                    } else {
                        (lj + last).div_ceil(2)
                    }
                }
                (None, None) => self.predict(cand, target, None),
            };
            let cells = self.eval(cand.edges[j], acoustic)?;
            let side = if cells <= target {
                hi = Some((j, cells));
                1
            } else {
                lo = Some((j, cells));
                -1
            };
            repeats = if side == last_side { repeats + 1 } else { 0 };
            last_side = side;
        }
        Ok((lo, hi))
    }

    fn for_each_flip(&self, mut f: impl FnMut(f64)) {
        let ratio = self.cfg.coarsen_ratio;
        for &(l, v) in &self.real {
            if self.cfg.can_refine(l) {
                f(v);
            }
            if self.cfg.can_coarsen(l) {
                f(v / ratio);
            }
        }
    }

    fn flips_between(&self, lo: f64, hi: f64) -> Vec<f64> {
        let mut out = Vec::new();
        self.for_each_flip(|v| {
            if v > lo && v < hi {
                out.push(v);
            }
        });
        out.sort_by(|a, b| a.total_cmp(b));
        out.dedup();
        out
    }

    fn next_flip_below(&self, theta: f64) -> Option<f64> {
        let mut best: Option<f64> = None;
        self.for_each_flip(|v| {
            if v < theta && best.is_none_or(|b| v > b) {
                best = Some(v);
            }
        });
        best
    }
}

fn log_edges(lo: f64, hi: f64, bins: usize) -> Vec<f64> {
    if !(hi > lo) {
        return vec![lo];
    }
    let step = (hi / lo).ln() / bins as f64;
    let mut e: Vec<f64> = (0..bins).map(|j| lo * (step * j as f64).exp()).collect();
    e.push(hi);
    e.dedup();
    e
}

/// Plans one regrid of the derived tree `ex` and leaves its marks there (the decision of the
/// chosen thresholds), ready for the change with data. `values` holds the indicator of every
/// patch (aligned with the patch list, at least `derived.n_patches()` entries); band patches
/// are masked in it. `trial` is a second tree on the same device that the search counts on;
/// its contents are overwritten. The locks (`lock`) must be set when `cfg.decide.locked`.
///
/// The budget is shared as in the module documentation. The result never exceeds the budget
/// unless the old mesh already did and one regrid cannot shrink it enough
/// (`over_budget`); when nothing evaluated fits, no marks are left.
pub fn plan<E: PlanExec>(
    ex: &mut E,
    trial: &mut E,
    tbox: &TreeBox,
    derived: &Derived,
    values: &mut E::Values,
    cfg: &PlanConfig,
    previous: Option<PlanThresholds>,
) -> Result<Plan, KernelError> {
    cfg.validate()?;
    let n_patches = derived.n_patches();
    if ex.values_len(values) < n_patches {
        return Err(KernelError::invalid(format!(
            "plan: {} indicator values for {n_patches} patches",
            ex.values_len(values)
        )));
    }
    let band_patches = ex.plan_mask(values, 0, n_patches)?;
    let host = ex.read_values(values)?;
    let nl = derived.n_levels();
    let mut real = Vec::new();
    let mut real_d2 = Vec::new();
    for l in 0..nl {
        let r = derived.ranges[l];
        for k in r[0]..r[1] {
            let v = &host[k as usize];
            if !v.eta.is_finite() || !v.d2.is_finite() || v.eta < 0.0 || v.d2 < 0.0 {
                return Err(KernelError::invalid(format!(
                    "plan: patch {k} has eta {} and d2 {}; they must be finite and not negative",
                    v.eta, v.d2
                )));
            }
            real.push((l, v.eta));
            real_d2.push((l, v.d2));
        }
    }
    let budget = cfg.budget_cells;
    let target = ((cfg.target_fraction * budget as f64) as u64).min(budget);
    let cells_before = n_patches * PATCH_CELLS;
    let ratio = cfg.coarsen_ratio;
    let bins = cfg.histogram_bins as usize;

    let mut s = Search {
        main: &*ex,
        trial,
        tbox,
        derived,
        values: &*values,
        cfg,
        n_patches,
        real,
        real_d2,
        evaluations: 0,
        trace: Vec::new(),
        best_small: None,
    };

    // Stage 2: the acoustic demand. A patch asks for something when 4 d2 > 1.
    let max_d2 = s.real_d2.iter().map(|&(_, d)| d).fold(0.0f64, f64::max);
    let mut acoustic = 1.0f64;
    let mut acoustic_reduced = false;
    if 4.0 * max_d2 > 1.0 {
        let all = s.count(f64::INFINITY, 1.0)?;
        if all > target {
            acoustic_reduced = true;
            // Above every flip: no acoustic request is left.
            let off = 4.0 * max_d2 * (1.0 + 1e-9);
            let cand = log_edges(1.0, off, bins);
            let last = cand.len() - 1;
            let none = s.count(f64::INFINITY, cand[last])?;
            acoustic = if none > target {
                cand[last]
            } else {
                s.acoustic_search(cand, 0, (last, none), target)?.0
            };
        }
    }
    let acoustic_evaluations = s.evaluations;
    s.evaluations = 0;

    // Stage 3: the flow indicator in what remains (lbm-mesh regrid.rs plan).
    let mut max_ind = 0.0f64;
    let mut min_pos = f64::INFINITY;
    for &(_, v) in &s.real {
        max_ind = max_ind.max(v);
        if v > 0.0 {
            min_pos = min_pos.min(v);
        }
    }
    let theta_min = if max_ind > 0.0 {
        cfg.refine_floor.max(min_pos.max(max_ind * 1e-12))
    } else {
        cfg.refine_floor.max(f64::MIN_POSITIVE)
    };
    let theta_max = if ratio > 0.0 { max_ind / ratio } else { max_ind } * (1.0 + 1e-9);
    let mut edges = log_edges(theta_min, theta_max.max(theta_min), bins);
    let previous_refine = previous
        .map(|t| t.refine)
        .filter(|t| t.is_finite() && *t > theta_min && *t < theta_max);
    if let Some(t) = previous_refine {
        let below = s.next_flip_below(t).filter(|b| *b > theta_min);
        let keep_from = below.unwrap_or(theta_min);
        edges.retain(|&e| e <= keep_from || e >= t);
        for v in [below, Some(t)].into_iter().flatten() {
            let at = edges.partition_point(|&e| e < v);
            if edges.get(at) != Some(&v) {
                edges.insert(at, v);
            }
        }
    }
    let mut cand = s.candidates(edges);
    let histogram = {
        let mut counts = vec![0u64; cand.edges.len() + 1];
        for &(_, v) in &s.real {
            counts[cand.edges.partition_point(|&e| e <= v)] += 1;
        }
        Histogram {
            edges: cand.edges.clone(),
            counts,
        }
    };

    let hold = ((1.0 - cfg.hold_band) * target as f64) as u64;
    let close = ((1.0 - cfg.tolerance) * target as f64) as u64;
    let mut held_previous = false;
    let mut settled = false;
    let mut lo = None;
    let mut hi = None;
    if let Some(t) = previous_refine {
        let j = cand.edges.partition_point(|&e| e < t);
        let cells = s.eval(cand.edges[j], acoustic)?;
        if cells > target {
            lo = Some((j, cells));
        } else {
            hi = Some((j, cells));
            if cells >= hold {
                held_previous = true;
                settled = true;
            } else {
                let cells_below = s.eval(cand.edges[j - 1], acoustic)?;
                if cells_below > target {
                    lo = Some((j - 1, cells_below));
                    held_previous = true;
                    settled = true;
                } else {
                    hi = Some((j - 1, cells_below));
                }
            }
        }
    }
    if !settled {
        (lo, hi) = s.search(&cand, target, acoustic, lo, hi)?;
        if let (Some((lj, ln)), Some((hj, hn))) = (lo, hi)
            && hj == lj + 1
            && hn < close
            && s.evaluations < cfg.max_evaluations
        {
            let (a, b) = (cand.edges[lj], cand.edges[hj]);
            let inner = s.flips_between(a, b);
            if !inner.is_empty() {
                let mut fine = Vec::with_capacity(inner.len() + 2);
                fine.push(a);
                fine.extend(inner);
                fine.push(b);
                cand = s.candidates(fine);
                let n = cand.edges.len();
                (lo, hi) = s.search(&cand, target, acoustic, Some((0, ln)), Some((n - 1, hn)))?;
            }
        }
    }
    let _ = lo;

    // Choice: a candidate that fits the target wins; otherwise the smallest mesh seen while it
    // fits the budget; otherwise, when the old mesh exceeds the budget, the smallest mesh seen
    // that shrinks it.
    let mut over_budget = false;
    let mut choice: Option<(f64, u64)> = hi.map(|(j, n)| (cand.edges[j], n));
    if choice.is_none() {
        let top = *cand.edges.last().unwrap_or(&theta_max);
        if !s.trace.iter().any(|e| e.refine == top && e.acoustic == acoustic) {
            s.eval(top, acoustic)?;
        }
        choice = s.best_small.filter(|b| b.1 <= budget);
        if choice.is_none() && cells_before > budget {
            over_budget = true;
            choice = s.best_small.filter(|b| b.1 < cells_before);
        }
    }
    let trace = std::mem::take(&mut s.trace);
    drop(s);

    let (thresholds, cells_after, args) = match choice {
        Some((theta, cells)) => (
            PlanThresholds {
                refine: theta,
                coarsen: if ratio > 0.0 { theta * ratio } else { 0.0 },
                acoustic,
            },
            cells,
            cfg.args(theta, acoustic),
        ),
        None => {
            // Nothing evaluated fits: no requests, the old mesh stays.
            let theta = previous.map_or(f64::INFINITY, |t| t.refine);
            (
                PlanThresholds {
                    refine: theta,
                    coarsen: if ratio > 0.0 { theta * ratio } else { 0.0 },
                    acoustic,
                },
                cells_before,
                PlanArgs {
                    ratio: 0.0,
                    ..cfg.args(f64::INFINITY, f64::INFINITY)
                },
            )
        }
    };
    ex.plan_seed(values, 0, n_patches, &args)?;
    let decided = tree::decide(ex, derived, &cfg.decide)?;
    Ok(Plan {
        thresholds,
        decided,
        budget_cells: budget,
        target_cells: target,
        cells_before,
        cells_after,
        trace,
        acoustic_evaluations,
        acoustic_reduced,
        held_previous,
        over_budget: over_budget || cells_after > budget,
        band_patches,
        histogram,
        values: host,
        args,
    })
}

// ---------------------------------------------------------------- the record (12.4)

/// Amplitude bins of the record: ten per decade from 1e-6 to 1 of A / q_inf.
pub const AMP_BINS: usize = 60;

/// One line of `amr_indicator.csv` (12.4): the settings, the thresholds the regrid chose, the
/// cells of the real patches by the reason they asked for refinement (seeds, before the
/// buffer and the 2:1 rule; cells = 64 per patch) and the distribution of the acoustic
/// candidates' amplitude, from which the cells any eps would demand can be read.
#[derive(Clone, Debug, PartialEq)]
pub struct IndicatorRecord {
    pub eps: f64,
    pub q_inf: f64,
    pub cells_per_wave: f64,
    pub n_eff: f64,
    pub thresholds: PlanThresholds,
    pub budget_cells: u64,
    pub target_cells: u64,
    pub cells_before: u64,
    pub cells_after: u64,
    pub evaluations: u32,
    pub held_previous: bool,
    pub over_budget: bool,
    pub real_cells: u64,
    pub band_cells: u64,
    pub acoustic_refine_cells: u64,
    pub acoustic_keep_cells: u64,
    pub flow_refine_cells: u64,
    pub shock_cells: u64,
    pub shock_refine_cells: u64,
    /// Candidate patches with A / q_inf below 1e-6, in the bins of [`AMP_BINS`], and at or
    /// above 1.
    pub amp_below: u64,
    pub amp_bins: [u64; AMP_BINS],
    pub amp_above: u64,
}

impl IndicatorRecord {
    /// The record of `plan` on the tree `derived`, for the threshold `eps` (a fraction of
    /// q_inf), the free-stream dynamic pressure `q_inf` (lattice units) and N.
    pub fn new(plan: &Plan, derived: &Derived, cfg: &PlanConfig, eps: f64, q_inf: f64, cells_per_wave: f64) -> Self {
        let t = plan.thresholds;
        let mut r = IndicatorRecord {
            eps,
            q_inf,
            cells_per_wave,
            n_eff: t.cells_per_wave(cells_per_wave),
            thresholds: t,
            budget_cells: plan.budget_cells,
            target_cells: plan.target_cells,
            cells_before: plan.cells_before,
            cells_after: plan.cells_after,
            evaluations: plan.trace.len() as u32,
            held_previous: plan.held_previous,
            over_budget: plan.over_budget,
            real_cells: 0,
            band_cells: plan.band_patches * PATCH_CELLS,
            acoustic_refine_cells: 0,
            acoustic_keep_cells: 0,
            flow_refine_cells: 0,
            shock_cells: 0,
            shock_refine_cells: 0,
            amp_below: 0,
            amp_bins: [0; AMP_BINS],
            amp_above: 0,
        };
        for l in 0..derived.n_levels() {
            let rg = derived.ranges[l];
            for k in rg[0]..rg[1] {
                let v = &plan.values[k as usize];
                r.real_cells += PATCH_CELLS;
                if v.j == BAND {
                    continue;
                }
                let refine = cfg.can_refine(l);
                if refine && v.d2 > t.acoustic {
                    r.acoustic_refine_cells += PATCH_CELLS;
                } else if 4.0 * v.d2 > t.acoustic {
                    r.acoustic_keep_cells += PATCH_CELLS;
                }
                let flow = refine && v.eta >= t.refine;
                if flow {
                    r.flow_refine_cells += PATCH_CELLS;
                }
                if v.shock != 0 {
                    r.shock_cells += PATCH_CELLS;
                    if flow {
                        r.shock_refine_cells += PATCH_CELLS;
                    }
                }
                if v.amp2 > 0.0 && q_inf > 0.0 {
                    let x = v.amp2.sqrt() / q_inf;
                    if x < 1e-6 {
                        r.amp_below += 1;
                    } else if x >= 1.0 {
                        r.amp_above += 1;
                    } else {
                        let b = ((x.log10() + 6.0) * 10.0).floor() as i64;
                        r.amp_bins[b.clamp(0, AMP_BINS as i64 - 1) as usize] += 1;
                    }
                }
            }
        }
        r
    }

    /// The column names.
    pub fn csv_header() -> String {
        let mut h = String::from(
            "regrid,step,eps,q_inf,cells_per_wave,n_eff,acoustic_threshold,refine_threshold,\
             coarsen_threshold,budget_cells,target_cells,cells_before,cells_after,evaluations,\
             held_previous,over_budget,real_cells,band_cells,acoustic_refine_cells,\
             acoustic_keep_cells,flow_refine_cells,shock_cells,shock_refine_cells,amp_below_1e-6",
        );
        for b in 0..AMP_BINS {
            h.push_str(&format!(",amp_{:.1}", b as f64 / 10.0 - 6.0));
        }
        h.push_str(",amp_at_least_1");
        h
    }

    /// The line of regrid number `regrid` at time step `step`.
    pub fn csv_line(&self, regrid: u64, step: u64) -> String {
        let t = &self.thresholds;
        let mut s = format!(
            "{regrid},{step},{:e},{:e},{},{},{:e},{:e},{:e},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            self.eps,
            self.q_inf,
            self.cells_per_wave,
            self.n_eff,
            t.acoustic,
            t.refine,
            t.coarsen,
            self.budget_cells,
            self.target_cells,
            self.cells_before,
            self.cells_after,
            self.evaluations,
            self.held_previous as u8,
            self.over_budget as u8,
            self.real_cells,
            self.band_cells,
            self.acoustic_refine_cells,
            self.acoustic_keep_cells,
            self.flow_refine_cells,
            self.shock_cells,
            self.shock_refine_cells,
            self.amp_below,
        );
        for b in &self.amp_bins {
            s.push_str(&format!(",{b}"));
        }
        s.push_str(&format!(",{}", self.amp_above));
        s
    }
}

/// Appends the line to the record file at `path`, writing the header first when the file is
/// new or empty.
pub fn append_record(path: &Path, rec: &IndicatorRecord, regrid: u64, step: u64) -> std::io::Result<()> {
    let fresh = std::fs::metadata(path).map_or(true, |m| m.len() == 0);
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    if fresh {
        writeln!(f, "{}", IndicatorRecord::csv_header())?;
    }
    writeln!(f, "{}", rec.csv_line(regrid, step))
}
