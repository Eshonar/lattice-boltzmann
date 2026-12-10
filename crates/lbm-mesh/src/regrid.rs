//! Regrid planning: from one indicator value per real patch to a new topology that fits the
//! cell budget.
//!
//! The refine threshold is not a fixed number. It is read off the distribution of the
//! indicator: the planner looks for the lowest threshold whose resulting mesh (real, ghost and
//! covered cells, counted exactly) stays within a target fraction of the budget. The coarsen
//! threshold follows the refine threshold at a fixed ratio, so cells move from the quietest
//! regions to the most active ones when the budget binds.

use crate::adapt::{AdaptOptions, COK, Engine, LOCK_BAND, SEED, TransferMap};
use crate::bands::Bands;
use crate::error::MeshError;
use crate::key::PatchKey;
use crate::par;
use crate::topology::{Counts, Topology};
use lbm_core::{PATCH_CELLS, PATCH_N};

/// Hard limits on the mesh size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Cap on the cells of all roles (real + ghost + covered).
    pub max_cells: u64,
    /// Memory available for field data.
    pub memory_bytes: u64,
    /// Field bytes per cell (about 465 with two distribution buffers, `docs/DESIGN.md` 4.3).
    pub bytes_per_cell: u64,
}

impl Limits {
    pub const UNLIMITED: Limits = Limits {
        max_cells: u64::MAX,
        memory_bytes: u64::MAX,
        bytes_per_cell: 1,
    };

    /// Only a cell cap.
    pub fn cells(max_cells: u64) -> Limits {
        Limits {
            max_cells,
            ..Limits::UNLIMITED
        }
    }

    /// Cells that fit both the cap and the memory.
    pub fn budget_cells(&self) -> u64 {
        let by_memory = self
            .memory_bytes
            .checked_div(self.bytes_per_cell)
            .unwrap_or(u64::MAX);
        self.max_cells.min(by_memory)
    }
}

/// The knobs that the performance-versus-quality setting moves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tuning {
    /// Fraction of the budget the planner tries to fill.
    pub target_fraction: f64,
    /// Buffer width in patches around refinement requests and around everything that stays
    /// fine.
    pub buffer: u8,
    /// Coarsen threshold divided by refine threshold. Must stay below `2^-p` for an indicator
    /// that scales like `dx^p`, otherwise a patch refined in one regrid is merged in the next.
    pub coarsen_ratio: f64,
    /// Fraction of the buffer crossing time used as regrid interval.
    pub interval_safety: f64,
}

impl Tuning {
    /// `quality = 0` favours speed, `1` favours resolution; values in between interpolate.
    ///
    /// | | 0 | 0.5 | 1 |
    /// | --- | --- | --- | --- |
    /// | target fraction of the budget | 0.50 | 0.70 | 0.90 |
    /// | buffer (patches) | 1 | 1 | 2 |
    /// | coarsen / refine threshold | 0.40 | 0.20 | 0.10 |
    /// | regrid interval / buffer crossing time | 1.0 | 0.75 | 0.5 |
    pub fn from_quality(quality: f64) -> Tuning {
        let q = if quality.is_finite() {
            quality.clamp(0.0, 1.0)
        } else {
            0.5
        };
        Tuning {
            target_fraction: 0.5 + 0.4 * q,
            buffer: if q < 2.0 / 3.0 { 1 } else { 2 },
            coarsen_ratio: 0.4 * 0.25f64.powf(q),
            interval_safety: 1.0 - 0.5 * q,
        }
    }

    pub fn performance() -> Tuning {
        Tuning::from_quality(0.0)
    }

    pub fn balanced() -> Tuning {
        Tuning::from_quality(0.5)
    }

    pub fn quality() -> Tuning {
        Tuning::from_quality(1.0)
    }

    /// Upper bound for the regrid interval, in steps of the level whose patches were flagged:
    /// the number of steps after which a signal moving at `max_speed` cells per step (lattice
    /// units, the same on every level) has crossed `interval_safety` of the buffer. The buffer
    /// is `buffer` patches of the flagged level, 4 cells each.
    pub fn regrid_interval(&self, max_speed: f64) -> u32 {
        if !(max_speed > 0.0) || self.buffer == 0 {
            return 1;
        }
        let width = (PATCH_N * self.buffer as usize) as f64;
        ((self.interval_safety * width / max_speed).floor() as u32).max(1)
    }
}

/// Configuration of [`regrid`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegridConfig {
    /// Finest level that may exist.
    pub max_level: u8,
    /// Regrid only levels `>= min_level`: patches of coarser levels are neither created nor
    /// removed. 1 regrids everything.
    pub min_level: u8,
    pub limits: Limits,
    pub tuning: Tuning,
    /// Indicator values below this never trigger refinement, whatever the budget.
    pub refine_floor: f64,
    /// The search stops when the cell count lies within this fraction below the target.
    pub tolerance: f64,
    /// The previous thresholds are kept while the cell count they give lies within this
    /// fraction below the target.
    pub hold_band: f64,
    /// Exact mesh evaluations the threshold search may spend.
    pub max_evaluations: u32,
    /// Histogram bins (candidate thresholds) over the indicator range.
    pub histogram_bins: u32,
}

impl RegridConfig {
    pub fn new(max_level: u8, limits: Limits, tuning: Tuning) -> RegridConfig {
        RegridConfig {
            max_level,
            min_level: 1,
            limits,
            tuning,
            refine_floor: 0.0,
            tolerance: 0.03,
            hold_band: 0.10,
            max_evaluations: 12,
            histogram_bins: 256,
        }
    }

    fn validate(&self, old: &Topology) -> Result<(), MeshError> {
        self.options().validate(old)?;
        let t = &self.tuning;
        let bad = |what: &str| Err(MeshError::InvalidInput(what.to_string()));
        if !(t.target_fraction > 0.0 && t.target_fraction <= 1.0) {
            return bad("target_fraction must lie in (0, 1]");
        }
        if !(t.coarsen_ratio >= 0.0 && t.coarsen_ratio < 1.0) {
            return bad("coarsen_ratio must lie in [0, 1)");
        }
        if !(self.refine_floor >= 0.0 && self.refine_floor.is_finite()) {
            return bad("refine_floor must be finite and not negative");
        }
        if !(self.tolerance >= 0.0 && self.tolerance < 1.0)
            || !(self.hold_band >= 0.0 && self.hold_band < 1.0)
        {
            return bad("tolerance and hold_band must lie in [0, 1)");
        }
        if self.histogram_bins < 2 || self.max_evaluations < 2 {
            return bad("histogram_bins and max_evaluations must be at least 2");
        }
        Ok(())
    }

    fn options(&self) -> AdaptOptions {
        AdaptOptions {
            max_level: self.max_level,
            min_level: self.min_level,
            buffer: self.tuning.buffer,
        }
    }
}

/// A forced-refinement rule: the level the region of a patch must at least have (0 for no
/// requirement). It is asked about real patches and about parents of sibling groups, so it must
/// answer for any patch key, and a parent must require at least what its children require.
pub type ForcedLevel<'a> = dyn Fn(PatchKey) -> u8 + Sync + 'a;

/// Input of one regrid.
#[derive(Clone, Copy)]
pub struct RegridInput<'a> {
    /// One value per patch of the old topology, indexed by patch index. Only the entries of
    /// real patches are read. Larger means more need for resolution; the caller has already
    /// combined and weighted its sensors.
    pub indicator: &'a [f64],
    /// Forced-refinement rules; the strictest wins.
    pub forced: &'a [&'a ForcedLevel<'a>],
    /// Thresholds of the previous regrid. They are kept while they still fit the target.
    pub previous: Option<Thresholds>,
}

/// Indicator thresholds of one regrid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thresholds {
    /// Real patches at or above this are refined (budget permitting).
    pub refine: f64,
    /// Sibling groups entirely below this may be merged.
    pub coarsen: f64,
}

/// Distribution of the indicator over the real patches.
#[derive(Clone, Debug, PartialEq)]
pub struct Histogram {
    /// Candidate thresholds in increasing order.
    pub edges: Vec<f64>,
    /// `counts[0]`: real patches below `edges[0]`; `counts[j]`: in `edges[j-1]..edges[j]`;
    /// last: at or above the last edge.
    pub counts: Vec<u64>,
}

/// What the planner did.
#[derive(Clone, Debug, PartialEq)]
pub struct RegridStats {
    /// Cells allowed by the cap and the memory.
    pub budget_cells: u64,
    /// `target_fraction * budget_cells`.
    pub target_cells: u64,
    pub cells_before: u64,
    pub cells_after: u64,
    pub counts_after: Counts,
    /// Old real patches that were refined (the buffer and the balance included).
    pub refined: usize,
    /// Sibling groups that were merged.
    pub coarsened_groups: usize,
    /// Exact mesh evaluations spent by the threshold search.
    pub evaluations: u32,
    /// `(refine threshold, cells)` of every evaluation in order.
    pub trace: Vec<(f64, u64)>,
    /// Forced-refinement requirements above this level were ignored to stay within the budget
    /// (`max_level` when nothing was ignored).
    pub forced_level_cap: u8,
    /// The result exceeds the budget: the old mesh already did and one regrid could not shrink
    /// it enough.
    pub over_budget: bool,
    /// The thresholds of the previous regrid were kept.
    pub held_previous: bool,
    /// Nothing changed: the topology is the old one.
    pub unchanged: bool,
    /// Heap bytes the planner held besides the old and the new topology (state bits, leaf
    /// lists and the node tree of the candidate meshes).
    pub workspace_bytes: usize,
    pub histogram: Histogram,
}

/// Result of [`regrid`].
#[derive(Clone, Debug)]
pub struct Regrid {
    pub topology: Topology,
    pub transfer: TransferMap,
    pub thresholds: Thresholds,
    pub stats: RegridStats,
}

/// Candidate thresholds and, for each, the predicted change in real patches.
struct Candidates {
    edges: Vec<f64>,
    /// Non-increasing: `7 * (1 + buffer) * refined(edge) - 7/8 * mergeable(edge)`.
    s: Vec<f64>,
}

struct Planner<'a> {
    old: &'a Topology,
    cfg: &'a RegridConfig,
    ind: &'a [f64],
    engine: Engine<'a>,
    /// Required level per real patch, 0 without forced rules.
    forced_req: Vec<u8>,
    /// Required level of the parent, stored at child 0 of every complete real sibling group.
    parent_req: Option<Vec<u8>>,
    evaluations: u32,
    trace: Vec<(f64, u64)>,
    /// Lowest cell count seen: `(threshold, forced cap, cells)`.
    best_small: Option<(f64, u8, u64)>,
}

impl<'a> Planner<'a> {
    fn coarsen_threshold(&self, theta: f64) -> f64 {
        let ratio = self.cfg.tuning.coarsen_ratio;
        if ratio > 0.0 { theta * ratio } else { 0.0 }
    }

    /// Sets the request bits for one threshold and runs the decision pass.
    fn decide(&mut self, theta: f64, req_cap: u8) {
        let old = self.old;
        let ratio = self.cfg.tuning.coarsen_ratio;
        for l in 0..old.num_levels() {
            let can_refine = self.engine.can_refine(l);
            let can_coarsen = self.engine.can_coarsen(l) && ratio > 0.0;
            for p in old.real_range(l) {
                let p = p as usize;
                let v = self.ind[p];
                let mut s = 0u8;
                if can_refine && (v >= theta || self.forced_req[p].min(req_cap) as usize > l) {
                    s |= SEED;
                }
                // Written as a comparison with theta so that `v / ratio` is the exact
                // threshold at which this request flips (`for_each_flip`).
                if can_coarsen && v / ratio < theta {
                    s |= COK;
                }
                self.engine.st[p] = s;
            }
        }
        self.engine.decide(self.parent_req.as_deref(), req_cap);
    }

    /// Cells of the mesh that threshold `theta` leads to, counted exactly.
    fn eval(&mut self, theta: f64, req_cap: u8) -> Result<u64, MeshError> {
        self.decide(theta, req_cap);
        let cells = self.engine.count()?.cells();
        self.evaluations += 1;
        self.trace.push((theta, cells));
        if self.best_small.is_none_or(|b| cells < b.2) {
            self.best_small = Some((theta, req_cap, cells));
        }
        Ok(cells)
    }

    fn candidates(&self, edges: Vec<f64>) -> Candidates {
        let old = self.old;
        let ratio = self.cfg.tuning.coarsen_ratio;
        let n = edges.len();
        let mut up = vec![0u64; n + 1];
        let mut down = vec![0u64; n + 1];
        for l in 0..old.num_levels() {
            let can_refine = self.engine.can_refine(l);
            let can_coarsen = self.engine.can_coarsen(l) && ratio > 0.0;
            for p in old.real_range(l) {
                let v = self.ind[p as usize];
                if can_refine {
                    // refined at edges[j] for every j below this
                    up[edges.partition_point(|&e| e <= v)] += 1;
                }
                if can_coarsen {
                    // mergeable at edges[j] for every j from this on
                    down[edges.partition_point(|&e| e <= v / ratio)] += 1;
                }
            }
        }
        let gain = 7.0 * (1.0 + self.cfg.tuning.buffer as f64);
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
    /// the target. The model is calibrated on one exact evaluation when there is one.
    fn predict(&self, cand: &Candidates, target: u64, known: Option<(usize, u64)>) -> usize {
        let before = self.old.total_cells() as f64;
        let c = self.old.counts();
        let mut gamma = PATCH_CELLS as f64 * c.patches() as f64 / c.real.max(1) as f64;
        if let Some((j, cells)) = known {
            let g = (cells as f64 - before) / cand.s[j];
            if g.is_finite() && g > 0.0 {
                gamma = g;
            }
        }
        let want = (target as f64 - before) / gamma;
        cand.s
            .partition_point(|&v| v > want)
            .min(cand.edges.len() - 1)
    }

    /// Narrows the bracket `lo` (highest candidate known to exceed the target) / `hi` (lowest
    /// candidate known to fit) by exact evaluations until the two are neighbours, the fitting
    /// one is close enough to the target, or the evaluations are spent.
    #[allow(clippy::type_complexity)]
    fn search(
        &mut self,
        cand: &Candidates,
        target: u64,
        mut lo: Option<(usize, u64)>,
        mut hi: Option<(usize, u64)>,
    ) -> Result<(Option<(usize, u64)>, Option<(usize, u64)>), MeshError> {
        let last = cand.edges.len() - 1;
        let close = ((1.0 - self.cfg.tolerance) * target as f64) as u64;
        let req_cap = self.cfg.max_level;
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
                    // Regula falsi in the predicted-change coordinate; bisection when the same
                    // end moved twice.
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

            let cells = self.eval(cand.edges[j], req_cap)?;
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

    /// Calls `f` with every threshold at which the request of one real patch flips: its
    /// indicator (refined at or below it) and its indicator over the coarsen ratio (mergeable
    /// above it).
    fn for_each_flip(&self, mut f: impl FnMut(f64)) {
        let old = self.old;
        let ratio = self.cfg.tuning.coarsen_ratio;
        for l in 0..old.num_levels() {
            let can_refine = self.engine.can_refine(l);
            let can_coarsen = self.engine.can_coarsen(l) && ratio > 0.0;
            for p in old.real_range(l) {
                let v = self.ind[p as usize];
                if can_refine {
                    f(v);
                }
                if can_coarsen {
                    f(v / ratio);
                }
            }
        }
    }

    /// The thresholds strictly between `lo` and `hi` at which some request flips, sorted.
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

    /// The largest threshold below `theta` at which some request flips.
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

/// Plans one regrid.
///
/// The refine threshold is the lowest candidate whose mesh, counted exactly with its ghost and
/// covered layers, stays within `target_fraction` of the budget, but never below
/// `refine_floor`. The coarsen threshold is `coarsen_ratio` times the refine threshold. Forced
/// refinement comes on top of the indicator and is only limited by the hard budget: when it
/// alone does not fit, the finest forced levels are dropped first. The result never exceeds
/// the budget unless the old topology already did and one regrid cannot shrink it enough
/// (`stats.over_budget`).
pub fn regrid(
    old: &Topology,
    cfg: &RegridConfig,
    input: &RegridInput<'_>,
) -> Result<Regrid, MeshError> {
    plan(old, cfg, input, Vec::new(), 0)
}

/// [`regrid`] with wall bands. The patches of a band keep their level whatever the indicator,
/// the forced rules, the buffer and the 2:1 balance ask for, and they are never given up for
/// the budget: when the budget cannot hold [`Bands::base`], the call fails with
/// [`MeshError::BandBudget`], which says how many cells the bands need. When the bands fit but
/// the ordinary forced rules on top of them do not, the forced rules are dropped as in
/// [`regrid`], finest level first, and the bands stay.
///
/// `old` must hold the bands and the absent positions of `bands`; otherwise the call fails
/// with [`MeshError::BandMismatch`] and nothing is changed. That is also what happens when
/// the rules were changed and the bands rebuilt between two calls: a solid does not move in
/// its frame, so a mesh is tied to the bands it was started from.
pub fn regrid_pinned(
    old: &Topology,
    cfg: &RegridConfig,
    input: &RegridInput<'_>,
    bands: &Bands,
) -> Result<Regrid, MeshError> {
    let lock = bands.locks(old)?;
    plan(old, cfg, input, lock, bands.min_cells())
}

/// `lock` holds the `Engine::lock` values (empty without bands); `band_cells` is what the
/// bands cost at least.
fn plan(
    old: &Topology,
    cfg: &RegridConfig,
    input: &RegridInput<'_>,
    lock: Vec<u8>,
    band_cells: u64,
) -> Result<Regrid, MeshError> {
    cfg.validate(old)?;
    let np = old.num_patches();
    if input.indicator.len() != np {
        return Err(MeshError::InvalidInput(format!(
            "indicator has {} entries for {} patches",
            input.indicator.len(),
            np
        )));
    }
    let budget = cfg.limits.budget_cells();
    if band_cells > budget {
        return Err(MeshError::BandBudget {
            needed_cells: band_cells,
            budget_cells: budget,
        });
    }
    let nl = old.num_levels();
    for l in 0..nl {
        for p in old.real_range(l) {
            let v = input.indicator[p as usize];
            if !v.is_finite() {
                return Err(MeshError::InvalidInput(format!(
                    "indicator of patch {p} is {v}; it must be finite"
                )));
            }
        }
    }
    // A band patch asks for nothing: its indicator must not steer the thresholds.
    let masked: Vec<f64>;
    let ind: &[f64] = if lock.is_empty() {
        input.indicator
    } else {
        masked = input
            .indicator
            .iter()
            .zip(&lock)
            .map(|(&v, &k)| if k == LOCK_BAND { 0.0 } else { v })
            .collect();
        &masked
    };
    let mut max_ind = 0.0f64;
    let mut min_pos = f64::INFINITY;
    for l in 0..nl {
        for p in old.real_range(l) {
            let v = ind[p as usize];
            max_ind = max_ind.max(v);
            if v > 0.0 {
                min_pos = min_pos.min(v);
            }
        }
    }

    let target = ((cfg.tuning.target_fraction * budget as f64) as u64).min(budget);
    let cells_before = old.total_cells();

    let mut engine = Engine::new(old, cfg.options());
    engine.lock = lock;
    let mut forced_req = vec![0u8; np];
    let mut parent_req = None;
    if !input.forced.is_empty() {
        let rules = input.forced;
        let required = |key: PatchKey| rules.iter().map(|f| f(key)).max().unwrap_or(0);
        let mut preq = vec![0u8; np];
        for l in 0..nl {
            let r = old.real_range(l);
            let keys = &old.morton()[r.start as usize..r.end as usize];
            par::chunks_mut(
                &mut forced_req[r.start as usize..r.end as usize],
                1,
                |first, out| {
                    for (j, q) in out.iter_mut().enumerate() {
                        *q = required(PatchKey::from_morton(l as u8, keys[first + j]));
                    }
                },
            );
            if l == 0 {
                continue;
            }
            par::chunks_mut(
                &mut preq[r.start as usize..r.end as usize],
                1,
                |first, out| {
                    for (j, q) in out.iter_mut().enumerate() {
                        let i = first + j;
                        let m = keys[i];
                        if m & 7 == 0 && i + 7 < keys.len() && keys[i + 7] == m + 7 {
                            *q = required(PatchKey::from_morton(l as u8 - 1, m >> 3));
                        }
                    }
                },
            );
        }
        parent_req = Some(preq);
    }

    let mut pl = Planner {
        old,
        cfg,
        ind,
        engine,
        forced_req,
        parent_req,
        evaluations: 0,
        trace: Vec::new(),
        best_small: None,
    };

    // Candidate thresholds: logarithmic from the lowest threshold that may refine up to the
    // value above which nothing is refined and everything may be merged.
    let ratio = cfg.tuning.coarsen_ratio;
    let bins = cfg.histogram_bins as usize;
    let theta_min = if max_ind > 0.0 {
        cfg.refine_floor.max(min_pos.max(max_ind * 1e-12))
    } else {
        cfg.refine_floor.max(f64::MIN_POSITIVE)
    };
    let theta_max = if ratio > 0.0 {
        max_ind / ratio
    } else {
        max_ind
    } * (1.0 + 1e-9);
    let mut edges = log_edges(theta_min, theta_max.max(theta_min), bins);
    // The previous threshold becomes a candidate, and so does the next threshold below it at
    // which anything changes: when the previous one still fits and that one does not, the
    // previous threshold is still the answer and two evaluations settle it.
    let previous = input
        .previous
        .map(|t| t.refine)
        .filter(|t| t.is_finite() && *t > theta_min && *t < theta_max);
    if let Some(t) = previous {
        let below = pl.next_flip_below(t).filter(|b| *b > theta_min);
        let keep_from = below.unwrap_or(theta_min);
        edges.retain(|&e| e <= keep_from || e >= t);
        for v in [below, Some(t)].into_iter().flatten() {
            let at = edges.partition_point(|&e| e < v);
            if edges.get(at) != Some(&v) {
                edges.insert(at, v);
            }
        }
    }
    let mut cand = pl.candidates(edges);
    let histogram = {
        let mut counts = vec![0u64; cand.edges.len() + 1];
        for l in 0..nl {
            for p in old.real_range(l) {
                counts[cand.edges.partition_point(|&e| e <= ind[p as usize])] += 1;
            }
        }
        Histogram {
            edges: cand.edges.clone(),
            counts,
        }
    };

    // Search.
    let hold = ((1.0 - cfg.hold_band) * target as f64) as u64;
    let close = ((1.0 - cfg.tolerance) * target as f64) as u64;
    let mut held_previous = false;
    let mut settled = false;
    let mut lo = None;
    let mut hi = None;
    if let Some(t) = previous {
        let j = cand.edges.partition_point(|&e| e < t);
        let cells = pl.eval(cand.edges[j], cfg.max_level)?;
        if cells > target {
            lo = Some((j, cells));
        } else {
            hi = Some((j, cells));
            if cells >= hold {
                held_previous = true;
                settled = true;
            } else {
                // Candidate j - 1 is the next flip below (or the floor).
                let cells_below = pl.eval(cand.edges[j - 1], cfg.max_level)?;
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
        (lo, hi) = pl.search(&cand, target, lo, hi)?;
        // The bracket closed on two neighbouring histogram edges but the fitting one is still
        // far below the target: continue on the exact values between them, where every
        // candidate changes the request of at least one patch.
        if let (Some((lj, ln)), Some((hj, hn))) = (lo, hi)
            && hj == lj + 1
            && hn < close
            && pl.evaluations < cfg.max_evaluations
        {
            let (a, b) = (cand.edges[lj], cand.edges[hj]);
            let inner = pl.flips_between(a, b);
            if !inner.is_empty() {
                let mut fine = Vec::with_capacity(inner.len() + 2);
                fine.push(a);
                fine.extend(inner);
                fine.push(b);
                cand = pl.candidates(fine);
                let n = cand.edges.len();
                (lo, hi) = pl.search(&cand, target, Some((0, ln)), Some((n - 1, hn)))?;
            }
        }
    }
    // Only the fitting end of the bracket is used from here on.
    let _ = lo;

    // Choice. A candidate that fits the target wins. Otherwise forced refinement or the old
    // mesh itself exceeds the target, and the smallest mesh seen is taken as long as it fits
    // the hard budget.
    let mut req_cap = cfg.max_level;
    let mut over_budget = false;
    let mut choice: Option<(f64, u8, u64)> = hi.map(|(j, n)| (cand.edges[j], req_cap, n));
    if choice.is_none() {
        let top = *cand.edges.last().unwrap_or(&theta_max);
        if !pl.trace.iter().any(|&(t, _)| t == top) {
            pl.eval(top, req_cap)?;
        }
        choice = pl.best_small.filter(|b| b.2 <= budget);
        if choice.is_none() {
            // Even without indicator refinement the budget is exceeded: drop forced levels,
            // finest first.
            while req_cap > 0 && choice.is_none() {
                req_cap -= 1;
                let cells = pl.eval(top, req_cap)?;
                if cells <= budget {
                    choice = Some((top, req_cap, cells));
                }
            }
        }
        if choice.is_none() && cells_before > budget {
            over_budget = true;
            choice = pl.best_small.filter(|b| b.2 < cells_before);
        }
    }

    let stats_base = |pl: &Planner<'_>| RegridStats {
        budget_cells: budget,
        target_cells: target,
        cells_before,
        cells_after: cells_before,
        counts_after: old.counts(),
        refined: 0,
        coarsened_groups: 0,
        evaluations: pl.evaluations,
        trace: pl.trace.clone(),
        forced_level_cap: req_cap,
        over_budget,
        held_previous,
        unchanged: true,
        workspace_bytes: pl.engine.memory_bytes(),
        histogram: histogram.clone(),
    };

    let Some((theta, cap, _)) = choice else {
        // Nothing evaluated fits: keep the old mesh.
        let theta = input.previous.map_or(f64::INFINITY, |t| t.refine);
        let stats = stats_base(&pl);
        return Ok(Regrid {
            topology: old.clone(),
            transfer: TransferMap::identity(old),
            thresholds: Thresholds {
                refine: theta,
                coarsen: pl.coarsen_threshold(theta),
            },
            stats,
        });
    };

    pl.decide(theta, cap);
    let (topology, transfer) = pl.engine.finish()?;
    let mut stats = stats_base(&pl);
    stats.forced_level_cap = cap;
    stats.cells_after = topology.total_cells();
    stats.counts_after = topology.counts();
    stats.refined = pl.engine.n_refine;
    stats.coarsened_groups = pl.engine.n_groups;
    stats.unchanged = transfer.is_identity();
    stats.over_budget = stats.cells_after > budget;
    Ok(Regrid {
        topology,
        transfer,
        thresholds: Thresholds {
            refine: theta,
            coarsen: pl.coarsen_threshold(theta),
        },
        stats,
    })
}

/// Refines a topology until every patch meets the forced rules, as far as `cfg` allows, with
/// no indicator (nothing is refined for other reasons and nothing is merged). Used to build
/// the initial mesh and static multi-level meshes.
pub fn refine_to_rules(
    start: &Topology,
    cfg: &RegridConfig,
    forced: &[&ForcedLevel<'_>],
) -> Result<Topology, MeshError> {
    refine_to(start, cfg, forced, None)
}

/// [`refine_to_rules`] with wall bands, which stay as they are. `start` is [`Bands::base`] or
/// a mesh that descends from it.
pub fn refine_to_rules_pinned(
    start: &Topology,
    cfg: &RegridConfig,
    forced: &[&ForcedLevel<'_>],
    bands: &Bands,
) -> Result<Topology, MeshError> {
    refine_to(start, cfg, forced, Some(bands))
}

fn refine_to(
    start: &Topology,
    cfg: &RegridConfig,
    forced: &[&ForcedLevel<'_>],
    bands: Option<&Bands>,
) -> Result<Topology, MeshError> {
    let mut cfg = *cfg;
    cfg.tuning.coarsen_ratio = 0.0;
    let mut topo = start.clone();
    for _ in 0..=cfg.max_level as usize + 1 {
        let indicator = vec![0.0f64; topo.num_patches()];
        let input = RegridInput {
            indicator: &indicator,
            forced,
            previous: None,
        };
        let out = match bands {
            Some(b) => regrid_pinned(&topo, &cfg, &input, b)?,
            None => regrid(&topo, &cfg, &input)?,
        };
        if out.stats.unchanged {
            break;
        }
        topo = out.topology;
    }
    Ok(topo)
}
