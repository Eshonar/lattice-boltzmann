//! The threshold search of a regrid (`docs/spec/amr_pool.md` 6.8 and 12.5): with the flow
//! indicator alone it picks the thresholds, the counts and the mesh of `lbm_mesh::regrid`
//! regrid after regrid; the acoustic demand goes first and, when it does not fit, is thinned
//! out to the smallest acoustic threshold that fits; the indicator of the pool's own fields
//! drives it; and the CPU with several splits and the GPU give the same plan and marks.

use lbm_mesh::{
    AdaptOptions, Bands, Domain, Limits, MeshError, PatchKey, Pinned, Regrid, RegridConfig, RegridInput,
    Thresholds, Topology, Tuning, adapt, regrid, regrid_pinned,
};
use lbm_pool::data_move::{GpuSlotFields, SlotFields};
use lbm_pool::indicator::{IndicatorParams, PatchIndicator};
use lbm_pool::plan::{self, IndicatorRecord, Plan, PlanArgs, PlanConfig, PlanExec, PlanThresholds, no_request};
use lbm_pool::tree::{
    self, DecideOptions, Derived, Forest, Pool, Snapshot, TreeBox, TreeExec, derive, finish, load, morton_decode,
    restructure, snapshot,
};
use lbm_pool::{CpuTree, GpuTree, Split};

const CELLS: usize = 64;

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn chance(&mut self, p: f64) -> bool {
        self.uniform() < p
    }
}

fn gpu_present() -> bool {
    lbm_kernels::gpu_count().unwrap_or(0) >= 1
}

fn random_mesh(n0: [u32; 3], periodic: [bool; 3], seed: u64, rounds: usize, p: f64) -> Topology {
    let domain = Domain::new(n0, periodic).unwrap();
    let mut t = Topology::uniform(domain).unwrap();
    let mut rng = Rng(seed);
    let opts = AdaptOptions {
        max_level: rounds as u8,
        min_level: 1,
        buffer: 1,
    };
    for _ in 0..rounds {
        let np = t.num_patches();
        let refine: Vec<bool> = (0..np).map(|_| rng.chance(p)).collect();
        t = adapt(&t, &opts, &refine, &vec![false; np]).unwrap().topology;
    }
    t
}

/// A box with a ball cut out: a wall band on `level` and absent positions inside.
fn ball_bands(n: u32, periodic: bool, c: [f64; 3], r: f64, level: u8) -> Bands {
    let range = move |k: PatchKey| -> (f64, f64) {
        let (lo, hi) = k.unit_box();
        let (mut near, mut far) = (0.0f64, 0.0f64);
        for a in 0..3 {
            near += (lo[a] - c[a]).max(c[a] - hi[a]).max(0.0).powi(2);
            far += (c[a] - lo[a]).abs().max((c[a] - hi[a]).abs()).powi(2);
        }
        (near.sqrt(), far.sqrt())
    };
    let touches = move |k: PatchKey| {
        let (near, far) = range(k);
        near <= r && r <= far
    };
    let absent = move |k: PatchKey| range(k).1 < r;
    let walls = [Pinned {
        level,
        margin: 2,
        solid_margin: 1,
        touches: &touches,
        absent: Some(&absent),
    }];
    let domain = Domain::new([n, n, n], [periodic; 3]).unwrap();
    Bands::build(domain, &walls).unwrap()
}

fn forest_of(t: &Topology) -> Forest {
    let d = t.domain();
    let mut leaves: Vec<Vec<u64>> = vec![Vec::new(); t.num_levels()];
    for k in t.leaves() {
        leaves[k.level as usize].push(k.morton());
    }
    for l in &mut leaves {
        l.sort_unstable();
    }
    let holes: Vec<Vec<u64>> = (0..t.num_levels()).map(|l| t.hole_codes(l).to_vec()).collect();
    let tbox = TreeBox {
        n0: d.n0,
        periodic: d.periodic,
    };
    Forest::from_leaves(tbox, &leaves, &holes).unwrap()
}

/// The locks of the bands for the real patches of `t` (lbm-mesh bands.rs `locks`).
fn locks_of(t: &Topology, b: &Bands) -> Vec<u8> {
    let mut lock = vec![0u8; t.num_patches()];
    for l in 0..t.num_levels().min(b.num_levels()) {
        let band = b.band(l);
        for p in t.real_range(l) {
            if band.binary_search(&t.morton()[p as usize]).is_ok() {
                lock[p as usize] = tree::LOCK_BAND;
            }
        }
    }
    let base = b.base();
    for l in 1..t.num_levels().min(base.num_levels()) {
        let r = base.real_range(l);
        let c = &base.morton()[r.start as usize..r.end as usize];
        for p in t.real_range(l) {
            if lock[p as usize] == 0 && c.binary_search(&t.morton()[p as usize]).is_ok() {
                lock[p as usize] = tree::LOCK_NEXT;
            }
        }
    }
    lock
}

/// A tree on one device with the trial tree its search counts on.
struct Dev<E: PlanExec> {
    ex: E,
    trial: E,
    tbox: TreeBox,
    d: Derived,
}

impl<E: PlanExec> Dev<E> {
    fn new(mut ex: E, trial: E, f: &Forest) -> Self {
        load(&mut ex, f).unwrap();
        let d = derive(&mut ex, &f.tbox).unwrap();
        Dev {
            ex,
            trial,
            tbox: f.tbox,
            d,
        }
    }

    fn snapshot(&mut self) -> Snapshot {
        snapshot(&mut self.ex, &self.d).unwrap()
    }

    /// Locks per patch of the patch list (real patches only).
    fn set_locks(&mut self, lock: &[u8]) {
        let s = self.snapshot();
        let g = self.ex.hwm(Pool::Groups).unwrap();
        let mut n = self.ex.get_groups(0, g).unwrap();
        n.lock.iter_mut().for_each(|v| *v = 0);
        for l in 0..self.d.n_levels() {
            let r = self.d.ranges[l];
            for k in r[0]..r[1] {
                n.lock[s.patches[k as usize] as usize] = lock[k as usize];
            }
        }
        self.ex.put_groups(&n, 0).unwrap();
    }

    fn values(&self, v: &[PatchIndicator]) -> E::Values {
        let mut out = self.ex.new_values(v.len() as u64).unwrap();
        self.ex.write_values(&mut out, 0, v).unwrap();
        out
    }

    /// One plan and the change it marks (no data). Returns the plan, the marks of the old tree
    /// and the snapshot after the change.
    fn step(
        &mut self,
        v: &[PatchIndicator],
        lock: Option<&[u8]>,
        cfg: &PlanConfig,
        previous: Option<PlanThresholds>,
    ) -> (Plan, Vec<u8>, Snapshot) {
        if let Some(l) = lock {
            self.set_locks(l);
        }
        let mut values = self.values(v);
        let p = plan::plan(&mut self.ex, &mut self.trial, &self.tbox, &self.d, &mut values, cfg, previous).unwrap();
        let g = self.ex.hwm(Pool::Groups).unwrap();
        let marks = self.ex.get_groups(0, g).unwrap().mark;
        restructure(&mut self.ex).unwrap();
        self.d = derive(&mut self.ex, &self.tbox).unwrap();
        finish(&mut self.ex).unwrap();
        let s = self.snapshot();
        (p, marks, s)
    }

    /// Cells of the mesh that `(theta, acoustic)` lead to, counted on the trial tree.
    fn count(&mut self, v: &E::Values, cfg: &PlanConfig, theta: f64, acoustic: f64) -> u64 {
        self.trial.copy_nodes_from(&self.ex).unwrap();
        let n = self.d.n_patches();
        let a = PlanArgs {
            theta,
            ratio: cfg.coarsen_ratio,
            acoustic,
            flow_level: i32::from(cfg.flow_level.min(cfg.decide.max_level)),
            reserved: 0,
        };
        self.trial.plan_seed(v, 0, n, &a).unwrap();
        tree::decide(&mut self.trial, &self.d, &cfg.decide).unwrap();
        restructure(&mut self.trial).unwrap();
        tree::count_patches(&mut self.trial, &self.tbox).unwrap() * CELLS as u64
    }
}

fn cpu_dev(f: &Forest, split: Split) -> Dev<CpuTree> {
    Dev::new(
        CpuTree::new(f.nodes.groups(), 1, split).unwrap(),
        CpuTree::new(1, 1, split).unwrap(),
        f,
    )
}

fn gpu_dev(f: &Forest) -> Dev<GpuTree> {
    Dev::new(GpuTree::new(0, f.nodes.groups(), 1).unwrap(), GpuTree::new(0, 1, 1).unwrap(), f)
}

/// One device's tree behind a trait object, so that one driver runs every device.
trait Runner {
    fn step_v(
        &mut self,
        v: &[PatchIndicator],
        lock: &[u8],
        cfg: &PlanConfig,
        previous: Option<PlanThresholds>,
    ) -> (Plan, Vec<u8>, Snapshot);
    /// Cells for (theta infinite, `acoustic`) with the locks set.
    fn count_v(&mut self, v: &[PatchIndicator], lock: &[u8], cfg: &PlanConfig, acoustic: f64) -> u64;
}

impl<E: PlanExec> Runner for Dev<E> {
    fn step_v(
        &mut self,
        v: &[PatchIndicator],
        lock: &[u8],
        cfg: &PlanConfig,
        previous: Option<PlanThresholds>,
    ) -> (Plan, Vec<u8>, Snapshot) {
        self.step(v, Some(lock), cfg, previous)
    }

    fn count_v(&mut self, v: &[PatchIndicator], lock: &[u8], cfg: &PlanConfig, acoustic: f64) -> u64 {
        self.set_locks(lock);
        let vals = self.values(v);
        self.count(&vals, cfg, f64::INFINITY, acoustic)
    }
}

/// The snapshot's patch list is the topology's.
fn assert_mesh(s: &Snapshot, t: &Topology, name: &str) {
    let d = &s.derived;
    assert_eq!(d.n_levels(), t.num_levels(), "{name}: levels");
    for l in 0..t.num_levels() {
        let r = t.level_range(l);
        let want = [
            r.start as u64,
            t.real_range(l).end as u64,
            t.ghost_range(l).end as u64,
            r.end as u64,
        ];
        assert_eq!(d.ranges[l], want, "{name}: ranges of level {l}");
    }
    for k in 0..t.num_patches() {
        assert_eq!(s.nodes.key[s.patches[k] as usize], t.morton()[k], "{name}: Morton code of patch {k}");
    }
}

fn flow_values(t: &Topology, rng: &mut Rng) -> (Vec<f64>, Vec<PatchIndicator>) {
    let np = t.num_patches();
    let mut ind = vec![0.0f64; np];
    let mut v = vec![no_request(); np];
    for l in 0..t.num_levels() {
        for p in t.real_range(l) {
            let x = if rng.chance(0.1) { 0.0 } else { 10f64.powf(-4.0 * rng.uniform()) };
            ind[p as usize] = x;
            v[p as usize].eta = x;
        }
    }
    (ind, v)
}

fn mesh_config(max_level: u8, budget: u64) -> RegridConfig {
    let tuning = Tuning {
        target_fraction: 0.7,
        buffer: 1,
        coarsen_ratio: 0.2,
        interval_safety: 0.75,
    };
    RegridConfig::new(max_level, Limits::cells(budget), tuning)
}

fn plan_config(r: &RegridConfig, locked: bool) -> PlanConfig {
    PlanConfig {
        decide: DecideOptions {
            max_level: r.max_level,
            min_level: r.min_level,
            buffer: r.tuning.buffer,
            locked,
        },
        budget_cells: r.limits.budget_cells(),
        target_fraction: r.tuning.target_fraction,
        coarsen_ratio: r.tuning.coarsen_ratio,
        refine_floor: r.refine_floor,
        flow_level: r.max_level,
        tolerance: r.tolerance,
        hold_band: r.hold_band,
        max_evaluations: r.max_evaluations,
        histogram_bins: r.histogram_bins,
    }
}

/// The plan, its marks and the new mesh are those of the lbm-mesh regrid `want`.
fn check_plan(rname: &str, p: &Plan, s: &Snapshot, want: &Regrid, banded: bool) {
    let st = &want.stats;
    println!(
        "{rname}: threshold {:.4e}, {} counts, cells {} -> {}, refined {} merged {}{}{}",
        p.thresholds.refine,
        p.trace.len(),
        p.cells_before,
        p.cells_after,
        p.decided.refined,
        p.decided.merged,
        if p.held_previous { ", held" } else { "" },
        if p.over_budget { ", over budget" } else { "" },
    );
    assert_eq!(p.acoustic_evaluations, 0, "{rname}: acoustic counts");
    assert_eq!(p.thresholds.refine.to_bits(), want.thresholds.refine.to_bits(), "{rname}: refine threshold");
    assert_eq!(p.thresholds.coarsen.to_bits(), want.thresholds.coarsen.to_bits(), "{rname}: coarsen threshold");
    assert_eq!(p.thresholds.acoustic, 1.0, "{rname}: acoustic threshold");
    assert_eq!(p.histogram.edges, st.histogram.edges, "{rname}: histogram edges");
    assert_eq!(p.histogram.counts, st.histogram.counts, "{rname}: histogram counts");
    assert_eq!(p.held_previous, st.held_previous, "{rname}: held");
    // lbm-mesh may count the top threshold again while it drops forced levels, which the pool
    // does not have.
    let got: Vec<(f64, u64)> = p.trace.iter().map(|e| (e.refine, e.cells)).collect();
    assert!(st.trace.len() >= got.len(), "{rname}: {} counts, lbm-mesh {}", got.len(), st.trace.len());
    assert_eq!(got[..], st.trace[..got.len()], "{rname}: counts");
    let top = *st.histogram.edges.last().unwrap();
    assert!(st.trace[got.len()..].iter().all(|e| e.0 == top), "{rname}: extra counts of lbm-mesh");
    assert_eq!(p.cells_before, st.cells_before, "{rname}: cells before");
    assert_eq!(p.cells_after, st.cells_after, "{rname}: cells after");
    assert_eq!(p.over_budget, st.over_budget, "{rname}: over budget");
    assert_eq!(p.decided.refined as usize, st.refined, "{rname}: refined leaves");
    assert_eq!(p.decided.merged as usize, st.coarsened_groups, "{rname}: merged groups");
    assert_eq!(p.unchanged(), st.unchanged, "{rname}: unchanged");
    assert_mesh(s, &want.topology, rname);
    if banded {
        assert!(p.band_patches > 0, "{rname}: no band patch masked");
    }
}

/// With the flow indicator alone (no acoustic demand), regrid after regrid: the thresholds,
/// the exact counts in order, the histogram, the refined leaves and merged groups and the new
/// mesh are those of `lbm_mesh::regrid` (with bands: `regrid_pinned`). Each regrid is also
/// done again from the same mesh and values with the thresholds it chose as the previous
/// ones, which takes the hold path.
#[test]
fn flow_search_follows_lbm_mesh_regrid() {
    let cases: Vec<(String, Topology, Option<Bands>, u8)> = vec![
        (
            "random 3 levels, 4x3x2 periodic in x".into(),
            random_mesh([4, 3, 2], [true, false, false], 4, 3, 0.08),
            None,
            4,
        ),
        ("random 2 levels, 3x3x2 closed".into(), random_mesh([3, 3, 2], [false; 3], 3, 2, 0.15), None, 3),
        {
            let b = ball_bands(4, false, [2.1, 1.9, 2.2], 1.2, 2);
            ("ball, level 2".into(), b.base().clone(), Some(b), 3)
        },
    ];
    let factors = [4.0, 1.3, 1.0, 2.0, 0.9];
    let (mut held, mut repeats) = (0, 0);
    for (name, start, bands, max_level) in cases {
        let f = forest_of(&start);
        let mut dev = cpu_dev(&f, Split::serial());
        let mut t = start.clone();
        let mut rng = Rng(7 + max_level as u64);
        let mut prev_mesh: Option<Thresholds> = None;
        let mut prev_pool: Option<PlanThresholds> = None;
        for (r, &factor) in factors.iter().enumerate() {
            let rname = format!("{name}, regrid {r}");
            let budget = (t.total_cells() as f64 * factor) as u64;
            let mcfg = mesh_config(max_level, budget);
            let (ind, v) = flow_values(&t, &mut rng);
            let mesh_regrid = |previous: Option<Thresholds>| {
                let input = RegridInput {
                    indicator: &ind,
                    forced: &[],
                    previous,
                };
                match &bands {
                    Some(b) => regrid_pinned(&t, &mcfg, &input, b),
                    None => regrid(&t, &mcfg, &input),
                }
            };
            let want = match mesh_regrid(prev_mesh) {
                Ok(w) => w,
                Err(MeshError::BandBudget { .. }) => {
                    println!("{rname}: the bands exceed the budget, skipped");
                    continue;
                }
                Err(e) => panic!("{rname}: {e}"),
            };
            let lock = bands.as_ref().map(|b| locks_of(&t, b));
            let pcfg = plan_config(&mcfg, bands.is_some());
            let (p, _, s) = dev.step(&v, lock.as_deref(), &pcfg, prev_pool);
            check_plan(&rname, &p, &s, &want, bands.is_some());

            // Again from the same mesh and values, the chosen thresholds as the previous ones.
            let again = mesh_regrid(Some(want.thresholds)).unwrap();
            let mut fresh = cpu_dev(&forest_of(&t), Split::serial());
            let (p2, _, s2) = fresh.step(&v, lock.as_deref(), &pcfg, Some(p.thresholds));
            check_plan(&format!("{rname}, again"), &p2, &s2, &again, bands.is_some());
            held += p2.held_previous as u32;
            repeats += 1;

            t = want.topology;
            prev_mesh = Some(want.thresholds);
            prev_pool = Some(p.thresholds);
        }
    }
    println!("held the previous threshold in {held} of {repeats} repeats");
    assert!(held > 0, "the hold path never ran");
}

/// Values with an acoustic demand in a slab of x: d2 in (1, 9) refines, d2 = 0.5 keeps the
/// level next to it; a weak flow indicator elsewhere.
fn acoustic_values(t: &Topology, rng: &mut Rng) -> Vec<PatchIndicator> {
    let mut v = vec![no_request(); t.num_patches()];
    let n0 = t.domain().n0[0] as f64;
    for l in 0..t.num_levels() {
        for p in t.real_range(l) {
            let k = PatchKey::from_morton(l as u8, t.morton()[p as usize]);
            let (lo, hi) = k.unit_box();
            let x = 0.5 * (lo[0] + hi[0]) / n0;
            let e = &mut v[p as usize];
            e.eta = 1e-3 * rng.uniform();
            if (0.3..0.5).contains(&x) {
                e.d2 = 1.0 + 8.0 * rng.uniform();
                e.j = 1;
            } else if (0.5..0.6).contains(&x) {
                e.d2 = 0.5;
                e.j = 0;
            }
            e.shock = rng.chance(0.05) as i32;
        }
    }
    v
}

/// The acoustic demand goes first: when it fits, every patch it refines is marked and none it
/// keeps is merged, with no flow refinement on top (the floor); when it does not, the search
/// takes the smallest acoustic threshold whose mesh fits, and the next smaller flip does not.
#[test]
fn acoustic_demand_goes_first() {
    let t = random_mesh([4, 4, 2], [true; 3], 21, 2, 0.15);
    let f = forest_of(&t);
    let mut rng = Rng(99);
    let v = acoustic_values(&t, &mut rng);
    let opts = DecideOptions {
        max_level: 3,
        min_level: 1,
        buffer: 1,
        locked: false,
    };
    let mut cfg = PlanConfig::new(opts, u64::MAX / 4);
    cfg.refine_floor = 1.0;

    // (a) everything fits.
    let mut dev = cpu_dev(&f, Split::serial());
    let s0 = dev.snapshot();
    let (p, marks, _) = dev.step(&v, None, &cfg, None);
    println!(
        "fits: acoustic threshold {}, {} counts, refined {} merged {}",
        p.thresholds.acoustic,
        p.trace.len(),
        p.decided.refined,
        p.decided.merged
    );
    assert_eq!(p.thresholds.acoustic, 1.0);
    assert!(!p.acoustic_reduced);
    assert_eq!(p.acoustic_evaluations, 1);
    assert_eq!(p.thresholds.cells_per_wave(16.0), 16.0);
    let (mut seeds, mut kept) = (0, 0);
    for l in 0..t.num_levels() {
        for k in t.real_range(l) {
            let node = s0.patches[k as usize] as usize;
            let e = &v[k as usize];
            if e.d2 > 1.0 && l < 3 {
                assert_eq!(marks[node], tree::MARK_REFINE, "patch {k} (level {l}, d2 {}) not refined", e.d2);
                seeds += 1;
            }
            if 4.0 * e.d2 > 1.0 && l > 0 {
                let parent = s0.nodes.parent[node / 8];
                assert!(parent >= 0 && marks[parent as usize] != tree::MARK_MERGE, "patch {k} kept, but merged");
                kept += 1;
            }
        }
    }
    assert!(seeds > 0 && kept > 0, "{seeds} seeds, {kept} kept");
    assert!(p.decided.merged > 0, "nothing merged outside the demand");

    // (b) the target lies between the mesh of the whole demand and the mesh without it.
    let mut dev = cpu_dev(&f, Split::serial());
    let vals = dev.values(&v);
    let all = dev.count(&vals, &cfg, f64::INFINITY, 1.0);
    let none = dev.count(&vals, &cfg, f64::INFINITY, 1e9);
    assert!(all > none, "the demand costs nothing: {all} cells, {none} without");
    let target = (all + none) / 2;
    cfg.budget_cells = (target as f64 / cfg.target_fraction).ceil() as u64;
    let target = ((cfg.target_fraction * cfg.budget_cells as f64) as u64).min(cfg.budget_cells);
    cfg.max_evaluations = 64;
    let s0 = dev.snapshot();
    let (p, _, _) = dev.step(&v, None, &cfg, None);
    let a = p.thresholds.acoustic;
    println!(
        "thinned: target {target} between {none} and {all}; acoustic threshold {a} (N_eff {:.3}), {} acoustic counts, cells {}",
        p.thresholds.cells_per_wave(16.0),
        p.acoustic_evaluations,
        p.cells_after
    );
    assert!(p.acoustic_reduced && a > 1.0);
    assert!(p.cells_after <= target, "{} cells over the target {target}", p.cells_after);
    // The flip just below a exceeds the target: a is the smallest that fits.
    let mut flips = vec![1.0f64];
    for l in 0..t.num_levels() {
        for k in t.real_range(l) {
            let d2 = v[k as usize].d2;
            if l < 3 {
                flips.push(d2);
            }
            if l >= 1 {
                flips.push(4.0 * d2);
            }
        }
    }
    let below = flips.iter().copied().filter(|&x| x < a).fold(f64::NEG_INFINITY, f64::max);
    let mut check = cpu_dev(&f, Split::serial());
    let cv = check.values(&v);
    assert_eq!(check.snapshot().patches, s0.patches);
    assert!(check.count(&cv, &cfg, f64::INFINITY, a) <= target, "the chosen threshold does not fit");
    assert!(
        check.count(&cv, &cfg, f64::INFINITY, below) > target,
        "the flip {below} below the chosen {a} fits too"
    );
}

type Round = (Plan, Vec<u8>, Derived, Vec<u64>);

/// Two regrids of the banded ball mesh on one device. The budgets put the target halfway
/// between the mesh of the whole acoustic demand and the mesh without it; they are worked out
/// on the first device run and reused by the others.
fn agree_run(dev: &mut dyn Runner, t0: &Topology, b: &Bands, opts: DecideOptions, budgets: &mut Vec<u64>) -> Vec<Round> {
    let mut t = t0.clone();
    let mut rng = Rng(5);
    let mut prev = None;
    let mut out = Vec::new();
    for round in 0..2 {
        let mut v = acoustic_values(&t, &mut rng);
        for e in &mut v {
            e.eta = if rng.chance(0.1) { 0.0 } else { 10f64.powf(-3.0 * rng.uniform()) };
        }
        let lock = locks_of(&t, b);
        if budgets.len() == round {
            let probe = PlanConfig::new(opts, u64::MAX / 4);
            let all = dev.count_v(&v, &lock, &probe, 1.0);
            let none = dev.count_v(&v, &lock, &probe, 1e9);
            println!("round {round}: {all} cells with the whole demand, {none} without");
            assert!(all > none, "round {round}: the demand costs nothing");
            budgets.push((((all + none) / 2) as f64 / probe.target_fraction).ceil() as u64);
        }
        let cfg = PlanConfig::new(opts, budgets[round]);
        let (p, marks, s) = dev.step_v(&v, &lock, &cfg, prev);
        prev = Some(p.thresholds);
        // The next topology: the snapshot's real patches and the bands' absent positions.
        let mut leaves = Vec::new();
        for l in 0..s.derived.n_levels() {
            let r = s.derived.ranges[l];
            for k in r[0]..r[1] {
                leaves.push(PatchKey::from_morton(l as u8, s.nodes.key[s.patches[k as usize] as usize]));
            }
        }
        t = Topology::from_leaves_with_holes(t0.domain(), &leaves, &t0.holes()).unwrap();
        out.push((p, marks, s.derived.clone(), s.patches.clone()));
    }
    out
}

/// Banded mesh, flow and acoustic values and a budget that thins the demand out: the CPU
/// with several splits and the GPU give the same plans, marks and meshes over two regrids.
#[test]
fn cpu_splits_and_gpu_agree() {
    let b = ball_bands(4, true, [0.3, 3.8, 2.0], 1.3, 2);
    let t0 = b.base().clone();
    let f = forest_of(&t0);
    let opts = DecideOptions {
        max_level: 3,
        min_level: 1,
        buffer: 1,
        locked: true,
    };
    let mut budgets = Vec::new();
    let want = agree_run(&mut cpu_dev(&f, Split::serial()), &t0, &b, opts, &mut budgets);
    for (r, (p, _, _, _)) in want.iter().enumerate() {
        println!(
            "regrid {r}: budget {}, acoustic threshold {:.4} (N_eff {:.3}), refine threshold {:.4e}, {} counts ({} acoustic), \
             band patches {}, refined {} merged {}, cells {} -> {}",
            p.budget_cells,
            p.thresholds.acoustic,
            p.thresholds.cells_per_wave(16.0),
            p.thresholds.refine,
            p.trace.len(),
            p.acoustic_evaluations,
            p.band_patches,
            p.decided.refined,
            p.decided.merged,
            p.cells_before,
            p.cells_after
        );
        assert!(p.band_patches > 0, "regrid {r}: no band patch");
        assert!(p.acoustic_reduced && p.thresholds.acoustic > 1.0, "regrid {r}: the demand was not thinned");
        assert!(p.decided.refined > 0, "regrid {r}: nothing refined");
    }
    let mut others: Vec<(String, Vec<Round>)> = Vec::new();
    for (name, split) in [("cpu 5 threads", Split { threads: 5, grain: 1 }), ("cpu 64 threads", Split { threads: 64, grain: 1 })] {
        others.push((name.into(), agree_run(&mut cpu_dev(&f, split), &t0, &b, opts, &mut budgets)));
    }
    if gpu_present() {
        others.push(("gpu".into(), agree_run(&mut gpu_dev(&f), &t0, &b, opts, &mut budgets)));
    } else {
        println!("no GPU: CPU splits only");
    }
    for (name, got) in others {
        assert_eq!(got.len(), want.len());
        for (r, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(g.0 == w.0, "{name}, regrid {r}: plan differs");
            assert!(g.1 == w.1, "{name}, regrid {r}: marks differ");
            assert!(g.2 == w.2 && g.3 == w.3, "{name}, regrid {r}: meshes differ");
        }
    }
}

/// The real patches of `t` on level `l`, sorted.
fn leaves_of(t: &Topology, l: usize) -> Vec<u64> {
    if l >= t.num_levels() {
        return Vec::new();
    }
    let mut v: Vec<u64> = t.real_range(l).map(|p| t.morton()[p as usize]).collect();
    v.sort_unstable();
    v
}

/// Regrids from `t` with the flow indicator `eta` of every real patch until nothing changes.
fn settle<E: PlanExec>(
    mut dev: Dev<E>,
    t: &Topology,
    b: &Bands,
    cfg: &PlanConfig,
    eta: impl Fn(&Topology, PatchKey) -> f64,
) -> Topology {
    let mut t = t.clone();
    for _ in 0..12 {
        let mut v = vec![no_request(); t.num_patches()];
        for l in 0..t.num_levels() {
            for p in t.real_range(l) {
                v[p as usize].eta = eta(&t, PatchKey::from_morton(l as u8, t.morton()[p as usize]));
            }
        }
        let (p, _, s) = dev.step(&v, Some(&locks_of(&t, b)), cfg, None);
        if p.unchanged() {
            return t;
        }
        let mut leaves = Vec::new();
        for l in 0..s.derived.n_levels() {
            let r = s.derived.ranges[l];
            for k in r[0]..r[1] {
                leaves.push(PatchKey::from_morton(l as u8, s.nodes.key[s.patches[k as usize] as usize]));
            }
        }
        t = Topology::from_leaves_with_holes(t.domain(), &leaves, &t.holes()).unwrap();
    }
    panic!("the grid did not settle");
}

/// With `flow_level` below the finest level (amr_pool.md 14.60, C-D92) the flow's demand fills
/// the grid to that level and no further: the finer levels are those of the grid nothing asks
/// anything of, the wall band and its steps down; and where the finer levels had spread over
/// the flow they go back to that.
#[test]
fn levels_above_the_flow_s_are_for_the_bands() {
    let b = ball_bands(6, true, [3.0; 3], 1.3, 3);
    let t0 = b.base().clone();
    let opts = DecideOptions {
        max_level: 3,
        min_level: 1,
        buffer: 1,
        locked: true,
    };
    let mut open = PlanConfig::new(opts, u64::MAX / 4);
    open.refine_floor = 1.0;
    assert_eq!(open.flow_level, 3);
    let walls = PlanConfig { flow_level: 1, ..open };
    // the half of the box the flow asks for
    let half = |_: &Topology, k: PatchKey| if k.unit_box().0[0] < 3.0 { 2.0 } else { 0.0 };
    let run = |t: &Topology, cfg: &PlanConfig, gpu: bool, asks: bool| {
        let eta = |t: &Topology, k: PatchKey| if asks { half(t, k) } else { 0.0 };
        let f = forest_of(t);
        if gpu { settle(gpu_dev(&f), t, &b, cfg, eta) } else { settle(cpu_dev(&f, Split::serial()), t, &b, cfg, eta) }
    };
    let quiet = run(&t0, &open, false, false);
    let spread = run(&t0, &open, false, true);
    let count = |t: &Topology| (0..4).map(|l| leaves_of(t, l).len()).collect::<Vec<_>>();
    println!("nothing asked {:?}, to level 3 {:?}", count(&quiet), count(&spread));
    assert!(leaves_of(&spread, 3).len() > 2 * leaves_of(&quiet, 3).len());
    for (from, name) in [(&t0, "from the first grid"), (&spread, "from the spread grid")] {
        for gpu in [false, true] {
            if gpu && !gpu_present() {
                continue;
            }
            let got = run(from, &walls, gpu, true);
            println!("to level 1 {name}: {:?}", count(&got));
            for l in 2..4 {
                assert!(leaves_of(&got, l) == leaves_of(&quiet, l), "{name}: level {l} differs from the walls' own");
            }
            // the demand is met to level 1
            assert!(leaves_of(&got, 0).iter().all(|&m| half(&got, PatchKey::from_morton(0, m)) == 0.0), "{name}");
            assert!(leaves_of(&got, 1).len() > leaves_of(&quiet, 1).len(), "{name}");
        }
    }
}

/// A plane pressure wave along x of 8 level-0 cells per wavelength in the pool's own fields:
/// the indicator (CPU = GPU) asks one level more of every level-0 patch (d2 = 3.80) and keeps
/// level 1 (d2 = 0.987); the plan refines exactly the level-0 patches and merges nothing, and
/// the record says so.
#[test]
fn indicator_drives_the_plan() {
    // Level 1 over x in 0 .. 2 (and its buffer): the level-0 patches with x in 3 .. 6 stay.
    let t = {
        let t = Topology::uniform(Domain::new([8, 4, 4], [true; 3]).unwrap()).unwrap();
        let refine: Vec<bool> = (0..t.num_patches()).map(|p| t.key(p as u32).coords[0] < 2).collect();
        let opts = AdaptOptions {
            max_level: 1,
            min_level: 1,
            buffer: 1,
        };
        adapt(&t, &opts, &refine, &vec![false; t.num_patches()]).unwrap().topology
    };
    let f = forest_of(&t);
    let mut dev = cpu_dev(&f, Split { threads: 5, grain: 1 });
    let s = dev.snapshot();
    let slots = dev.ex.hwm(Pool::Slots).unwrap();
    let mut fields = SlotFields::new(slots);
    let amp = 3e-3; // density amplitude: pressure amplitude 1e-3
    let lambda = 8.0;
    for k in 0..s.derived.n_patches() as usize {
        let node = s.patches[k] as usize;
        let slot = s.patch_slots[k] as usize;
        let level = s.nodes.level[node] as i32;
        let pc = morton_decode(s.nodes.key[node]);
        for c in 0..CELLS {
            let cx = (c & 3) as f64;
            let x = (4.0 * pc[0] as f64 + cx + 0.5) / 2f64.powi(level);
            fields.m[(slot * 4) * CELLS + c] = amp * (2.0 * std::f64::consts::PI * x / lambda).sin();
        }
    }
    let eps = 4e-4;
    let q_inf = 0.025;
    let params = IndicatorParams {
        amp_min: eps * q_inf,
        cells_per_wave: 16.0,
        ..IndicatorParams::default()
    };
    let n = s.derived.n_patches();
    let mut values = dev.ex.new_values(n).unwrap();
    dev.ex.indicate(&fields, &dev.d, &params, &mut values).unwrap();
    let host = dev.ex.read_values(&values).unwrap();
    if gpu_present() {
        let mut g = gpu_dev(&f);
        let gf = GpuSlotFields::upload(0, &fields).unwrap();
        let mut gv = g.ex.new_values(n).unwrap();
        g.ex.indicate(&gf, &g.d, &params, &mut gv).unwrap();
        assert!(g.ex.read_values(&gv).unwrap() == host, "the GPU's indicator differs");
    }
    let kappa = 2.0 * std::f64::consts::PI / 16.0;
    let d2_of = |k: f64| (2.0 - 2.0 * k.cos()) / (kappa * kappa);
    let mut level0 = 0u64;
    for l in 0..s.derived.n_levels() {
        let r = s.derived.ranges[l];
        let want_d2 = d2_of(2.0 * std::f64::consts::PI / (lambda * 2f64.powi(l as i32)));
        for k in r[0]..r[1] {
            let e = &host[k as usize];
            assert_eq!(e.j, if l == 0 { 1 } else { 0 }, "patch {k} of level {l}: j");
            assert!((e.d2 - want_d2).abs() < 1e-6, "patch {k} of level {l}: d2 {} for {want_d2}", e.d2);
            level0 += (l == 0) as u64;
        }
    }
    let opts = DecideOptions {
        max_level: 3,
        min_level: 1,
        buffer: 1,
        locked: false,
    };
    let mut cfg = PlanConfig::new(opts, u64::MAX / 4);
    cfg.refine_floor = 1e9;
    assert!(level0 > 0 && level0 < 8 * 4 * 4, "{level0} level-0 patches of 128");
    let p = plan::plan(&mut dev.ex, &mut dev.trial, &dev.tbox, &dev.d, &mut values, &cfg, None).unwrap();
    println!(
        "{level0} level-0 patches; refined {}, merged {}, cells {} -> {}",
        p.decided.refined, p.decided.merged, p.cells_before, p.cells_after
    );
    assert_eq!(p.thresholds.acoustic, 1.0);
    assert_eq!(p.decided.refined, level0);
    assert_eq!(p.decided.merged, 0);
    let rec = IndicatorRecord::new(&p, &dev.d, &cfg, eps, q_inf, 16.0);
    assert_eq!(rec.acoustic_refine_cells, level0 * CELLS as u64);
    assert_eq!(rec.flow_refine_cells, 0);
    assert_eq!(rec.n_eff, 16.0);
    // Candidates are the cells with k >= kappa*: the level-0 patches (d2 3.80), not level 1.
    let candidates = rec.amp_below + rec.amp_bins.iter().sum::<u64>() + rec.amp_above;
    assert_eq!(candidates, level0, "acoustic candidates");
    assert_eq!(rec.amp_below + rec.amp_above, 0, "A / q_inf = 0.04 lies in the bins");
    let path = std::env::temp_dir().join(format!("lbm_pool_amr_indicator_{}.csv", std::process::id()));
    let _ = std::fs::remove_file(&path);
    plan::append_record(&path, &rec, 0, 0).unwrap();
    plan::append_record(&path, &rec, 1, 64).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 3);
    let cols = lines[0].split(',').count();
    assert!(lines.iter().all(|l| l.split(',').count() == cols), "ragged record");
    println!("record: {cols} columns; {}", lines[2]);
}
