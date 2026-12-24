//! The compressible multi-level step on several devices (`docs/spec/amr_pool.md` 14.14, tests
//! C3a and C3b): every device steps only the patches it owns, and the exchanges between the
//! passes (M, the pushed F back to the owner, the merged F and the face fluxes the energy reads,
//! F and the fluxes the fine refluxing pass reads, F, E, A and r of the children of covered
//! patches) give every owned patch the bits of the same step on one device, on static meshes
//! and over chains of regrids, for CPU devices with several splits and a GPU among them. With
//! the AA layout (14.16, C4e) the same against one AA device, the F of a swapped state
//! compared where each owned cell's next step reads it. On the integer path (14.18, C5e) the
//! same, and the range records of the devices OR to that of one device: 0, although the copies
//! no exchange wrote hold poison (14.19, C-D20). With load movement (14.40, T1 to T3) the same:
//! patches of the finest level computed in a transit buffer hold the bits of one device, and those
//! of every level (T7, `docs/spec/load_queue.md` Q-D7).

use std::collections::{HashMap, HashSet};

use lbm_kernels::comp::{self, CompCellState, CompParams, ENERGY_NONE, level};
use lbm_kernels::force::{Force, ForceStep};
use lbm_kernels::pool_step_ffi::{LBM_POOL_SLOT_COVERED_RING, LBM_POOL_SLOT_GHOST, LBM_POOL_SLOT_REAL, LBM_POOL_SLOT_RING};
use lbm_kernels::{Storage, cell};
use lbm_mesh::{AdaptOptions, Domain, PatchKey, Topology, adapt};
use lbm_pool::comp_devices::{self, CompDevice, CompLinks, CompStepDevice, Lane, NoHook};
use lbm_pool::comp_step::{CompMultiStep, CompRows, CompStepExec, CompStepFields, GpuCompStepFields, M_ROWS, comp_level_params};
use lbm_pool::data_move::{MoveExec, Moved};
use lbm_pool::multi::{self, Cuts, NEED_OWN, Placement};
use lbm_pool::step::{Exchange, Reflux, StepOp};
use lbm_pool::transit::{Chunk, ChunkWork, CpuTransit, GpuTransit, Pieces, RunTimes, SIDE, SideRows, TransitExec, TransitPlan, TransitRows, WindowSteps};
use lbm_pool::tree::{
    self, DecideOptions, Derived, Forest, List, Pool, Snapshot, Table, TreeBox, TreeExec, decide, derive, finish, load,
    restructure, snapshot,
};
use lbm_pool::{CpuTree, GpuTree, Split};

const CELLS: usize = 64;
const Q: usize = 27;
const STEPS: usize = 3;
/// Whether the buffer restricts covered cells for a home in host memory (Q-D13).
const COVERS: bool = <CpuTree as CompStepExec>::COVERS;
/// What a copy holds before an exchange writes it: a NaN that no pass makes (F, M, A), and
/// garbage that no pass makes (E, r, fluxes).
const POISON: u64 = 0x7ff8_dead_beef_0001;
const POISON_E: i64 = 0x2bad_f00d_dead_0003;
const POISON_R: u32 = 0xdead_0005;
const POISON_FLUX: i64 = 0x5bd1_e995_1234_5678;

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

    fn chance(&mut self, p: f64) -> bool {
        ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64) < p
    }

    fn below(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { self.next_u64() % n }
    }
}

fn gpu_ok() -> bool {
    if std::env::var_os("LBM_POOL_NO_GPU").is_some() {
        println!("LBM_POOL_NO_GPU set: GPU devices left out");
        return false;
    }
    if lbm_kernels::gpu_count().map(|n| n < 1).unwrap_or(true) {
        println!("no CUDA device: GPU devices left out");
        return false;
    }
    if lbm_kernels::gpu_fmad_enabled() {
        println!("GPU built with FMA contraction: GPU devices left out");
        return false;
    }
    true
}

// ------------------------------------------------------------------ parameters and states (as tests/comp_step.rs)

/// Air with the defaults of the proposal: total energy, characteristic defect, sensor, blend
/// schedule, entropy transport.
fn air(storage: Storage) -> CompParams {
    use comp::flag::*;
    CompParams {
        nu: 4e-3,
        r_zeta: 0.6,
        omega2: 0.0,
        sigma: 0.98,
        c_wale: 0.325,
        force: Default::default(),
        gamma: 1.4,
        prandtl: 0.71,
        prandtl_t: 0.9,
        theta_ref: 0.0,
        suth_s: 0.0,
        upwind_lo: 0.8,
        upwind_hi: 0.9,
        sensor_s0: 0.02,
        sensor_s1: 0.05,
        c_beta: 4.0,
        sigma_shock: 0.0,
        sched_s0: 0.9,
        sched_m1: 0.3,
        sched_s1: 0.5,
        sched_m2: 0.9,
        sched_m3: 1.15,
        visc: comp::VISC_DYNAMIC,
        defect: comp::DEFECT_CHARACTERISTIC,
        energy: comp::ENERGY_TOTAL,
        pow_p: 2,
        pow_q: 5,
        flags: USE_GRAD
            | GALILEAN
            | FD_DEFECT
            | POST_CORRECTION
            | CUBIC_FD
            | SENSOR
            | DUCROS
            | SCHEDULE
            | ENTROPY
            | SECOND_ORDER
            | CLIP
            | HEAT,
        storage: 0,
        frac: 0,
        sa_scale: 1.0,
        sa_far: 0.0,
        sigma_dist: 0.0,
        sst_k: 0.0,
        sst_omega: 0.0,
        sst_cd: 0.0,
        sa: 0,
        reserved: 0,
    }
    .with_storage(storage)
}

/// The state of a point in level-0 cell units; gradients per level-0 cell.
#[derive(Clone, Copy, Default)]
struct Point {
    drho: f64,
    u: [f64; 3],
    theta: f64,
    /// `grad[3 a + b] = d u_b / d x_a`.
    grad: [f64; 9],
    grho: [f64; 3],
    gtheta: [f64; 3],
}

/// A smooth periodic bump of density and temperature in a sheared flow, on a box of `len`
/// level-0 cells.
fn pulse(len: [f64; 3], x: [f64; 3]) -> Point {
    let k: [f64; 3] = std::array::from_fn(|a| 2.0 * std::f64::consts::PI / len[a]);
    let c = [0.37 * len[0], 0.52 * len[1], 0.45 * len[2]];
    let h: [f64; 3] = std::array::from_fn(|a| 0.5 + 0.5 * (k[a] * (x[a] - c[a])).cos());
    let dh: [f64; 3] = std::array::from_fn(|a| -0.5 * k[a] * (k[a] * (x[a] - c[a])).sin());
    let g = h[0] * h[1] * h[2];
    let dg = [dh[0] * h[1] * h[2], h[0] * dh[1] * h[2], h[0] * h[1] * dh[2]];
    let (sy, cy) = (k[1] * x[1]).sin_cos();
    let (sz, cz) = (k[2] * x[2]).sin_cos();
    let (sx, cx) = (k[0] * x[0]).sin_cos();
    let mut grad = [0.0; 9];
    grad[3] = 0.02 * k[1] * cy;
    grad[7] = 0.01 * k[2] * cz;
    grad[2] = 0.01 * k[0] * cx;
    Point {
        drho: 0.02 * g,
        u: [0.05 + 0.02 * sy, 0.01 * sz, -0.02 + 0.01 * sx],
        theta: 1.0 + 0.01 * g,
        grad,
        grho: dg.map(|v| 0.02 * v),
        gtheta: dg.map(|v| 0.01 * v),
    }
}

// ------------------------------------------------------------------ meshes (periodic boxes, 14.1)

fn nested(n0: [u32; 3], boxes: &[([u32; 3], [u32; 3])]) -> Topology {
    let domain = Domain::new(n0, [true; 3]).unwrap();
    let mut leaves = Vec::new();
    fn walk(k: PatchKey, boxes: &[([u32; 3], [u32; 3])], out: &mut Vec<PatchKey>) {
        let l = k.level as usize;
        let inside = l < boxes.len() && (0..3).all(|a| k.coords[a] >= boxes[l].0[a] && k.coords[a] < boxes[l].1[a]);
        if inside {
            for o in 0..8u32 {
                let c = [0, 1, 2].map(|a| 2 * k.coords[a] + ((o >> a) & 1));
                walk(PatchKey::new(k.level + 1, c[0], c[1], c[2]), boxes, out);
            }
        } else {
            out.push(k);
        }
    }
    for z in 0..n0[2] {
        for y in 0..n0[1] {
            for x in 0..n0[0] {
                walk(PatchKey::new(0, x, y, z), boxes, &mut leaves);
            }
        }
    }
    Topology::from_leaves(domain, &leaves).unwrap()
}

fn random_mesh(n0: [u32; 3], seed: u64, rounds: usize, p: f64) -> Topology {
    let domain = Domain::new(n0, [true; 3]).unwrap();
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

/// A random periodic mesh with `rounds + 1` levels, every level present, at most `max_patches`.
fn random_case(n0: [u32; 3], seed: u64, rounds: usize, p: f64, max_patches: usize) -> Topology {
    for s in seed..seed + 200 {
        let t = random_mesh(n0, s, rounds, p);
        let full = t.num_levels() == rounds + 1 && (0..t.num_levels()).all(|l| !t.level_range(l).is_empty());
        if full && t.num_patches() <= max_patches {
            return t;
        }
    }
    panic!("no random mesh with {rounds} levels and every level present from seed {seed}");
}

struct Case {
    name: &'static str,
    topo: Topology,
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "nested 2 levels, 4^3",
            topo: nested([4, 4, 4], &[([1, 1, 1], [3, 3, 3])]),
        },
        Case {
            name: "nested 3 levels, 6^3",
            topo: nested([6, 6, 6], &[([1, 1, 1], [5, 5, 5]), ([4, 4, 4], [6, 7, 6])]),
        },
        Case {
            name: "random 3 levels, 5^3",
            topo: random_case([5, 5, 5], 11, 2, 0.012, 1200),
        },
    ]
}

fn len_of(t: &Topology) -> [f64; 3] {
    t.domain().n0.map(|n| 4.0 * n as f64)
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

/// Random cuts: per level of the mesh, `n - 1` Morton codes of its patches (sorted; a device
/// may own nothing on a level). Deeper levels take the last level's cuts.
fn random_cuts(t: &Topology, n: usize, rng: &mut Rng) -> Cuts {
    let keys: Vec<Vec<u64>> = (0..t.num_levels())
        .map(|l| {
            let mut codes: Vec<u64> = t.level_range(l).map(|k| t.morton()[k as usize]).collect();
            codes.sort_unstable();
            // a level without leaves (every patch refined) is cut at code 0
            let mut cut: Vec<u64> = (1..n).map(|_| if codes.is_empty() { 0 } else { codes[rng.below(codes.len() as u64) as usize] }).collect();
            cut.sort_unstable();
            cut
        })
        .collect();
    Cuts::new(n as u32, keys).unwrap()
}

// ------------------------------------------------------------------ devices

#[derive(Clone, Copy, Debug)]
enum Kind {
    Cpu(Split),
    Gpu,
}

enum Dev {
    Cpu(CompDevice<CpuTree>),
    Gpu(CompDevice<GpuTree>),
}

macro_rules! on {
    ($dev:expr, |$d:ident| $body:expr) => {
        match $dev {
            Dev::Cpu($d) => $body,
            Dev::Gpu($d) => $body,
        }
    };
}

impl Dev {
    fn as_dyn(&mut self) -> &mut dyn CompStepDevice {
        match self {
            Dev::Cpu(d) => d,
            Dev::Gpu(d) => d,
        }
    }

    fn host(&self) -> CompStepFields {
        match self {
            Dev::Cpu(d) => d.f.clone(),
            Dev::Gpu(d) => d.f.download().unwrap(),
        }
    }

    fn owners(&self) -> Vec<u8> {
        match self {
            Dev::Cpu(d) => d.f.owners().to_vec(),
            Dev::Gpu(d) => d.f.owners().unwrap(),
        }
    }
}

fn dyns(devs: &mut [Dev]) -> Vec<&mut dyn CompStepDevice> {
    devs.iter_mut().map(|d| d.as_dyn()).collect()
}

fn kinds(n: usize, gpu: bool) -> Vec<Kind> {
    let mut v = Vec::new();
    if gpu {
        v.push(Kind::Gpu);
    }
    let cpus = [Split { threads: 5, grain: 1 }, Split { threads: 64, grain: 1 }, Split::serial()];
    for s in cpus {
        if v.len() < n {
            v.push(Kind::Cpu(s));
        }
    }
    v
}

/// The slot and the need bits of every patch this device keeps, by (level, Morton code).
fn slot_map(s: &Snapshot) -> HashMap<(u8, u64), (usize, u8)> {
    let mut map = HashMap::new();
    for k in 0..s.patches.len() {
        let slot = s.patch_slots[k];
        if slot == u64::MAX {
            continue;
        }
        let node = s.patches[k] as usize;
        let key = (s.nodes.level[node], s.nodes.key[node]);
        assert!(map.insert(key, (slot as usize, s.nodes.need[node])).is_none(), "two patches at {key:?}");
    }
    map
}

/// The role of every patch (real, ghost, covered) by (level, Morton code).
fn role_map(s: &Snapshot) -> HashMap<(u8, u64), &'static str> {
    let mut map = HashMap::new();
    for (l, r) in s.derived.ranges.iter().enumerate() {
        for k in r[0]..r[3] {
            let node = s.patches[k as usize] as usize;
            let role = if k < r[1] {
                "real"
            } else if k < r[2] {
                "ghost"
            } else {
                "covered"
            };
            map.insert((l as u8, s.nodes.key[node]), role);
        }
    }
    map
}

/// Cell centre in level-0 cell units.
fn centre(key: PatchKey, c: usize) -> [f64; 3] {
    let h = 1.0 / (1u64 << key.level) as f64;
    let ijk = [c & 3, (c >> 2) & 3, c >> 4];
    std::array::from_fn(|a| (4.0 * key.coords[a] as f64 + ijk[a] as f64 + 0.5) * h)
}

/// The fields of a device from the pulse: every patch it owns (every patch on one device) gets
/// F0 rebuilt from the state with the parameters of its level, A of the state and E none; its
/// copies hold poison in every field, so that a pass that read a copy no exchange wrote would
/// show. One F buffer when `aa`.
#[allow(clippy::too_many_arguments)]
fn fields_for(s: &Snapshot, cap: u64, params: &[CompParams], storage: Storage, len: [f64; 3], single: bool, aa: bool) -> CompStepFields {
    let mut f = if aa { CompStepFields::new_aa(cap) } else { CompStepFields::new(cap) };
    // the Spalart-Allmaras model: nu~ and the wall distance of the owned patches, poison in the copies
    let sa = params[0].sa != comp::SA_OFF;
    if sa {
        f.comp.enable_sa();
    }
    for k in 0..s.patches.len() {
        let slot = s.patch_slots[k];
        if slot == u64::MAX {
            continue;
        }
        let slot = slot as usize;
        let node = s.patches[k] as usize;
        let l = s.nodes.level[node] as usize;
        let key = PatchKey::from_morton(l as u8, s.nodes.key[node]);
        let rows = |n: usize| slot * n * CELLS..(slot + 1) * n * CELLS;
        if !single && s.nodes.need[node] & NEED_OWN == 0 {
            f.f[0][rows(Q)].fill(POISON);
            if !aa {
                f.f[1][rows(Q)].fill(POISON);
            }
            f.comp.m[rows(M_ROWS)].fill(f64::from_bits(POISON));
            f.comp.a[rows(1)].fill(f64::from_bits(POISON));
            f.comp.e[rows(1)].fill(POISON_E);
            f.comp.r[rows(1)].fill(POISON_R);
            f.flux[rows(3)].fill(POISON_FLUX);
            if sa {
                f.comp.nt[rows(1)].fill(f64::from_bits(POISON));
                f.comp.dist[rows(1)].fill(f32::NAN);
            }
            continue;
        }
        let prm = &params[l];
        let h = 1.0 / (1u64 << l) as f64;
        for c in 0..CELLS {
            let p = pulse(len, centre(key, c));
            let state = CompCellState {
                drho: p.drho,
                u: p.u,
                theta: p.theta,
                grad: p.grad.map(|v| v * h),
                grho: p.grho.map(|v| v * h),
                gtheta: p.gtheta.map(|v| v * h),
            };
            let src = level::defect_source(prm, &state).unwrap();
            let df = level::rebuild_cell_at(prm, &state, &[0.0; 3], &src).unwrap();
            let mut bits = [0u64; Q];
            cell::encode(storage, &df, &mut bits).unwrap();
            for q in 0..Q {
                f.f[0][(slot * Q + q) * CELLS + c] = bits[q];
            }
            let i = slot * CELLS + c;
            f.comp.a[i] = p.theta / (1.0 + p.drho).powf(prm.gamma - 1.0);
            f.comp.e[i] = ENERGY_NONE;
            f.comp.r[i] = 0;
            if sa {
                f.comp.nt[i] = sa_nt(params[0].nu, &p);
                f.comp.dist[i] = sa_dist(len, centre(key, c), l);
            }
        }
    }
    f
}

/// The owner table of a device names, for every patch it keeps, the device whose need bits
/// say it owns the patch: `d` exactly where this device has `NEED_OWN`.
fn check_owners(dev: &mut Dev, d: usize, derived: &Derived, what: &str) {
    dev.as_dyn().sync().unwrap();
    let owners = dev.owners();
    let s = on!(dev, |x| snapshot(&mut x.ex, derived).unwrap());
    let roles = role_map(&s);
    for (key, &(slot, need)) in &slot_map(&s) {
        let mine = owners[slot] as usize == d;
        assert!(
            mine == (need & NEED_OWN != 0),
            "{what}: device {d}, level {} key {:#x} ({}): owner table {}, need {need:#x}",
            key.0,
            key.1,
            roles[key],
            owners[slot]
        );
    }
}

/// How a run is set up.
#[derive(Clone, Copy, Debug)]
struct Setup {
    storage: Storage,
    reflux: Reflux,
    /// L, the finest level of the run.
    finest: usize,
    /// One F buffer, the AA layout (14.16).
    aa: bool,
    /// The integer path (14.18; `storage` must be Fx64 with 60 fractional bits).
    int: bool,
    /// The Spalart-Allmaras model (turbulence.md 9.8), with the viscosity [`SA_NU`].
    sa: bool,
    /// A body force of a turning frame, which depends on the position (force.md 2.4).
    field: bool,
}

impl Setup {
    fn params(&self) -> Vec<CompParams> {
        let mut p = air(self.storage);
        if self.sa {
            p.nu = SA_NU;
            p.sa = comp::SA_RANS;
            p.sa_scale = 1.0;
            p.sa_far = 3.0 * SA_NU;
        }
        if self.field {
            let turning = |s: f64| Force::frame([2e-5 * s, -1e-5, 3e-5], [3e-4, -2e-4 * s, 1e-3], [1e-6, 0.0, -2e-6], [2.0, 1.5, 3.0]);
            p.force = ForceStep::new(&turning(1.0), &turning(0.9), 0).unwrap();
        }
        let p0 = if self.int { p.with_int_arithmetic() } else { p };
        (0..=self.finest).map(|l| comp_level_params(&p0, l).unwrap()).collect()
    }
}

fn make_dev<E: TreeExec + lbm_pool::comp_step::CompStepExec>(
    mut ex: E,
    forest: &Forest,
    place: Placement,
    setup: &Setup,
    len: [f64; 3],
    upload: impl FnOnce(&CompStepFields) -> E::CompStepFields,
) -> CompDevice<E> {
    let single = place.cuts.n_devices() == 1;
    ex.set_placement(place).unwrap();
    load(&mut ex, forest).unwrap();
    let d = derive(&mut ex, &forest.tbox).unwrap();
    let s = snapshot(&mut ex, &d).unwrap();
    let params = setup.params();
    let cap = ex.capacity(Pool::Slots).unwrap();
    let host = fields_for(&s, cap, &params, setup.storage, len, single, setup.aa);
    let mut f = upload(&host);
    let mut ms = CompMultiStep::new(&mut ex, &mut f, &d, &params, setup.finest as u8).unwrap();
    ms.set_reflux(setup.reflux);
    CompDevice { ex, f, ms, hook: NoHook }
}

fn make(kind: Kind, forest: &Forest, place: Placement, setup: &Setup, len: [f64; 3]) -> Dev {
    match kind {
        Kind::Cpu(split) => {
            let ex = CpuTree::new(forest.nodes.groups(), 1, split).unwrap();
            Dev::Cpu(make_dev(ex, forest, place, setup, len, |h| h.clone()))
        }
        Kind::Gpu => {
            let ex = GpuTree::new(0, forest.nodes.groups(), 1).unwrap();
            Dev::Gpu(make_dev(ex, forest, place, setup, len, |h| GpuCompStepFields::upload(0, h).unwrap()))
        }
    }
}

/// One device and several devices on the same mesh, and the exchange lists of the devices.
struct Run {
    reference: CompDevice<CpuTree>,
    devs: Vec<Dev>,
    links: CompLinks,
    tbox: TreeBox,
    /// Per device, the slots whose face fluxes are not compared: patches computed in a transit
    /// buffer bring back their state and M, not the fluxes (14.40).
    stale_flux: Vec<HashSet<usize>>,
    /// The run steps the Spalart-Allmaras model; the box in level-0 cells.
    sa: bool,
    len: [f64; 3],
}

fn start(case: &Case, kinds: &[Kind], cuts: &Cuts, setup: &Setup) -> Run {
    let forest = forest_of(&case.topo);
    let len = len_of(&case.topo);
    let mut reference = match make(Kind::Cpu(Split::serial()), &forest, Placement::single(), setup, len) {
        Dev::Cpu(d) => d,
        Dev::Gpu(_) => unreachable!(),
    };
    reference.ms.restrict_all(&mut reference.ex, &mut reference.f).unwrap();
    let mut devs: Vec<Dev> = kinds
        .iter()
        .enumerate()
        .map(|(d, &k)| make(k, &forest, Placement::new(d as u32, cuts.clone()).unwrap(), setup, len))
        .collect();
    for (d, dev) in devs.iter_mut().enumerate() {
        let derived = on!(dev, |x| x.ms.derived().clone());
        assert!(&derived == reference.ms.derived(), "{}: device {d} derived another patch list", case.name);
        check_owners(dev, d, &derived, case.name);
    }
    let links = comp_devices::links(&mut dyns(&mut devs)).unwrap();
    comp_devices::restrict_all(&mut dyns(&mut devs), &links).unwrap();
    Run {
        reference,
        devs,
        links,
        tbox: forest.tbox,
        stale_flux: Vec::new(),
        sa: setup.sa,
        len,
    }
}

/// The rows `[slot][rows][64]` of slot `sa` of `a` and `sb` of `b` hold the same values (`eq`).
#[allow(clippy::too_many_arguments)]
fn same_rows<T: Copy + std::fmt::Debug>(
    tag: &str,
    name: &str,
    a: &[T],
    sa: usize,
    b: &[T],
    sb: usize,
    rows: usize,
    eq: impl Fn(T, T) -> bool,
) {
    let n = rows * CELLS;
    let (x, y) = (&a[sa * n..(sa + 1) * n], &b[sb * n..(sb + 1) * n]);
    if let Some(i) = (0..n).find(|&i| !eq(x[i], y[i])) {
        panic!("{tag}: {name}[{}] cell {}: {:?} vs one device {:?}", i / CELLS, i % CELLS, x[i], y[i]);
    }
}

fn bits_eq(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

/// The element of the F buffer that holds f_q of cell `c` of slot `s` between steps
/// (`pool_comp_step.h` `comp_state_elem`, 14.16): with AA at parity 1 element `26 - q` of the
/// cell at `-c_q`, None when that cell's patch is not on the device; else `[s][q][c]`.
fn state_elem(nbr: &[i64], swapped: bool, s: usize, c: usize, q: usize) -> Option<usize> {
    if !swapped {
        return Some((s * Q + q) * CELLS + c);
    }
    let e = [(q % 3) as i32 - 1, ((q / 3) % 3) as i32 - 1, (q / 9) as i32 - 1];
    let x = (c & 3) as i32 - e[0];
    let y = ((c >> 2) & 3) as i32 - e[1];
    let z = (c >> 4) as i32 - e[2];
    let k = ((x >> 2) + 1) + 3 * ((y >> 2) + 1) + 9 * ((z >> 2) + 1);
    let p = nbr[s * Q + k as usize];
    if p < 0 {
        return None;
    }
    let cn = ((x & 3) + 4 * (y & 3) + 16 * (z & 3)) as usize;
    Some((p as usize * Q + (Q - 1 - q)) * CELLS + cn)
}

/// The swapped AA state of a patch the device owns (slot `sa` of `a`, neighbours `na`) against
/// the reference (slot `sb` of `b`, `nb`): f_q of every cell where its next step reads it.
/// Places the device does not hold (outer cells of covered patches) are left out (counted):
/// the restriction drops them there and no pass reads them (14.16). A real cell has every
/// place.
#[allow(clippy::too_many_arguments)]
fn same_swapped(tag: &str, real: bool, a: &[u64], na: &[i64], sa: usize, b: &[u64], nb: &[i64], sb: usize) -> usize {
    let mut missing = 0;
    for q in 0..Q {
        for c in 0..CELLS {
            let (x, y) = (state_elem(na, true, sa, c, q), state_elem(nb, true, sb, c, q));
            match (x, y) {
                (Some(i), Some(j)) => {
                    assert!(a[i] == b[j], "{tag}: f[{q}] cell {c}: {:?} vs one device {:?}", f64::from_bits(a[i]), f64::from_bits(b[j]));
                }
                _ => {
                    assert!(!real, "{tag}: f[{q}] cell {c} has no place ({x:?} on the device, {y:?} on one device)");
                    missing += 1;
                }
            }
        }
    }
    missing
}

/// Every patch a device owns against the reference: real patches F of their level's current
/// buffer, A, E, r, and after a step M and the face fluxes; covered patches F, A, E and r.
/// Ghosts are left out (the next step rebuilds them before a pass reads them, and the slots
/// of the reference and the devices hold different leftovers). After a regrid (`after_step`
/// false) M and the fluxes are left out too: a regrid leaves them dead (14.12, C2d). Returns
/// the patches compared.
fn check(run: &mut Run, what: &str, after_step: bool) -> usize {
    let derived = run.reference.ms.derived().clone();
    let rs = snapshot(&mut run.reference.ex, &derived).unwrap();
    let (rmap, roles) = (slot_map(&rs), role_map(&rs));
    let rh = run.reference.f.clone();
    let nl = derived.n_levels();
    let parity: Vec<u8> = (0..nl).map(|l| run.reference.ms.parity(l)).collect();
    let mut owned: HashMap<(u8, u64), usize> = HashMap::new();
    let mut fallback = 0;
    let mut compared = 0;
    let aa = run.reference.f.aa();
    for (d, dev) in run.devs.iter_mut().enumerate() {
        dev.as_dyn().sync().unwrap();
        let h = dev.host();
        let (s, par, fb) = on!(dev, |x| {
            let s = snapshot(&mut x.ex, &derived).unwrap();
            let p: Vec<u8> = (0..nl).map(|l| x.ms.parity(l)).collect();
            (s, p, x.ms.fallback_cells())
        });
        assert_eq!(par, parity, "{what}: device {d} parities");
        fallback += fb;
        for (&(l, key), &(sa, need)) in &slot_map(&s) {
            if need & NEED_OWN == 0 {
                continue;
            }
            *owned.entry((l, key)).or_default() += 1;
            let role = roles[&(l, key)];
            if role == "ghost" {
                continue;
            }
            compared += 1;
            let (sb, _) = rmap[&(l, key)];
            let tag = format!("{what}: device {d}, level {l} key {key:#x} ({role})");
            let p = parity[l as usize];
            if aa && p == 1 {
                same_swapped(&tag, role == "real", h.f(p), &s.nbr, sa, rh.f(p), &rs.nbr, sb);
            } else {
                same_rows(&tag, &format!("F{p}"), h.f(p), sa, rh.f(p), sb, Q, |x, y| x == y);
            }
            same_rows(&tag, "A", &h.comp.a, sa, &rh.comp.a, sb, 1, bits_eq);
            same_rows(&tag, "E", &h.comp.e, sa, &rh.comp.e, sb, 1, |x, y| x == y);
            same_rows(&tag, "r", &h.comp.r, sa, &rh.comp.r, sb, 1, |x, y| x == y);
            if run.sa {
                same_rows(&tag, "nu~", &h.comp.nt, sa, &rh.comp.nt, sb, 1, bits_eq);
                same_rows(&tag, "wall distance", &h.comp.dist, sa, &rh.comp.dist, sb, 1, |x, y| x.to_bits() == y.to_bits());
            }
            if role == "real" && after_step {
                same_rows(&tag, "M", &h.comp.m, sa, &rh.comp.m, sb, M_ROWS, bits_eq);
                if !run.stale_flux.get(d).is_some_and(|s| s.contains(&sa)) {
                    same_rows(&tag, "flux", &h.flux, sa, &rh.flux, sb, 3, |x, y| x == y);
                }
            }
        }
    }
    let range = {
        let r = &mut run.reference;
        r.ms.range_record(&mut r.ex, &mut r.f).unwrap()
    };
    assert_eq!(comp_devices::range_record(&mut dyns(&mut run.devs)).unwrap(), range, "{what}: range records");
    assert_eq!(owned.len(), rmap.len(), "{what}: owned patches");
    assert!(owned.values().all(|&n| n == 1), "{what}: a patch with two owners");
    assert_eq!(fallback, run.reference.ms.fallback_cells(), "{what}: fallback cells");
    compared
}

fn step_all(run: &mut Run) {
    let r = &mut run.reference;
    r.ms.step(&mut r.ex, &mut r.f).unwrap();
    comp_devices::step(&mut dyns(&mut run.devs), &run.links).unwrap();
}

/// C3a: static meshes on 2 and 3 devices (the GPU among the 3 when there is one), each
/// refluxing choice and fx64 storage on one case: after every level-0 step the owned patches
/// hold the bits of one device.
#[test]
fn comp_devices_step_like_one() {
    let gpu = gpu_ok();
    let fx = Storage::Fx64 { frac: 60 };
    let mut runs = 0;
    for (ci, case) in cases().iter().enumerate() {
        let finest = case.topo.num_levels() - 1;
        let setups: Vec<Setup> = match ci {
            0 => [Reflux::MassMomentum, Reflux::Mass, Reflux::Off]
                .map(|reflux| Setup {
                    storage: Storage::Fp64,
                    reflux,
                    finest,
                    aa: false,
                    int: false,
                    sa: false,
                    field: false,
                })
                .to_vec(),
            1 => [Storage::Fp64, fx]
                .map(|storage| Setup {
                    storage,
                    reflux: Reflux::MassMomentum,
                    finest,
                    aa: false,
                    int: false,
                    sa: false,
                    field: false,
                })
                .to_vec(),
            _ => vec![Setup {
                storage: Storage::Fp64,
                reflux: Reflux::MassMomentum,
                finest,
                aa: false,
                int: false,
                sa: false,
                field: false,
            }],
        };
        for setup in &setups {
            for (n_dev, with_gpu) in [(2usize, false), (3, gpu)] {
                let mut rng = Rng(101 + 7 * ci as u64 + n_dev as u64);
                let cuts = random_cuts(&case.topo, n_dev, &mut rng);
                let ks = kinds(n_dev, with_gpu);
                let mut run = start(case, &ks, &cuts, setup);
                let what = format!("{}, {:?} {:?}, devices {ks:?}", case.name, setup.storage, setup.reflux);
                check(&mut run, &format!("{what}, start"), false);
                for k in 0..STEPS {
                    step_all(&mut run);
                    let n = check(&mut run, &format!("{what}, step {}", k + 1), true);
                    if k + 1 == STEPS {
                        println!(
                            "{what}: {n} patches, {} rows in the lists, fallback {}: bits of one device",
                            run.links.rows(),
                            run.reference.ms.fallback_cells()
                        );
                    }
                }
                runs += 1;
            }
        }
    }
    assert!(runs >= 12, "only {runs} runs");
}

/// C3c: the poison shows: one step that leaves out every exchange of one kind changes the bits
/// of an owned patch, for each of the six kinds (the comparison of C3a sees a missing exchange).
#[test]
fn comp_devices_every_exchange_is_needed() {
    let case = &cases()[1];
    let setup = Setup {
        storage: Storage::Fp64,
        reflux: Reflux::MassMomentum,
        finest: case.topo.num_levels() - 1,
        aa: false,
        int: false,
        sa: false,
        field: false,
    };
    let n_dev = 3;
    let mut rng = Rng(101 + 7 + n_dev as u64);
    let cuts = random_cuts(&case.topo, n_dev, &mut rng);
    let ks = kinds(n_dev, false);
    let index = |x: Exchange| match x {
        Exchange::Macro(_) => 0,
        Exchange::Push(_) => 1,
        Exchange::Post(_) => 2,
        Exchange::Faces(_) => 3,
        Exchange::Reflux(_) => 4,
        Exchange::Children(_) => 5,
    };
    for (k, name) in ["Macro", "Push", "Post", "Faces", "Reflux", "Children"].iter().enumerate() {
        let mut run = start(case, &ks, &cuts, &setup);
        {
            let r = &mut run.reference;
            r.ms.step(&mut r.ex, &mut r.f).unwrap();
        }
        let ops = run.reference.ms.schedule();
        let mut left_out = 0;
        {
            let mut ds = dyns(&mut run.devs);
            for op in ops {
                match op {
                    StepOp::Exchange(x) if index(x) == k => left_out += run.links.of(x).len(),
                    StepOp::Exchange(x) => comp_devices::exchange(&mut ds, &run.links, x).unwrap(),
                    _ => {
                        for d in ds.iter_mut() {
                            d.run(op).unwrap();
                        }
                    }
                }
            }
            for d in ds.iter_mut() {
                d.end_step().unwrap();
            }
        }
        assert!(left_out > 0, "{name}: no list to leave out");
        let what = format!("{}, without {name}", case.name);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(&mut run, &what, true)));
        assert!(caught.is_err(), "{what}: no bit of an owned patch changed");
        println!("{what} ({left_out} lists left out): an owned patch differs, as it should");
    }
}

// ------------------------------------------------------------------ regrid chains (C3b)

/// The finest level the chains may reach.
const L_MAX: u8 = 3;

const OPTS: DecideOptions = DecideOptions {
    max_level: L_MAX,
    min_level: 1,
    buffer: 1,
    locked: false,
};

/// After level-0 step k + 1: a regrid with this many refinement seeds and this merge
/// probability, or none (as tests/comp_step.rs).
type Plan = Option<(usize, f64)>;
const PLAN: [Plan; 6] = [Some((2, 0.0)), None, Some((0, 1.0)), Some((1, 0.3)), Some((1, 1.0)), None];

/// One regrid between steps on the reference and on every device (14.14, C-D15): the start
/// (align, M, the ghosts rebuilt, with M exchanged), the same requests and decision
/// everywhere, the move sources from their owners, the change, the moves into owned patches
/// with the conservation, the finish, then the level structure, the new lists and the covered
/// patches with the children exchanged.
fn regrid(run: &mut Run, rng: &mut Rng, plan: (usize, f64), what: &str) -> Moved {
    let tbox = run.tbox;
    {
        let r = &mut run.reference;
        r.ms.regrid_begin(&mut r.ex, &mut r.f).unwrap();
    }
    comp_devices::regrid_begin(&mut dyns(&mut run.devs), &run.links).unwrap();
    let derived = run.reference.ms.derived().clone();
    // requests on the reference, copied to every device; the decision everywhere
    let g = run.reference.ex.hwm(Pool::Groups).unwrap();
    let mut rn = run.reference.ex.get_groups(0, g).unwrap();
    let mut real = Vec::new();
    for i in 0..rn.state.len() {
        rn.dec[i] = 0;
        rn.lock[i] = 0;
        if rn.state[i] == tree::REAL {
            real.push(i);
            if rng.chance(plan.1) {
                rn.dec[i] |= tree::DEC_COK;
            }
        }
    }
    for _ in 0..plan.0.min(real.len()) {
        let i = real[rng.below(real.len() as u64) as usize];
        rn.dec[i] |= tree::DEC_SEED;
    }
    run.reference.ex.put_groups(&rn, 0).unwrap();
    let decided = decide(&mut run.reference.ex, &derived, &OPTS).unwrap();
    let marks = run.reference.ex.get_groups(0, g).unwrap().mark;
    for (d, dev) in run.devs.iter_mut().enumerate() {
        on!(dev, |x| {
            let mut n = x.ex.get_groups(0, g).unwrap();
            n.dec.copy_from_slice(&rn.dec);
            n.lock.copy_from_slice(&rn.lock);
            x.ex.put_groups(&n, 0).unwrap();
            assert_eq!(decide(&mut x.ex, &derived, &OPTS).unwrap(), decided, "{what}: device {d} decided otherwise");
            assert!(x.ex.get_groups(0, g).unwrap().mark == marks, "{what}: device {d} has other marks");
            multi::prepare_moves(&mut x.ex, &derived).unwrap();
        });
    }
    // the rows of the old tree kept, the move sources from their owners
    run.reference.ex.save_rows().unwrap();
    for dev in run.devs.iter_mut() {
        dev.as_dyn().fit().unwrap();
        on!(dev, |x| x.ex.save_rows().unwrap());
    }
    comp_devices::move_sources(&mut dyns(&mut run.devs), derived.n_patches()).unwrap();
    // the change
    restructure(&mut run.reference.ex).unwrap();
    let d2 = derive(&mut run.reference.ex, &tbox).unwrap();
    for (d, dev) in run.devs.iter_mut().enumerate() {
        let dd = on!(dev, |x| {
            restructure(&mut x.ex).unwrap();
            derive(&mut x.ex, &tbox).unwrap()
        });
        assert!(dd == d2, "{what}: device {d} derived another patch list");
    }
    // the moves, the finish, the level structure
    let moved = {
        let r = &mut run.reference;
        let m = r.ms.regrid_move(&mut r.ex, &mut r.f, &d2, true).unwrap();
        finish(&mut r.ex).unwrap();
        r.ms.regrid_end(&mut r.ex, &mut r.f, &d2).unwrap();
        m
    };
    let mut sum = Moved::default();
    for dev in run.devs.iter_mut() {
        on!(dev, |x| {
            let m = x.ms.regrid_move(&mut x.ex, &mut x.f, &d2, true).unwrap();
            finish(&mut x.ex).unwrap();
            x.ms.prepare(&mut x.ex, &mut x.f, &d2).unwrap();
            sum.patches += m.patches;
            sum.fallback_cells += m.fallback_cells;
        });
    }
    assert_eq!(sum, moved, "{what}: the devices moved other patches than one device");
    for (d, dev) in run.devs.iter_mut().enumerate() {
        check_owners(dev, d, &d2, what);
    }
    if run.sa {
        // the caller owes the wall distance of the slots the regrid filled
        let len = run.len;
        let r = &mut run.reference;
        give_distances(&mut r.ex, &mut r.f, &d2, len, true);
        for dev in run.devs.iter_mut() {
            on!(dev, |x| give_distances(&mut x.ex, &mut x.f, &d2, len, false));
        }
    }
    run.links = comp_devices::links(&mut dyns(&mut run.devs)).unwrap();
    comp_devices::restrict_all(&mut dyns(&mut run.devs), &run.links).unwrap();
    moved
}

/// C3b: chains of steps and random regrids (with the conservation) on 2 devices (the GPU
/// among them when there is one) and 3 CPU devices: the owned patches hold the bits of one
/// device after every step and every regrid.
#[test]
fn comp_devices_regrid_chain_like_one() {
    let gpu = gpu_ok();
    let mut runs = 0;
    let mut moved_total = 0;
    for (ci, case) in cases().iter().enumerate().take(2) {
        let setup = Setup {
            storage: Storage::Fp64,
            reflux: Reflux::MassMomentum,
            finest: L_MAX as usize,
            aa: false,
            int: false,
            sa: false,
            field: false,
        };
        for (n_dev, with_gpu) in [(2usize, gpu), (3, false)] {
            let mut rng = Rng(907 + 13 * ci as u64 + n_dev as u64);
            let cuts = random_cuts(&case.topo, n_dev, &mut rng);
            let ks = kinds(n_dev, with_gpu);
            let mut run = start(case, &ks, &cuts, &setup);
            let what = format!("{}, devices {ks:?}", case.name);
            for (k, p) in PLAN.iter().enumerate() {
                step_all(&mut run);
                check(&mut run, &format!("{what}, step {}", k + 1), true);
                let Some(p) = *p else { continue };
                let rname = format!("{what}, regrid after step {}", k + 1);
                let moved = regrid(&mut run, &mut rng, p, &rname);
                let n = check(&mut run, &rname, false);
                println!(
                    "{rname}: {} patches moved ({} fallback cells), {n} patches besides the ghosts, {} rows in the new lists: bits of one device",
                    moved.patches,
                    moved.fallback_cells,
                    run.links.rows()
                );
                moved_total += moved.patches;
            }
            println!(
                "{what}: {} patches at the end, fallback cells of the steps {}",
                run.reference.ms.derived().n_patches(),
                run.reference.ms.fallback_cells()
            );
            runs += 1;
        }
    }
    assert!(runs >= 4, "only {runs} runs");
    assert!(moved_total > 0, "no regrid moved a patch");
}

// ------------------------------------------------------------------ the AA layout (C4e)

/// Regrids after even steps only (AA, C-D16).
const PLAN_AA: [Plan; 8] = [None, Some((2, 0.0)), None, Some((0, 1.0)), None, Some((1, 0.3)), None, Some((1, 1.0))];

/// C4e: the AA layout on 2 devices and 3 (the GPU among them when there is one), static
/// meshes over odd and even steps, and chains of regrids after even steps: the owned patches
/// hold the bits of one AA device (F where each cell's next step reads it).
#[test]
fn comp_devices_aa_like_one() {
    let gpu = gpu_ok();
    let mut runs = 0;
    for (ci, case) in cases().iter().enumerate() {
        let setup = Setup {
            storage: Storage::Fp64,
            reflux: Reflux::MassMomentum,
            finest: case.topo.num_levels() - 1,
            aa: true,
            int: false,
            sa: false,
            field: false,
        };
        for (n_dev, with_gpu) in [(2usize, false), (3, gpu)] {
            let mut rng = Rng(101 + 7 * ci as u64 + n_dev as u64);
            let cuts = random_cuts(&case.topo, n_dev, &mut rng);
            let ks = kinds(n_dev, with_gpu);
            let mut run = start(case, &ks, &cuts, &setup);
            let what = format!("{} AA, devices {ks:?}", case.name);
            check(&mut run, &format!("{what}, start"), false);
            for k in 0..STEPS + 1 {
                step_all(&mut run);
                check(&mut run, &format!("{what}, step {}", k + 1), true);
            }
            println!("{what}: {} steps, {} rows in the lists: bits of one AA device", STEPS + 1, run.links.rows());
            runs += 1;
        }
    }
    for (ci, case) in cases().iter().enumerate().take(2) {
        let setup = Setup {
            storage: Storage::Fp64,
            reflux: Reflux::MassMomentum,
            finest: L_MAX as usize,
            aa: true,
            int: false,
            sa: false,
            field: false,
        };
        for (n_dev, with_gpu) in [(2usize, gpu), (3, false)] {
            let mut rng = Rng(1907 + 13 * ci as u64 + n_dev as u64);
            let cuts = random_cuts(&case.topo, n_dev, &mut rng);
            let ks = kinds(n_dev, with_gpu);
            let mut run = start(case, &ks, &cuts, &setup);
            let what = format!("{} AA chain, devices {ks:?}", case.name);
            let mut moved = 0;
            for (k, p) in PLAN_AA.iter().enumerate() {
                step_all(&mut run);
                check(&mut run, &format!("{what}, step {}", k + 1), true);
                let Some(p) = *p else { continue };
                let rname = format!("{what}, regrid after step {}", k + 1);
                moved += regrid(&mut run, &mut rng, p, &rname).patches;
                check(&mut run, &rname, false);
            }
            assert!(moved > 0, "{what}: nothing moved");
            println!(
                "{what}: {moved} patches moved, {} patches at the end: bits of one AA device",
                run.reference.ms.derived().n_patches()
            );
            runs += 1;
        }
    }
    assert!(runs >= 10, "only {runs} runs");
}

// ------------------------------------------------------------------ the integer path (C5e)

/// C5e: the integer path on 2 devices and 3 (the GPU among them when there is one): static
/// meshes with two buffers, and chains of regrids with AA: the owned patches hold the bits of
/// one device and the range records agree (0).
#[test]
fn comp_devices_int_like_one() {
    let gpu = gpu_ok();
    let fx = Storage::Fx64 { frac: 60 };
    let mut runs = 0;
    for (ci, case) in cases().iter().enumerate() {
        let setup = Setup {
            storage: fx,
            reflux: Reflux::MassMomentum,
            finest: case.topo.num_levels() - 1,
            aa: false,
            int: true,
            sa: false,
            field: false,
        };
        for (n_dev, with_gpu) in [(2usize, false), (3, gpu)] {
            let mut rng = Rng(301 + 7 * ci as u64 + n_dev as u64);
            let cuts = random_cuts(&case.topo, n_dev, &mut rng);
            let ks = kinds(n_dev, with_gpu);
            let mut run = start(case, &ks, &cuts, &setup);
            let what = format!("{} integer path, devices {ks:?}", case.name);
            check(&mut run, &format!("{what}, start"), false);
            for k in 0..STEPS {
                step_all(&mut run);
                check(&mut run, &format!("{what}, step {}", k + 1), true);
            }
            println!("{what}: {STEPS} steps: bits of one device, range record 0");
            runs += 1;
        }
    }
    for (ci, case) in cases().iter().enumerate().take(2) {
        let setup = Setup {
            storage: fx,
            reflux: Reflux::MassMomentum,
            finest: L_MAX as usize,
            aa: true,
            int: true,
            sa: false,
            field: false,
        };
        let n_dev = 2;
        let mut rng = Rng(2907 + 13 * ci as u64);
        let cuts = random_cuts(&case.topo, n_dev, &mut rng);
        let ks = kinds(n_dev, gpu);
        let mut run = start(case, &ks, &cuts, &setup);
        let what = format!("{} integer path AA chain, devices {ks:?}", case.name);
        let mut moved = 0;
        for (k, p) in PLAN_AA.iter().enumerate().take(6) {
            step_all(&mut run);
            check(&mut run, &format!("{what}, step {}", k + 1), true);
            let Some(p) = *p else { continue };
            let rname = format!("{what}, regrid after step {}", k + 1);
            moved += regrid(&mut run, &mut rng, p, &rname).patches;
            check(&mut run, &rname, false);
        }
        assert!(moved > 0, "{what}: nothing moved");
        println!("{what}: {moved} patches moved: bits of one device, range record 0");
        runs += 1;
    }
    assert!(runs >= 8, "only {runs} runs");
}

// ------------------------------------------------------------------ load movement (14.40)

/// Meshes whose finest level has patches with 26 neighbours of their own level.
fn transit_cases() -> Vec<Case> {
    vec![
        // level 1 everywhere: no ghosts
        Case {
            name: "all fine, 2 levels, 3^3",
            topo: nested([3, 3, 3], &[([0, 0, 0], [3, 3, 3])]),
        },
        // a fine box: ghosts around the finest level
        Case {
            name: "fine box, 2 levels, 5^3",
            topo: nested([5, 5, 5], &[([1, 1, 1], [4, 4, 4])]),
        },
        // three levels: two windows in every level-0 step
        Case {
            name: "nested 3 levels, 4^3",
            topo: nested([4, 4, 4], &[([0, 0, 0], [4, 4, 3]), ([2, 2, 1], [6, 6, 5])]),
        },
    ]
}

#[derive(Clone, Copy, Debug)]
enum Buffer {
    Cpu,
    Gpu,
}

fn make_lane(home: usize, buffer: Buffer, capacity: u64) -> Lane {
    make_lane_rows(home, buffer, capacity, TransitRows::default())
}

/// [`make_lane`] with a buffer for the rows `rows` (those of the run).
fn make_lane_rows(home: usize, buffer: Buffer, capacity: u64, rows: TransitRows) -> Lane {
    Lane::new(home, make_exec(buffer, capacity, rows), 3)
}

fn make_exec(buffer: Buffer, capacity: u64, rows: TransitRows) -> Box<dyn TransitExec> {
    match buffer {
        Buffer::Cpu => Box::new(CpuTransit::new_rows(capacity, Split { threads: 3, grain: 1 }, rows)),
        Buffer::Gpu => Box::new(GpuTransit::new_rows(0, capacity, rows).unwrap()),
    }
}

/// A buffer that waits before it asks for a chunk, so that the others take more of them.
struct Late(Box<dyn TransitExec>, std::time::Duration);

impl TransitExec for Late {
    fn capacity(&self) -> u64 {
        self.0.capacity()
    }
    fn rows(&self) -> TransitRows {
        self.0.rows()
    }
    fn sides(&self) -> usize {
        self.0.sides()
    }
    fn run(&mut self, chunks: &[Chunk], win: &WindowSteps, work: ChunkWork<'_>) -> Result<RunTimes, lbm_kernels::KernelError> {
        let (ChunkWork { take, pack, put }, wait) = (work, self.1);
        let mut late = || {
            std::thread::sleep(wait);
            take()
        };
        self.0.run(chunks, win, ChunkWork { take: &mut late, pack, put })
    }
}

/// What the plans of the lanes hold together.
#[derive(Clone, Copy, Debug, Default)]
struct Planned {
    candidates: u64,
    eligible: u64,
    moved: u64,
    loaded: u64,
    chunks: u64,
    /// Moved patches the home computes a ring on.
    border: u64,
    /// Results that wait for the end of the window, the border among them.
    held: u64,
    /// Rows a chunk reads from the free slots that keep them.
    kept: u64,
    /// Rows that wait outside the home's fields (14.50), the plans the places cut short, and
    /// the plans with rows in free slots and in side rows.
    side: u64,
    short: u64,
    mixed: u64,
    /// Moved patches next to a ghost, patches computed twice, the interface patches whose
    /// refluxing passes the buffers run, and the ghosts the home leaves out (load_queue.md
    /// Q-D2).
    edge: u64,
    twice: u64,
    ifaces: u64,
    idle: u64,
    /// Windows of one step (Q-D7): the ghosts and covered patches whose rows come back, the
    /// interface patches whose coarse refluxing pass the buffers run.
    back: u64,
    coarse: u64,
    /// Octants of covered patches the buffers restrict (Q-D13).
    covers: u64,
    /// Ghosts a chunk waits for (Q-D22).
    fills: u64,
    /// Plans whose home restricts before the window ends (Q-D21).
    open: u64,
    /// Chunks that may run in any order (Q-D26).
    any: u64,
}

impl Planned {
    fn add(&mut self, o: &Planned) {
        self.candidates += o.candidates;
        self.eligible += o.eligible;
        self.moved += o.moved;
        self.loaded += o.loaded;
        self.chunks += o.chunks;
        self.border += o.border;
        self.held += o.held;
        self.kept += o.kept;
        self.side += o.side;
        self.short += o.short;
        self.mixed += o.mixed;
        self.edge += o.edge;
        self.twice += o.twice;
        self.ifaces += o.ifaces;
        self.idle += o.idle;
        self.back += o.back;
        self.coarse += o.coarse;
        self.covers += o.covers;
        self.fills += o.fills;
        self.open += o.open;
        self.any += o.any;
    }
}

/// Plans every lane for the run's tree and checks the plan against its buffer.
fn plan_lanes(run: &mut Run, lanes: &mut [Lane], max_moved: u64, what: &str) -> Planned {
    plan_lanes_side(run, lanes, max_moved, 0, what)
}

/// [`plan_lanes`] with at most `side_bytes` bytes for the rows that wait outside the fields of
/// each home (14.50).
fn plan_lanes_side(run: &mut Run, lanes: &mut [Lane], max_moved: u64, side_bytes: u64, what: &str) -> Planned {
    run.stale_flux = vec![HashSet::new(); run.devs.len()];
    let mut sum = Planned::default();
    for lane in lanes.iter_mut() {
        comp_devices::plan_lane(&mut dyns(&mut run.devs), &run.links, lane, max_moved, side_bytes).unwrap();
        let p = lane.plan();
        assert_eq!(lane.side_bytes(), p.side_bytes(), "{what}: the lane's memory for its side rows");
        sum.add(&check_plan(p, lane.capacity(), max_moved, side_bytes, what));
        run.stale_flux[lane.home].extend(p.ring.iter().chain(&p.away).map(|&s| s as usize));
    }
    sum
}

/// Plans every lane for the windows of every level (at most `max_moved[l]` patches of level `l`)
/// and checks the plans; their counts by level.
fn plan_levels(run: &mut Run, lanes: &mut [Lane], max_moved: &[u64], side_bytes: u64, what: &str) -> Vec<Planned> {
    run.stale_flux = vec![HashSet::new(); run.devs.len()];
    let nl = run.reference.ms.derived().n_levels();
    let mut sums = vec![Planned::default(); nl];
    for lane in lanes.iter_mut() {
        comp_devices::plan_lane_levels(&mut dyns(&mut run.devs), &run.links, lane, &max_moved[..nl], side_bytes).unwrap();
        assert_eq!(lane.plans().len(), nl, "{what}: plans");
        // one memory for the side rows of every plan
        let most = lane.plans().iter().map(|p| p.side_bytes()).max().unwrap();
        assert!(lane.side_bytes() >= most && lane.side_bytes() <= side_bytes, "{what}: {} bytes of side rows for {most}", lane.side_bytes());
        for (l, p) in lane.plans().iter().enumerate() {
            if max_moved[l] == 0 {
                assert!(p.is_empty(), "{what}: level {l} moves");
                continue;
            }
            assert_eq!((p.level, p.steps), (l, if l + 1 == nl && l > 0 { 2 } else { 1 }), "{what}: windows");
            sums[l].add(&check_plan(p, lane.capacity(), max_moved[l], side_bytes, &format!("{what}, level {l}")));
            run.stale_flux[lane.home].extend(p.ring.iter().chain(&p.away).map(|&s| s as usize));
        }
    }
    sums
}

/// Checks a plan against its buffer of `cap` slots.
fn check_plan(p: &TransitPlan, cap: u64, max_moved: u64, side_bytes: u64, what: &str) -> Planned {
    {
        let mut owned = HashSet::new();
        let mut coarse = Vec::new();
        let mut sums = Vec::new();
        let mut covers = HashSet::new();
        let mut edge = 0;
        for (c, ch) in p.chunks.iter().enumerate() {
            assert!(ch.n() as u64 <= cap, "{what}: chunk {c} of {} patches in a buffer of {cap}", ch.n());
            assert!(ch.n_direct <= ch.n_owned && ch.n_owned <= ch.n() && ch.n_owned > 0, "{what}: chunk {c}");
            for &s in &ch.slots[..ch.n_owned] {
                assert!(owned.insert(s), "{what}: slot {s} moves twice");
            }
            assert!(ch.n_owned <= ch.n_calc && ch.n_calc <= ch.n_real && ch.n_real <= ch.n(), "{what}: chunk {c}");
            assert_eq!(ch.roles.len(), ch.n(), "{what}: chunk {c}: roles");
            let real = |r: u8| r == LBM_POOL_SLOT_REAL || r == LBM_POOL_SLOT_RING;
            for (i, &r) in ch.roles.iter().enumerate() {
                let row = &ch.nbr[i * Q..(i + 1) * Q];
                assert!(row.iter().all(|&x| x < ch.n() as i64), "{what}: chunk {c}: a neighbour outside the buffer");
                assert!([LBM_POOL_SLOT_REAL, LBM_POOL_SLOT_RING, LBM_POOL_SLOT_GHOST, LBM_POOL_SLOT_COVERED_RING].contains(&r), "{what}: chunk {c}: role {r}");
                if r == LBM_POOL_SLOT_REAL {
                    // every computed patch has its 26 neighbours in the buffer
                    assert!(i < ch.n_calc && row.iter().all(|&x| x >= 0), "{what}: chunk {c}: a computed patch without a neighbour");
                    edge += (i < ch.n_owned && row.iter().any(|&x| !real(ch.roles[x as usize]))) as u64;
                } else if i < ch.n_owned {
                    // the rows of a ghost or covered patch that come back: all that is next to it
                    // is computed here
                    assert!(p.steps == 1 && r != LBM_POOL_SLOT_RING, "{what}: chunk {c}: the rows of role {r} come back");
                    assert!(row.iter().all(|&x| x < 0 || ch.roles[x as usize] != LBM_POOL_SLOT_RING), "{what}: chunk {c}: a patch next to slot {i} is not computed");
                }
            }
            assert_eq!(ch.n_moved, ch.roles[..ch.n_owned].iter().filter(|&&r| r == LBM_POOL_SLOT_REAL).count(), "{what}: chunk {c}: moved patches");
            assert_eq!(ch.coarse.len(), ch.coarse_rows.len(), "{what}: chunk {c}: places for the sums of the coarse pass");
            for (&at, &row) in ch.coarse.iter().zip(&ch.coarse_rows) {
                assert!(row % 2 == 0 && (at as usize) < ch.n_owned && ch.roles[at as usize] == LBM_POOL_SLOT_REAL, "{what}: chunk {c}: the coarse pass of slot {at}");
                coarse.push(row / 2);
            }
            // the octants the buffer restricts: each once, of a moved patch that the coarse
            // refluxing does not change after its window
            for v in &ch.covers {
                let at = v.from as usize;
                assert!(at < ch.n_owned && ch.roles[at] == LBM_POOL_SLOT_REAL && !ch.coarse.contains(&v.from), "{what}: chunk {c}: the octant above slot {at}");
                assert!((0..8).contains(&v.octant) && covers.insert((v.to, v.octant)), "{what}: chunk {c}: octant {} of slot {} twice", v.octant, v.to);
            }
            // the interface patches: their ghost children are ghosts, and the real patches next
            // to these are computed
            assert_eq!(ch.ifaces.len(), ch.acc_rows.len(), "{what}: chunk {c}: places for the sums");
            for (it, &row) in ch.ifaces.iter().zip(&ch.acc_rows) {
                assert!(row % 2 == 1, "{what}: chunk {c}: the sums of the coarse pass at row {row}");
                sums.push(row / 2);
                assert!(it.kids.iter().any(|&g| g >= 0), "{what}: chunk {c}: an interface patch without ghosts");
                for g in it.kids.iter().filter(|&&g| g >= 0).map(|&g| g as usize) {
                    assert!(ch.roles[g] == LBM_POOL_SLOT_GHOST, "{what}: chunk {c}: the child {g} is no ghost");
                    assert_eq!(g < ch.n_owned, p.steps == 1, "{what}: chunk {c}: the rows of the child {g}");
                    assert!(
                        ch.nbr[g * Q..(g + 1) * Q].iter().all(|&x| x < 0 || ch.roles[x as usize] != LBM_POOL_SLOT_RING),
                        "{what}: chunk {c}: a patch next to the child {g} is not computed"
                    );
                }
            }
        }
        // the sums of an interface patch are made by one chunk
        sums.sort_unstable();
        assert_eq!(sums, p.ifaces, "{what}: interface patches");
        coarse.sort_unstable();
        assert_eq!(coarse, p.coarse, "{what}: interface patches of the coarse pass");
        assert_eq!(covers.len(), p.covers.len(), "{what}: octants the buffer restricts");
        assert!(p.steps == 1 || (p.coarse.is_empty() && p.back() == 0), "{what}: two steps");
        assert_eq!(p.restricts_open(), p.steps == 2 && !covers.is_empty(), "{what}: the end of the window");
        // the ghosts filled while the window is open: those no pass of the home reads and whose
        // rows are not kept, each with the first chunk that loads it
        let idle: HashSet<u64> = p.ghosts.iter().copied().collect();
        let kept: HashSet<u64> = p.snapshot.iter().copied().collect();
        let mut filled = HashSet::new();
        assert_eq!(p.fills.len(), p.chunks.len(), "{what}: ghosts by chunk");
        for (c, (ch, f)) in p.chunks.iter().zip(&p.fills).enumerate() {
            let here: HashSet<u64> = f.iter().copied().collect();
            assert!(here.len() == f.len() && f.iter().all(|s| idle.contains(s) && !kept.contains(s)), "{what}: chunk {c}: ghosts to fill");
            let mut loaded = 0;
            for (s, _) in ch.slots.iter().zip(&ch.roles).filter(|&(s, &r)| r == LBM_POOL_SLOT_GHOST && idle.contains(s)) {
                loaded += here.contains(s) as usize;
                assert!(here.contains(s) || filled.contains(s), "{what}: chunk {c} loads ghost {s} before it is filled");
            }
            assert_eq!(loaded, f.len(), "{what}: chunk {c} waits for a ghost it does not load");
            assert!(f.iter().all(|&s| filled.insert(s)), "{what}: chunk {c}: a ghost filled twice");
        }
        assert!(p.moved() <= max_moved && p.moved() <= p.eligible && p.eligible <= p.candidates, "{what}: {} moved of {} eligible", p.moved(), p.eligible);
        assert_eq!(p.ring.len() + p.away.len(), p.moved() as usize, "{what}: window roles");
        // the rows that wait: one free slot or one side row each, none of them a slot of the
        // plan's patches
        assert!(
            p.waiting() <= p.free + p.side_rows(),
            "{what}: {} rows wait in {} free slots and {} side rows",
            p.waiting(),
            p.free,
            p.side_rows()
        );
        assert_eq!((p.kept_at.len(), p.held_at.len()), (p.snapshot.len(), p.held.len()), "{what}: places of the rows that wait");
        let used: HashSet<u64> = p.chunks.iter().flat_map(|c| &c.slots).chain(&p.snapshot).copied().collect();
        let mut places = HashSet::new();
        for &s in p.kept_at.iter().chain(&p.held_at) {
            assert!(places.insert(s) && !used.contains(&s), "{what}: slot {s} keeps two rows or holds a patch");
        }
        // the side rows (14.50): the kept ones first, each once, within the bytes given, and
        // the lane holds their memory; a slot is used before a side row is
        let side = |list: &[u64]| -> Vec<u64> { list.iter().filter(|&&s| s & SIDE != 0).map(|&s| s & !SIDE).collect() };
        let (mut sk, mut sh) = (side(&p.kept_at), side(&p.held_at));
        sk.sort_unstable();
        sh.sort_unstable();
        assert_eq!(sk, (0..p.side_kept).collect::<Vec<_>>(), "{what}: kept side rows");
        assert_eq!(sh, (p.side_kept..p.side_kept + p.side_held).collect::<Vec<_>>(), "{what}: held side rows");
        assert_eq!(p.side_bytes(), SideRows::bytes_of(p.rows, p.side_kept, p.side_held), "{what}: bytes of the side rows");
        assert!(p.side_bytes() <= side_bytes, "{what}: {} bytes of side rows, {side_bytes} given", p.side_bytes());
        assert!(p.side_rows() == 0 || p.waiting() - p.side_rows() == p.free, "{what}: side rows while {} of {} free slots are used", p.waiting() - p.side_rows(), p.free);
        for (c, ch) in p.chunks.iter().enumerate() {
            assert_eq!((ch.src.len(), ch.dst.len()), (ch.n(), ch.n_owned), "{what}: chunk {c}");
            assert_eq!(&ch.dst[..ch.n_direct], &ch.slots[..ch.n_direct], "{what}: chunk {c}: direct results");
            assert!(ch.dst[ch.n_direct..].iter().all(|s| places.contains(s)), "{what}: chunk {c}: held results");
            assert!(ch.src.iter().zip(&ch.slots).all(|(a, b)| a == b || places.contains(a)), "{what}: chunk {c}: sources");
        }
        // a chunk that runs in its turn writes no row that a later chunk reads, one that runs at
        // any time none that another one reads
        assert_eq!(p.held_ends.len(), p.chunks.len(), "{what}: held results by chunk");
        assert_eq!(p.held_ends.last().copied().unwrap_or(0), p.held.len(), "{what}: held results by chunk");
        let mut read: HashMap<u64, Vec<usize>> = HashMap::new();
        for (c, ch) in p.chunks.iter().enumerate() {
            let begin = if c == 0 { 0 } else { p.held_ends[c - 1] };
            assert_eq!(&ch.dst[ch.n_direct..], &p.held_at[begin..p.held_ends[c]], "{what}: chunk {c}: places of the held results");
            ch.src.iter().for_each(|&s| read.entry(s).or_default().push(c));
        }
        for (c, ch) in p.chunks.iter().enumerate() {
            for s in &ch.dst[..ch.n_direct] {
                let bad = read.get(s).into_iter().flatten().find(|&&r| r > c || (r < c && p.any_order));
                assert!(bad.is_none(), "{what}: chunk {c} of {} (any order {}) writes slot {s}, which chunk {bad:?} reads", p.chunks.len(), p.any_order);
            }
        }
        Planned {
            candidates: p.candidates,
            eligible: p.eligible,
            moved: p.moved(),
            loaded: p.loaded(),
            chunks: p.chunks.len() as u64,
            border: p.ring.len() as u64,
            held: p.held.len() as u64,
            kept: p.chunks.iter().map(|c| c.src.iter().zip(&c.slots).filter(|(a, b)| a != b).count() as u64).sum(),
            side: p.side_rows(),
            short: p.short as u64,
            mixed: (p.side_rows() > 0 && p.free > 0) as u64,
            edge,
            twice: p.twice(),
            ifaces: p.ifaces.len() as u64,
            idle: p.ghosts.len() as u64,
            back: p.back(),
            coarse: p.coarse.len() as u64,
            covers: p.covers.len() as u64,
            fills: filled.len() as u64,
            open: p.restricts_open() as u64,
            any: if p.any_order { p.chunks.len() as u64 } else { 0 },
        }
    }
}

/// The real patches of level `l > 0` under a covered patch with a slot (those far from every
/// coarser patch have none) and next to no covered patch of their own level.
fn under_covered(run: &mut Run, l: usize) -> u64 {
    let d = run.reference.ms.derived().clone();
    let ex = &mut run.reference.ex;
    let (up, r) = (d.ranges[l - 1], d.ranges[l]);
    let real: HashSet<u64> = ex.get_list(List::PatchSlots, r[0], r[1] - r[0]).unwrap().into_iter().collect();
    let covered: HashSet<u64> = ex.get_list(List::PatchSlots, r[2], r[3] - r[2]).unwrap().into_iter().collect();
    let kids = ex.get_table(Table::Covered, d.cov_off[l - 1] * 8, (up[3] - up[2]) * 8).unwrap();
    let mut n = 0;
    for k in kids.into_iter().filter(|&k| k >= 0).map(|k| k as u64).filter(|k| real.contains(k)) {
        let row = ex.get_table(Table::Nbr, k * Q as u64, Q as u64).unwrap();
        n += row.iter().all(|&x| x < 0 || !covered.contains(&(x as u64))) as u64;
    }
    n
}

fn step_transit_all(run: &mut Run, lanes: &mut [Lane]) {
    let r = &mut run.reference;
    r.ms.step(&mut r.ex, &mut r.f).unwrap();
    comp_devices::step_transit(&mut dyns(&mut run.devs), &run.links, lanes).unwrap();
}

fn transit_setup(case: &Case, int: bool) -> Setup {
    Setup {
        storage: if int { Storage::Fx64 { frac: 60 } } else { Storage::Fp64 },
        reflux: Reflux::MassMomentum,
        finest: case.topo.num_levels() - 1,
        aa: true,
        int,
        sa: false,
        field: false,
    }
}

/// T1: one CPU device whose finest patches are computed in a CPU transit buffer: one chunk
/// that holds them all, many small chunks (their rings are other chunks' patches, so results
/// wait and rows come from the snapshot), and a part of the patches only (the home computes a
/// ring on the border): after every level-0 step the bits of one device without load
/// movement, on fp64 and on the integer path.
#[test]
fn comp_transit_one_device_like_one() {
    let mut all = Planned::default();
    let mut runs = 0;
    for (ci, case) in transit_cases().iter().enumerate() {
        for int in [false, true] {
            // the integer path on the first two meshes only (time)
            if int && ci == 2 {
                continue;
            }
            let setup = transit_setup(case, int);
            for (capacity, max_moved) in [(4096u64, u64::MAX), (64, u64::MAX), (48, 40)] {
                let mut rng = Rng(11);
                let cuts = random_cuts(&case.topo, 1, &mut rng);
                let ks = [Kind::Cpu(Split { threads: 5, grain: 1 })];
                let mut run = start(case, &ks, &cuts, &setup);
                let mut lanes = vec![make_lane(0, Buffer::Cpu, capacity)];
                let what = format!("{}, int {int}, buffer of {capacity}, at most {max_moved}", case.name);
                let p = plan_lanes(&mut run, &mut lanes, max_moved, &what);
                assert!(p.moved > 0, "{what}: nothing moves ({} eligible)", p.eligible);
                for k in 0..STEPS {
                    step_transit_all(&mut run, &mut lanes);
                    check(&mut run, &format!("{what}, step {}", k + 1), true);
                }
                println!("{what}: {p:?}: bits of one device");
                all.add(&p);
                runs += 1;
            }
        }
    }
    let t = comp_devices::take_times().transit;
    println!("{runs} runs, {all:?}, {t:?}");
    assert!(runs >= 15, "only {runs} runs");
    assert!(all.chunks > runs && all.border > 0 && all.held > all.border && all.kept > 0, "the plans miss a case: {all:?}");
    assert!(t.windows > 0 && t.moved > 0, "no window ran: {t:?}");
}

/// T2: several devices with random cuts, a lane for every device (CPU buffers; with a GPU
/// the CPU's patches go through a buffer on the GPU and the GPU's through a CPU buffer): the
/// owned patches hold the bits of one device.
#[test]
fn comp_transit_devices_like_one() {
    let gpu = gpu_ok();
    let mut all = Planned::default();
    let mut runs = 0;
    for (ci, case) in transit_cases().iter().enumerate() {
        for (n_dev, with_gpu, int) in [(2usize, false, false), (3, gpu, true), (2, gpu, false)] {
            if ci == 2 && int {
                continue;
            }
            let setup = transit_setup(case, int);
            let mut rng = Rng(4101 + 7 * ci as u64 + n_dev as u64);
            let cuts = random_cuts(&case.topo, n_dev, &mut rng);
            let ks = kinds(n_dev, with_gpu);
            let mut run = start(case, &ks, &cuts, &setup);
            let mut lanes: Vec<Lane> = ks
                .iter()
                .enumerate()
                .map(|(d, k)| {
                    // a GPU's patches through host memory, a CPU's through the GPU when there is one
                    let buffer = if with_gpu && matches!(k, Kind::Cpu(_)) { Buffer::Gpu } else { Buffer::Cpu };
                    make_lane(d, buffer, 72 + 8 * d as u64)
                })
                .collect();
            let what = format!("{}, int {int}, devices {ks:?}", case.name);
            let p = plan_lanes(&mut run, &mut lanes, u64::MAX, &what);
            for k in 0..STEPS {
                step_transit_all(&mut run, &mut lanes);
                check(&mut run, &format!("{what}, step {}", k + 1), true);
            }
            println!("{what}: {p:?}: bits of one device");
            all.add(&p);
            runs += 1;
        }
    }
    println!("{runs} runs, {all:?}");
    assert!(runs >= 8, "only {runs} runs");
    assert!(all.moved > 0 && all.chunks > 0 && all.border > 0, "the plans miss a case: {all:?}");
}

/// T4 (14.50, C-D81): the rows that wait outside the home's fields. The pools do not grow and
/// have no free slot, 30, or 60, fewer than the rows that wait. With no bytes for side rows
/// fewer patches move or none (C-D64); with all the bytes the plan asks for as many move as on
/// pools that grow, the rows that find no slot in side rows; with half of those bytes fewer
/// move. One CPU device and two, fp64 and the integer path; the buffers are CPU buffers, and
/// with a GPU the first device's is on the GPU (the layout of a run: the patches of the CPU
/// through a buffer on the GPU; the buffer's end does not know where the home's rows lie).
/// After every level-0 step the bits of one device without load movement.
#[test]
fn comp_transit_side_rows_like_one() {
    let gpu = gpu_ok();
    // [no bytes, all the bytes, half of them]
    let mut all = [Planned::default(); 3];
    let mut runs = 0;
    for (ci, case) in transit_cases().iter().enumerate() {
        for (n_dev, int, capacity, spare) in [(1usize, false, 64u64, 0u64), (1, true, 48, 30), (2, true, 72, 60)] {
            // the integer path on the first two meshes only (time)
            if int && ci == 2 {
                continue;
            }
            let setup = transit_setup(case, int);
            let ks: Vec<Kind> = [Split { threads: 5, grain: 1 }, Split { threads: 3, grain: 1 }][..n_dev].iter().map(|&s| Kind::Cpu(s)).collect();
            let what = format!("{}, int {int}, {n_dev} devices, buffers of {capacity}, {spare} free slots", case.name);
            let begin = |fixed: bool| {
                let mut rng = Rng(7001 + 13 * ci as u64 + n_dev as u64);
                let cuts = random_cuts(&case.topo, n_dev, &mut rng);
                let mut run = start(case, &ks, &cuts, &setup);
                for dev in &mut run.devs {
                    assert_eq!(dev.as_dyn().grow_slots(spare).unwrap(), spare > 0, "{what}: the pool before it is fixed");
                    on!(dev, |d| d.ex.fix_slots(fixed));
                }
                let lanes: Vec<Lane> = (0..n_dev).map(|d| make_lane(d, if gpu && d == 0 { Buffer::Gpu } else { Buffer::Cpu }, capacity)).collect();
                (run, lanes)
            };
            // what pools that grow move: every place the plans ask for
            let grown = {
                let (mut run, mut lanes) = begin(false);
                plan_lanes(&mut run, &mut lanes, u64::MAX, &format!("{what}, pools that grow"))
            };
            assert!(grown.moved > 0 && grown.side == 0, "{what}: pools that grow: {grown:?}");
            let mut full_bytes = 0u64;
            for (mode, name) in ["no bytes", "all the bytes", "half the bytes"].into_iter().enumerate() {
                let (mut run, mut lanes) = begin(true);
                let side_bytes = [0, u64::MAX, full_bytes / 2][mode];
                let what = format!("{what}, {name} for side rows");
                let p = plan_lanes_side(&mut run, &mut lanes, u64::MAX, side_bytes, &what);
                let held: u64 = lanes.iter().map(|l| l.side_bytes()).sum();
                match mode {
                    0 => assert!(p.side == 0 && held == 0 && p.moved <= grown.moved, "{what}: {p:?}"),
                    1 => {
                        assert_eq!((p.moved, p.loaded, p.chunks, p.short), (grown.moved, grown.loaded, grown.chunks, 0), "{what}: {p:?}, pools that grow {grown:?}");
                        full_bytes = lanes.iter().map(|l| l.side_bytes()).max().unwrap_or(0);
                    }
                    _ => assert!(p.moved <= grown.moved && held <= lanes.len() as u64 * side_bytes, "{what}: {p:?}, {held} bytes held"),
                }
                for k in 0..STEPS {
                    step_transit_all(&mut run, &mut lanes);
                    check(&mut run, &format!("{what}, step {}", k + 1), true);
                }
                // the memory of the side rows leaves with the plan
                for lane in &mut lanes {
                    lane.release();
                    assert_eq!(lane.side_bytes(), 0, "{what}: memory held after the release");
                }
                println!("{what}: {p:?}, {held} bytes of side rows: bits of one device");
                all[mode].add(&p);
                runs += 1;
            }
        }
    }
    println!("{runs} runs; no bytes {:?}; all the bytes {:?}; half the bytes {:?}", all[0], all[1], all[2]);
    assert!(runs >= 21, "only {runs} runs");
    // the free slots alone cut plans short (some patches move in them), side rows lift that
    // beside the free slots, and a part of the bytes lifts a part
    assert!(all[0].short > 0 && all[0].moved > 0 && all[0].moved < all[1].moved, "the free slots alone: {:?}", all[0]);
    assert!(all[1].side > 0 && all[1].short == 0 && all[1].mixed > 0, "all the bytes: {:?}", all[1]);
    assert!(all[2].side > 0 && all[2].short > 0 && all[2].mixed > 0 && all[2].moved > all[0].moved, "half the bytes: {:?}", all[2]);
}

/// T3: a chain of steps and regrids (after even steps, AA) with a new plan after every
/// regrid, on one device and on two: the bits of one device after every step and regrid.
#[test]
fn comp_transit_regrid_chain_like_one() {
    let gpu = gpu_ok();
    let cases = transit_cases();
    let case = &cases[1];
    let mut runs = 0;
    let mut edge = 0;
    for (n_dev, with_gpu, capacity) in [(1usize, false, 96u64), (1, false, 400), (2, gpu, 400)] {
        let setup = Setup {
            storage: Storage::Fx64 { frac: 60 },
            reflux: Reflux::MassMomentum,
            finest: L_MAX as usize,
            aa: true,
            int: true,
            sa: false,
            field: false,
        };
        let mut rng = Rng(5907 + n_dev as u64);
        let cuts = random_cuts(&case.topo, n_dev, &mut rng);
        let ks = if n_dev == 1 { vec![Kind::Cpu(Split { threads: 5, grain: 1 })] } else { kinds(n_dev, with_gpu) };
        let mut run = start(case, &ks, &cuts, &setup);
        let mut lanes: Vec<Lane> = ks
            .iter()
            .enumerate()
            .map(|(d, k)| make_lane(d, if with_gpu && matches!(k, Kind::Cpu(_)) { Buffer::Gpu } else { Buffer::Cpu }, capacity))
            .collect();
        let what = format!("{} chain, devices {ks:?}, buffers of {capacity}", case.name);
        let mut all = plan_lanes(&mut run, &mut lanes, u64::MAX, &what);
        let mut moved = 0;
        for (k, p) in PLAN_AA.iter().enumerate().take(6) {
            step_transit_all(&mut run, &mut lanes);
            check(&mut run, &format!("{what}, step {}", k + 1), true);
            let Some(p) = *p else { continue };
            let rname = format!("{what}, regrid after step {}", k + 1);
            moved += regrid(&mut run, &mut rng, p, &rname).patches;
            // the old plan is of the old patch list
            let planned = plan_lanes(&mut run, &mut lanes, u64::MAX, &rname);
            check(&mut run, &rname, false);
            println!("{rname}: {planned:?}");
            all.add(&planned);
        }
        assert!(moved > 0, "{what}: no regrid moved a patch");
        assert!(all.moved > 0, "{what}: nothing went through a buffer");
        println!("{what}: {all:?}: bits of one device");
        edge += all.edge;
        runs += 1;
    }
    assert_eq!(runs, 3);
    assert!(edge > 0, "no patch at the edge of its level moved");
}

/// T6 (load_queue.md Q-D2): patches at the edge of their level move too, and the fine refluxing
/// passes of the interface patches next to them run in the buffer. Meshes with ghosts around
/// the finest level; buffers that hold everything, buffers that take the edge in several
/// chunks (patches computed twice), and a part of the patches (interface patches shared with
/// patches that stay); refluxing of mass and momentum, of mass, and none; homes and buffers on
/// the CPU and on the GPU. Then several devices, whose cuts leave interface patches with ghosts
/// of two devices. After every level-0 step the bits of one device without load movement, the
/// covered patches and the coarse patches the sums correct among them.
#[test]
fn comp_transit_edge_like_one() {
    let gpu = gpu_ok();
    let mut all = Planned::default();
    let mut runs = 0;
    let cpu = Kind::Cpu(Split { threads: 5, grain: 1 });
    let places: &[(Kind, Buffer)] = if gpu {
        &[
            (cpu, Buffer::Cpu),
            (cpu, Buffer::Gpu),
            (Kind::Gpu, Buffer::Gpu),
            (Kind::Gpu, Buffer::Cpu),
        ]
    } else {
        &[(cpu, Buffer::Cpu)]
    };
    for case in &transit_cases()[1..] {
        for &(home, buffer) in places {
            for (int, reflux) in [
                (false, Reflux::MassMomentum),
                (true, Reflux::MassMomentum),
                (true, Reflux::Mass),
                (true, Reflux::Off),
            ] {
                let setup = Setup {
                    reflux,
                    ..transit_setup(case, int)
                };
                for (capacity, max_moved) in [(4096u64, u64::MAX), (400, u64::MAX), (300, 90)] {
                    let what = format!("{}, int {int}, {reflux:?}, home {home:?}, {buffer:?} buffer of {capacity}, at most {max_moved}", case.name);
                    let mut rng = Rng(11);
                    let cuts = random_cuts(&case.topo, 1, &mut rng);
                    let mut run = start(case, &[home], &cuts, &setup);
                    let mut lanes = vec![make_lane(0, buffer, capacity)];
                    let p = plan_lanes(&mut run, &mut lanes, max_moved, &what);
                    assert!(p.edge > 0, "{what}: no patch at the edge moves: {p:?}");
                    assert_eq!(p.ifaces > 0, reflux != Reflux::Off, "{what}: {p:?}");
                    if capacity == 4096 {
                        // everything in one chunk, nothing twice, no ghost left to the home
                        assert_eq!((p.moved, p.chunks, p.twice, p.border), (p.eligible, 1, 0, 0), "{what}: {p:?}");
                        assert!(p.idle > 0, "{what}: {p:?}");
                    }
                    for k in 0..STEPS {
                        step_transit_all(&mut run, &mut lanes);
                        check(&mut run, &format!("{what}, step {}", k + 1), true);
                    }
                    println!("{what}: {p:?}: bits of one device");
                    all.add(&p);
                    runs += 1;
                }
            }
        }
    }
    assert!(all.twice > 0 && all.border > 0 && all.chunks > runs, "the plans miss a case: {all:?}");
    let mut several = Planned::default();
    for (ci, case) in transit_cases().iter().enumerate().skip(1) {
        for (n_dev, with_gpu, int) in [(2usize, false, false), (2, gpu, true), (3, gpu, true)] {
            let setup = transit_setup(case, int);
            let mut rng = Rng(9103 + 5 * ci as u64 + n_dev as u64);
            let cuts = random_cuts(&case.topo, n_dev, &mut rng);
            let ks = kinds(n_dev, with_gpu);
            let mut run = start(case, &ks, &cuts, &setup);
            let mut lanes: Vec<Lane> = ks
                .iter()
                .enumerate()
                .map(|(d, k)| {
                    let buffer = if with_gpu && matches!(k, Kind::Cpu(_)) { Buffer::Gpu } else { Buffer::Cpu };
                    make_lane(d, buffer, 400)
                })
                .collect();
            let what = format!("{}, int {int}, devices {ks:?}, buffers of 400", case.name);
            let p = plan_lanes(&mut run, &mut lanes, u64::MAX, &what);
            for k in 0..STEPS {
                step_transit_all(&mut run, &mut lanes);
                check(&mut run, &format!("{what}, step {}", k + 1), true);
            }
            println!("{what}: {p:?}: bits of one device");
            several.add(&p);
            runs += 1;
        }
    }
    println!("{runs} runs, one device {all:?}, several {several:?}");
    assert!(several.edge > 0 && several.ifaces > 0, "the plans of several devices miss a case: {several:?}");
}

/// The meshes of T7: those of the finest level's windows, a box one patch wide (a patch of level
/// 0 is its own neighbour, one of level 1 has the same neighbour on both sides), and a random one.
fn level_cases() -> Vec<Case> {
    let mut v = transit_cases();
    v.push(Case {
        name: "one patch wide, 3 levels, 6x5x1",
        topo: nested([6, 5, 1], &[([1, 1, 0], [5, 4, 1]), ([4, 4, 0], [8, 7, 2])]),
    });
    v.extend(cases().into_iter().skip(2));
    v
}

/// T7 (load_queue.md Q-D7): patches of every level move. The windows of a level above the finest
/// are one step of it: the ghosts and the covered patches next to the moved ones come back, the
/// fine refluxing sums go on from one window to the next, the coarse ones are made in the buffer.
/// One device, homes and buffers on the CPU and the GPU; buffers that hold everything, buffers
/// that take a level in several chunks, a part of every level, and one level alone; refluxing of
/// mass and momentum, of mass, and none. After every level-0 step (odd ones leave level 0 at
/// parity 1) the bits of one device without load movement, the covered patches among them.
#[test]
fn comp_transit_levels_like_one() {
    let gpu = gpu_ok();
    let mut all: Vec<Planned> = vec![Planned::default(); 3];
    let mut runs = 0;
    let cpu = Kind::Cpu(Split { threads: 5, grain: 1 });
    let places: &[(Kind, Buffer)] = if gpu {
        &[
            (cpu, Buffer::Cpu),
            (cpu, Buffer::Gpu),
            (Kind::Gpu, Buffer::Gpu),
            (Kind::Gpu, Buffer::Cpu),
        ]
    } else {
        &[(cpu, Buffer::Cpu)]
    };
    for (ci, case) in level_cases().iter().enumerate() {
        let nl = case.topo.num_levels();
        for (pi, &(home, buffer)) in places.iter().enumerate() {
            for (int, reflux) in [
                (true, Reflux::MassMomentum),
                (false, Reflux::MassMomentum),
                (true, Reflux::Mass),
                (true, Reflux::Off),
            ] {
                // the choices of refluxing on the meshes of the windows of the finest level only,
                // the last places on the integer path only (time)
                if (ci >= 3 && reflux != Reflux::MassMomentum) || (pi >= 2 && !int) {
                    continue;
                }
                let setup = Setup {
                    reflux,
                    ..transit_setup(case, int)
                };
                let mut amounts = vec![(4096u64, vec![u64::MAX; nl]), (400, vec![u64::MAX; nl]), (300, vec![70; nl])];
                if int && reflux == Reflux::MassMomentum {
                    amounts.extend((0..nl - 1).map(|l| (400, (0..nl).map(|k| if k == l { u64::MAX } else { 0 }).collect())));
                }
                for (capacity, max_moved) in amounts {
                    let what = format!("{}, int {int}, {reflux:?}, home {home:?}, {buffer:?} buffer of {capacity}, at most {max_moved:?}", case.name);
                    let mut rng = Rng(11);
                    let cuts = random_cuts(&case.topo, 1, &mut rng);
                    let mut run = start(case, &[home], &cuts, &setup);
                    let mut lanes = vec![make_lane(0, buffer, capacity)];
                    let p = plan_levels(&mut run, &mut lanes, &max_moved, 0, &what);
                    for (l, p) in p.iter().enumerate().filter(|&(l, _)| max_moved[l] == u64::MAX && reflux != Reflux::Off) {
                        // one device owns everything: every patch of the level moves
                        let n = lanes[0].plans()[l].candidates;
                        assert_eq!((p.moved, p.eligible, p.border), (n, n, 0), "{what}, level {l}: {p:?}");
                        if capacity == 4096 {
                            assert_eq!((p.chunks, p.twice, p.held), ((n > 0) as u64, 0, 0), "{what}, level {l}: {p:?}");
                        }
                        // the buffer restricts every patch that moves, lies under a covered one
                        // and that no refluxing changes after its window, when the home is in
                        // host memory (Q-D13)
                        let restricts = COVERS && l > 0 && matches!(home, Kind::Cpu(_));
                        assert_eq!(p.covers, if restricts { under_covered(&mut run, l) } else { 0 }, "{what}, level {l}: {p:?}");
                    }
                    for k in 0..STEPS {
                        step_transit_all(&mut run, &mut lanes);
                        check(&mut run, &format!("{what}, step {}", k + 1), true);
                    }
                    println!("{what}: {p:?}: bits of one device");
                    for (a, p) in all.iter_mut().zip(&p) {
                        a.add(p);
                    }
                    runs += 1;
                }
            }
        }
    }
    // a force that depends on the position: the buffer takes the centres of the covered cells from
    // the origins of their children (Q-D13)
    for case in &transit_cases()[..2] {
        for &(home, buffer) in places {
            for int in [true, false] {
                let setup = Setup {
                    field: true,
                    ..transit_setup(case, int)
                };
                let mut rng = Rng(11);
                let cuts = random_cuts(&case.topo, 1, &mut rng);
                let mut run = start(case, &[home], &cuts, &setup);
                let mut lanes = vec![make_lane(0, buffer, 400)];
                let what = format!("{}, int {int}, a field of forces, home {home:?}, {buffer:?} buffer of 400", case.name);
                let p = plan_levels(&mut run, &mut lanes, &vec![u64::MAX; case.topo.num_levels()], 0, &what);
                for k in 0..STEPS {
                    step_transit_all(&mut run, &mut lanes);
                    check(&mut run, &format!("{what}, step {}", k + 1), true);
                }
                println!("{what}: {p:?}: bits of one device");
                runs += 1;
            }
        }
    }
    println!("{runs} runs, by level {all:?}");
    assert!(runs >= 40, "only {runs} runs");
    for (l, a) in all.iter().enumerate() {
        assert!(a.moved > 0 && a.twice > 0 && a.border > 0 && a.held > a.border && a.kept > 0 && a.edge > 0 && a.idle > 0, "the plans of level {l} miss a case: {a:?}");
        assert_eq!((a.ifaces > 0, a.coarse > 0, a.back > 0, a.covers > 0), (l > 0, l < 2, l < 2, COVERS && l > 0), "level {l}: {a:?}");
        assert_eq!((a.fills > 0, a.open > 0), (l > 0, COVERS && l > 0), "level {l}: {a:?}");
    }
}

/// T8 (load_queue.md Q-D26): the chunks of a window in one queue for one buffer and for several,
/// on one device and on two, with buffers that come late, so that each of them takes chunks: the
/// bits of one device, whichever buffer takes which.
#[test]
fn comp_transit_queue_like_one() {
    let gpu = gpu_ok();
    let late = std::time::Duration::from_millis(3);
    let cpu = Kind::Cpu(Split { threads: 5, grain: 1 });
    let fast = if gpu { Buffer::Gpu } else { Buffer::Cpu };
    // the buffers of a lane and whether each comes late
    let lists: [&[(Buffer, bool)]; 4] = [
        &[(fast, true)],
        &[(Buffer::Cpu, false), (fast, false)],
        &[(fast, true), (Buffer::Cpu, false)],
        &[(fast, false), (Buffer::Cpu, true), (Buffer::Cpu, false)],
    ];
    comp_devices::take_times();
    let (mut sum, mut runs) = (Planned::default(), 0);
    for (ci, case) in level_cases().iter().enumerate() {
        let nl = case.topo.num_levels();
        for (ti, &buffers) in lists.iter().enumerate() {
            for n_dev in [1usize, 2] {
                let int = (ci + ti + n_dev) % 4 != 0;
                let sa = int && (ci + ti) % 3 == 0;
                let reflux = [Reflux::MassMomentum, Reflux::Mass, Reflux::Off][if int && !sa { (ci + ti) % 3 } else { 0 }];
                let setup = Setup {
                    reflux,
                    sa,
                    ..transit_setup(case, int)
                };
                let rows = TransitRows { sa, sst: false };
                let mut rng = Rng(8101 + 13 * ci as u64 + ti as u64);
                let cuts = random_cuts(&case.topo, n_dev, &mut rng);
                let ks = vec![cpu; n_dev];
                let mut run = start(case, &ks, &cuts, &setup);
                let capacity = [400, 200, 4096][(ci + ti) % 3];
                let exec = |b: Buffer, is_late: bool| -> Box<dyn TransitExec> {
                    let mut e = make_exec(b, capacity, rows);
                    // pieces of any size give the same bits
                    e.set_pieces(Pieces { slots: 37, bytes: 100_000 });
                    if is_late { Box::new(Late(e, late)) } else { e }
                };
                let mut lanes: Vec<Lane> = (0..n_dev)
                    .map(|d| {
                        let mut lane = Lane::new(d, exec(buffers[0].0, buffers[0].1), 3);
                        lane.execs.extend(buffers[1..].iter().map(|&(b, l)| exec(b, l)));
                        lane
                    })
                    .collect();
                let what = format!("{}, int {int}, model {sa}, {reflux:?}, {n_dev} devices, buffers {buffers:?} of {capacity}", case.name);
                let p = plan_levels(&mut run, &mut lanes, &vec![u64::MAX; nl], 0, &what);
                for k in 0..STEPS {
                    step_transit_all(&mut run, &mut lanes);
                    check(&mut run, &format!("{what}, step {}", k + 1), true);
                }
                let t = comp_devices::take_times().transit;
                println!("{what}: {p:?}: bits of one device ({} patches in the buffers)", t.moved);
                p.iter().for_each(|p| sum.add(p));
                runs += 1;
            }
        }
    }
    println!("{runs} runs: {sum:?}");
    assert!(sum.any > 0 && sum.any < sum.chunks && sum.back > 0 && sum.ifaces > 0, "the queues miss a case: {sum:?}");
}

/// T7 on several devices: random cuts on every level, so parents and children, ghosts and covered
/// patches of a device lie next to patches of another one; a lane for every device. Then pools
/// without a free slot, whose rows wait in side rows that the plans of all levels share, and
/// chains of regrids with new plans after each, with the Spalart-Allmaras model too.
#[test]
fn comp_transit_levels_devices_like_one() {
    let gpu = gpu_ok();
    let mut all: Vec<Planned> = vec![Planned::default(); 3];
    let mut runs = 0;
    let lanes_of = |ks: &[Kind], with_gpu: bool, capacity: u64, rows: TransitRows| -> Vec<Lane> {
        ks.iter()
            .enumerate()
            .map(|(d, k)| make_lane_rows(d, if with_gpu && matches!(k, Kind::Cpu(_)) { Buffer::Gpu } else { Buffer::Cpu }, capacity, rows))
            .collect()
    };
    // and a box whose level 0 has patches away from every patch of another device
    let wide = Case {
        name: "nested 3 levels, 12x8x6",
        topo: nested([12, 8, 6], &[([3, 2, 2], [9, 6, 4]), ([9, 6, 5], [14, 10, 7])]),
    };
    for (ci, case) in level_cases().iter().chain([&wide]).enumerate() {
        let nl = case.topo.num_levels();
        for (n_dev, with_gpu, int, capacity) in [(2usize, false, false, 400u64), (2, gpu, true, 400), (3, gpu, true, 150)] {
            let setup = transit_setup(case, int);
            let mut rng = Rng(6007 + 11 * ci as u64 + n_dev as u64);
            let cuts = random_cuts(&case.topo, n_dev, &mut rng);
            let ks = kinds(n_dev, with_gpu);
            let mut run = start(case, &ks, &cuts, &setup);
            let mut lanes = lanes_of(&ks, with_gpu, capacity, TransitRows::default());
            let what = format!("{}, int {int}, devices {ks:?}, buffers of {capacity}", case.name);
            let p = plan_levels(&mut run, &mut lanes, &vec![u64::MAX; nl], 0, &what);
            for k in 0..STEPS {
                step_transit_all(&mut run, &mut lanes);
                check(&mut run, &format!("{what}, step {}", k + 1), true);
            }
            println!("{what}: {p:?}: bits of one device");
            for (a, p) in all.iter_mut().zip(&p) {
                a.add(p);
            }
            runs += 1;
        }
    }
    println!("{runs} runs on several devices, by level {all:?}");
    assert!(all.iter().all(|a| a.moved > 0 && a.eligible < a.candidates), "the plans of several devices miss a case: {all:?}");
    // pools without a free slot: all the side rows the plans ask for, and a third of them
    let mut side = [0u64; 2];
    for case in &level_cases()[2..4] {
        let nl = case.topo.num_levels();
        let setup = transit_setup(case, true);
        let ks = [Kind::Cpu(Split { threads: 5, grain: 1 })];
        let mut most = 0;
        for mode in 0..2 {
            let mut rng = Rng(7001);
            let cuts = random_cuts(&case.topo, 1, &mut rng);
            let mut run = start(case, &ks, &cuts, &setup);
            for dev in &mut run.devs {
                on!(dev, |d| d.ex.fix_slots(true));
            }
            let mut lanes = vec![make_lane(0, if gpu { Buffer::Gpu } else { Buffer::Cpu }, 130)];
            let side_bytes = [u64::MAX, most / 3][mode];
            let what = format!("{}, a pool without free slots, {side_bytes} bytes of side rows", case.name);
            let p = plan_levels(&mut run, &mut lanes, &vec![u64::MAX; nl], side_bytes, &what);
            most = most.max(lanes[0].side_bytes());
            for k in 0..STEPS {
                step_transit_all(&mut run, &mut lanes);
                check(&mut run, &format!("{what}, step {}", k + 1), true);
            }
            println!("{what}: {} bytes held, {p:?}: bits of one device", lanes[0].side_bytes());
            side[mode] += p.iter().map(|p| p.side).sum::<u64>();
            runs += 1;
        }
    }
    assert!(side[0] > side[1] && side[1] > 0, "side rows: {side:?}");
    // chains of regrids
    let cases = level_cases();
    let case = &cases[2];
    for (n_dev, with_gpu, sa) in [(1usize, false, false), (2, gpu, false), (2, gpu, true)] {
        let setup = Setup {
            storage: Storage::Fx64 { frac: 60 },
            reflux: Reflux::MassMomentum,
            finest: L_MAX as usize,
            aa: true,
            int: true,
            sa,
            field: false,
        };
        let mut rng = Rng(5907 + n_dev as u64);
        let cuts = random_cuts(&case.topo, n_dev, &mut rng);
        let ks = if n_dev == 1 { vec![Kind::Cpu(Split { threads: 5, grain: 1 })] } else { kinds(n_dev, with_gpu) };
        let mut run = start(case, &ks, &cuts, &setup);
        let mut lanes = lanes_of(&ks, with_gpu, 300, TransitRows { sa, sst: false });
        let what = format!("{} chain, model {sa}, devices {ks:?}", case.name);
        let most = [u64::MAX; L_MAX as usize + 1];
        plan_levels(&mut run, &mut lanes, &most, 0, &what);
        let (mut moved, mut through) = (0, 0);
        for (k, p) in PLAN_AA.iter().enumerate().take(6) {
            step_transit_all(&mut run, &mut lanes);
            check(&mut run, &format!("{what}, step {}", k + 1), true);
            let Some(p) = *p else { continue };
            let rname = format!("{what}, regrid after step {}", k + 1);
            moved += regrid(&mut run, &mut rng, p, &rname).patches;
            // the old plans are of the old patch list
            let planned = plan_levels(&mut run, &mut lanes, &most, 0, &rname);
            check(&mut run, &rname, false);
            let nl = planned.len();
            through += planned[..nl - 1].iter().map(|p| p.moved).sum::<u64>();
            println!("{rname}: {planned:?}");
        }
        assert!(moved > 0 && through > 0, "{what}: {moved} patches of regrids, {through} above the finest level through a buffer");
        println!("{what}: bits of one device");
        runs += 1;
    }
    assert!(runs >= 22, "only {runs} runs");
}

// ------------------------------------------------------------------ the Spalart-Allmaras model (K5)

/// The viscosity of the model's runs (as tests/comp_sa.rs): small, so that `nu~` of up to 23
/// times it stays inside the diffusion bound on the finest level.
const SA_NU: f64 = 5e-4;

/// The stored `nu~` of the model's runs at a point of the pulse: 3 to 23 times the viscosity.
fn sa_nt(nu: f64, p: &Point) -> f64 {
    nu * (3.0 + 20.0 * p.drho / 0.02)
}

/// The wall distance of the model's runs at `x`, as level `l` stores it (cells of the level):
/// 2 to 10 level-0 cells. No wall is there: the model's wall terms act as if one were.
fn sa_dist(len: [f64; 3], x: [f64; 3], l: usize) -> f32 {
    let d = 6.0 + 4.0 * (2.0 * std::f64::consts::PI / len[1] * (x[1] - 0.2 * len[1])).cos();
    (d * (1u64 << l) as f64) as f32
}

/// The wall distance of every patch the device owns (of every patch when `single`): what the
/// caller owes the slots a regrid filled (turbulence.md 9.5).
fn give_distances<E: TreeExec + lbm_pool::comp_step::CompStepExec>(
    ex: &mut E,
    f: &mut E::CompStepFields,
    derived: &Derived,
    len: [f64; 3],
    single: bool,
) {
    let s = snapshot(ex, derived).unwrap();
    let (mut slots, mut packed) = (Vec::new(), Vec::new());
    for k in 0..s.patches.len() {
        let slot = s.patch_slots[k];
        let node = s.patches[k] as usize;
        if slot == u64::MAX || (!single && s.nodes.need[node] & NEED_OWN == 0) {
            continue;
        }
        let l = s.nodes.level[node] as usize;
        let key = PatchKey::from_morton(l as u8, s.nodes.key[node]);
        slots.push(slot);
        for c in 0..CELLS {
            packed.extend_from_slice(&sa_dist(len, centre(key, c), l).to_le_bytes());
        }
    }
    ex.comp_scatter(f, &[CompRows::Dist], &slots, &packed).unwrap();
}

/// How many values of `a` and `b` differ in their bits.
fn changed(a: &[f64], b: &[f64]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

/// C6 (turbulence.md 9.8, K5): the Spalart-Allmaras model on 2 devices and 3 (the GPU among
/// them when there is one). Static meshes with fp64 and two buffers and with the integer path
/// and AA, and chains of regrids after even steps with the integer path and AA: the owned
/// patches hold the bits of one device, `nu~` and the wall distance among them, and the range
/// records agree (0). The copies no exchange wrote hold poison in `nu~` too.
#[test]
fn comp_devices_sa_like_one() {
    let gpu = gpu_ok();
    let fx = Storage::Fx64 { frac: 60 };
    let mut runs = 0;
    for (ci, case) in cases().iter().enumerate() {
        for (storage, aa, int) in [(Storage::Fp64, false, false), (fx, true, true)] {
            let setup = Setup {
                storage,
                reflux: Reflux::MassMomentum,
                finest: case.topo.num_levels() - 1,
                aa,
                int,
                sa: true,
                field: false,
            };
            for (n_dev, with_gpu) in [(2usize, false), (3, gpu)] {
                let mut rng = Rng(301 + 7 * ci as u64 + n_dev as u64);
                let cuts = random_cuts(&case.topo, n_dev, &mut rng);
                let ks = kinds(n_dev, with_gpu);
                let mut run = start(case, &ks, &cuts, &setup);
                let what = format!("{} with the model, {}, devices {ks:?}", case.name, if int { "integer path AA" } else { "fp64" });
                check(&mut run, &format!("{what}, start"), false);
                let first = run.reference.f.comp.nt.clone();
                for k in 0..STEPS + 1 {
                    step_all(&mut run);
                    check(&mut run, &format!("{what}, step {}", k + 1), true);
                }
                let moved = changed(&first, &run.reference.f.comp.nt);
                assert!(moved > 0, "{what}: nu~ did not change");
                assert_eq!(comp_devices::range_record(&mut dyns(&mut run.devs)).unwrap(), 0, "{what}: range record");
                println!(
                    "{what}: {} steps, {} rows in the lists: bits of one device, nu~ (changed in {moved} cells) and the wall distance among them",
                    STEPS + 1,
                    run.links.rows()
                );
                runs += 1;
            }
        }
    }
    for (ci, case) in cases().iter().enumerate().take(2) {
        let setup = Setup {
            storage: fx,
            reflux: Reflux::MassMomentum,
            finest: L_MAX as usize,
            aa: true,
            int: true,
            sa: true,
            field: false,
        };
        for (n_dev, with_gpu) in [(2usize, gpu), (3, false)] {
            let mut rng = Rng(2907 + 13 * ci as u64 + n_dev as u64);
            let cuts = random_cuts(&case.topo, n_dev, &mut rng);
            let ks = kinds(n_dev, with_gpu);
            let mut run = start(case, &ks, &cuts, &setup);
            let what = format!("{} with the model, integer path AA chain, devices {ks:?}", case.name);
            let mut moved = 0;
            for (k, p) in PLAN_AA.iter().enumerate() {
                step_all(&mut run);
                check(&mut run, &format!("{what}, step {}", k + 1), true);
                let Some(p) = *p else { continue };
                let rname = format!("{what}, regrid after step {}", k + 1);
                moved += regrid(&mut run, &mut rng, p, &rname).patches;
                check(&mut run, &rname, false);
            }
            assert!(moved > 0, "{what}: nothing moved");
            assert_eq!(comp_devices::range_record(&mut dyns(&mut run.devs)).unwrap(), 0, "{what}: range record");
            println!(
                "{what}: {moved} patches moved, {} patches at the end: bits of one device, nu~ and the wall distance among them",
                run.reference.ms.derived().n_patches()
            );
            runs += 1;
        }
    }
    assert!(runs >= 16, "only {runs} runs");
}

// ------------------------------------------------------------------ load movement with the model (K5b)

/// T5 (turbulence.md 9.8, K5b): load movement with the Spalart-Allmaras model: the buffer
/// takes `nu~` and the wall distance with the patches. One CPU device with a CPU buffer (one
/// chunk, many chunks, a part of the patches), two devices and three with a lane each (with a
/// GPU the CPU's patches through a buffer on the GPU), a pool without free slots whose rows
/// wait in side rows, and a chain of regrids with a new plan after each: after every level-0
/// step and regrid the bits of one device without load movement, `nu~` and the wall distance
/// among them, and the range records are 0. A buffer without the model's rows is refused.
#[test]
fn comp_transit_sa_like_one() {
    let gpu = gpu_ok();
    let rows = TransitRows { sa: true, sst: false };
    let sa_setup = |case: &Case, int: bool| Setup {
        sa: true,
        ..transit_setup(case, int)
    };
    let mut all = Planned::default();
    let mut runs = 0;
    // one device
    for (ci, case) in transit_cases().iter().enumerate() {
        for int in [false, true] {
            // the integer path on the first two meshes only (time)
            if int && ci == 2 {
                continue;
            }
            let setup = sa_setup(case, int);
            for (capacity, max_moved) in [(4096u64, u64::MAX), (400, u64::MAX), (64, u64::MAX), (48, 40)] {
                let mut rng = Rng(11);
                let cuts = random_cuts(&case.topo, 1, &mut rng);
                let ks = [Kind::Cpu(Split { threads: 5, grain: 1 })];
                let mut run = start(case, &ks, &cuts, &setup);
                let mut lanes = vec![make_lane_rows(0, Buffer::Cpu, capacity, rows)];
                let what = format!("{} with the model, int {int}, buffer of {capacity}, at most {max_moved}", case.name);
                let p = plan_lanes(&mut run, &mut lanes, max_moved, &what);
                assert!(p.moved > 0, "{what}: nothing moves ({} eligible)", p.eligible);
                let first = run.reference.f.comp.nt.clone();
                for k in 0..STEPS {
                    step_transit_all(&mut run, &mut lanes);
                    check(&mut run, &format!("{what}, step {}", k + 1), true);
                }
                let moved = changed(&first, &run.reference.f.comp.nt);
                assert!(moved > 0, "{what}: nu~ did not change");
                assert_eq!(comp_devices::range_record(&mut dyns(&mut run.devs)).unwrap(), 0, "{what}: range record");
                println!("{what}: {p:?}: bits of one device, nu~ (changed in {moved} cells) and the wall distance among them");
                all.add(&p);
                runs += 1;
            }
        }
    }
    assert!(all.chunks > runs && all.border > 0 && all.held > all.border && all.kept > 0, "the plans of one device miss a case: {all:?}");
    assert!(all.edge > 0 && all.twice > 0 && all.ifaces > 0, "no patch at the edge of its level moved: {all:?}");
    // several devices, a lane for each
    let mut several = Planned::default();
    for (ci, case) in transit_cases().iter().enumerate() {
        for (n_dev, with_gpu, int) in [(2usize, false, false), (3, gpu, true), (2, gpu, true)] {
            if ci == 2 && int {
                continue;
            }
            let setup = sa_setup(case, int);
            let mut rng = Rng(4101 + 7 * ci as u64 + n_dev as u64);
            let cuts = random_cuts(&case.topo, n_dev, &mut rng);
            let ks = kinds(n_dev, with_gpu);
            let mut run = start(case, &ks, &cuts, &setup);
            let mut lanes: Vec<Lane> = ks
                .iter()
                .enumerate()
                .map(|(d, k)| {
                    let buffer = if with_gpu && matches!(k, Kind::Cpu(_)) { Buffer::Gpu } else { Buffer::Cpu };
                    make_lane_rows(d, buffer, 72 + 8 * d as u64, rows)
                })
                .collect();
            let what = format!("{} with the model, int {int}, devices {ks:?}", case.name);
            let p = plan_lanes(&mut run, &mut lanes, u64::MAX, &what);
            for k in 0..STEPS {
                step_transit_all(&mut run, &mut lanes);
                check(&mut run, &format!("{what}, step {}", k + 1), true);
            }
            assert_eq!(comp_devices::range_record(&mut dyns(&mut run.devs)).unwrap(), 0, "{what}: range record");
            println!("{what}: {p:?}: bits of one device");
            several.add(&p);
            runs += 1;
        }
    }
    assert!(several.moved > 0 && several.chunks > 0 && several.border > 0, "the plans of several devices miss a case: {several:?}");
    // a pool without free slots: the rows that wait lie in side rows (14.50), which have the
    // model's rows too
    {
        let cases = transit_cases();
        let case = &cases[1];
        let setup = sa_setup(case, true);
        let ks = [Kind::Cpu(Split { threads: 5, grain: 1 })];
        let mut rng = Rng(7001);
        let cuts = random_cuts(&case.topo, 1, &mut rng);
        let mut run = start(case, &ks, &cuts, &setup);
        for dev in &mut run.devs {
            on!(dev, |d| d.ex.fix_slots(true));
        }
        let mut lanes = vec![make_lane_rows(0, if gpu { Buffer::Gpu } else { Buffer::Cpu }, 64, rows)];
        let what = format!("{} with the model, a pool without free slots", case.name);
        let p = plan_lanes_side(&mut run, &mut lanes, u64::MAX, u64::MAX, &what);
        assert!(p.moved > 0 && p.side > 0, "{what}: {p:?}");
        let bytes = lanes[0].side_bytes();
        let plan = lanes[0].plan();
        assert_eq!(
            bytes,
            plan.side_kept * rows.up_bytes() as u64 + plan.side_held * rows.down_bytes() as u64,
            "{what}: the side rows have the model's rows"
        );
        for k in 0..STEPS {
            step_transit_all(&mut run, &mut lanes);
            check(&mut run, &format!("{what}, step {}", k + 1), true);
        }
        for lane in &mut lanes {
            lane.release();
        }
        println!("{what}: {p:?}, {bytes} bytes of side rows: bits of one device");
        runs += 1;
    }
    // a chain of regrids, a new plan after each
    {
        let cases = transit_cases();
        let case = &cases[1];
        for (n_dev, with_gpu) in [(1usize, false), (2, gpu)] {
            let setup = Setup {
                storage: Storage::Fx64 { frac: 60 },
                reflux: Reflux::MassMomentum,
                finest: L_MAX as usize,
                aa: true,
                int: true,
                sa: true,
                field: false,
            };
            let mut rng = Rng(5907 + n_dev as u64);
            let cuts = random_cuts(&case.topo, n_dev, &mut rng);
            let ks = if n_dev == 1 { vec![Kind::Cpu(Split { threads: 5, grain: 1 })] } else { kinds(n_dev, with_gpu) };
            let mut run = start(case, &ks, &cuts, &setup);
            let mut lanes: Vec<Lane> = ks
                .iter()
                .enumerate()
                .map(|(d, k)| make_lane_rows(d, if with_gpu && matches!(k, Kind::Cpu(_)) { Buffer::Gpu } else { Buffer::Cpu }, 96, rows))
                .collect();
            let what = format!("{} with the model, chain, devices {ks:?}", case.name);
            let mut sum = plan_lanes(&mut run, &mut lanes, u64::MAX, &what);
            let mut moved = 0;
            for (k, p) in PLAN_AA.iter().enumerate().take(6) {
                step_transit_all(&mut run, &mut lanes);
                check(&mut run, &format!("{what}, step {}", k + 1), true);
                let Some(p) = *p else { continue };
                let rname = format!("{what}, regrid after step {}", k + 1);
                moved += regrid(&mut run, &mut rng, p, &rname).patches;
                let planned = plan_lanes(&mut run, &mut lanes, u64::MAX, &rname);
                check(&mut run, &rname, false);
                sum.add(&planned);
            }
            assert!(moved > 0, "{what}: no regrid moved a patch");
            assert!(sum.moved > 0, "{what}: nothing went through a buffer");
            assert_eq!(comp_devices::range_record(&mut dyns(&mut run.devs)).unwrap(), 0, "{what}: range record");
            println!("{what}: {sum:?}: bits of one device");
            runs += 1;
        }
    }
    // a buffer without the model's rows does not serve a run with the model
    {
        let cases = transit_cases();
        let case = &cases[0];
        let setup = sa_setup(case, false);
        let ks = [Kind::Cpu(Split { threads: 5, grain: 1 })];
        let mut rng = Rng(11);
        let cuts = random_cuts(&case.topo, 1, &mut rng);
        let mut run = start(case, &ks, &cuts, &setup);
        let mut lane = make_lane(0, Buffer::Cpu, 64);
        let e = comp_devices::plan_lane(&mut dyns(&mut run.devs), &run.links, &mut lane, u64::MAX, 0);
        assert!(e.is_err(), "a buffer without the model's rows was taken");
    }
    println!("{runs} runs with the model");
    assert!(runs >= 22, "only {runs} runs");
}
