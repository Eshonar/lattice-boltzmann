//! The multi-level step on several devices (`docs/spec/amr_pool.md` 13.9, test S3): every
//! device steps only the patches it owns, and the exchanges between the passes (M, the pushed
//! F back to the owner, the F the fine refluxing pass reads, the children of covered patches)
//! give every owned patch the bits of the same step on one device, on static meshes and over
//! a chain of regrids, for CPU devices with several splits and a GPU among them.

use std::collections::HashMap;

use lbm_amr::{MultiLevel, level_params};
use lbm_kernels::force::Force;
use lbm_kernels::{Params, Storage};
use lbm_mesh::{AdaptOptions, Bands, Domain, PatchKey, Pinned, Topology, adapt};
use lbm_pool::data_move::{GpuSlotFields, MoveExec, Moved, SlotFields};
use lbm_pool::devices::{self, Device, Links, StepDevice};
use lbm_pool::multi::{self, Cuts, NEED_MSRC, NEED_OWN, Placement, SlotRows};
use lbm_pool::step::{GpuStepFields, MultiStep, Reflux, StepFields, StepOp};
use lbm_pool::tree::{
    self, DecideOptions, Derived, Forest, Pool, Snapshot, TreeBox, TreeExec, decide, derive, finish, load,
    restructure, snapshot,
};
use lbm_pool::{CpuTree, GpuTree, Split};

const CELLS: usize = 64;
const Q: usize = 27;
const MACRO: usize = 4;
const THREADS: usize = 4;
const STEPS: usize = 3;
/// What a copy holds before an exchange writes it: a NaN that no pass makes.
const POISON: u64 = 0x7ff8_dead_beef_0001;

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

// ------------------------------------------------------------------ meshes (as tests/step.rs)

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

fn random_case(n0: [u32; 3], periodic: [bool; 3], seed: u64, rounds: usize, p: f64, max_patches: usize) -> Topology {
    for s in seed..seed + 200 {
        let t = random_mesh(n0, periodic, s, rounds, p);
        let full = t.num_levels() == rounds + 1 && (0..t.num_levels()).all(|l| !t.level_range(l).is_empty());
        if full && t.num_patches() <= max_patches {
            return t;
        }
    }
    panic!("no random mesh with {rounds} levels and every level present from seed {seed}");
}

fn ball_mesh(n: u32, periodic: bool, c: [f64; 3], r: f64, level: u8) -> Topology {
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
    Bands::build(domain, &walls).unwrap().base().clone()
}

struct Case {
    name: &'static str,
    topo: Topology,
    ball: Option<([f64; 3], f64)>,
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "nested 3 levels, 8^3 periodic",
            topo: nested([8, 8, 8], &[([1, 2, 2], [5, 6, 7]), ([4, 6, 6], [8, 10, 10])]),
            ball: None,
        },
        Case {
            name: "random 3 levels, 6x4x3 periodic in x",
            topo: random_case([6, 4, 3], [true, false, false], 4, 2, 0.04, 6000),
            ball: None,
        },
        Case {
            name: "ball, level 2, closed",
            topo: ball_mesh(8, false, [4.1, 3.9, 4.2], 1.1, 2),
            ball: Some(([16.4, 15.6, 16.8], 4.4)),
        },
    ]
}

fn flag_of(ball: Option<([f64; 3], f64)>, key: PatchKey, c: usize) -> u8 {
    let Some((centre, r)) = ball else { return 0 };
    let dx = 1.0 / (1u64 << key.level) as f64;
    let cell = [c & 3, (c >> 2) & 3, c >> 4];
    let x: [f64; 3] = [0, 1, 2].map(|a| (4.0 * key.coords[a] as f64 + cell[a] as f64 + 0.5) * dx);
    let d2: f64 = (0..3).map(|a| (x[a] - centre[a]).powi(2)).sum();
    if d2 < r * r { 1 } else { 0 }
}

fn field(x: [f64; 3]) -> lbm_amr::CellState {
    let c = [7.0, 9.0, 8.0];
    let r2: f64 = (0..3).map(|a| (x[a] - c[a]).powi(2)).sum();
    let mut s = lbm_amr::CellState::uniform(2e-3 * (-r2 / 18.0).exp(), [0.04, 0.02 + 0.001 * x[2], -0.01]);
    s.grad[2][1] = 0.001;
    s
}

fn p0() -> Params {
    Params::new(2e-3, 0.6)
}

const OPTS: DecideOptions = DecideOptions {
    max_level: 4,
    min_level: 1,
    buffer: 1,
    locked: false,
};

fn level_prm() -> Vec<Params> {
    (0..=OPTS.max_level as usize).map(|l| level_params(&p0(), l).unwrap()).collect()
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
            let mut cut: Vec<u64> = (1..n).map(|_| codes[rng.below(codes.len() as u64) as usize]).collect();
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

/// One device of a run (the reference is a `Device<CpuTree>` on its own).
enum Dev {
    Cpu(Device<CpuTree>),
    Gpu(Device<GpuTree>),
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
    fn as_dyn(&mut self) -> &mut dyn StepDevice {
        match self {
            Dev::Cpu(d) => d,
            Dev::Gpu(d) => d,
        }
    }

    fn host(&self) -> StepFields {
        match self {
            Dev::Cpu(d) => d.f.clone(),
            Dev::Gpu(d) => d.f.download().unwrap(),
        }
    }

    /// The fields raised to the slot capacity, with the flags of every patch of `s` when given.
    fn regrow(&mut self, s: Option<&Snapshot>, ball: Option<([f64; 3], f64)>) {
        match self {
            Dev::Cpu(d) => {
                let cap = d.ex.capacity(Pool::Slots).unwrap();
                d.f.grow(cap);
                if let Some(s) = s {
                    set_flags(s, ball, &mut d.f.slots);
                }
            }
            Dev::Gpu(d) => {
                let cap = d.ex.capacity(Pool::Slots).unwrap();
                let mut h = d.f.slots.download().unwrap();
                h.grow(cap);
                if let Some(s) = s {
                    set_flags(s, ball, &mut h);
                }
                d.f.slots = GpuSlotFields::upload(0, &h).unwrap();
            }
        }
    }
}

fn dyns(devs: &mut [Dev]) -> Vec<&mut dyn StepDevice> {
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
fn slot_map<E: TreeExec>(ex: &mut E, d: &Derived) -> HashMap<(u8, u64), (usize, u8)> {
    let s = snapshot(ex, d).unwrap();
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

/// The role of every patch (real, ghost, covered) by (level, Morton code), for messages.
fn role_map<E: TreeExec>(ex: &mut E, d: &Derived) -> HashMap<(u8, u64), &'static str> {
    let s = snapshot(ex, d).unwrap();
    let mut map = HashMap::new();
    for (l, r) in d.ranges.iter().enumerate() {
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

/// The state of `ml` in the patches this device owns; its copies hold `POISON` in F and M, so
/// that a pass that read a copy no exchange wrote would show.
fn fields_for<E: TreeExec>(ex: &mut E, d: &Derived, ml: &MultiLevel) -> StepFields {
    let map = slot_map(ex, d);
    let cap = ex.capacity(Pool::Slots).unwrap();
    let mut f = SlotFields::new(cap);
    let mut f1 = vec![0u64; cap as usize * Q * CELLS];
    let mut seen = 0;
    for (l, level) in ml.levels.iter().enumerate() {
        let fsrc = level.host.f_src_bits();
        let m = level.host.m();
        let flags = level.host.flags();
        for (p, k) in level.keys.iter().enumerate() {
            let Some(&(s, need)) = map.get(&(l as u8, k.morton())) else { continue };
            seen += 1;
            f.flags[s * CELLS..(s + 1) * CELLS].copy_from_slice(&flags[p * CELLS..(p + 1) * CELLS]);
            let row = Q * CELLS;
            if need & NEED_OWN != 0 {
                f.f[s * row..(s + 1) * row].copy_from_slice(&fsrc[p * row..(p + 1) * row]);
                f.m[s * MACRO * CELLS..(s + 1) * MACRO * CELLS]
                    .copy_from_slice(&m[p * MACRO * CELLS..(p + 1) * MACRO * CELLS]);
            } else {
                f.f[s * row..(s + 1) * row].fill(POISON);
                f1[s * row..(s + 1) * row].fill(POISON);
                f.m[s * MACRO * CELLS..(s + 1) * MACRO * CELLS].fill(f64::from_bits(POISON));
            }
        }
    }
    assert_eq!(seen, map.len(), "every kept patch is a patch of lbm-amr");
    let mut sf = StepFields::new(f, vec![[0.0; 3]]);
    sf.f1 = f1;
    sf
}

/// The owner table of a device names, for every patch it keeps, the device whose need bits
/// say it owns the patch: `d` exactly where this device has `NEED_OWN`.
fn check_owners(dev: &mut Dev, d: usize, derived: &Derived, what: &str) {
    dev.as_dyn().sync().unwrap();
    let owners = match dev {
        Dev::Cpu(x) => x.f.owners().to_vec(),
        Dev::Gpu(x) => x.f.owners().unwrap(),
    };
    let map = on!(dev, |x| slot_map(&mut x.ex, derived));
    let roles = on!(dev, |x| role_map(&mut x.ex, derived));
    for (key, &(s, need)) in &map {
        let mine = owners[s] as usize == d;
        assert!(
            mine == (need & NEED_OWN != 0),
            "{what}: device {d}, level {} key {:#x} ({}): owner table {}, need {need:#x}",
            key.0,
            key.1,
            roles[key],
            owners[s]
        );
    }
}

fn make_dev(kind: Kind, forest: &Forest, place: Placement, ml: &MultiLevel, reflux: Reflux) -> Dev {
    match kind {
        Kind::Cpu(split) => {
            let mut ex = CpuTree::new(forest.nodes.groups(), 1, split).unwrap();
            ex.set_placement(place).unwrap();
            load(&mut ex, forest).unwrap();
            let d = derive(&mut ex, &forest.tbox).unwrap();
            let mut f = fields_for(&mut ex, &d, ml);
            let mut ms = MultiStep::new(&mut ex, &mut f, &d, &level_prm(), Storage::Fp64).unwrap();
            ms.set_reflux(reflux);
            Dev::Cpu(Device { ex, f, ms })
        }
        Kind::Gpu => {
            let mut ex = GpuTree::new(0, forest.nodes.groups(), 1).unwrap();
            ex.set_placement(place).unwrap();
            load(&mut ex, forest).unwrap();
            let d = derive(&mut ex, &forest.tbox).unwrap();
            let host = fields_for(&mut ex, &d, ml);
            let mut f = GpuStepFields::upload(0, &host).unwrap();
            let mut ms = MultiStep::new(&mut ex, &mut f, &d, &level_prm(), Storage::Fp64).unwrap();
            ms.set_reflux(reflux);
            Dev::Gpu(Device { ex, f, ms })
        }
    }
}

/// One device and several devices on the same mesh, and the exchange lists of the devices.
struct Run {
    reference: Device<CpuTree>,
    devs: Vec<Dev>,
    links: Links,
    tbox: TreeBox,
    ball: Option<([f64; 3], f64)>,
}

fn start(case: &Case, kinds: &[Kind], cuts: &Cuts, reflux: Reflux) -> Option<Run> {
    let ball = case.ball;
    let mut ml =
        match MultiLevel::new(&case.topo, Storage::Fp64, &p0(), vec![[0.0; 3]], |k, c| flag_of(ball, k, c), THREADS) {
            Ok(ml) => ml,
            Err(e) => {
                println!("{}: lbm-amr refuses the mesh ({e}), skipped", case.name);
                return None;
            }
        };
    ml.init(field).unwrap();
    let forest = forest_of(&case.topo);
    let reference = match make_dev(Kind::Cpu(Split::serial()), &forest, Placement::single(), &ml, reflux) {
        Dev::Cpu(d) => d,
        Dev::Gpu(_) => unreachable!(),
    };
    let mut devs: Vec<Dev> = kinds
        .iter()
        .enumerate()
        .map(|(d, &k)| make_dev(k, &forest, Placement::new(d as u32, cuts.clone()).unwrap(), &ml, reflux))
        .collect();
    for (d, dev) in devs.iter().enumerate() {
        let derived = on!(dev, |x| x.ms.derived().clone());
        assert!(&derived == reference.ms.derived(), "{}: device {d} derived another patch list", case.name);
    }
    for (d, dev) in devs.iter_mut().enumerate() {
        check_owners(dev, d, reference.ms.derived(), case.name);
    }
    let links = devices::links(&mut dyns(&mut devs)).unwrap();
    Some(Run {
        reference,
        devs,
        links,
        tbox: forest.tbox,
        ball,
    })
}

/// Every patch a device owns against the reference: F of its level's current buffer and M,
/// on the fluid cells (a regrid's move leaves solid cells as the slot held them), and the
/// flags. After a regrid (`after_step` false) M and the ghost patches are left out: a regrid
/// leaves a ghost as its slot held it, and the next step rebuilds every ghost from the coarse
/// level before a pass reads it (`Prolong` before the level's `Macro`), so the slots of the
/// reference and of the devices, which differ, hold different leftovers there. Returns the
/// patches compared.
fn check(run: &mut Run, what: &str, after_step: bool) -> usize {
    let derived = run.reference.ms.derived().clone();
    let rmap = slot_map(&mut run.reference.ex, &derived);
    let roles = role_map(&mut run.reference.ex, &derived);
    let mut compared = 0;
    let rh = run.reference.f.clone();
    let nl = derived.n_levels();
    let parity: Vec<u8> = (0..nl).map(|l| run.reference.ms.parity(l)).collect();
    let mut owned: HashMap<(u8, u64), usize> = HashMap::new();
    let mut fallback = 0;
    for (d, dev) in run.devs.iter_mut().enumerate() {
        let h = dev.host();
        let (map, par, fb) = on!(dev, |x| {
            let m = slot_map(&mut x.ex, &derived);
            let p: Vec<u8> = (0..nl).map(|l| x.ms.parity(l)).collect();
            (m, p, x.ms.fallback_cells())
        });
        assert_eq!(par, parity, "{what}: device {d} parities");
        fallback += fb;
        for (&(l, key), &(s, need)) in &map {
            if need & NEED_OWN == 0 {
                continue;
            }
            *owned.entry((l, key)).or_default() += 1;
            let role = roles[&(l, key)];
            if !after_step && role == "ghost" {
                continue;
            }
            compared += 1;
            let (r, _) = rmap[&(l, key)];
            assert!(
                h.slots.flags[s * CELLS..(s + 1) * CELLS] == rh.slots.flags[r * CELLS..(r + 1) * CELLS],
                "{what}: device {d}, level {l} key {key:#x}: flags"
            );
            let p = parity[l as usize];
            let (fa, fb) = (h.f(p), rh.f(p));
            for c in 0..CELLS {
                if h.slots.flags[s * CELLS + c] != 0 {
                    continue;
                }
                for q in 0..Q {
                    let (a, b) = (fa[(s * Q + q) * CELLS + c], fb[(r * Q + q) * CELLS + c]);
                    if a != b {
                        panic!(
                            "{what}: device {d}, level {l} key {key:#x} ({role}), F{p}[{q}] cell {c}: {} vs one device {}",
                            f64::from_bits(a),
                            f64::from_bits(b)
                        );
                    }
                }
                if after_step {
                    for k in 0..MACRO {
                        let (a, b) = (h.slots.m[(s * MACRO + k) * CELLS + c], rh.slots.m[(r * MACRO + k) * CELLS + c]);
                        assert!(
                            a.to_bits() == b.to_bits(),
                            "{what}: device {d}, level {l} key {key:#x}, M[{k}] cell {c}: {a} vs one device {b}"
                        );
                    }
                }
            }
        }
    }
    assert_eq!(owned.len(), rmap.len(), "{what}: owned patches");
    assert!(owned.values().all(|&n| n == 1), "{what}: a patch with two owners");
    if after_step {
        assert_eq!(fallback, run.reference.ms.fallback_cells(), "{what}: fallback cells");
    }
    compared
}

fn step_all(run: &mut Run) {
    let r = &mut run.reference;
    r.ms.step(&mut r.ex, &mut r.f).unwrap();
    devices::step(&mut dyns(&mut run.devs), &run.links).unwrap();
}

/// S3a: static meshes on 2 and 3 devices, each refluxing choice on one case: after every
/// level-0 step the owned patches hold the bits of one device.
#[test]
fn devices_step_like_one() {
    let gpu = gpu_ok();
    let mut runs = 0;
    for (ci, case) in cases().iter().enumerate() {
        let refluxes: &[Reflux] = if ci == 0 {
            &[Reflux::MassMomentum, Reflux::Mass, Reflux::Off]
        } else {
            &[Reflux::MassMomentum]
        };
        for &reflux in refluxes {
            for (n_dev, with_gpu) in [(2usize, false), (3, gpu)] {
                let mut rng = Rng(101 + 7 * ci as u64 + n_dev as u64);
                let cuts = random_cuts(&case.topo, n_dev, &mut rng);
                let ks = kinds(n_dev, with_gpu);
                let Some(mut run) = start(case, &ks, &cuts, reflux) else { continue };
                let what = format!("{}, {reflux:?}, devices {ks:?}", case.name);
                for k in 0..STEPS {
                    step_all(&mut run);
                    let n = check(&mut run, &format!("{what}, step {}", k + 1), true);
                    if k + 1 == STEPS {
                        println!(
                            "{what}: {n} patches, {} rows exchanged, fallback {}: bits of one device",
                            run.links.rows(),
                            run.reference.ms.fallback_cells()
                        );
                    }
                }
                runs += 1;
            }
        }
    }
    assert!(runs >= 8, "only {runs} runs");
}

/// The force of level-0 step `k`: a frame that accelerates and turns (`Force::frame`), so that
/// the force of a cell depends on its position (the slot origins of every device) and its
/// velocity, and changes in every step.
fn frame(k: usize) -> Force {
    let s = k as f64;
    Force::frame(
        [1e-5 * (s + 1.0), -4e-6, 2e-6 * s],
        [2e-4 + 1e-5 * s, -1e-4, 3e-4],
        [1e-5, 0.0, -1e-5],
        [16.0, 15.0, 17.0],
    )
}

/// F-T6 (`docs/spec/force.md` 7): the force of a turning frame, a new one in every step, on 2
/// and 3 devices (the GPU among them when there is one), refluxing on: after every level-0
/// step the owned patches hold the bits of one device.
#[test]
fn devices_step_like_one_with_a_frame_force() {
    let gpu = gpu_ok();
    let mut runs = 0;
    for (ci, case) in cases().iter().enumerate().take(2) {
        for (n_dev, with_gpu) in [(2usize, false), (3, gpu)] {
            let mut rng = Rng(211 + 7 * ci as u64 + n_dev as u64);
            let cuts = random_cuts(&case.topo, n_dev, &mut rng);
            let ks = kinds(n_dev, with_gpu);
            let Some(mut run) = start(case, &ks, &cuts, Reflux::MassMomentum) else { continue };
            let what = format!("{}, frame force, devices {ks:?}", case.name);
            for k in 0..STEPS {
                let force = frame(k);
                run.reference.ms.set_force(&force).unwrap();
                for dev in run.devs.iter_mut() {
                    on!(dev, |x| x.ms.set_force(&force).unwrap());
                }
                step_all(&mut run);
                let n = check(&mut run, &format!("{what}, step {}", k + 1), true);
                if k + 1 == STEPS {
                    println!("{what}: {n} patches, {STEPS} steps: bits of one device");
                }
            }
            runs += 1;
        }
    }
    assert!(runs >= 2, "only {runs} runs");
}

// ------------------------------------------------------------------ regrids (S3b)

fn set_flags(s: &Snapshot, ball: Option<([f64; 3], f64)>, f: &mut SlotFields) {
    for k in 0..s.patches.len() {
        let slot = s.patch_slots[k];
        if slot == u64::MAX {
            continue;
        }
        let node = s.patches[k] as usize;
        let key = PatchKey::from_morton(s.nodes.level[node], s.nodes.key[node]);
        for c in 0..CELLS {
            f.flags[slot as usize * CELLS + c] = flag_of(ball, key, c);
        }
    }
}

/// One regrid between steps on the reference and on every device (13.7 with 8.6): align and
/// M, the same requests and decision everywhere, the move sources from their owners, the
/// change, the moves into owned patches with the conservation, the finish, then the level
/// structure and the covered patches (with the children exchanged) and the new lists.
fn regrid(run: &mut Run, rng: &mut Rng, p: (f64, f64), conserve: bool, what: &str) -> Moved {
    let ball = run.ball;
    let tbox = run.tbox;
    {
        let r = &mut run.reference;
        r.ms.align(&mut r.ex, &mut r.f).unwrap();
        r.ms.macro_all(&mut r.ex, &mut r.f).unwrap();
    }
    for dev in run.devs.iter_mut() {
        on!(dev, |x| {
            x.ms.align(&mut x.ex, &mut x.f).unwrap();
            x.ms.macro_all(&mut x.ex, &mut x.f).unwrap();
        });
    }
    let derived = run.reference.ms.derived().clone();
    // requests on the reference, copied to every device; the decision everywhere
    let g = run.reference.ex.hwm(Pool::Groups).unwrap();
    let mut rn = run.reference.ex.get_groups(0, g).unwrap();
    for i in 0..rn.state.len() {
        rn.dec[i] = 0;
        rn.lock[i] = 0;
        if rn.state[i] == tree::REAL {
            if rng.chance(p.0) {
                rn.dec[i] |= tree::DEC_SEED;
            }
            if rng.chance(p.1) {
                rn.dec[i] |= tree::DEC_COK;
            }
        }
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
    run.reference.f.grow(run.reference.ex.capacity(Pool::Slots).unwrap());
    run.reference.ex.save_rows().unwrap();
    for dev in run.devs.iter_mut() {
        dev.regrow(None, ball);
        on!(dev, |x| x.ex.save_rows().unwrap());
    }
    let n_patches = derived.n_patches();
    let nd = run.devs.len();
    for from in 0..nd {
        for to in 0..nd {
            if from == to {
                continue;
            }
            let (a, b) = (from as u32, to as u32);
            let (_, sf) = on!(&mut run.devs[from], |x| multi::peer_list(&mut x.ex, n_patches, a, b, NEED_MSRC).unwrap());
            let (_, st) = on!(&mut run.devs[to], |x| multi::peer_list(&mut x.ex, n_patches, a, b, NEED_MSRC).unwrap());
            assert_eq!(sf.len(), st.len(), "{what}: move source lists {from} -> {to}");
            let packed = on!(&mut run.devs[from], |x| x.f.slots.gather(&sf).unwrap());
            on!(&mut run.devs[to], |x| x.f.slots.scatter(&st, &packed).unwrap());
        }
    }
    // the change; the fields grown and the flags of every kept patch
    restructure(&mut run.reference.ex).unwrap();
    let d2 = derive(&mut run.reference.ex, &tbox).unwrap();
    {
        let r = &mut run.reference;
        let s = snapshot(&mut r.ex, &d2).unwrap();
        r.f.grow(r.ex.capacity(Pool::Slots).unwrap());
        set_flags(&s, ball, &mut r.f.slots);
    }
    for (d, dev) in run.devs.iter_mut().enumerate() {
        let (dd, s) = on!(dev, |x| {
            restructure(&mut x.ex).unwrap();
            let dd = derive(&mut x.ex, &tbox).unwrap();
            let s = snapshot(&mut x.ex, &dd).unwrap();
            (dd, s)
        });
        assert!(dd == d2, "{what}: device {d} derived another patch list");
        dev.regrow(Some(&s), ball);
    }
    // the moves, the finish, the level structure
    let moved = {
        let r = &mut run.reference;
        let m = r.ms.regrid_move(&mut r.ex, &mut r.f, &d2, conserve).unwrap();
        finish(&mut r.ex).unwrap();
        r.ms.regrid_end(&mut r.ex, &mut r.f, &d2).unwrap();
        m
    };
    let mut sum = Moved::default();
    for dev in run.devs.iter_mut() {
        on!(dev, |x| {
            let m = x.ms.regrid_move(&mut x.ex, &mut x.f, &d2, conserve).unwrap();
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
    run.links = devices::links(&mut dyns(&mut run.devs)).unwrap();
    devices::restrict_all(&mut dyns(&mut run.devs), &run.links).unwrap();
    moved
}

/// After level-0 step k + 1: a regrid with these refinement and merge probabilities, or none.
const PLAN: [Option<(f64, f64)>; 5] = [
    Some((0.02, 0.0)),
    None,
    Some((0.0, 1.0)),
    Some((0.01, 0.3)),
    None,
];

/// S3b: chains of steps and regrids (with the conservation) on 2 and 3 devices: the owned
/// patches hold the bits of one device after every step and every regrid.
#[test]
fn devices_regrid_chain_like_one() {
    let gpu = gpu_ok();
    let mut runs = 0;
    let mut moved_total = 0;
    for (ci, case) in cases().iter().enumerate() {
        if ci == 1 {
            continue;
        }
        for (n_dev, with_gpu) in [(2usize, gpu), (3, false)] {
            let mut rng = Rng(907 + 13 * ci as u64 + n_dev as u64);
            let cuts = random_cuts(&case.topo, n_dev, &mut rng);
            let ks = kinds(n_dev, with_gpu);
            let Some(mut run) = start(case, &ks, &cuts, Reflux::MassMomentum) else { continue };
            let what = format!("{}, devices {ks:?}", case.name);
            for (k, p) in PLAN.iter().enumerate() {
                step_all(&mut run);
                check(&mut run, &format!("{what}, step {}", k + 1), true);
                let Some(p) = *p else { continue };
                let rname = format!("{what}, regrid after step {}", k + 1);
                let moved = regrid(&mut run, &mut rng, p, true, &rname);
                let n = check(&mut run, &rname, false);
                println!(
                    "{rname}: {} patches moved, {n} patches besides the ghosts, {} rows in the new lists: bits of one device",
                    moved.patches,
                    run.links.rows()
                );
                moved_total += moved.patches;
            }
            runs += 1;
        }
    }
    assert!(runs >= 4, "only {runs} runs");
    assert!(moved_total > 0, "no regrid moved a patch");
}

// ------------------------------------------------------------------ GPU against CPU by pass (S3c)

/// The differences (at most 16) between two devices of the same placement, over every patch
/// both keep: flags, both F buffers and M on every cell, with the values both held before the
/// pass when `prev` has them; `prev` becomes the fields of now. Empty when they hold the same bits.
fn diffs(a: &mut Dev, b: &mut Dev, derived: &Derived, prev: &mut Option<(StepFields, StepFields)>) -> Vec<String> {
    a.as_dyn().sync().unwrap();
    b.as_dyn().sync().unwrap();
    let (ha, hb) = (a.host(), b.host());
    let ma = on!(a, |x| slot_map(&mut x.ex, derived));
    let mb = on!(b, |x| slot_map(&mut x.ex, derived));
    let roles = on!(a, |x| role_map(&mut x.ex, derived));
    let mut keys: Vec<_> = ma.keys().copied().collect();
    keys.sort_unstable();
    let mut out = Vec::new();
    'all: for key in keys {
        let (sa, need) = ma[&key];
        let Some(&(sb, _)) = mb.get(&key) else {
            out.push(format!("{key:?}: only on the first"));
            continue;
        };
        let tag = format!("level {} key {:#x} ({}, need {need:#x})", key.0, key.1, roles[&key]);
        for c in 0..CELLS {
            if ha.slots.flags[sa * CELLS + c] != hb.slots.flags[sb * CELLS + c] {
                out.push(format!("{tag}: flags of cell {c}"));
            }
            for p in 0..2u8 {
                for q in 0..Q {
                    let (ia, ib) = ((sa * Q + q) * CELLS + c, (sb * Q + q) * CELLS + c);
                    let (x, y) = (ha.f(p)[ia], hb.f(p)[ib]);
                    if x != y {
                        let before = prev.as_ref().map_or(String::new(), |(pa, pb)| {
                            format!(" (before {} vs {})", f64::from_bits(pa.f(p)[ia]), f64::from_bits(pb.f(p)[ib]))
                        });
                        out.push(format!(
                            "{tag}: F{p}[{q}] cell {c} (flag {}): {} vs {}{before}",
                            ha.slots.flags[sa * CELLS + c],
                            f64::from_bits(x),
                            f64::from_bits(y)
                        ));
                    }
                }
            }
            for k in 0..MACRO {
                let (x, y) = (ha.slots.m[(sa * MACRO + k) * CELLS + c], hb.slots.m[(sb * MACRO + k) * CELLS + c]);
                if x.to_bits() != y.to_bits() {
                    out.push(format!("{tag}: M[{k}] cell {c}: {x} vs {y}"));
                }
            }
            if out.len() >= 16 {
                break 'all;
            }
        }
    }
    *prev = Some((ha, hb));
    out
}

/// S3c: a GPU device and a CPU device in the same place (device 0 of the same cuts, the other
/// devices on the CPU) hold the same bits after every pass and every exchange of the schedule.
#[test]
fn devices_gpu_like_cpu_by_pass() {
    if !gpu_ok() {
        return;
    }
    for (ci, case) in cases().iter().enumerate() {
        let n_dev = 3;
        let mut rng = Rng(101 + 7 * ci as u64 + n_dev as u64);
        let cuts = random_cuts(&case.topo, n_dev, &mut rng);
        let cpu = [Split { threads: 3, grain: 1 }, Split { threads: 5, grain: 1 }, Split { threads: 64, grain: 1 }];
        let ka: Vec<Kind> = cpu.iter().map(|&s| Kind::Cpu(s)).collect();
        let kb = vec![Kind::Gpu, ka[1], ka[2]];
        let Some(mut a) = start(case, &ka, &cuts, Reflux::MassMomentum) else { continue };
        let Some(mut b) = start(case, &kb, &cuts, Reflux::MassMomentum) else { continue };
        assert!(a.links == b.links, "{}: the lists differ", case.name);
        let derived = a.reference.ms.derived().clone();
        let ops = a.devs[0].as_dyn().state().schedule();
        let mut prev: Vec<Option<(StepFields, StepFields)>> = (0..n_dev).map(|_| None).collect();
        for step in 0..2 {
            for (i, &op) in ops.iter().enumerate() {
                for run in [&mut a, &mut b] {
                    let mut ds = dyns(&mut run.devs);
                    match op {
                        StepOp::Exchange(x) => devices::exchange(&mut ds, &run.links, x).unwrap(),
                        _ => {
                            for d in ds.iter_mut() {
                                d.run(op).unwrap();
                            }
                        }
                    }
                }
                for d in 0..n_dev {
                    let (da, db) = (&mut a.devs[d], &mut b.devs[d]);
                    let found = diffs(da, db, &derived, &mut prev[d]);
                    if !found.is_empty() {
                        panic!(
                            "{}: step {}, op {i} {op:?} (op before {:?}): device {d}:
{}",
                            case.name,
                            step + 1,
                            i.checked_sub(1).map(|k| ops[k]),
                            found.join("
")
                        );
                    }
                }
            }
            for run in [&mut a, &mut b] {
                for d in dyns(&mut run.devs).iter_mut() {
                    d.end_step().unwrap();
                }
            }
        }
        println!("{}: {} passes, GPU device = CPU device after each", case.name, 2 * ops.len());
    }
}
