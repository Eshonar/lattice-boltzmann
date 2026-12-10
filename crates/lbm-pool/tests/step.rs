//! The multi-level step on the slots of a node pool (`docs/spec/amr_pool.md` section 13):
//! on static meshes every patch of every level (real, ghost and covered) holds the bits of
//! `lbm-amr`'s `MultiLevel` after each level-0 step, for each refluxing choice, on the CPU with
//! several splits and on the GPU (S1); regrids between steps keep the bits when nothing is
//! requested, conserve mass and momentum, give the same bits on every device and leave the
//! tables of the same leaves built from scratch (S2, tests R1 to R3). A rotating frame's force,
//! whose coefficients change every step, gives the bits of `MultiLevel` too (the slot origins,
//! `docs/spec/force.md` 2.4, 5).

use std::collections::HashMap;

use lbm_amr::{CellState, MultiLevel, level_params};
use lbm_kernels::force::Force;
use lbm_kernels::{Params, Storage};
use lbm_mesh::{AdaptOptions, Bands, Domain, PatchKey, Pinned, Topology, adapt};
use lbm_pool::data_move::{GpuSlotFields, Moved, SlotFields};
use lbm_pool::step::{GpuStepFields, MultiStep, Reflux, StepExec, StepFields};
use lbm_pool::tree::{
    self, DecideOptions, Derived, Forest, Pool, Snapshot, TreeBox, TreeExec, decide, derive, finish, load,
    restructure, snapshot,
};
use lbm_pool::{CpuTree, GpuTree, Split};

const CELLS: usize = 64;
const Q: usize = 27;
const THREADS: usize = 4;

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
}

fn gpu_ok() -> bool {
    if lbm_kernels::gpu_count().map(|n| n < 1).unwrap_or(true) {
        println!("no CUDA device: GPU part skipped");
        return false;
    }
    if lbm_kernels::gpu_fmad_enabled() {
        println!("GPU built with FMA contraction: bit comparison skipped");
        return false;
    }
    true
}

// ------------------------------------------------------------------ meshes

/// Level-0 patches `n0`, periodic; `boxes[l]` (patch coordinates of level `l`) is refined.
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

/// The first random mesh from seed `seed` on whose levels all exist and hold patches (the
/// reference `MultiLevel` needs a patch on every level, so level 0 must not be refined whole)
/// with at most `max_patches` patches.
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

/// A box with a ball cut out: a wall band on `level` and absent positions inside.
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

/// A mesh and its solid ball (centre and radius in level-0 cells), if any.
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
            name: "random 4 levels, 4x4x4 periodic",
            topo: random_case([4, 4, 4], [true; 3], 5, 3, 0.02, 9000),
            ball: None,
        },
        Case {
            name: "ball, level 2, closed",
            topo: ball_mesh(8, false, [4.1, 3.9, 4.2], 1.1, 2),
            ball: Some(([16.4, 15.6, 16.8], 4.4)),
        },
        Case {
            name: "ball, level 3, periodic",
            topo: ball_mesh(8, true, [0.6, 7.5, 4.0], 0.7, 3),
            ball: Some(([2.4, 30.0, 16.0], 2.8)),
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

/// A sound pulse in a uniform flow with a shear, in level-0 cells.
fn field(x: [f64; 3]) -> CellState {
    let c = [7.0, 9.0, 8.0];
    let r2: f64 = (0..3).map(|a| (x[a] - c[a]).powi(2)).sum();
    let mut s = CellState::uniform(2e-3 * (-r2 / 18.0).exp(), [0.04, 0.02 + 0.001 * x[2], -0.01]);
    s.grad[2][1] = 0.001;
    s
}

fn p0() -> Params {
    Params::new(2e-3, 0.6)
}

fn level_prm(n: usize) -> Vec<Params> {
    (0..n.max(1)).map(|l| level_params(&p0(), l).unwrap()).collect()
}

// ------------------------------------------------------------------ the pool side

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

/// The slot of every patch of the derived tree, by (level, Morton code).
fn slot_map<E: TreeExec>(ex: &mut E, d: &Derived) -> HashMap<(u8, u64), usize> {
    let s = snapshot(ex, d).unwrap();
    let mut map = HashMap::new();
    for k in 0..s.patches.len() {
        let node = s.patches[k] as usize;
        let key = (s.nodes.level[node], s.nodes.key[node]);
        assert!(map.insert(key, s.patch_slots[k] as usize).is_none(), "two patches at {key:?}");
    }
    map
}

/// Fields of `slots` slots holding the state of `ml` (F_src of every level, M, flags).
fn fields_from(ml: &MultiLevel, map: &HashMap<(u8, u64), usize>, slots: u64) -> StepFields {
    let mut f = SlotFields::new(slots);
    for (l, level) in ml.levels.iter().enumerate() {
        let fsrc = level.host.f_src_bits();
        let m = level.host.m();
        let flags = level.host.flags();
        for (p, k) in level.keys.iter().enumerate() {
            let s = map[&(l as u8, k.morton())];
            f.f[s * Q * CELLS..(s + 1) * Q * CELLS].copy_from_slice(&fsrc[p * Q * CELLS..(p + 1) * Q * CELLS]);
            f.m[s * 4 * CELLS..(s + 1) * 4 * CELLS].copy_from_slice(&m[p * 4 * CELLS..(p + 1) * 4 * CELLS]);
            f.flags[s * CELLS..(s + 1) * CELLS].copy_from_slice(&flags[p * CELLS..(p + 1) * CELLS]);
        }
    }
    StepFields::new(f, vec![[0.0; 3]])
}

/// Every patch of `ml` against its slot: F of the level's current buffer, and M. Returns the
/// patches compared.
fn compare(ml: &MultiLevel, map: &HashMap<(u8, u64), usize>, f: &StepFields, ms: &MultiStep, what: &str) -> usize {
    let mut n = 0;
    for (l, level) in ml.levels.iter().enumerate() {
        let fsrc = level.host.f_src_bits();
        let m = level.host.m();
        let fp = f.f(ms.parity(l));
        for (p, k) in level.keys.iter().enumerate() {
            let s = map[&(l as u8, k.morton())];
            for q in 0..Q {
                for c in 0..CELLS {
                    let a = fsrc[(p * Q + q) * CELLS + c];
                    let b = fp[(s * Q + q) * CELLS + c];
                    assert!(
                        a == b,
                        "{what}: level {l} patch {p} ({k:?}) F[{q}] cell {c}: lbm-amr {} pool {}",
                        f64::from_bits(a),
                        f64::from_bits(b)
                    );
                }
            }
            for i in 0..4 * CELLS {
                let (a, b) = (m[p * 4 * CELLS + i], f.slots.m[s * 4 * CELLS + i]);
                assert!(a.to_bits() == b.to_bits(), "{what}: level {l} patch {p} M[{i}]: {a} vs {b}");
            }
            n += 1;
        }
    }
    n
}

const STEPS: usize = 3;

/// One case and refluxing choice: lbm-amr and the pool on the CPU with `split`, compared after
/// every step. Returns the pool's fields after the last step, its parities and the fallback
/// cells; `None` when lbm-amr refuses the mesh.
fn run_cpu(case: &Case, reflux: Reflux, storage: Storage, split: Split) -> Option<(StepFields, Vec<u8>, u64)> {
    run_cpu_with(case, reflux, storage, split, None)
}

/// The level-0 body force of step `k` (`docs/spec/force.md` 4: both sides set it before the
/// step).
type Schedule = fn(usize) -> Force;

/// [`run_cpu`] with the body force `force` of every step.
fn run_cpu_with(
    case: &Case,
    reflux: Reflux,
    storage: Storage,
    split: Split,
    force: Option<Schedule>,
) -> Option<(StepFields, Vec<u8>, u64)> {
    let topo = &case.topo;
    let ball = case.ball;
    let mut ml = match MultiLevel::new(topo, storage, &p0(), vec![[0.0; 3]], |k, c| flag_of(ball, k, c), THREADS) {
        Ok(ml) => ml,
        Err(e) => {
            let sizes: Vec<usize> = (0..topo.num_levels()).map(|l| topo.level_range(l).len()).collect();
            println!("{}: lbm-amr refuses the mesh ({e}; patches per level {sizes:?}), skipped", case.name);
            return None;
        }
    };
    ml.set_reflux(match reflux {
        Reflux::Off => lbm_amr::Reflux::Off,
        Reflux::Mass => lbm_amr::Reflux::Mass,
        Reflux::MassMomentum => lbm_amr::Reflux::MassMomentum,
    });
    ml.init(field).unwrap();

    let mut ex = CpuTree::new(1, 1, split).unwrap();
    let forest = forest_of(topo);
    load(&mut ex, &forest).unwrap();
    let d = derive(&mut ex, &forest.tbox).unwrap();
    assert_eq!(d.n_levels(), ml.levels.len(), "{}: levels", case.name);
    let map = slot_map(&mut ex, &d);
    let cap = ex.capacity(Pool::Slots).unwrap();
    let mut f = fields_from(&ml, &map, cap);
    let mut ms = MultiStep::new(&mut ex, &mut f, &d, &level_prm(d.n_levels()), storage).unwrap();
    ms.set_reflux(reflux);
    let what = format!("{} {reflux:?} {storage:?} CPU {split:?}", case.name);
    for k in 0..STEPS {
        if let Some(fk) = force {
            ml.set_force(&fk(k)).unwrap();
            ms.set_force(&fk(k)).unwrap();
        }
        ml.step().unwrap();
        ms.step(&mut ex, &mut f).unwrap();
        compare(&ml, &map, &f, &ms, &format!("{what}, step {}", k + 1));
    }
    assert_eq!(ms.fallback_cells(), ml.fallback_cells().unwrap(), "{what}: fallback cells");
    let parity: Vec<u8> = (0..d.n_levels()).map(|l| ms.parity(l)).collect();
    let fallback = ms.fallback_cells();
    println!(
        "{what}: {} levels, {} patches, interfaces {:?}, fallback {fallback}: bits of lbm-amr",
        d.n_levels(),
        d.n_patches(),
        ms.interfaces()
    );
    Some((f, parity, fallback))
}

fn run_gpu(case: &Case, reflux: Reflux, storage: Storage) -> Option<(StepFields, Vec<u8>, u64)> {
    run_gpu_with(case, reflux, storage, None)
}

/// [`run_gpu`] with the body force `force` of every step.
fn run_gpu_with(case: &Case, reflux: Reflux, storage: Storage, force: Option<Schedule>) -> Option<(StepFields, Vec<u8>, u64)> {
    let topo = &case.topo;
    let ball = case.ball;
    let mut ml = MultiLevel::new(topo, storage, &p0(), vec![[0.0; 3]], |k, c| flag_of(ball, k, c), THREADS).ok()?;
    ml.init(field).unwrap();
    let mut ex = GpuTree::new(0, 1, 1).unwrap();
    let forest = forest_of(topo);
    load(&mut ex, &forest).unwrap();
    let d = derive(&mut ex, &forest.tbox).unwrap();
    let map = slot_map(&mut ex, &d);
    let cap = ex.capacity(Pool::Slots).unwrap();
    let host = fields_from(&ml, &map, cap);
    let mut f = GpuStepFields::upload(0, &host).unwrap();
    let mut ms = MultiStep::new(&mut ex, &mut f, &d, &level_prm(d.n_levels()), storage).unwrap();
    ms.set_reflux(reflux);
    for k in 0..STEPS {
        if let Some(fk) = force {
            ms.set_force(&fk(k)).unwrap();
        }
        ms.step(&mut ex, &mut f).unwrap();
    }
    let parity: Vec<u8> = (0..d.n_levels()).map(|l| ms.parity(l)).collect();
    Some((f.download().unwrap(), parity, ms.fallback_cells()))
}

fn same(a: &(StepFields, Vec<u8>, u64), b: &(StepFields, Vec<u8>, u64), what: &str) {
    assert_eq!(a.1, b.1, "{what}: parities");
    assert_eq!(a.2, b.2, "{what}: fallback cells");
    assert!(a.0.slots.f == b.0.slots.f, "{what}: F0 differs");
    assert!(a.0.f1 == b.0.f1, "{what}: F1 differs");
    assert!(
        a.0.slots.m.iter().zip(&b.0.slots.m).all(|(x, y)| x.to_bits() == y.to_bits()),
        "{what}: M differs"
    );
    assert!(a.0.slots.flags == b.0.slots.flags, "{what}: flags differ");
}

/// S1a and S1b: lbm-amr bits on the CPU (serial), the same bits with other splits and on the
/// GPU, for every case and refluxing choice.
#[test]
fn step_matches_lbm_amr() {
    let gpu = gpu_ok();
    let mut compared = 0;
    for case in cases() {
        for reflux in [Reflux::Off, Reflux::Mass, Reflux::MassMomentum] {
            let Some(serial) = run_cpu(&case, reflux, Storage::Fp64, Split::serial()) else {
                continue;
            };
            compared += 1;
            for threads in [5, 64] {
                let r = run_cpu(&case, reflux, Storage::Fp64, Split::new(threads)).unwrap();
                same(&serial, &r, &format!("{} {reflux:?}: CPU {threads} threads", case.name));
            }
            if gpu {
                let r = run_gpu(&case, reflux, Storage::Fp64).unwrap();
                same(&serial, &r, &format!("{} {reflux:?}: GPU", case.name));
                println!("{} {reflux:?}: GPU same bits", case.name);
            }
        }
    }
    assert!(compared >= 9, "only {compared} runs compared");
}

/// A rotating frame (`docs/spec/force.md` 5.1) whose coefficients change every step, so that
/// the position and velocity parts are on and the previous force differs from the current one.
fn frame(k: usize) -> Force {
    let s = k as f64;
    Force::frame(
        [1e-5 * (s + 1.0), -4e-6, 2e-6 * s],
        [2e-4 + 1e-5 * s, -1e-4, 3e-4],
        [1e-5, 0.0, -1e-5],
        [16.0, 15.0, 17.0],
    )
}

/// F-T8 on the pool: with a force that depends on the position and the velocity (the slot
/// origins of the tree, `docs/spec/force.md` 2.4) every patch holds the bits of `MultiLevel`
/// (its patch origins from the keys), without and with refluxing, on the CPU with two splits
/// and on the GPU.
#[test]
fn field_force_matches_lbm_amr() {
    let gpu = gpu_ok();
    let mut compared = 0;
    for case in cases() {
        for reflux in [Reflux::Off, Reflux::MassMomentum] {
            let Some(serial) = run_cpu_with(&case, reflux, Storage::Fp64, Split::serial(), Some(frame)) else {
                continue;
            };
            compared += 1;
            let r = run_cpu_with(&case, reflux, Storage::Fp64, Split::new(5), Some(frame)).unwrap();
            same(&serial, &r, &format!("{} {reflux:?} frame: CPU 5 threads", case.name));
            if gpu {
                let r = run_gpu_with(&case, reflux, Storage::Fp64, Some(frame)).unwrap();
                same(&serial, &r, &format!("{} {reflux:?} frame: GPU", case.name));
                println!("{} {reflux:?} frame: GPU same bits", case.name);
            }
        }
    }
    assert!(compared >= 6, "only {compared} runs compared");
}

/// Fixed-point slots (store only) take the same path.
#[test]
fn step_matches_lbm_amr_fx64() {
    let case = &cases()[0];
    let storage = Storage::Fx64 { frac: 40 };
    let serial = run_cpu(case, Reflux::MassMomentum, storage, Split::serial()).unwrap();
    if gpu_ok() {
        let r = run_gpu(case, Reflux::MassMomentum, storage).unwrap();
        same(&serial, &r, "fx64: GPU");
    }
}
// ------------------------------------------------------------------ regrids between steps (S2)

const OPTS: DecideOptions = DecideOptions {
    max_level: 4,
    min_level: 1,
    buffer: 1,
    locked: false,
};

/// Random refinement and merge requests on the real leaves.
fn request<E: TreeExec>(ex: &mut E, rng: &mut Rng, p_refine: f64, p_coarsen: f64) {
    let g = ex.hwm(Pool::Groups).unwrap();
    let mut n = ex.get_groups(0, g).unwrap();
    for i in 0..n.state.len() {
        n.dec[i] = 0;
        n.lock[i] = 0;
        if n.state[i] == tree::REAL {
            if rng.chance(p_refine) {
                n.dec[i] |= tree::DEC_SEED;
            }
            if rng.chance(p_coarsen) {
                n.dec[i] |= tree::DEC_COK;
            }
        }
    }
    ex.put_groups(&n, 0).unwrap();
}

/// Flags of every patch of the snapshot from the geometry.
fn set_flags(s: &Snapshot, ball: Option<([f64; 3], f64)>, f: &mut SlotFields) {
    for k in 0..s.patches.len() {
        let node = s.patches[k] as usize;
        let key = PatchKey::from_morton(s.nodes.level[node], s.nodes.key[node]);
        let slot = s.patch_slots[k] as usize;
        for c in 0..CELLS {
            f.flags[slot * CELLS + c] = flag_of(ball, key, c);
        }
    }
}

/// Neumaier's compensated sum: the totals below add some 10^5 cell values of one sign, whose
/// plain sum would lose 1e-12 of the momentum to rounding and hide what the regrid did.
#[derive(Clone, Copy, Default)]
struct Sum {
    s: f64,
    c: f64,
}

impl Sum {
    fn add(&mut self, v: f64) {
        let t = self.s + v;
        if self.s.abs() >= v.abs() {
            self.c += (self.s - t) + v;
        } else {
            self.c += (v - t) + self.s;
        }
        self.s = t;
    }

    fn value(&self) -> f64 {
        self.s + self.c
    }
}

/// Total mass deviation and momentum of the real fluid cells, in level-0 cell volumes.
/// Mass deviation and rho V = j + rho a_prev / 2 (`docs/spec/force.md` 2.1) of the real fluid
/// cells, `half[l]` = a_prev / 2 of level `l` (zero without a force: the raw j).
fn totals(s: &Snapshot, d: &Derived, f: &StepFields, parity: &[u8], half: &[[f64; 3]]) -> [f64; 4] {
    let mut t = [Sum::default(); 4];
    for l in 0..d.n_levels() {
        let r = d.ranges[l];
        let vol = 1.0 / (1u64 << (3 * l)) as f64;
        let fp = f.f(parity[l]);
        for k in r[0] as usize..r[1] as usize {
            let slot = s.patch_slots[k] as usize;
            for c in 0..CELLS {
                if f.slots.flags[slot * CELLS + c] != 0 {
                    continue;
                }
                let mut cell = [Sum::default(); 4];
                for q in 0..Q {
                    let v = f64::from_bits(fp[(slot * Q + q) * CELLS + c]);
                    // q = x + 3 y + 9 z, components -1 .. 1
                    let e = [(q % 3) as f64 - 1.0, ((q / 3) % 3) as f64 - 1.0, (q / 9) as f64 - 1.0];
                    cell[0].add(v);
                    for a in 0..3 {
                        cell[1 + a].add(e[a] * v);
                    }
                }
                // vol is a power of two: the product is exact
                let rho = 1.0 + cell[0].value();
                t[0].add(vol * cell[0].value());
                for a in 0..3 {
                    t[1 + a].add(vol * (cell[1 + a].value() + rho * half[l][a]));
                }
            }
        }
    }
    t.map(|x| x.value())
}

/// A device the regrid tests run on: how its fields are made, read back and grown.
trait Dev: StepExec {
    fn make(&self, host: &StepFields) -> Self::StepFields;
    fn host(f: &Self::StepFields) -> StepFields;
    /// The fields raised to `cap` slots, the flags of every patch of `s` from the geometry.
    fn regrow(f: &mut Self::StepFields, cap: u64, s: &Snapshot, ball: Option<([f64; 3], f64)>);
}

impl Dev for CpuTree {
    fn make(&self, host: &StepFields) -> StepFields {
        host.clone()
    }
    fn host(f: &StepFields) -> StepFields {
        f.clone()
    }
    fn regrow(f: &mut StepFields, cap: u64, s: &Snapshot, ball: Option<([f64; 3], f64)>) {
        f.grow(cap);
        set_flags(s, ball, &mut f.slots);
    }
}

impl Dev for GpuTree {
    fn make(&self, host: &StepFields) -> GpuStepFields {
        GpuStepFields::upload(0, host).unwrap()
    }
    fn host(f: &GpuStepFields) -> StepFields {
        f.download().unwrap()
    }
    fn regrow(f: &mut GpuStepFields, cap: u64, s: &Snapshot, ball: Option<([f64; 3], f64)>) {
        let mut h = f.slots.download().unwrap();
        h.grow(cap);
        set_flags(s, ball, &mut h);
        f.slots = GpuSlotFields::upload(0, &h).unwrap();
    }
}

/// What a chain of steps and regrids left: the step state on the device, the tree's last
/// derive and its slots by (level, Morton code), per regrid the real-cell totals before and
/// after and what moved.
struct Chain<E: Dev> {
    ms: MultiStep,
    f: E::StepFields,
    derived: Derived,
    map: HashMap<(u8, u64), usize>,
    tbox: TreeBox,
    regrids: Vec<([f64; 4], [f64; 4], Moved)>,
}

impl<E: Dev> Chain<E> {
    fn host(&self) -> StepFields {
        E::host(&self.f)
    }

    fn parity(&self) -> Vec<u8> {
        (0..self.derived.n_levels()).map(|l| self.ms.parity(l)).collect()
    }
}

/// `plan[k]`: after level-0 step k + 1, a regrid with random requests (refine and merge
/// probabilities; (0, 0) is a regrid without requests), or none.
fn chain<E: Dev>(ex: &mut E, case: &Case, reflux: Reflux, conserve: bool, plan: &[Option<(f64, f64)>], seed: u64) -> Chain<E> {
    chain_with(ex, case, reflux, conserve, plan, seed, None)
}

/// a_prev / 2 of every level of the step state (`docs/spec/force.md` 4: after a level-0 step
/// every level's stored distributions carry the force of its last step).
fn half_prev(ms: &MultiStep, n: usize) -> Vec<[f64; 3]> {
    (0..n).map(|l| ms.force(l).prev.a0.map(|v| 0.5 * v)).collect()
}

/// [`chain`] with the uniform body force `force` of every step (set before the step).
fn chain_with<E: Dev>(
    ex: &mut E,
    case: &Case,
    reflux: Reflux,
    conserve: bool,
    plan: &[Option<(f64, f64)>],
    seed: u64,
    force: Option<Schedule>,
) -> Chain<E> {
    let ball = case.ball;
    let mut ml = MultiLevel::new(&case.topo, Storage::Fp64, &p0(), vec![[0.0; 3]], |k, c| flag_of(ball, k, c), THREADS).unwrap();
    ml.init(field).unwrap();
    let forest = forest_of(&case.topo);
    load(ex, &forest).unwrap();
    let mut d = derive(ex, &forest.tbox).unwrap();
    let map = slot_map(ex, &d);
    let cap = ex.capacity(Pool::Slots).unwrap();
    let host = fields_from(&ml, &map, cap);
    let mut f = ex.make(&host);
    let mut ms = MultiStep::new(ex, &mut f, &d, &level_prm(OPTS.max_level as usize + 1), Storage::Fp64).unwrap();
    ms.set_reflux(reflux);
    let mut rng = Rng(seed);
    let mut regrids = Vec::new();
    for (k, p) in plan.iter().enumerate() {
        if let Some(fk) = force {
            ms.set_force(&fk(k)).unwrap();
        }
        ms.step(ex, &mut f).unwrap();
        let Some((p_refine, p_merge)) = *p else { continue };
        ms.align(ex, &mut f).unwrap();
        ms.macro_all(ex, &mut f).unwrap();
        let before = totals(&snapshot(ex, &d).unwrap(), &d, &E::host(&f), &vec![0; d.n_levels()], &half_prev(&ms, d.n_levels()));
        if p_refine > 0.0 || p_merge > 0.0 {
            request(ex, &mut rng, p_refine, p_merge);
            decide(ex, &d, &OPTS).unwrap();
        }
        ex.save_rows().unwrap();
        restructure(ex).unwrap();
        let d2 = derive(ex, &forest.tbox).unwrap();
        let mid = snapshot(ex, &d2).unwrap();
        let cap = ex.capacity(Pool::Slots).unwrap();
        E::regrow(&mut f, cap, &mid, ball);
        let moved = ms.regrid_move(ex, &mut f, &d2, conserve).unwrap();
        finish(ex).unwrap();
        ms.regrid_end(ex, &mut f, &d2).unwrap();
        d = d2;
        let after = totals(&snapshot(ex, &d).unwrap(), &d, &E::host(&f), &vec![0; d.n_levels()], &half_prev(&ms, d.n_levels()));
        regrids.push((before, after, moved));
    }
    let map = slot_map(ex, &d);
    Chain {
        ms,
        f,
        derived: d,
        map,
        tbox: forest.tbox,
        regrids,
    }
}

/// Every patch of the two chains (the same tree) holds the same bits in both buffers, and M.
fn same_chain<A: Dev, B: Dev>(a: &Chain<A>, b: &Chain<B>, what: &str) {
    let (ha, hb) = (a.host(), b.host());
    let (pa, pb) = (a.parity(), b.parity());
    assert_eq!(pa, pb, "{what}: parities");
    assert_eq!(a.ms.fallback_cells(), b.ms.fallback_cells(), "{what}: fallback cells");
    assert_eq!(a.map, b.map, "{what}: patches and slots");
    let row = Q * CELLS;
    for (&(l, key), &s) in &a.map {
        let p = pa[l as usize];
        for x in [p, 1 - p] {
            let fa = &ha.f(x)[s * row..(s + 1) * row];
            let fb = &hb.f(x)[s * row..(s + 1) * row];
            assert!(fa == fb, "{what}: level {l} key {key:#x} F{x}");
        }
        let ma = &ha.slots.m[s * 4 * CELLS..(s + 1) * 4 * CELLS];
        let mb = &hb.slots.m[s * 4 * CELLS..(s + 1) * 4 * CELLS];
        assert!(ma.iter().zip(mb).all(|(x, y)| x.to_bits() == y.to_bits()), "{what}: level {l} key {key:#x} M");
    }
}

fn amr_reflux(r: Reflux) -> lbm_amr::Reflux {
    match r {
        Reflux::Off => lbm_amr::Reflux::Off,
        Reflux::Mass => lbm_amr::Reflux::Mass,
        Reflux::MassMomentum => lbm_amr::Reflux::MassMomentum,
    }
}

fn amr_accepts(case: &Case) -> bool {
    let ok = MultiLevel::new(&case.topo, Storage::Fp64, &p0(), vec![[0.0; 3]], |k, c| flag_of(case.ball, k, c), THREADS).is_ok();
    if !ok {
        println!("{}: lbm-amr refuses the mesh, skipped", case.name);
    }
    ok
}

/// R1: regrids without requests, after an odd and an even step, change no bit.
#[test]
fn regrid_without_requests_keeps_bits() {
    let cases = cases();
    let mut ran = 0;
    for case in [&cases[0], &cases[3]] {
        if !amr_accepts(case) {
            continue;
        }
        let plain = [None, None, None, None];
        let with = [Some((0.0, 0.0)), Some((0.0, 0.0)), None, None];
        let a = chain(&mut CpuTree::new(1, 1, Split::serial()).unwrap(), case, Reflux::MassMomentum, true, &plain, 1);
        let b = chain(&mut CpuTree::new(1, 1, Split::serial()).unwrap(), case, Reflux::MassMomentum, true, &with, 1);
        assert!(b.regrids.iter().all(|r| r.2 == Moved::default()), "{}: something moved", case.name);
        same_chain(&a, &b, &format!("{}: identity regrids", case.name));
        println!("{}: regrids after steps 1 and 2 without requests: same bits", case.name);
        ran += 1;
    }
    assert!(ran >= 1);
}

/// The plan of the regrid chains: refinement, merging and both, between steps.
const PLAN: [Option<(f64, f64)>; 6] = [
    Some((0.02, 0.0)),
    None,
    Some((0.0, 1.0)),
    Some((0.01, 0.3)),
    Some((0.01, 1.0)),
    None,
];

/// R2: chains of random regrids between steps. With the conservation (13.8) the real cells keep
/// their mass and momentum through every regrid to rounding; without it the refinements drift
/// (printed). The CPU with several splits and the GPU give the same bits.
#[test]
fn regrid_chain_conserves() {
    let cases = cases();
    let gpu = gpu_ok();
    let mut ran = 0;
    for (k, case) in cases.iter().enumerate().filter(|(_, c)| c.ball.is_none()) {
        if !amr_accepts(case) {
            continue;
        }
        let seed = 100 + k as u64;
        let on = chain(&mut CpuTree::new(1, 1, Split::serial()).unwrap(), case, Reflux::MassMomentum, true, &PLAN, seed);
        let off = chain(&mut CpuTree::new(1, 1, Split::serial()).unwrap(), case, Reflux::MassMomentum, false, &PLAN, seed);
        // the total mass: the volume (rest density 1, no solid) plus the deviation
        let volume = 64.0 * case.topo.domain().n0.iter().map(|&n| n as f64).product::<f64>();
        for (i, ((b, a, m), (bo, ao, _))) in on.regrids.iter().zip(&off.regrids).enumerate() {
            let j = (b[1] * b[1] + b[2] * b[2] + b[3] * b[3]).sqrt();
            let rel = |x: &[f64; 4], y: &[f64; 4]| -> [f64; 2] {
                let dj = ((y[1] - x[1]).powi(2) + (y[2] - x[2]).powi(2) + (y[3] - x[3]).powi(2)).sqrt();
                [(y[0] - x[0]).abs() / (volume + x[0]), dj / j]
            };
            let (e_on, e_off) = (rel(b, a), rel(bo, ao));
            println!(
                "{} regrid {i}: {} patches moved, {} fallback cells; relative change of mass and \
                 momentum: with the conservation {:.1e} {:.1e}, without {:.1e} {:.1e}",
                case.name, m.patches, m.fallback_cells, e_on[0], e_on[1], e_off[0], e_off[1]
            );
            assert!(e_on[0] <= 1e-13 && e_on[1] <= 1e-13, "{} regrid {i}: not conserved: {e_on:?}", case.name);
        }
        assert!(on.regrids.iter().any(|r| r.2.patches > 0), "{}: nothing moved", case.name);
        for threads in [5, 64] {
            let r = chain(&mut CpuTree::new(1, 1, Split::new(threads)).unwrap(), case, Reflux::MassMomentum, true, &PLAN, seed);
            same_chain(&on, &r, &format!("{}: CPU {threads} threads", case.name));
        }
        if gpu {
            let r = chain(&mut GpuTree::new(0, 1, 1).unwrap(), case, Reflux::MassMomentum, true, &PLAN, seed);
            same_chain(&on, &r, &format!("{}: GPU", case.name));
            println!("{}: GPU same bits", case.name);
        }
        ran += 1;
    }
    assert!(ran >= 2, "only {ran} chains");
}

/// The ramp of F-T4: a uniform force that changes every step.
fn ramp(k: usize) -> Force {
    let s = k as f64 + 1.0;
    Force::uniform([2e-4 * s, -1e-4 * s, 5e-5])
}

/// F-T4: regrids between the steps of a ramp conserve mass and rho V = j + rho a_prev / 2
/// (`amr_pool.md` 13.8, `force.md` 3) to rounding, with the same bits on every split and on
/// the GPU.
#[test]
fn regrid_chain_conserves_during_a_ramp() {
    let cases = cases();
    let gpu = gpu_ok();
    let mut ran = 0;
    for (k, case) in cases.iter().enumerate().filter(|(_, c)| c.ball.is_none()) {
        if !amr_accepts(case) {
            continue;
        }
        let seed = 300 + k as u64;
        let cpu = |threads: usize| {
            let split = if threads == 1 { Split::serial() } else { Split::new(threads) };
            chain_with(&mut CpuTree::new(1, 1, split).unwrap(), case, Reflux::MassMomentum, true, &PLAN, seed, Some(ramp))
        };
        let on = cpu(1);
        let volume = 64.0 * case.topo.domain().n0.iter().map(|&n| n as f64).product::<f64>();
        for (i, (b, a, m)) in on.regrids.iter().enumerate() {
            let j = (b[1] * b[1] + b[2] * b[2] + b[3] * b[3]).sqrt();
            let dm = (a[0] - b[0]).abs() / (volume + b[0]);
            let dj = ((a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2) + (a[3] - b[3]).powi(2)).sqrt() / j;
            println!(
                "{} ramp regrid {i}: {} patches moved, {} fallback cells; relative change of mass {dm:.1e}, of rho V {dj:.1e}",
                case.name, m.patches, m.fallback_cells
            );
            assert!(dm <= 1e-13 && dj <= 1e-13, "{} ramp regrid {i}: not conserved: {dm:e} {dj:e}", case.name);
        }
        assert!(on.regrids.iter().any(|r| r.2.patches > 0), "{}: nothing moved", case.name);
        let r = cpu(5);
        same_chain(&on, &r, &format!("{} ramp: CPU 5 threads", case.name));
        if gpu {
            let r = chain_with(&mut GpuTree::new(0, 1, 1).unwrap(), case, Reflux::MassMomentum, true, &PLAN, seed, Some(ramp));
            same_chain(&on, &r, &format!("{} ramp: GPU", case.name));
            println!("{} ramp: GPU same bits", case.name);
        }
        ran += 1;
    }
    assert!(ran >= 2, "only {ran} chains");
}

/// Refinement, merging, refinement: every level keeps patches, which `MultiLevel` needs.
const R3_PLAN: [Option<(f64, f64)>; 4] = [Some((0.01, 0.0)), None, Some((0.0, 0.3)), Some((0.01, 0.0))];

/// R3: the tables after a chain of regrids are those of the same leaves built from scratch:
/// `MultiLevel` of the pool's leaves, given the pool's state, steps to the pool's bits.
#[test]
fn regrid_chain_matches_lbm_amr() {
    let cases = cases();
    let mut ran = 0;
    for (k, case) in cases.iter().enumerate().filter(|(_, c)| c.ball.is_none()) {
        if !amr_accepts(case) {
            continue;
        }
        for reflux in [Reflux::Off, Reflux::MassMomentum] {
            let mut ex = CpuTree::new(1, 1, Split::new(4)).unwrap();
            // ends with a regrid: every parity is 0
            let mut c = chain(&mut ex, case, reflux, true, &R3_PLAN, 200 + k as u64);
            let s = snapshot(&mut ex, &c.derived).unwrap();
            let mut leaves = Vec::new();
            for l in 0..c.derived.n_levels() {
                let r = c.derived.ranges[l];
                for p in r[0] as usize..r[1] as usize {
                    let node = s.patches[p] as usize;
                    leaves.push(PatchKey::from_morton(s.nodes.level[node], s.nodes.key[node]));
                }
            }
            let topo = Topology::from_leaves(Domain::new(c.tbox.n0, c.tbox.periodic).unwrap(), &leaves).unwrap();
            let what = format!("{} {reflux:?}", case.name);
            let mut ml = match MultiLevel::new(&topo, Storage::Fp64, &p0(), vec![[0.0; 3]], |_, _| 0, THREADS) {
                Ok(ml) => ml,
                Err(e) => {
                    println!("{what}: lbm-amr refuses the leaves after the regrids ({e}), skipped");
                    continue;
                }
            };
            ml.set_reflux(amr_reflux(reflux));
            let host = c.host();
            let parity = c.parity();
            assert!(parity.iter().all(|&p| p == 0));
            let row = Q * CELLS;
            for (l, level) in ml.levels.iter_mut().enumerate() {
                let keys = level.keys.clone();
                for (i, key) in keys.iter().enumerate() {
                    let s = c.map[&(l as u8, key.morton())];
                    level.host.f_src_bits_mut()[i * row..(i + 1) * row].copy_from_slice(&host.f(0)[s * row..(s + 1) * row]);
                    level.host.f_dst_bits_mut()[i * row..(i + 1) * row].copy_from_slice(&host.f(1)[s * row..(s + 1) * row]);
                    level.host.m_mut()[i * 4 * CELLS..(i + 1) * 4 * CELLS].copy_from_slice(&host.slots.m[s * 4 * CELLS..(s + 1) * 4 * CELLS]);
                }
            }
            let fallback0 = c.ms.fallback_cells();
            for step in 0..3 {
                ml.step().unwrap();
                c.ms.step(&mut ex, &mut c.f).unwrap();
                compare(&ml, &c.map, &c.f, &c.ms, &format!("{what}: step {} after the regrids", step + 1));
            }
            assert_eq!(c.ms.fallback_cells() - fallback0, ml.fallback_cells().unwrap(), "{what}: fallback cells");
            println!(
                "{what}: {} levels, {} patches after {} regrids: bits of lbm-amr on the same leaves",
                c.derived.n_levels(),
                c.derived.n_patches(),
                c.regrids.len()
            );
            ran += 1;
        }
    }
    assert!(ran >= 2, "only {ran} runs");
}
