//! The compressible multi-level step on the slots of a node pool (`docs/spec/amr_pool.md`
//! section 14, tests C1a to C1e): one level is the single-level kernels bit for bit (C1a); a
//! uniform state stays uniform on nested levels (C1b); a smooth pulse keeps mass and momentum
//! to rounding and the total energy exactly (C1c); whatever the ghost and covered slots held
//! before their rebuild never reaches a real cell (C1d); the CPU with any split and the GPU
//! give the same bits (C1e). Regrids between steps (section 14.12, tests C2a to C2d): without
//! requests they change no bit; chains of random refinements and merges keep mass and momentum
//! to rounding and the total energy exactly; the CPU with any split and the GPU give the same
//! bits; after a regrid only F0, E, r and A carry the state.

use std::collections::HashMap;

use lbm_kernels::comp::{self, CompCellState, CompLayout, CompLevel, CompParams, ENERGY_NONE, level};
use lbm_kernels::{Storage, cell};
use lbm_mesh::{Domain, PatchKey, Topology};
use lbm_pool::comp_step::{
    CompMultiStep, CompStepExec, CompStepFields, GpuCompStepFields, M_ROWS, comp_level_params,
};
use lbm_pool::data_move::Moved;
use lbm_pool::step::{Reflux, StepOp};
use lbm_pool::tree::{
    self, DecideOptions, Forest, Pool, Snapshot, TreeBox, TreeExec, decide, derive, finish, load, restructure,
    snapshot,
};
use lbm_pool::{CpuTree, GpuTree, Split};

const CELLS: usize = 64;
const Q: usize = 27;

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

// ------------------------------------------------------------------ parameters

/// Air with the defaults of the proposal (`lbm_comp::CompParams::air`): total energy,
/// characteristic defect, sensor, blend schedule, entropy transport.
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

/// Sutherland's law, a body force, upwind defect, no sensor and no schedule.
fn sutherland(storage: Storage) -> CompParams {
    use comp::flag::*;
    CompParams {
        visc: comp::VISC_SUTHERLAND,
        theta_ref: 1.0,
        suth_s: 0.38,
        force: lbm_kernels::force::ForceStep::uniform([2e-5, -1e-5, 3e-5], [2e-5, -1e-5, 3e-5]),
        defect: comp::DEFECT_UPWIND,
        flags: air(storage).flags & !(SENSOR | DUCROS | SCHEDULE),
        ..air(storage)
    }
}

/// The entropy equation alone (no total energy: no flux and no energy pass).
fn entropy_only(storage: Storage) -> CompParams {
    CompParams {
        energy: comp::ENERGY_ENTROPY,
        ..air(storage)
    }
}

// ------------------------------------------------------------------ states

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

type Init = Box<dyn Fn([f64; 3]) -> Point>;

fn uniform() -> Init {
    Box::new(|_| Point {
        drho: 0.01,
        u: [0.05, -0.03, 0.02],
        theta: 1.05,
        ..Point::default()
    })
}

/// A smooth periodic bump of density and temperature in a sheared flow, on a box of `len`
/// level-0 cells.
fn pulse(len: [f64; 3]) -> Init {
    Box::new(move |x| {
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
        grad[3] = 0.02 * k[1] * cy; // d ux / dy
        grad[7] = 0.01 * k[2] * cz; // d uy / dz
        grad[2] = 0.01 * k[0] * cx; // d uz / dx
        Point {
            drho: 0.02 * g,
            u: [0.05 + 0.02 * sy, 0.01 * sz, -0.02 + 0.01 * sx],
            theta: 1.0 + 0.01 * g,
            grad,
            grho: dg.map(|v| 0.02 * v),
            gtheta: dg.map(|v| 0.01 * v),
        }
    })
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

struct Mesh {
    name: &'static str,
    topo: Topology,
}

fn meshes() -> Vec<Mesh> {
    vec![
        Mesh {
            name: "2 levels, 4^3 periodic",
            topo: nested([4, 4, 4], &[([1, 1, 1], [3, 3, 3])]),
        },
        Mesh {
            name: "3 levels, 6^3 periodic",
            topo: nested([6, 6, 6], &[([1, 1, 1], [5, 5, 5]), ([4, 4, 4], [6, 7, 6])]),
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

// ------------------------------------------------------------------ runs

/// A device the tests run on: how its fields are made and read back.
trait Dev: CompStepExec + Sized {
    fn make(&self, host: &CompStepFields) -> Self::CompStepFields;
    fn host(f: &Self::CompStepFields) -> CompStepFields;
    /// F1, M and the fluxes of every slot filled with NaN or garbage (CPU only).
    fn poison_dead(_f: &mut Self::CompStepFields) {
        unimplemented!("poisoning on the host fields only")
    }
}

impl Dev for CpuTree {
    fn make(&self, host: &CompStepFields) -> CompStepFields {
        host.clone()
    }
    fn host(f: &CompStepFields) -> CompStepFields {
        f.clone()
    }
    fn poison_dead(f: &mut CompStepFields) {
        f.f[1].fill(f64::NAN.to_bits());
        f.comp.m.fill(f64::NAN);
        f.flux.fill(0x5bd1_e995_1234_5678);
    }
}

impl Dev for GpuTree {
    fn make(&self, host: &CompStepFields) -> GpuCompStepFields {
        GpuCompStepFields::upload(0, host).unwrap()
    }
    fn host(f: &GpuCompStepFields) -> CompStepFields {
        f.download().unwrap()
    }
}

struct Run<E: Dev> {
    ex: E,
    f: E::CompStepFields,
    ms: CompMultiStep,
    s: Snapshot,
    storage: Storage,
}

/// Cell centre in level-0 cell units.
fn centre(key: PatchKey, c: usize) -> [f64; 3] {
    let h = 1.0 / (1u64 << key.level) as f64;
    let ijk = [c & 3, (c >> 2) & 3, c >> 4];
    std::array::from_fn(|a| (4.0 * key.coords[a] as f64 + ijk[a] as f64 + 0.5) * h)
}

/// Every patch of the snapshot: (level, slot, key).
fn patches_of(s: &Snapshot) -> Vec<(usize, usize, PatchKey)> {
    (0..s.patches.len())
        .map(|k| {
            let node = s.patches[k] as usize;
            let level = s.nodes.level[node];
            (level as usize, s.patch_slots[k] as usize, PatchKey::from_morton(level, s.nodes.key[node]))
        })
        .collect()
}

/// The real slots of level `l`.
fn real_slots(s: &Snapshot, l: usize) -> Vec<usize> {
    let r = s.derived.ranges[l];
    (r[0]..r[1]).map(|k| s.patch_slots[k as usize] as usize).collect()
}

/// The slots of part `part` (0 real, 1 ghost, 2 covered) of level `l`.
fn part_slots(s: &Snapshot, l: usize, part: usize) -> Vec<usize> {
    let r = s.derived.ranges[l];
    (r[part]..r[part + 1]).map(|k| s.patch_slots[k as usize] as usize).collect()
}

/// Every slot of the snapshot from `init`: F of parity 0 rebuilt from the state and its
/// gradients with the parameters of the level (`compressible.md` 15.1), A of the state, E none.
fn fill(s: &Snapshot, params: &[CompParams], storage: Storage, init: &Init, f: &mut CompStepFields) {
    for (l, slot, key) in patches_of(s) {
        let prm = &params[l];
        let h = 1.0 / (1u64 << l) as f64;
        for c in 0..CELLS {
            let p = init(centre(key, c));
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
            let rho = 1.0 + p.drho;
            let i = slot * CELLS + c;
            f.comp.a[i] = p.theta / rho.powf(prm.gamma - 1.0);
            f.comp.e[i] = ENERGY_NONE;
            f.comp.r[i] = 0;
            f.comp.flags[i] = 0;
        }
    }
}

fn start<E: Dev>(ex: E, topo: &Topology, p0: &CompParams, storage: Storage, init: &Init, reflux: Reflux) -> Run<E> {
    start_with(ex, topo, p0, storage, init, reflux, None)
}

/// [`start`] with the finest level of the run (the mesh's finest level when None).
fn start_with<E: Dev>(
    mut ex: E,
    topo: &Topology,
    p0: &CompParams,
    storage: Storage,
    init: &Init,
    reflux: Reflux,
    finest: Option<usize>,
) -> Run<E> {
    let forest = forest_of(topo);
    load(&mut ex, &forest).unwrap();
    let d = derive(&mut ex, &forest.tbox).unwrap();
    let s = snapshot(&mut ex, &d).unwrap();
    let nl = d.n_levels();
    let finest = finest.unwrap_or(nl - 1);
    let params: Vec<CompParams> = (0..=finest).map(|l| comp_level_params(p0, l).unwrap()).collect();
    let cap = ex.capacity(Pool::Slots).unwrap();
    let mut host = CompStepFields::new(cap);
    fill(&s, &params, storage, init, &mut host);
    let mut f = ex.make(&host);
    let mut ms = CompMultiStep::new(&mut ex, &mut f, &d, &params, finest as u8).unwrap();
    ms.set_reflux(reflux);
    ms.restrict_all(&mut ex, &mut f).unwrap();
    Run { ex, f, ms, s, storage }
}

impl<E: Dev> Run<E> {
    fn step(&mut self) {
        self.ms.step(&mut self.ex, &mut self.f).unwrap();
    }

    fn parities(&self) -> Vec<u8> {
        (0..self.s.derived.n_levels()).map(|l| self.ms.parity(l)).collect()
    }

    fn host(&self) -> CompStepFields {
        E::host(&self.f)
    }
}

/// Neumaier's compensated sum.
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

/// Mass deviation and momentum of the real fluid cells in level-0 cell volumes, and the total
/// energy `sum (E N_l + r)` (None while a real cell has none).
fn totals(s: &Snapshot, f: &CompStepFields, parity: &[u8], storage: Storage, finest: usize) -> ([f64; 4], Option<i128>) {
    let mut t = [Sum::default(); 4];
    let mut energy = Some(0i128);
    for l in 0..s.derived.n_levels() {
        let vol = 1.0 / (1u64 << (3 * l)) as f64;
        let n = level::energy_subunits((finest - l) as u32) as i128;
        let fp = f.f(parity[l]);
        for slot in real_slots(s, l) {
            for c in 0..CELLS {
                let i = slot * CELLS + c;
                if f.comp.flags[i] != 0 {
                    continue;
                }
                let bits: [u64; Q] = std::array::from_fn(|q| fp[(slot * Q + q) * CELLS + c]);
                let mut df = [0.0; Q];
                cell::decode(storage, &bits, &mut df).unwrap();
                let mut cell = [Sum::default(); 4];
                for (q, v) in df.iter().enumerate() {
                    let e = [(q % 3) as f64 - 1.0, ((q / 3) % 3) as f64 - 1.0, (q / 9) as f64 - 1.0];
                    cell[0].add(*v);
                    for a in 0..3 {
                        cell[1 + a].add(e[a] * v);
                    }
                }
                for a in 0..4 {
                    t[a].add(vol * cell[a].value());
                }
                energy = match energy {
                    Some(sum) if f.comp.e[i] != ENERGY_NONE => Some(sum + f.comp.e[i] as i128 * n + f.comp.r[i] as i128),
                    _ => None,
                };
            }
        }
    }
    (t.map(|x| x.value()), energy)
}

/// The real slots of every level hold the same bits in `a` and `b`: F of the level's current
/// buffer (`pa`, `pb`), M, A, E, the remainders and the fluxes.
fn same_real(s: &Snapshot, pa: &[u8], a: &CompStepFields, pb: &[u8], b: &CompStepFields, what: &str) {
    for l in 0..s.derived.n_levels() {
        let (fa, fb) = (a.f(pa[l]), b.f(pb[l]));
        for slot in real_slots(s, l) {
            let fr = slot * Q * CELLS..(slot + 1) * Q * CELLS;
            if let Some(i) = fr.clone().find(|&i| fa[i] != fb[i]) {
                let (q, c) = ((i / CELLS) % Q, i % CELLS);
                panic!(
                    "{what}: level {l} slot {slot} F[{q}] cell {c}: {} vs {}",
                    f64::from_bits(fa[i]),
                    f64::from_bits(fb[i])
                );
            }
            let mr = slot * M_ROWS * CELLS..(slot + 1) * M_ROWS * CELLS;
            if let Some(i) = mr.clone().find(|&i| a.comp.m[i].to_bits() != b.comp.m[i].to_bits()) {
                panic!("{what}: level {l} slot {slot} M[{}] cell {}: {} vs {}", (i / CELLS) % M_ROWS, i % CELLS, a.comp.m[i], b.comp.m[i]);
            }
            for c in 0..CELLS {
                let i = slot * CELLS + c;
                assert!(a.comp.a[i].to_bits() == b.comp.a[i].to_bits(), "{what}: level {l} slot {slot} A cell {c}: {} vs {}", a.comp.a[i], b.comp.a[i]);
                assert!(a.comp.e[i] == b.comp.e[i], "{what}: level {l} slot {slot} E cell {c}: {} vs {}", a.comp.e[i], b.comp.e[i]);
                assert!(a.comp.r[i] == b.comp.r[i], "{what}: level {l} slot {slot} r cell {c}: {} vs {}", a.comp.r[i], b.comp.r[i]);
            }
            let xr = slot * 3 * CELLS..(slot + 1) * 3 * CELLS;
            if let Some(i) = xr.clone().find(|&i| a.flux[i] != b.flux[i]) {
                panic!("{what}: level {l} slot {slot} flux[{}] cell {}: {} vs {}", (i / CELLS) % 3, i % CELLS, a.flux[i], b.flux[i]);
            }
        }
    }
}

/// Every slot below the mark holds the same bits in `a` and `b` (both buffers and every field).
fn same_all(s: &Snapshot, a: &CompStepFields, b: &CompStepFields, what: &str) {
    let n = s.slot_live.len();
    for p in 0..2 {
        let r = 0..n * Q * CELLS;
        if let Some(i) = r.clone().find(|&i| a.f[p][i] != b.f[p][i]) {
            panic!(
                "{what}: F{p} slot {} F[{}] cell {}: {} vs {}",
                i / (Q * CELLS),
                (i / CELLS) % Q,
                i % CELLS,
                f64::from_bits(a.f[p][i]),
                f64::from_bits(b.f[p][i])
            );
        }
    }
    let bits = |v: &[f64], k: usize| -> Vec<u64> { v[..n * k * CELLS].iter().map(|x| x.to_bits()).collect() };
    assert!(bits(&a.comp.m, M_ROWS) == bits(&b.comp.m, M_ROWS), "{what}: M differs");
    assert!(bits(&a.comp.a, 1) == bits(&b.comp.a, 1), "{what}: A differs");
    assert!(a.comp.e[..n * CELLS] == b.comp.e[..n * CELLS], "{what}: E differs");
    assert!(a.comp.r[..n * CELLS] == b.comp.r[..n * CELLS], "{what}: r differs");
    assert!(a.flux[..n * 3 * CELLS] == b.flux[..n * 3 * CELLS], "{what}: fluxes differ");
}

// ------------------------------------------------------------------ C1a

/// C1a: one periodic level of the pool against `CompLevel` (two buffers) with the pool's
/// neighbour table: F, M, A, E and the fluxes, bit for bit, after every step.
#[test]
fn single_level_is_the_level_kernels() {
    const STEPS: usize = 3;
    let topo = Topology::uniform(Domain::new([3, 2, 4], [true; 3]).unwrap()).unwrap();
    let init = pulse(len_of(&topo));
    let fx = Storage::Fx64 { frac: 60 };
    let sets: [(&str, CompParams, Storage); 5] = [
        ("air fp64", air(Storage::Fp64), Storage::Fp64),
        ("air fx64", air(fx), fx),
        ("sutherland, body force", sutherland(Storage::Fp64), Storage::Fp64),
        ("sutherland fx64", sutherland(fx), fx),
        ("entropy only", entropy_only(Storage::Fp64), Storage::Fp64),
    ];
    for (name, prm, storage) in sets {
        let mut run = start(CpuTree::new(1, 1, Split::serial()).unwrap(), &topo, &prm, storage, &init, Reflux::MassMomentum);
        let r = run.s.derived.ranges[0];
        assert_eq!(run.s.derived.n_levels(), 1);
        assert_eq!(r[1], r[3], "{name}: one level has no ghost or covered patches");
        let slots = real_slots(&run.s, 0);
        let np = slots.len();
        let of_slot: HashMap<usize, usize> = slots.iter().enumerate().map(|(p, &s)| (s, p)).collect();
        let mut lv = CompLevel::new(np, storage, CompLayout::TwoBuffers).unwrap();
        for (p, &slot) in slots.iter().enumerate() {
            for q in 0..Q {
                let n = run.s.nbr[slot * Q + q];
                assert!(n >= 0, "{name}: a periodic box lacks a neighbour");
                lv.nbr_mut()[p * Q + q] = of_slot[&(n as usize)] as _;
            }
        }
        let host = run.host();
        for (p, &slot) in slots.iter().enumerate() {
            lv.f_src_bits_mut()[p * Q * CELLS..(p + 1) * Q * CELLS]
                .copy_from_slice(&host.f[0][slot * Q * CELLS..(slot + 1) * Q * CELLS]);
            lv.a_mut()[p * CELLS..(p + 1) * CELLS].copy_from_slice(&host.comp.a[slot * CELLS..(slot + 1) * CELLS]);
            lv.e_mut()[p * CELLS..(p + 1) * CELLS].copy_from_slice(&host.comp.e[slot * CELLS..(slot + 1) * CELLS]);
        }
        for k in 0..STEPS {
            lv.step(&prm, 1).unwrap();
            run.step();
            let f = run.host();
            let fp = f.f(run.ms.parity(0));
            let what = format!("{name}, step {}", k + 1);
            for (p, &slot) in slots.iter().enumerate() {
                let a = &lv.f_src_bits()[p * Q * CELLS..(p + 1) * Q * CELLS];
                let b = &fp[slot * Q * CELLS..(slot + 1) * Q * CELLS];
                if let Some(i) = (0..Q * CELLS).find(|&i| a[i] != b[i]) {
                    panic!("{what}: patch {p} F[{}] cell {}: level {} pool {}", i / CELLS, i % CELLS, f64::from_bits(a[i]), f64::from_bits(b[i]));
                }
                for i in 0..M_ROWS * CELLS {
                    let (x, y) = (lv.m()[p * M_ROWS * CELLS + i], f.comp.m[slot * M_ROWS * CELLS + i]);
                    assert!(x.to_bits() == y.to_bits(), "{what}: patch {p} M[{}] cell {}: {x} vs {y}", i / CELLS, i % CELLS);
                }
                for c in 0..CELLS {
                    let (x, y) = (lv.a()[p * CELLS + c], f.comp.a[slot * CELLS + c]);
                    assert!(x.to_bits() == y.to_bits(), "{what}: patch {p} A cell {c}: {x} vs {y}");
                    let (x, y) = (lv.e()[p * CELLS + c], f.comp.e[slot * CELLS + c]);
                    assert!(x == y, "{what}: patch {p} E cell {c}: {x} vs {y}");
                }
                if prm.energy == comp::ENERGY_TOTAL {
                    let (x, y) = (&lv.flux()[p * 3 * CELLS..(p + 1) * 3 * CELLS], &f.flux[slot * 3 * CELLS..(slot + 1) * 3 * CELLS]);
                    assert!(x == y, "{what}: patch {p} fluxes differ");
                }
            }
        }
        println!("{name}: {np} patches, {STEPS} steps: bits of the level kernels");
    }
}

// ------------------------------------------------------------------ C1b

/// C1b: a uniform state with a velocity stays uniform on nested levels. E moves at rounding
/// level only: the restriction (mean of eight equal values) and the prolongation round, so the
/// face fluxes next to an interface differ from the others in their last bits (one bit of a
/// flux is about 8 units of 2^-60). The noise levels off near 1e-15 of E (16 steps, spec 14.9).
#[test]
fn uniform_state_stays() {
    // C1B_STEPS: a longer run to see the rounding noise level off
    let steps: usize = std::env::var("C1B_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let init = uniform();
    let p0 = init([0.0; 3]);
    let want = [p0.drho, p0.u[0], p0.u[1], p0.u[2], p0.theta];
    for mesh in meshes() {
        let mut run = start(CpuTree::new(1, 1, Split::serial()).unwrap(), &mesh.topo, &air(Storage::Fp64), Storage::Fp64, &init, Reflux::MassMomentum);
        let nl = run.s.derived.n_levels();
        let mut e_ref: Option<i64> = None;
        let mut worst = 0.0f64;
        let mut worst_e = 0i64;
        for k in 0..steps {
            run.step();
            run.ms.macro_all(&mut run.ex, &mut run.f).unwrap();
            let f = run.host();
            if e_ref.is_none() {
                // the most common value: that of the cells away from the interfaces
                let mut count: HashMap<i64, usize> = HashMap::new();
                for l in 0..nl {
                    for slot in real_slots(&run.s, l) {
                        for c in 0..CELLS {
                            *count.entry(f.comp.e[slot * CELLS + c]).or_default() += 1;
                        }
                    }
                }
                e_ref = count.into_iter().max_by_key(|&(e, n)| (n, e)).map(|(e, _)| e);
            }
            let e_ref = e_ref.unwrap();
            assert!(e_ref != ENERGY_NONE, "{}: no energy", mesh.name);
            for l in 0..nl {
                let (mut w, mut we, mut moved) = (0.0f64, 0i64, 0usize);
                for slot in real_slots(&run.s, l) {
                    for c in 0..CELLS {
                        for (row, v) in want.iter().enumerate() {
                            w = w.max((f.comp.m[(slot * M_ROWS + row) * CELLS + c] - v).abs());
                        }
                        let e = f.comp.e[slot * CELLS + c];
                        assert!(e != ENERGY_NONE, "{}: level {l} slot {slot} cell {c} has no energy", mesh.name);
                        let d = (e - e_ref).abs();
                        we = we.max(d);
                        moved += (d != 0) as usize;
                    }
                }
                println!(
                    "{} step {} level {l}: largest change of drho, u, theta {w:.1e}; E off by up to {we} units of 2^-60 in {moved} cells",
                    mesh.name,
                    k + 1
                );
                worst = worst.max(w);
                worst_e = worst_e.max(we);
            }
        }
        println!(
            "{}: {nl} levels, {} patches, interfaces {:?}: drho, u, theta within {worst:.1e}, E within {:.1e} relative",
            mesh.name,
            run.s.derived.n_patches(),
            run.ms.interfaces(),
            worst_e as f64 / e_ref.unwrap() as f64
        );
        assert!(worst <= 1e-15, "{}: the uniform state moved by {worst:e}", mesh.name);
        assert!(worst_e as f64 <= 4e-15 * e_ref.unwrap() as f64, "{}: E moved by {worst_e} units", mesh.name);
    }
}

// ------------------------------------------------------------------ C1c

/// C1c: a smooth pulse: with refluxing mass and momentum to rounding and `sum (E N + r)`
/// exactly; without, the drift is printed.
#[test]
fn pulse_conserves() {
    const STEPS: usize = 4;
    for mesh in meshes() {
        let init = pulse(len_of(&mesh.topo));
        let volume = 64.0 * mesh.topo.domain().n0.iter().map(|&n| n as f64).product::<f64>();
        for reflux in [Reflux::MassMomentum, Reflux::Off] {
            let mut run = start(CpuTree::new(1, 1, Split::serial()).unwrap(), &mesh.topo, &air(Storage::Fp64), Storage::Fp64, &init, reflux);
            let finest = run.ms.finest() as usize;
            let (m0, e_none) = totals(&run.s, &run.host(), &run.parities(), run.storage, finest);
            assert!(e_none.is_none(), "E is none before the first step");
            let j0 = (m0[1] * m0[1] + m0[2] * m0[2] + m0[3] * m0[3]).sqrt();
            let mut e1: Option<i128> = None;
            for k in 0..STEPS {
                run.step();
                let (m, e) = totals(&run.s, &run.host(), &run.parities(), run.storage, finest);
                let e = e.unwrap_or_else(|| panic!("{}: a real cell has no energy after step {}", mesh.name, k + 1));
                let e1 = *e1.get_or_insert(e);
                let dm = (m[0] - m0[0]).abs() / (volume + m0[0]);
                let dj = ((m[1] - m0[1]).powi(2) + (m[2] - m0[2]).powi(2) + (m[3] - m0[3]).powi(2)).sqrt() / j0;
                let de = (e - e1) as f64 / e1 as f64;
                println!(
                    "{} {reflux:?} step {}: relative change of mass {dm:.1e}, momentum {dj:.1e}, energy since step 1 {de:.1e} ({} units)",
                    mesh.name,
                    k + 1,
                    e - e1
                );
                if reflux == Reflux::MassMomentum {
                    assert!(dm <= 1e-13 && dj <= 1e-13, "{} step {}: mass {dm:e} momentum {dj:e}", mesh.name, k + 1);
                    assert_eq!(e, e1, "{} step {}: the total energy changed", mesh.name, k + 1);
                }
            }
            println!("{} {reflux:?}: fallback cells {}", mesh.name, run.ms.fallback_cells());
        }
    }
}

// ------------------------------------------------------------------ C1d

/// Fills every buffer of `slots` with NaN or garbage.
fn poison(f: &mut CompStepFields, slots: &[usize]) {
    for &s in slots {
        for p in 0..2 {
            f.f[p][s * Q * CELLS..(s + 1) * Q * CELLS].fill(f64::NAN.to_bits());
        }
        f.comp.m[s * M_ROWS * CELLS..(s + 1) * M_ROWS * CELLS].fill(f64::NAN);
        f.comp.a[s * CELLS..(s + 1) * CELLS].fill(f64::NAN);
        f.comp.e[s * CELLS..(s + 1) * CELLS].fill(0x2545_f491_4f6c_dd1d);
        f.comp.r[s * CELLS..(s + 1) * CELLS].fill(0x9e37_79b9);
        f.flux[s * 3 * CELLS..(s + 1) * 3 * CELLS].fill(0x5bd1_e995_1234_5678);
    }
}

/// C1d: the ghost slots of a level poisoned right before their prolongation, the covered
/// slots right before their restriction: the real cells keep the bits of the clean run.
#[test]
fn rebuilt_slots_do_not_leak() {
    const STEPS: usize = 2;
    for mesh in meshes() {
        let init = pulse(len_of(&mesh.topo));
        let prm = air(Storage::Fp64);
        let mut clean = start(CpuTree::new(1, 1, Split::serial()).unwrap(), &mesh.topo, &prm, Storage::Fp64, &init, Reflux::MassMomentum);
        let mut dirty = start(CpuTree::new(1, 1, Split::serial()).unwrap(), &mesh.topo, &prm, Storage::Fp64, &init, Reflux::MassMomentum);
        let (mut ghosts, mut covered) = (0usize, 0usize);
        for k in 0..STEPS {
            clean.step();
            for op in dirty.ms.schedule() {
                match op {
                    StepOp::Prolong(l) => {
                        let slots = part_slots(&dirty.s, l, 1);
                        ghosts += slots.len();
                        poison(&mut dirty.f, &slots);
                    }
                    StepOp::Restrict(l) => {
                        let slots = part_slots(&dirty.s, l, 2);
                        covered += slots.len();
                        poison(&mut dirty.f, &slots);
                    }
                    _ => {}
                }
                dirty.ms.run(&mut dirty.ex, &mut dirty.f, op).unwrap();
            }
            dirty.ms.end_step(&mut dirty.ex, &mut dirty.f).unwrap();
            assert_eq!(clean.parities(), dirty.parities());
            same_real(&clean.s, &clean.parities(), &clean.f, &dirty.parities(), &dirty.f, &format!("{} step {}", mesh.name, k + 1));
        }
        assert_eq!(clean.ms.fallback_cells(), dirty.ms.fallback_cells(), "{}: fallback cells", mesh.name);
        assert!(ghosts > 0 && covered > 0, "{}: nothing poisoned", mesh.name);
        println!("{}: {ghosts} ghost and {covered} covered patch rebuilds poisoned: real cells unchanged", mesh.name);
    }
}

// ------------------------------------------------------------------ C1e

/// C1e: the CPU with 1, 5 and 64 threads and the GPU give the same bits in every slot.
#[test]
fn cpu_splits_and_gpu_agree() {
    const STEPS: usize = 2;
    let gpu = gpu_ok();
    let fx = Storage::Fx64 { frac: 60 };
    for mesh in meshes() {
        let init = pulse(len_of(&mesh.topo));
        for (prm, storage) in [(air(Storage::Fp64), Storage::Fp64), (air(fx), fx)] {
            let what = format!("{} {storage:?}", mesh.name);
            let run_cpu = |split: Split| {
                let mut r = start(CpuTree::new(1, 1, split).unwrap(), &mesh.topo, &prm, storage, &init, Reflux::MassMomentum);
                for _ in 0..STEPS {
                    r.step();
                }
                r
            };
            let serial = run_cpu(Split::serial());
            for threads in [5, 64] {
                let r = run_cpu(Split { threads, grain: 1 });
                assert_eq!(serial.parities(), r.parities());
                assert_eq!(serial.ms.fallback_cells(), r.ms.fallback_cells());
                same_all(&serial.s, &serial.f, &r.f, &format!("{what}: CPU {threads} threads"));
            }
            if gpu {
                let mut r = start(GpuTree::new(0, 1, 1).unwrap(), &mesh.topo, &prm, storage, &init, Reflux::MassMomentum);
                for _ in 0..STEPS {
                    r.step();
                }
                assert_eq!(serial.parities(), r.parities());
                assert_eq!(serial.ms.fallback_cells(), r.ms.fallback_cells(), "{what}: GPU fallback cells");
                same_all(&serial.s, &serial.f, &r.host(), &format!("{what}: GPU"));
                println!("{what}: GPU same bits");
            }
            println!("{what}: CPU 1, 5, 64 threads same bits, fallback cells {}", serial.ms.fallback_cells());
        }
    }
}

// ------------------------------------------------------------------ regrids between steps (C2)

/// The finest level the regrid chains may reach.
const L_MAX: u8 = 3;

const OPTS: DecideOptions = DecideOptions {
    max_level: L_MAX,
    min_level: 1,
    buffer: 1,
    locked: false,
};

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

/// Random requests on the real leaves: `n_refine` refinement seeds (each with its buffer
/// refines some 27 patches, a fixed count keeps the meshes small on a shared GPU) and merge
/// requests with probability `p_merge`.
fn request<E: TreeExec>(ex: &mut E, rng: &mut Rng, n_refine: usize, p_merge: f64) {
    let g = ex.hwm(Pool::Groups).unwrap();
    let mut n = ex.get_groups(0, g).unwrap();
    let mut real = Vec::new();
    for i in 0..n.state.len() {
        n.dec[i] = 0;
        n.lock[i] = 0;
        if n.state[i] == tree::REAL {
            real.push(i);
            if rng.chance(p_merge) {
                n.dec[i] |= tree::DEC_COK;
            }
        }
    }
    for _ in 0..n_refine.min(real.len()) {
        let i = real[(rng.next_u64() % real.len() as u64) as usize];
        n.dec[i] |= tree::DEC_SEED;
    }
    ex.put_groups(&n, 0).unwrap();
}

/// Mass deviation and momentum of the real cells, and their total energy `sum (E N + r)`.
type Totals = ([f64; 4], i128);

/// One regrid of a chain: the totals before and after, what moved, and the patches that
/// became real by refinement (new children) and by merging.
struct Regrid {
    before: Totals,
    after: Totals,
    moved: Moved,
    refined: usize,
    merged: usize,
}

/// What a chain of steps and regrids left: the run and its regrids.
struct Chain<E: Dev> {
    run: Run<E>,
    regrids: Vec<Regrid>,
}

/// The (level, Morton code) of every patch of part `part` (0 real, 1 ghost, 2 covered).
fn keys_of(s: &Snapshot, part: usize) -> std::collections::HashSet<(u8, u64)> {
    let mut out = std::collections::HashSet::new();
    for r in &s.derived.ranges {
        for k in r[part]..r[part + 1] {
            let node = s.patches[k as usize] as usize;
            out.insert((s.nodes.level[node], s.nodes.key[node]));
        }
    }
    out
}

/// The plan of the chains: after level-0 step k + 1, a regrid with random requests
/// (refinement seeds and the merge probability; (0, 0) a regrid without requests), or none.
type Plan = Option<(usize, f64)>;
const PLAN: [Plan; 6] = [Some((2, 0.0)), None, Some((0, 1.0)), Some((1, 0.3)), Some((1, 1.0)), None];

/// A chain on `topo` from the pulse: `plan` as [`PLAN`]; `conserve` the conservation of new
/// children; `poison` F1, M and the fluxes poisoned after every regrid (CPU).
#[allow(clippy::too_many_arguments)]
fn chain<E: Dev>(
    ex: E,
    topo: &Topology,
    prm: &CompParams,
    storage: Storage,
    plan: &[Plan],
    seed: u64,
    conserve: bool,
    poison: bool,
) -> Chain<E> {
    let init = pulse(len_of(topo));
    let mut run = start_with(ex, topo, prm, storage, &init, Reflux::MassMomentum, Some(L_MAX as usize));
    let tbox = forest_of(topo).tbox;
    let finest = L_MAX as usize;
    let mut rng = Rng(seed);
    let mut regrids = Vec::new();
    let sums = |run: &Run<E>| -> Totals {
        let zero = vec![0u8; run.s.derived.n_levels()];
        let (m, e) = totals(&run.s, &run.host(), &zero, storage, finest);
        (m, e.expect("a real cell without energy"))
    };
    for p in plan {
        run.step();
        let Some((n_refine, p_merge)) = *p else { continue };
        run.ms.regrid_begin(&mut run.ex, &mut run.f).unwrap();
        let before = sums(&run);
        if n_refine > 0 || p_merge > 0.0 {
            request(&mut run.ex, &mut rng, n_refine, p_merge);
            decide(&mut run.ex, &run.s.derived, &OPTS).unwrap();
        }
        let real0 = keys_of(&run.s, 0);
        run.ex.save_rows().unwrap();
        restructure(&mut run.ex).unwrap();
        let d2 = derive(&mut run.ex, &tbox).unwrap();
        let moved = run.ms.regrid_move(&mut run.ex, &mut run.f, &d2, conserve).unwrap();
        finish(&mut run.ex).unwrap();
        run.ms.regrid_end(&mut run.ex, &mut run.f, &d2).unwrap();
        run.s = snapshot(&mut run.ex, &d2).unwrap();
        if poison {
            E::poison_dead(&mut run.f);
        }
        let after = sums(&run);
        // a new real patch is a new child when its parent was a real leaf, else a merged patch
        // (whose slot may be new: covered patches away from real ones have none)
        let new_real: Vec<(u8, u64)> = keys_of(&run.s, 0).difference(&real0).copied().collect();
        let refined = new_real
            .iter()
            .filter(|&&(l, key)| {
                PatchKey::from_morton(l, key)
                    .parent()
                    .is_some_and(|p| real0.contains(&(p.level, p.morton())))
            })
            .count();
        regrids.push(Regrid {
            before,
            after,
            moved,
            refined,
            merged: new_real.len() - refined,
        });
    }
    Chain { run, regrids }
}

/// The slot of every patch, by (level, Morton code).
fn slot_map(s: &Snapshot) -> HashMap<(u8, u64), usize> {
    let mut map = HashMap::new();
    for k in 0..s.patches.len() {
        let node = s.patches[k] as usize;
        let key = (s.nodes.level[node], s.nodes.key[node]);
        assert!(map.insert(key, s.patch_slots[k] as usize).is_none(), "two patches at {key:?}");
    }
    map
}

/// Patches per level: (real, ghost, covered).
fn census(s: &Snapshot) -> Vec<[u64; 3]> {
    s.derived.ranges.iter().map(|r| [r[1] - r[0], r[2] - r[1], r[3] - r[2]]).collect()
}

/// The two chains (the same plan and seed) took the same regrids and hold the same bits.
fn same_chain<A: Dev, B: Dev>(a: &Chain<A>, b: &Chain<B>, what: &str) {
    assert_eq!(a.run.parities(), b.run.parities(), "{what}: parities");
    assert_eq!(a.run.ms.fallback_cells(), b.run.ms.fallback_cells(), "{what}: fallback cells");
    assert_eq!(slot_map(&a.run.s), slot_map(&b.run.s), "{what}: patches and slots");
    let moved = |c: &[Regrid]| -> Vec<Moved> { c.iter().map(|r| r.moved).collect() };
    assert_eq!(moved(&a.regrids), moved(&b.regrids), "{what}: moves");
    same_all(&a.run.s, &a.run.host(), &b.run.host(), what);
}

/// C2a: regrids without requests after an odd and an even step change no bit of the real
/// cells, nor the totals.
#[test]
fn regrid_without_requests_keeps_bits() {
    let prm = air(Storage::Fp64);
    for mesh in meshes() {
        let cpu = || CpuTree::new(1, 1, Split::serial()).unwrap();
        let plain = chain(cpu(), &mesh.topo, &prm, Storage::Fp64, &[None; 4], 1, true, false);
        let with = [Some((0, 0.0)), Some((0, 0.0)), None, None];
        let b = chain(cpu(), &mesh.topo, &prm, Storage::Fp64, &with, 1, true, false);
        for (i, r) in b.regrids.iter().enumerate() {
            let (x, y) = (&r.before, &r.after);
            assert_eq!(r.moved, Moved::default(), "{}: regrid {i} moved something", mesh.name);
            assert_eq!(x.1, y.1, "{}: regrid {i} changed the energy", mesh.name);
            assert!((0..4).all(|a| x.0[a].to_bits() == y.0[a].to_bits()), "{}: regrid {i} changed mass or momentum", mesh.name);
        }
        let (pa, pb) = (plain.run.parities(), b.run.parities());
        same_real(&plain.run.s, &pa, &plain.run.host(), &pb, &b.run.host(), &format!("{}: identity regrids", mesh.name));
        println!(
            "{}: regrids after steps 1 and 2 without requests: same bits in the real cells after step 4 (fallback cells {} and {})",
            mesh.name,
            plain.run.ms.fallback_cells(),
            b.run.ms.fallback_cells()
        );
    }
}

/// C2b: chains of random regrids. Every regrid keeps `sum (E N + r)` of the real cells
/// exactly; with the conservation the mass and momentum to rounding, without it the
/// refinements drift (printed).
#[test]
fn regrid_chain_conserves() {
    let prm = air(Storage::Fp64);
    for (k, mesh) in meshes().iter().enumerate() {
        let seed = 100 + k as u64;
        let cpu = || CpuTree::new(1, 1, Split::serial()).unwrap();
        let on = chain(cpu(), &mesh.topo, &prm, Storage::Fp64, &PLAN, seed, true, false);
        let off = chain(cpu(), &mesh.topo, &prm, Storage::Fp64, &PLAN, seed, false, false);
        let volume = 64.0 * mesh.topo.domain().n0.iter().map(|&n| n as f64).product::<f64>();
        for (i, (r, ro)) in on.regrids.iter().zip(&off.regrids).enumerate() {
            let (b, a, m) = (&r.before, &r.after, &r.moved);
            let (bo, ao) = (&ro.before, &ro.after);
            let j = (b.0[1] * b.0[1] + b.0[2] * b.0[2] + b.0[3] * b.0[3]).sqrt();
            let rel = |x: &Totals, y: &Totals| -> [f64; 2] {
                let dj = ((y.0[1] - x.0[1]).powi(2) + (y.0[2] - x.0[2]).powi(2) + (y.0[3] - x.0[3]).powi(2)).sqrt();
                [(y.0[0] - x.0[0]).abs() / (volume + x.0[0]), dj / j]
            };
            let (e_on, e_off) = (rel(b, a), rel(bo, ao));
            assert_eq!(m.patches as usize, r.refined + r.merged, "{} regrid {i}: moves and new real patches", mesh.name);
            println!(
                "{} regrid {i}: {} patches moved ({} new children, {} merged), {} fallback cells; relative change of mass and momentum: \
                 with the conservation {:.1e} {:.1e}, without {:.1e} {:.1e}; energy {} and {} units",
                mesh.name,
                m.patches,
                r.refined,
                r.merged,
                m.fallback_cells,
                e_on[0],
                e_on[1],
                e_off[0],
                e_off[1],
                a.1 - b.1,
                ao.1 - bo.1
            );
            assert_eq!(a.1, b.1, "{} regrid {i}: the total energy changed", mesh.name);
            assert_eq!(ao.1, bo.1, "{} regrid {i}: the total energy changed without the conservation", mesh.name);
            assert!(e_on[0] <= 1e-13 && e_on[1] <= 1e-13, "{} regrid {i}: not conserved: {e_on:?}", mesh.name);
        }
        assert!(on.regrids.iter().map(|r| r.refined).sum::<usize>() > 0, "{}: nothing refined", mesh.name);
        assert!(on.regrids.iter().map(|r| r.merged).sum::<usize>() > 0, "{}: nothing merged", mesh.name);
        println!(
            "{}: patches per level (real, ghost, covered) at the end {:?}, fallback cells of the steps {}",
            mesh.name,
            census(&on.run.s),
            on.run.ms.fallback_cells()
        );
    }
}

/// C2c: the chains on the CPU with 1, 5 and 64 threads and on the GPU give the same bits in
/// every slot (fp64 and fx64 storage).
#[test]
fn regrid_chain_cpu_splits_and_gpu_agree() {
    let gpu = gpu_ok();
    let fx = Storage::Fx64 { frac: 60 };
    for (k, mesh) in meshes().iter().enumerate() {
        let seed = 200 + k as u64;
        for (prm, storage) in [(air(Storage::Fp64), Storage::Fp64), (air(fx), fx)] {
            let what = format!("{} {storage:?}", mesh.name);
            let serial = chain(CpuTree::new(1, 1, Split::serial()).unwrap(), &mesh.topo, &prm, storage, &PLAN, seed, true, false);
            assert!(serial.regrids.iter().any(|r| r.moved.patches > 0), "{what}: nothing moved");
            for threads in [5, 64] {
                let r = chain(CpuTree::new(1, 1, Split { threads, grain: 1 }).unwrap(), &mesh.topo, &prm, storage, &PLAN, seed, true, false);
                same_chain(&serial, &r, &format!("{what}: CPU {threads} threads"));
            }
            if gpu {
                let r = chain(GpuTree::new(0, 1, 1).unwrap(), &mesh.topo, &prm, storage, &PLAN, seed, true, false);
                same_chain(&serial, &r, &format!("{what}: GPU"));
                println!("{what}: GPU same bits");
            }
            println!("{what}: CPU 1, 5, 64 threads same bits; {} patches at the end", serial.run.s.derived.n_patches());
        }
    }
}

/// C2d: after every regrid F1, M and the fluxes of every slot are poisoned: the real cells
/// keep the bits of the clean chain (the state lives in F0, E, r and A alone).
#[test]
fn regrid_leaves_only_the_state() {
    let prm = air(Storage::Fp64);
    for (k, mesh) in meshes().iter().enumerate() {
        let seed = 300 + k as u64;
        let cpu = || CpuTree::new(1, 1, Split::serial()).unwrap();
        let clean = chain(cpu(), &mesh.topo, &prm, Storage::Fp64, &PLAN, seed, true, false);
        let dirty = chain(cpu(), &mesh.topo, &prm, Storage::Fp64, &PLAN, seed, true, true);
        let (pa, pb) = (clean.run.parities(), dirty.run.parities());
        same_real(&clean.run.s, &pa, &clean.run.host(), &pb, &dirty.run.host(), &format!("{}: poisoned after regrids", mesh.name));
        assert_eq!(clean.run.ms.fallback_cells(), dirty.run.ms.fallback_cells(), "{}: fallback cells", mesh.name);
        println!("{}: F1, M and fluxes poisoned after {} regrids: real cells unchanged", mesh.name, dirty.regrids.len());
    }
}
