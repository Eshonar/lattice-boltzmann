//! The compressible multi-level step on the pool on the integer path (`docs/spec/amr_pool.md`
//! 14.18, tests C5a to C5d and C5f; C5e, several devices, is in `comp_devices.rs`): the passes
//! of each level in 64-bit integers (`compressible.md` 17) on Fx64(60) slots, the level
//! coupling in fp64 on the same slots. One level is the integer level kernels bit for bit
//! (C5a); nested levels follow fp64 arithmetic to rounding and keep the total energy exactly
//! (C5b); the CPU with any split, the GPU and AA agree bit for bit (C5c); regrid chains keep
//! the total energy and agree on CPU and GPU (C5d); values out of range are recorded alike
//! everywhere, also those the ghost rebuild writes (C5f).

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

/// Air with the defaults of the proposal (as `comp_step.rs`).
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

// ------------------------------------------------------------------ states and meshes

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

/// A smooth periodic bump of density and temperature in a sheared flow, on a box of `len`
/// level-0 cells (as `comp_step.rs`).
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
    })
}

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
}

impl Dev for CpuTree {
    fn make(&self, host: &CompStepFields) -> CompStepFields {
        host.clone()
    }
    fn host(f: &CompStepFields) -> CompStepFields {
        f.clone()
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

/// The slots of part `part` (0 real, 1 ghost, 2 covered) of level `l`.
fn part_slots(s: &Snapshot, l: usize, part: usize) -> Vec<usize> {
    let r = s.derived.ranges[l];
    (r[part]..r[part + 1]).map(|k| s.patch_slots[k as usize] as usize).collect()
}

/// Every slot of the snapshot from `init`: F0 rebuilt from the state and its gradients with
/// the parameters of the level (natural: every parity starts at 0), A of the state, E none.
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

/// A run on `topo` from `init`: the AA layout when `aa`; `finest` the finest level of the run
/// (the mesh's finest level when None).
#[allow(clippy::too_many_arguments)]
fn start<E: Dev>(
    mut ex: E,
    topo: &Topology,
    p0: &CompParams,
    storage: Storage,
    init: &Init,
    reflux: Reflux,
    finest: Option<usize>,
    aa: bool,
) -> Run<E> {
    let forest = forest_of(topo);
    load(&mut ex, &forest).unwrap();
    let d = derive(&mut ex, &forest.tbox).unwrap();
    let s = snapshot(&mut ex, &d).unwrap();
    let nl = d.n_levels();
    let finest = finest.unwrap_or(nl - 1);
    let params: Vec<CompParams> = (0..=finest).map(|l| comp_level_params(p0, l).unwrap()).collect();
    let cap = ex.capacity(Pool::Slots).unwrap();
    let mut host = if aa { CompStepFields::new_aa(cap) } else { CompStepFields::new(cap) };
    fill(&s, &params, storage, init, &mut host);
    let mut f = ex.make(&host);
    let mut ms = CompMultiStep::new(&mut ex, &mut f, &d, &params, finest as u8).unwrap();
    ms.set_reflux(reflux);
    ms.restrict_all(&mut ex, &mut f).unwrap();
    Run { ex, f, ms, s }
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

// ------------------------------------------------------------------ the AA state

/// The element of the F buffer that holds f_q of cell `c` of slot `s` between steps
/// (`pool_comp_step.h` `comp_state_elem`, 14.16): `[s][q][c]`, except with AA at parity 1
/// element `26 - q` of the cell at `-c_q`; None when that cell's patch is missing.
fn state_elem(nbr: &[i64], aa: bool, parity: u8, s: usize, c: usize, q: usize) -> Option<usize> {
    if !aa || parity == 0 {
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

/// f_q of cell `c` of slot `s` between steps (the bits the next step reads).
fn logical(s: &Snapshot, f: &CompStepFields, aa: bool, parity: u8, slot: usize, c: usize, q: usize) -> u64 {
    let at = state_elem(&s.nbr, aa, parity, slot, c, q)
        .unwrap_or_else(|| panic!("slot {slot} cell {c} q {q}: the cell at -c_q has no patch"));
    f.f(parity)[at]
}

/// The real cells of `b` (the AA run) hold the bits of `a` (the two-buffer run): the logical
/// F, M, A, E, r and the fluxes. Both runs have the same tree and slots (`s`).
fn same_logical(s: &Snapshot, a: &CompStepFields, pa: &[u8], b: &CompStepFields, pb: &[u8], what: &str) {
    assert_eq!(pa, pb, "{what}: parities");
    let (aa_a, aa_b) = (a.aa(), b.aa());
    for l in 0..s.derived.n_levels() {
        for slot in part_slots(s, l, 0) {
            for q in 0..Q {
                for c in 0..CELLS {
                    let x = logical(s, a, aa_a, pa[l], slot, c, q);
                    let y = logical(s, b, aa_b, pb[l], slot, c, q);
                    assert!(
                        x == y,
                        "{what}: level {l} slot {slot} f[{q}] cell {c}: {} vs {}",
                        f64::from_bits(x),
                        f64::from_bits(y)
                    );
                }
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

/// Every slot below the mark holds the same bits in `a` and `b` (the F buffers there are and
/// every other field).
fn same_all(s: &Snapshot, a: &CompStepFields, b: &CompStepFields, what: &str) {
    assert_eq!(a.aa(), b.aa(), "{what}: layouts");
    let n = s.slot_live.len();
    for p in 0..if a.aa() { 1 } else { 2 } {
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

// ------------------------------------------------------------------ the integer path

/// Fx64 slots with 60 fractional bits: the storage of the integer path.
const FX60: Storage = Storage::Fx64 { frac: 60 };

/// Air on the integer path (total energy, `CUBIC_FD`).
fn air_int() -> CompParams {
    air(FX60).with_int_arithmetic()
}

/// Sutherland's law, a body force, upwind defect on the integer path.
fn sutherland_int() -> CompParams {
    sutherland(FX60).with_int_arithmetic()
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

/// Mass deviation and momentum of the real fluid cells in level-0 cell volumes (from the
/// logical F), and `sum (E N_l + r)` (None while a real cell has none).
fn totals(s: &Snapshot, f: &CompStepFields, parity: &[u8], finest: usize) -> ([f64; 4], Option<i128>) {
    let mut t = [Sum::default(); 4];
    let mut energy = Some(0i128);
    for l in 0..s.derived.n_levels() {
        let vol = 1.0 / (1u64 << (3 * l)) as f64;
        let n = level::energy_subunits((finest - l) as u32) as i128;
        for slot in part_slots(s, l, 0) {
            for c in 0..CELLS {
                let i = slot * CELLS + c;
                if f.comp.flags[i] != 0 {
                    continue;
                }
                let bits: [u64; Q] = std::array::from_fn(|q| logical(s, f, f.aa(), parity[l], slot, c, q));
                let mut df = [0.0; Q];
                cell::decode(FX60, &bits, &mut df).unwrap();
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

/// The largest differences between the real cells of `a` (integer path) and `b` (fp64
/// arithmetic on the same slots): |df|, |A| relative, |E| relative.
fn rounding(s: &Snapshot, a: &CompStepFields, b: &CompStepFields, parity: &[u8]) -> [f64; 3] {
    let mut d = [0.0f64; 3];
    for l in 0..s.derived.n_levels() {
        for slot in part_slots(s, l, 0) {
            for c in 0..CELLS {
                let ba: [u64; Q] = std::array::from_fn(|q| logical(s, a, a.aa(), parity[l], slot, c, q));
                let bb: [u64; Q] = std::array::from_fn(|q| logical(s, b, b.aa(), parity[l], slot, c, q));
                let (mut fa, mut fb) = ([0.0; Q], [0.0; Q]);
                cell::decode(FX60, &ba, &mut fa).unwrap();
                cell::decode(FX60, &bb, &mut fb).unwrap();
                for q in 0..Q {
                    d[0] = d[0].max((fa[q] - fb[q]).abs());
                }
                let i = slot * CELLS + c;
                d[1] = d[1].max((a.comp.a[i] - b.comp.a[i]).abs() / b.comp.a[i].abs());
                let (ea, eb) = (a.comp.e[i], b.comp.e[i]);
                assert!((ea == ENERGY_NONE) == (eb == ENERGY_NONE), "level {l} slot {slot} cell {c}: E none on one path only");
                if eb != ENERGY_NONE {
                    d[2] = d[2].max((ea - eb) as f64 / eb as f64);
                }
            }
        }
    }
    d
}

// ------------------------------------------------------------------ C5a

/// C5a: one periodic level on the integer path against `CompLevel` on the integer path, two
/// buffers and AA: F, M, A, E and the fluxes, bit for bit, after every step; no range bit.
#[test]
fn int_single_level_is_the_level_kernels() {
    const STEPS: usize = 4;
    let topo = Topology::uniform(Domain::new([3, 2, 4], [true; 3]).unwrap()).unwrap();
    let init = pulse(len_of(&topo));
    for (name, prm) in [("air", air_int()), ("sutherland, body force", sutherland_int())] {
        for aa in [false, true] {
            let what = format!("{name}, {}", if aa { "AA" } else { "two buffers" });
            let mut run = start(CpuTree::new(1, 1, Split::serial()).unwrap(), &topo, &prm, FX60, &init, Reflux::MassMomentum, None, aa);
            let slots = part_slots(&run.s, 0, 0);
            let np = slots.len();
            let of_slot: HashMap<usize, usize> = slots.iter().enumerate().map(|(p, &s)| (s, p)).collect();
            let layout = if aa { CompLayout::Aa } else { CompLayout::TwoBuffers };
            let mut lv = CompLevel::new(np, FX60, layout).unwrap();
            for (p, &slot) in slots.iter().enumerate() {
                for q in 0..Q {
                    lv.nbr_mut()[p * Q + q] = of_slot[&(run.s.nbr[slot * Q + q] as usize)] as _;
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
                let at = format!("{what}, step {}", k + 1);
                for (p, &slot) in slots.iter().enumerate() {
                    let a = &lv.f_src_bits()[p * Q * CELLS..(p + 1) * Q * CELLS];
                    let b = &fp[slot * Q * CELLS..(slot + 1) * Q * CELLS];
                    if let Some(i) = (0..Q * CELLS).find(|&i| a[i] != b[i]) {
                        panic!("{at}: patch {p} F[{}] cell {}: level {:#x} pool {:#x}", i / CELLS, i % CELLS, a[i], b[i]);
                    }
                    for i in 0..M_ROWS * CELLS {
                        let (x, y) = (lv.m()[p * M_ROWS * CELLS + i], f.comp.m[slot * M_ROWS * CELLS + i]);
                        assert!(x.to_bits() == y.to_bits(), "{at}: patch {p} M[{}] cell {}: {x} vs {y}", i / CELLS, i % CELLS);
                    }
                    for c in 0..CELLS {
                        let (x, y) = (lv.a()[p * CELLS + c], f.comp.a[slot * CELLS + c]);
                        assert!(x.to_bits() == y.to_bits(), "{at}: patch {p} A cell {c}: {x} vs {y}");
                        assert_eq!(lv.e()[p * CELLS + c], f.comp.e[slot * CELLS + c], "{at}: patch {p} E cell {c}");
                    }
                    assert!(lv.flux()[p * 3 * CELLS..(p + 1) * 3 * CELLS] == f.flux[slot * 3 * CELLS..(slot + 1) * 3 * CELLS], "{at}: patch {p} fluxes differ");
                }
                assert_eq!(lv.range_record(), 0, "{at}: range record of the level");
                assert_eq!(run.ms.range_record(&mut run.ex, &mut run.f).unwrap(), 0, "{at}: range record of the pool");
            }
            println!("{what}: {np} patches, {STEPS} steps: bits of the integer level kernels, range record 0");
        }
    }
}

// ------------------------------------------------------------------ C5b

/// C5b: nested levels on the integer path against fp64 arithmetic on the same Fx64(60) slots:
/// rounding-level differences (compressible.md 17.9), the total energy exactly the same from
/// step 1 on, mass and momentum with refluxing to rounding; no range bit.
#[test]
fn int_follows_fp64_on_levels() {
    const STEPS: usize = 4;
    for mesh in meshes() {
        let init = pulse(len_of(&mesh.topo));
        let volume = 64.0 * mesh.topo.domain().n0.iter().map(|&n| n as f64).product::<f64>();
        let cpu = || CpuTree::new(1, 1, Split::serial()).unwrap();
        let mut int = start(cpu(), &mesh.topo, &air_int(), FX60, &init, Reflux::MassMomentum, None, false);
        let mut fp = start(cpu(), &mesh.topo, &air(FX60), FX60, &init, Reflux::MassMomentum, None, false);
        let finest = int.ms.finest() as usize;
        let (m0, _) = totals(&int.s, &int.host(), &int.parities(), finest);
        let j0 = (m0[1] * m0[1] + m0[2] * m0[2] + m0[3] * m0[3]).sqrt();
        let mut e1: Option<i128> = None;
        let mut worst = [0.0f64; 3];
        for k in 0..STEPS {
            int.step();
            fp.step();
            let at = format!("{} step {}", mesh.name, k + 1);
            let h = int.host();
            let d = rounding(&int.s, &h, &fp.host(), &int.parities());
            for a in 0..3 {
                worst[a] = worst[a].max(d[a]);
            }
            let (m, e) = totals(&int.s, &h, &int.parities(), finest);
            let e = e.unwrap_or_else(|| panic!("{at}: a real cell without energy"));
            let e1 = *e1.get_or_insert(e);
            let dm = (m[0] - m0[0]).abs() / (volume + m0[0]);
            let dj = ((m[1] - m0[1]).powi(2) + (m[2] - m0[2]).powi(2) + (m[3] - m0[3]).powi(2)).sqrt() / j0;
            println!("{at}: |df| {:.1e}, A {:.1e}, E {:.1e} from fp64; mass {dm:.1e}, momentum {dj:.1e}, energy {} units", d[0], d[1], d[2], e - e1);
            assert_eq!(e, e1, "{at}: the total energy changed");
            assert!(dm <= 1e-13 && dj <= 1e-13, "{at}: mass {dm:e} momentum {dj:e}");
            assert_eq!(int.ms.range_record(&mut int.ex, &mut int.f).unwrap(), 0, "{at}: range record");
        }
        assert!(worst[0] <= 1e-12 && worst[1] <= 1e-11 && worst[2] <= 1e-11, "{}: {worst:?}", mesh.name);
        assert!(worst[0] > 0.0, "{}: the two paths gave the same bits (no integer path?)", mesh.name);
        println!(
            "{}: {} patches, {STEPS} steps: integer path within |df| {:.1e}, A {:.1e}, E {:.1e} of fp64; fallback cells {}",
            mesh.name,
            int.s.derived.n_patches(),
            worst[0],
            worst[1],
            worst[2],
            int.ms.fallback_cells()
        );
    }
}

// ------------------------------------------------------------------ C5c

/// C5c: the integer path on the CPU with 1, 5 and 64 threads and on the GPU, two buffers and
/// AA, gives the same bits in every slot; AA holds the logical F of two buffers in the real
/// cells.
#[test]
fn int_cpu_splits_gpu_and_aa_agree() {
    const STEPS: usize = 3;
    let gpu = gpu_ok();
    for mesh in meshes() {
        let init = pulse(len_of(&mesh.topo));
        let mut serial_two: Option<Run<CpuTree>> = None;
        for aa in [false, true] {
            let what = format!("{} {}", mesh.name, if aa { "AA" } else { "two buffers" });
            let run_cpu = |split: Split| {
                let mut r = start(CpuTree::new(1, 1, split).unwrap(), &mesh.topo, &air_int(), FX60, &init, Reflux::MassMomentum, None, aa);
                for _ in 0..STEPS {
                    r.step();
                }
                r
            };
            let mut serial = run_cpu(Split::serial());
            let range = serial.ms.range_record(&mut serial.ex, &mut serial.f).unwrap();
            assert_eq!(range, 0, "{what}: range record");
            for threads in [5, 64] {
                let mut r = run_cpu(Split { threads, grain: 1 });
                assert_eq!(serial.ms.fallback_cells(), r.ms.fallback_cells());
                assert_eq!(r.ms.range_record(&mut r.ex, &mut r.f).unwrap(), range);
                same_all(&serial.s, &serial.f, &r.f, &format!("{what}: CPU {threads} threads"));
            }
            if gpu {
                let mut r = start(GpuTree::new(0, 1, 1).unwrap(), &mesh.topo, &air_int(), FX60, &init, Reflux::MassMomentum, None, aa);
                for _ in 0..STEPS {
                    r.step();
                }
                assert_eq!(serial.ms.fallback_cells(), r.ms.fallback_cells(), "{what}: GPU fallback cells");
                assert_eq!(r.ms.range_record(&mut r.ex, &mut r.f).unwrap(), range, "{what}: GPU range record");
                same_all(&serial.s, &serial.f, &r.host(), &format!("{what}: GPU"));
                println!("{what}: GPU same bits");
            }
            if let Some(two) = &serial_two {
                same_logical(&two.s, &two.f, &two.parities(), &serial.f, &serial.parities(), &format!("{what}: AA against two buffers"));
                println!("{what}: AA = two buffers in the real cells");
            } else {
                serial_two = Some(serial);
            }
            println!("{what}: CPU 1, 5, 64 threads same bits");
        }
    }
}

// ------------------------------------------------------------------ C5d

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

/// Random requests on the real leaves (as `comp_step.rs`).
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

/// After level-0 step k + 1, a regrid with random requests or none; after even steps only (so
/// that AA may run the same plan).
type Plan = Option<(usize, f64)>;
const PLAN: [Plan; 6] = [None, Some((2, 0.0)), None, Some((0, 1.0)), None, Some((1, 0.3))];

/// A chain on the integer path; the moves and the energy sums before and after each regrid.
struct Chain<E: Dev> {
    run: Run<E>,
    moved: Vec<Moved>,
    energy: Vec<(i128, i128)>,
}

fn chain<E: Dev>(ex: E, topo: &Topology, seed: u64, aa: bool) -> Chain<E> {
    let init = pulse(len_of(topo));
    let mut run = start(ex, topo, &air_int(), FX60, &init, Reflux::MassMomentum, Some(L_MAX as usize), aa);
    let tbox = forest_of(topo).tbox;
    let mut rng = Rng(seed);
    let (mut moved, mut energy) = (Vec::new(), Vec::new());
    let finest = L_MAX as usize;
    let sum = |run: &Run<E>| -> i128 {
        let zero = vec![0u8; run.s.derived.n_levels()];
        totals(&run.s, &run.host(), &zero, finest).1.expect("a real cell without energy")
    };
    for p in PLAN {
        run.step();
        let Some((n_refine, p_merge)) = p else { continue };
        run.ms.regrid_begin(&mut run.ex, &mut run.f).unwrap();
        let before = sum(&run);
        if n_refine > 0 || p_merge > 0.0 {
            request(&mut run.ex, &mut rng, n_refine, p_merge);
            decide(&mut run.ex, &run.s.derived, &OPTS).unwrap();
        }
        run.ex.save_rows().unwrap();
        restructure(&mut run.ex).unwrap();
        let d2 = derive(&mut run.ex, &tbox).unwrap();
        moved.push(run.ms.regrid_move(&mut run.ex, &mut run.f, &d2, true).unwrap());
        finish(&mut run.ex).unwrap();
        run.ms.regrid_end(&mut run.ex, &mut run.f, &d2).unwrap();
        run.s = snapshot(&mut run.ex, &d2).unwrap();
        energy.push((before, sum(&run)));
    }
    Chain { run, moved, energy }
}

/// C5d: chains of random regrids on the integer path: every regrid keeps the total energy
/// exactly, the range record stays 0, the GPU gives the bits of the CPU in every slot, and AA
/// the logical F of two buffers in the real cells.
#[test]
fn int_regrid_chain() {
    let gpu = gpu_ok();
    for (k, mesh) in meshes().iter().enumerate() {
        let seed = 500 + k as u64;
        let what = mesh.name;
        let mut cpu = chain(CpuTree::new(1, 1, Split::serial()).unwrap(), &mesh.topo, seed, false);
        for (i, (b, a)) in cpu.energy.iter().enumerate() {
            assert_eq!(a, b, "{what}: regrid {i} changed the total energy");
        }
        assert!(cpu.moved.iter().any(|m| m.patches > 0), "{what}: nothing moved");
        assert_eq!(cpu.run.ms.range_record(&mut cpu.run.ex, &mut cpu.run.f).unwrap(), 0, "{what}: range record");
        let aa = chain(CpuTree::new(1, 1, Split::serial()).unwrap(), &mesh.topo, seed, true);
        assert_eq!(cpu.moved, aa.moved, "{what}: AA moves");
        same_logical(&cpu.run.s, &cpu.run.host(), &cpu.run.parities(), &aa.run.host(), &aa.run.parities(), &format!("{what}: AA chain"));
        if gpu {
            let mut g = chain(GpuTree::new(0, 1, 1).unwrap(), &mesh.topo, seed, false);
            assert_eq!(cpu.moved, g.moved, "{what}: GPU moves");
            assert_eq!(g.run.ms.range_record(&mut g.run.ex, &mut g.run.f).unwrap(), 0, "{what}: GPU range record");
            same_all(&cpu.run.s, &cpu.run.host(), &g.run.host(), &format!("{what}: GPU chain"));
            println!("{what}: GPU chain same bits");
        }
        println!(
            "{what}: {} regrids, {} patches moved, {} patches at the end: total energy kept by every regrid, range record 0, AA = two buffers",
            cpu.moved.len(),
            cpu.moved.iter().map(|m| m.patches).sum::<u64>(),
            cpu.run.s.derived.n_patches()
        );
    }
}

// ------------------------------------------------------------------ C5f

/// The range records of a run after one step from a pulse with a dense spot at `spot`
/// (level-0 cell units; drho 0.70 there, R1), on every device kind.
fn dense_spot_records(topo: &Topology, gpu: bool) -> Vec<u32> {
    let len = len_of(topo);
    let spot = [0.5 * len[0] + 0.5, 0.5 * len[1] + 0.5, 0.5 * len[2] + 0.5];
    let base = pulse(len);
    let init: Init = Box::new(move |x| {
        let mut p = base(x);
        if (0..3).all(|a| (x[a] - spot[a]).abs() < 0.3) {
            p.drho = 0.70;
        }
        p
    });
    let mut out = Vec::new();
    let cpu = |split: Split| {
        let mut r = start(CpuTree::new(1, 1, split).unwrap(), topo, &air_int(), FX60, &init, Reflux::MassMomentum, None, false);
        r.step();
        r.ms.range_record(&mut r.ex, &mut r.f).unwrap()
    };
    out.push(cpu(Split::serial()));
    out.push(cpu(Split { threads: 5, grain: 1 }));
    if gpu {
        let mut r = start(GpuTree::new(0, 1, 1).unwrap(), topo, &air_int(), FX60, &init, Reflux::MassMomentum, None, false);
        r.step();
        out.push(r.ms.range_record(&mut r.ex, &mut r.f).unwrap());
    }
    out
}

/// The range record after the ghosts of level 1 were rebuilt from a level 0 whose M holds
/// `drho` everywhere: the values the rebuild writes into F are checked against R5 (C-D19).
fn ghost_record<E: Dev>(ex: E, topo: &Topology, prm: &CompParams, drho: f64) -> u32 {
    let init = pulse(len_of(topo));
    let mut r = start(ex, topo, prm, FX60, &init, Reflux::MassMomentum, None, false);
    r.ms.macro_all(&mut r.ex, &mut r.f).unwrap();
    let mut h = r.host();
    for slot in (0..3).flat_map(|part| part_slots(&r.s, 0, part)) {
        h.comp.m[slot * M_ROWS * CELLS..slot * M_ROWS * CELLS + CELLS].fill(drho);
    }
    r.f = r.ex.make(&h);
    r.ms.prepare(&mut r.ex, &mut r.f, &r.s.derived).unwrap();
    r.ms.clear_range_record(&mut r.ex, &mut r.f).unwrap();
    r.ms.run(&mut r.ex, &mut r.f, StepOp::Prolong(1)).unwrap();
    r.ms.range_record(&mut r.ex, &mut r.f).unwrap()
}

/// C5f: values out of range are recorded alike on the CPU with any split and on the GPU: a
/// real cell with drho 0.70 (R1 in the macroscopic pass), and ghosts rebuilt from a coarse
/// drho of 3 (R5 of the written values: the rest value alone is some 8/27 drho). The same
/// rebuild on fp64 arithmetic records nothing.
#[test]
fn int_range_is_recorded() {
    use lbm_kernels::ffi::{LBM_RANGE_DENSITY, LBM_RANGE_VALUE};
    let gpu = gpu_ok();
    let mesh = &meshes()[0];
    let r = dense_spot_records(&mesh.topo, gpu);
    println!("{}: dense spot, range records (CPU 1, CPU 5{}): {r:?}", mesh.name, if gpu { ", GPU" } else { "" });
    assert!(r[0] & LBM_RANGE_DENSITY != 0, "{}: R1 not recorded: {:#x}", mesh.name, r[0]);
    assert!(r.iter().all(|&x| x == r[0]), "{}: the devices record differently: {r:?}", mesh.name);
    let cpu = || CpuTree::new(1, 1, Split::serial()).unwrap();
    let g_int = ghost_record(cpu(), &mesh.topo, &air_int(), 3.0);
    let g_ok = ghost_record(cpu(), &mesh.topo, &air_int(), 0.01);
    let g_fp = ghost_record(cpu(), &mesh.topo, &air(FX60), 3.0);
    println!("{}: ghost rebuild from drho 3: record {g_int:#x}; from 0.01: {g_ok:#x}; fp64 arithmetic from 3: {g_fp:#x}", mesh.name);
    assert_eq!(g_int, LBM_RANGE_VALUE, "{}: the rebuild did not record R5 alone", mesh.name);
    assert_eq!(g_ok, 0, "{}: a rebuild in range recorded something", mesh.name);
    assert_eq!(g_fp, 0, "{}: fp64 arithmetic recorded something", mesh.name);
    if gpu {
        let g = ghost_record(GpuTree::new(0, 1, 1).unwrap(), &mesh.topo, &air_int(), 3.0);
        assert_eq!(g, g_int, "{}: GPU ghost record", mesh.name);
        println!("{}: GPU ghost record {g:#x}", mesh.name);
    }
}

// ------------------------------------------------------------------ comparing two builds

/// FNV-1a over the real and covered cells between steps: logical F, M, A, E, r (and the
/// fluxes of real cells).
fn digest(s: &Snapshot, f: &CompStepFields, parity: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut put = |w: u64| {
        for b in w.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    };
    for l in 0..s.derived.n_levels() {
        for part in [0usize, 2] {
            for slot in part_slots(s, l, part) {
                for c in 0..CELLS {
                    let i = slot * CELLS + c;
                    if f.comp.flags[i] != 0 {
                        continue;
                    }
                    for q in 0..Q {
                        match state_elem(&s.nbr, f.aa(), parity[l], slot, c, q) {
                            Some(at) => put(f.f(parity[l])[at]),
                            None => put(0x5555),
                        }
                    }
                    for r in 0..M_ROWS {
                        put(f.comp.m[(slot * M_ROWS + r) * CELLS + c].to_bits());
                    }
                    put(f.comp.a[i].to_bits());
                    put(f.comp.e[i] as u64);
                    put(f.comp.r[i] as u64);
                    if part == 0 {
                        for a in 0..3 {
                            put(f.flux[(slot * 3 + a) * CELLS + c] as u64);
                        }
                    }
                }
            }
        }
    }
    h
}

/// Not a check: prints digests of the real and covered cells after each step of seven setups
/// and of regrid chains, so that two builds of the kernels can be compared (a change meant to
/// leave the real cells alone, such as C-D20 in 14.19, gives the same lines). Run with
/// `--ignored --nocapture`.
#[test]
#[ignore]
fn real_cell_digests() {
    for mesh in meshes() {
        let init = pulse(len_of(&mesh.topo));
        let configs: Vec<(&str, CompParams, Storage, Reflux, bool)> = vec![
            ("air fp64 two", air(Storage::Fp64), Storage::Fp64, Reflux::MassMomentum, false),
            ("air fp64 AA", air(Storage::Fp64), Storage::Fp64, Reflux::MassMomentum, true),
            ("suth fx64 two off", sutherland(FX60), FX60, Reflux::Off, false),
            ("suth fx64 AA mass", sutherland(FX60), FX60, Reflux::Mass, true),
            ("air int two", air_int(), FX60, Reflux::MassMomentum, false),
            ("air int AA", air_int(), FX60, Reflux::MassMomentum, true),
            ("suth int two", sutherland_int(), FX60, Reflux::MassMomentum, false),
        ];
        for (name, prm, st, rf, aa) in configs {
            let mut r = start(CpuTree::new(1, 1, Split::serial()).unwrap(), &mesh.topo, &prm, st, &init, rf, None, aa);
            let mut line = format!("DIGEST {} | {name}:", mesh.name);
            for _ in 0..4 {
                r.step();
                line += &format!(" {:016x}", digest(&r.s, &r.f, &r.parities()));
            }
            println!("{line}");
        }
        for aa in [false, true] {
            let c = chain(CpuTree::new(1, 1, Split::serial()).unwrap(), &mesh.topo, 500, aa);
            println!("DIGEST {} | int chain aa={aa}: {:016x}", mesh.name, digest(&c.run.s, &c.run.f, &c.run.parities()));
        }
    }
}
