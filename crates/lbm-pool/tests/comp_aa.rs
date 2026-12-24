//! The compressible multi-level step on the pool with the AA layout (`docs/spec/amr_pool.md`
//! 14.16, tests C4a to C4d; C4e, several devices, is in `comp_devices.rs`): one F buffer, the
//! state natural at parity 0 and swapped at parity 1. One level is the single-level AA kernels
//! bit for bit (C4a); on nested levels the logical distributions of the real cells (where the
//! next step reads them), M, A, E, r and the fluxes are those of the two-buffer pool after
//! every step, also with the ghost and covered cells poisoned before their rebuild (C4b); the
//! CPU with any split and the GPU give the same bits (C4c); chains of regrids after even steps
//! are those of the two-buffer chains, and a regrid after an odd step is refused (C4d).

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

/// The entropy equation alone (no total energy: no flux and no energy pass).
fn entropy_only(storage: Storage) -> CompParams {
    CompParams {
        energy: comp::ENERGY_ENTROPY,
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
    aa: bool,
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
    Run {
        ex,
        f,
        ms,
        s,
        aa,
    }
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

// ------------------------------------------------------------------ C4a

/// C4a: one periodic level of the pool with AA against `CompLevel` with AA and the pool's
/// neighbour table: the one F buffer, M, A, E and the fluxes, bit for bit, after every step
/// (odd and even).
#[test]
fn aa_single_level_is_the_level_kernels() {
    const STEPS: usize = 4;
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
        let mut run = start(CpuTree::new(1, 1, Split::serial()).unwrap(), &topo, &prm, storage, &init, Reflux::MassMomentum, None, true);
        assert_eq!(run.s.derived.n_levels(), 1);
        let slots = part_slots(&run.s, 0, 0);
        let np = slots.len();
        let of_slot: HashMap<usize, usize> = slots.iter().enumerate().map(|(p, &s)| (s, p)).collect();
        let mut lv = CompLevel::new(np, storage, CompLayout::Aa).unwrap();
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
            assert_eq!(lv.odd(), run.ms.parity(0) == 1, "{name}: parities");
            let f = run.host();
            let what = format!("{name}, step {}", k + 1);
            for (p, &slot) in slots.iter().enumerate() {
                let a = &lv.f_src_bits()[p * Q * CELLS..(p + 1) * Q * CELLS];
                let b = &f.f[0][slot * Q * CELLS..(slot + 1) * Q * CELLS];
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
        println!("{name}: {np} patches, {STEPS} steps: bits of the AA level kernels");
    }
}

// ------------------------------------------------------------------ C4b

/// Fills with NaN or garbage what the rebuild of slots `slots` (of a level at `parity`) must
/// write before anything reads it: the logical F of every cell (with AA at parity 1 partly in
/// the neighbouring slots, 14.16), M, A, E, r and the fluxes.
fn poison(s: &Snapshot, f: &mut CompStepFields, parity: u8, slots: &[usize]) {
    let aa = f.aa();
    for &slot in slots {
        let fp = if aa { 0 } else { parity as usize };
        for q in 0..Q {
            for c in 0..CELLS {
                if let Some(at) = state_elem(&s.nbr, aa, parity, slot, c, q) {
                    f.f[fp][at] = f64::NAN.to_bits();
                }
            }
        }
        f.comp.m[slot * M_ROWS * CELLS..(slot + 1) * M_ROWS * CELLS].fill(f64::NAN);
        f.comp.a[slot * CELLS..(slot + 1) * CELLS].fill(f64::NAN);
        f.comp.e[slot * CELLS..(slot + 1) * CELLS].fill(0x2545_f491_4f6c_dd1d);
        f.comp.r[slot * CELLS..(slot + 1) * CELLS].fill(0x9e37_79b9);
        f.flux[slot * 3 * CELLS..(slot + 1) * 3 * CELLS].fill(0x5bd1_e995_1234_5678);
    }
}

/// One level-0 step of `run`, the ghosts poisoned before their rebuild and the covered slots
/// before their restriction (C1d with the logical places of AA). Returns the slots poisoned.
fn dirty_step<E: Dev<CompStepFields = CompStepFields>>(run: &mut Run<E>) -> (usize, usize) {
    let (mut ghosts, mut covered) = (0, 0);
    for op in run.ms.schedule() {
        match op {
            StepOp::Prolong(l) => {
                assert_eq!(run.ms.parity(l), 0, "a ghost rebuild at parity 1");
                let slots = part_slots(&run.s, l, 1);
                ghosts += slots.len();
                poison(&run.s, &mut run.f, 0, &slots);
            }
            StepOp::Restrict(l) => {
                let slots = part_slots(&run.s, l, 2);
                covered += slots.len();
                poison(&run.s, &mut run.f, run.ms.parity(l), &slots);
            }
            _ => {}
        }
        run.ms.run(&mut run.ex, &mut run.f, op).unwrap();
    }
    run.ms.end_step(&mut run.ex, &mut run.f).unwrap();
    (ghosts, covered)
}

/// C4b: nested meshes, each refluxing choice, fp64 and fx64: after every level-0 step the
/// real cells of the AA run hold the logical F, M, A, E, r and fluxes of the two-buffer run;
/// with the ghost and covered cells poisoned before their rebuild too.
#[test]
fn aa_matches_two_buffers() {
    const STEPS: usize = 4;
    let fx = Storage::Fx64 { frac: 60 };
    for mesh in meshes() {
        let init = pulse(len_of(&mesh.topo));
        let cases = [
            (Reflux::MassMomentum, Storage::Fp64),
            (Reflux::Mass, Storage::Fp64),
            (Reflux::Off, Storage::Fp64),
            (Reflux::MassMomentum, fx),
        ];
        for (reflux, storage) in cases {
            let prm = air(storage);
            let what = format!("{} {reflux:?} {storage:?}", mesh.name);
            let cpu = || CpuTree::new(1, 1, Split::serial()).unwrap();
            let mut two = start(cpu(), &mesh.topo, &prm, storage, &init, reflux, None, false);
            let mut aa = start(cpu(), &mesh.topo, &prm, storage, &init, reflux, None, true);
            let mut dirty = start(cpu(), &mesh.topo, &prm, storage, &init, reflux, None, true);
            assert_eq!(two.s.patch_slots, aa.s.patch_slots, "{what}: slots");
            assert_eq!(two.s.patch_slots, dirty.s.patch_slots, "{what}: slots");
            let (mut ghosts, mut covered) = (0, 0);
            for k in 0..STEPS {
                two.step();
                aa.step();
                let (g, c) = dirty_step(&mut dirty);
                ghosts += g;
                covered += c;
                let at = format!("{what}, step {}", k + 1);
                same_logical(&two.s, &two.f, &two.parities(), &aa.f, &aa.parities(), &at);
                same_logical(&two.s, &two.f, &two.parities(), &dirty.f, &dirty.parities(), &format!("{at}, poisoned"));
            }
            assert_eq!(two.ms.fallback_cells(), aa.ms.fallback_cells(), "{what}: fallback cells");
            assert_eq!(two.ms.fallback_cells(), dirty.ms.fallback_cells(), "{what}: fallback cells, poisoned");
            assert!(ghosts > 0 && covered > 0, "{what}: nothing poisoned");
            println!(
                "{what}: {} patches, {STEPS} steps: AA = two buffers in the real cells, also with {ghosts} ghost and {covered} covered rebuilds poisoned; fallback cells {}",
                two.s.derived.n_patches(),
                aa.ms.fallback_cells()
            );
        }
    }
}

// ------------------------------------------------------------------ C4c

/// C4c: AA on the CPU with 1, 5 and 64 threads and on the GPU gives the same bits in every
/// slot (the one F buffer, M, A, E, r, fluxes), after an odd and an even number of steps.
#[test]
fn aa_cpu_splits_and_gpu_agree() {
    let gpu = gpu_ok();
    let fx = Storage::Fx64 { frac: 60 };
    for mesh in meshes() {
        let init = pulse(len_of(&mesh.topo));
        for (prm, storage) in [(air(Storage::Fp64), Storage::Fp64), (air(fx), fx)] {
            for steps in [1, 2] {
                let what = format!("{} {storage:?}, {steps} steps", mesh.name);
                let run_cpu = |split: Split| {
                    let mut r = start(CpuTree::new(1, 1, split).unwrap(), &mesh.topo, &prm, storage, &init, Reflux::MassMomentum, None, true);
                    for _ in 0..steps {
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
                    let mut r = start(GpuTree::new(0, 1, 1).unwrap(), &mesh.topo, &prm, storage, &init, Reflux::MassMomentum, None, true);
                    for _ in 0..steps {
                        r.step();
                    }
                    assert!(r.aa && r.f.aa(), "{what}: the GPU fields have one F buffer");
                    assert_eq!(serial.parities(), r.parities());
                    assert_eq!(serial.ms.fallback_cells(), r.ms.fallback_cells(), "{what}: GPU fallback cells");
                    same_all(&serial.s, &serial.f, &r.host(), &format!("{what}: GPU"));
                    println!("{what}: GPU same bits");
                }
                println!("{what}: CPU 1, 5, 64 threads same bits, fallback cells {}", serial.ms.fallback_cells());
            }
        }
    }
}

// ------------------------------------------------------------------ C4d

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

/// After level-0 step k + 1, a regrid with random requests (refinement seeds and the merge
/// probability), or none. Regrids only after even steps (AA, C-D16).
type Plan = Option<(usize, f64)>;
const PLAN: [Plan; 8] = [None, Some((2, 0.0)), None, Some((0, 1.0)), None, Some((1, 0.3)), None, Some((1, 1.0))];

/// What a chain of steps and regrids left: the run and the moves of its regrids.
struct Chain<E: Dev> {
    run: Run<E>,
    moved: Vec<Moved>,
}

/// A chain on `topo` from the pulse, with the conservation of new children.
fn chain<E: Dev>(ex: E, topo: &Topology, prm: &CompParams, storage: Storage, seed: u64, aa: bool) -> Chain<E> {
    let init = pulse(len_of(topo));
    let mut run = start(ex, topo, prm, storage, &init, Reflux::MassMomentum, Some(L_MAX as usize), aa);
    let tbox = forest_of(topo).tbox;
    let mut rng = Rng(seed);
    let mut moved = Vec::new();
    for p in PLAN {
        run.step();
        let Some((n_refine, p_merge)) = p else { continue };
        run.ms.regrid_begin(&mut run.ex, &mut run.f).unwrap();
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
    }
    Chain { run, moved }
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

/// C4d: chains of random regrids after even steps: the AA chain takes the regrids and moves of
/// the two-buffer chain and its real cells hold the same bits; the AA chain on the GPU gives
/// the bits of the CPU in every slot; a regrid after an odd step is refused.
#[test]
fn aa_regrid_chain_like_two_buffers() {
    let gpu = gpu_ok();
    let prm = air(Storage::Fp64);
    for (k, mesh) in meshes().iter().enumerate() {
        let seed = 400 + k as u64;
        let cpu = || CpuTree::new(1, 1, Split::serial()).unwrap();
        let two = chain(cpu(), &mesh.topo, &prm, Storage::Fp64, seed, false);
        let aa = chain(cpu(), &mesh.topo, &prm, Storage::Fp64, seed, true);
        let what = mesh.name;
        assert_eq!(slot_map(&two.run.s), slot_map(&aa.run.s), "{what}: patches and slots");
        assert_eq!(two.moved, aa.moved, "{what}: moves");
        assert!(aa.moved.iter().any(|m| m.patches > 0), "{what}: nothing moved");
        assert_eq!(two.run.ms.fallback_cells(), aa.run.ms.fallback_cells(), "{what}: fallback cells");
        same_logical(&two.run.s, &two.run.host(), &two.run.parities(), &aa.run.host(), &aa.run.parities(), &format!("{what}: AA chain"));
        if gpu {
            let g = chain(GpuTree::new(0, 1, 1).unwrap(), &mesh.topo, &prm, Storage::Fp64, seed, true);
            assert_eq!(slot_map(&aa.run.s), slot_map(&g.run.s), "{what}: GPU patches and slots");
            assert_eq!(aa.moved, g.moved, "{what}: GPU moves");
            same_all(&aa.run.s, &aa.run.host(), &g.run.host(), &format!("{what}: GPU AA chain"));
            println!("{what}: GPU AA chain same bits");
        }
        println!(
            "{what}: {} regrids, {} patches moved, {} patches at the end: AA chain = two-buffer chain in the real cells",
            aa.moved.len(),
            aa.moved.iter().map(|m| m.patches).sum::<u64>(),
            aa.run.s.derived.n_patches()
        );
        // after an odd step the state of level 0 is swapped: no regrid
        let init = pulse(len_of(&mesh.topo));
        let mut odd = start(cpu(), &mesh.topo, &prm, Storage::Fp64, &init, Reflux::MassMomentum, Some(L_MAX as usize), true);
        odd.step();
        let err = odd.ms.regrid_begin(&mut odd.ex, &mut odd.f).unwrap_err();
        println!("{what}: regrid after an odd step refused: {err}");
        odd.step();
        odd.ms.regrid_begin(&mut odd.ex, &mut odd.f).unwrap();
    }
}
