//! The Spalart-Allmaras model in the compressible multi-level step of a node pool
//! (`docs/spec/turbulence.md` 9.5 and 9.9, stage K3; tests S1 to S6): one level is the
//! single-level kernels bit for bit, `nu~` included (S1); a uniform state with a uniform `nu~`
//! stays uniform on nested levels (S2); whatever the ghost and covered slots held before their
//! rebuild, `nu~` included, never reaches a real cell (S3); the CPU with any split and the GPU
//! give the same bits (S4); chains of regrids give the same bits on every device, a regrid
//! without requests changes no bit, a new child takes the interpolant of its parent's
//! neighbourhood and a merged cell the mass-weighted mean of its children (S5); a bump of
//! `nu~` carried through a refined slab stays as close to the fine solution as the coarse
//! level allows (S6); noise of the shortest waves dies out in a stream whose eddy viscosity is
//! far above what the differences between neighbours alone can diffuse (S7).

use std::collections::{HashMap, HashSet};

use lbm_kernels::comp::{
    self, CompCellState, CompLayout, CompLevel, CompParams, ENERGY_NONE, level,
};
use lbm_kernels::{Storage, cell};
use lbm_mesh::{Domain, PatchKey, Topology};
use lbm_pool::comp_move::SA_DIST_FAR;
use lbm_pool::comp_step::{
    CompMultiStep, CompRows, CompStepExec, CompStepFields, GpuCompStepFields, M_ROWS,
    comp_level_params,
};
use lbm_pool::step::{Reflux, StepOp};
use lbm_pool::tree::{
    self, DecideOptions, Forest, Pool, Snapshot, TreeBox, TreeExec, decide, derive, finish, load,
    restructure, snapshot,
};
use lbm_pool::{CpuTree, GpuTree, Split};

const CELLS: usize = 64;
const Q: usize = 27;
const FX60: Storage = Storage::Fx64 { frac: 60 };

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

/// The lattice viscosity of level 0. Small, so that `nu~` of some twenty times it keeps the
/// explicit diffusion of the model stable on the third level (`6 (nu + nu~) / sigma <= 1` in
/// that level's units, eight times these) and the collision's `nu + nu_t` below 1/8 there.
const NU: f64 = 5e-4;

/// `nu~` of the free stream over `nu`.
const FREE: f64 = 3.0;

/// Air with the defaults of the proposal and the Spalart-Allmaras model.
fn air(storage: Storage) -> CompParams {
    use comp::flag::*;
    CompParams {
        nu: NU,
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
        sa_far: FREE * NU,
        sigma_dist: 0.0,
        sst_k: 0.0,
        sst_omega: 0.0,
        sst_cd: 0.0,
        sa: comp::SA_RANS,
        reserved: 0,
    }
    .with_storage(storage)
}

/// The same on the integer path.
fn air_int() -> CompParams {
    air(FX60).with_int_arithmetic()
}

/// The parameter sets of the bit tests: fp64 and the integer path.
fn sets() -> [(&'static str, CompParams, Storage); 2] {
    [
        ("fp64", air(Storage::Fp64), Storage::Fp64),
        ("int64", air_int(), FX60),
    ]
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
    /// The stored `nu~` (lattice units of level 0).
    nt: f64,
    /// The wall distance in level-0 cells; `None`: no wall ([`SA_DIST_FAR`]).
    dist: Option<f64>,
}

type Init = Box<dyn Fn([f64; 3]) -> Point>;

fn uniform() -> Init {
    Box::new(|_| Point {
        drho: 0.01,
        u: [0.05, -0.03, 0.02],
        theta: 1.05,
        nt: 5.0 * NU,
        dist: None,
        ..Point::default()
    })
}

/// A smooth periodic bump of density, temperature and `nu~` (3 to 23 times `nu`) in a sheared
/// flow, on a box of `len` level-0 cells, with a wall distance between 2 and 10 level-0 cells
/// (no wall is there: the model's wall terms act as if one were).
fn pulse(len: [f64; 3]) -> Init {
    Box::new(move |x| {
        let k: [f64; 3] = std::array::from_fn(|a| 2.0 * std::f64::consts::PI / len[a]);
        let c = [0.37 * len[0], 0.52 * len[1], 0.45 * len[2]];
        let h: [f64; 3] = std::array::from_fn(|a| 0.5 + 0.5 * (k[a] * (x[a] - c[a])).cos());
        let dh: [f64; 3] = std::array::from_fn(|a| -0.5 * k[a] * (k[a] * (x[a] - c[a])).sin());
        let g = h[0] * h[1] * h[2];
        let dg = [
            dh[0] * h[1] * h[2],
            h[0] * dh[1] * h[2],
            h[0] * h[1] * dh[2],
        ];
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
            nt: NU * (FREE + 20.0 * g),
            dist: Some(6.0 + 4.0 * (k[1] * (x[1] - 0.2 * len[1])).cos()),
        }
    })
}

/// A uniform stream along x that carries a bump of `nu~` (3 to 23 times `nu`, some 8 level-0
/// cells wide along x) centred at `cx`, on a box of `len` level-0 cells; no wall.
fn carried_bump(len: [f64; 3], cx: f64) -> Init {
    Box::new(move |x| {
        let k: [f64; 3] = std::array::from_fn(|a| 2.0 * std::f64::consts::PI / len[a]);
        let c = [cx, 0.5 * len[1], 0.5 * len[2]];
        let h: [f64; 3] = std::array::from_fn(|a| 0.5 + 0.5 * (k[a] * (x[a] - c[a])).cos());
        let g = h[0].powi(4) * h[1] * h[2];
        Point {
            u: [0.1, 0.0, 0.0],
            theta: 1.0,
            nt: NU * (FREE + 20.0 * g),
            dist: None,
            ..Point::default()
        }
    })
}

/// The wall distance of a point as level `l` stores it: in cells of the level.
fn stored_distance(p: &Point, l: usize) -> f32 {
    match p.dist {
        Some(d) => (d * (1u64 << l) as f64) as f32,
        None => SA_DIST_FAR,
    }
}

// ------------------------------------------------------------------ meshes

/// Level-0 patches `n0`, periodic; `boxes[l]` (patch coordinates of level `l`) is refined.
fn nested(n0: [u32; 3], boxes: &[([u32; 3], [u32; 3])]) -> Topology {
    let domain = Domain::new(n0, [true; 3]).unwrap();
    let mut leaves = Vec::new();
    fn walk(k: PatchKey, boxes: &[([u32; 3], [u32; 3])], out: &mut Vec<PatchKey>) {
        let l = k.level as usize;
        let inside = l < boxes.len()
            && (0..3).all(|a| k.coords[a] >= boxes[l].0[a] && k.coords[a] < boxes[l].1[a]);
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
    let holes: Vec<Vec<u64>> = (0..t.num_levels())
        .map(|l| t.hole_codes(l).to_vec())
        .collect();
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
            (
                level as usize,
                s.patch_slots[k] as usize,
                PatchKey::from_morton(level, s.nodes.key[node]),
            )
        })
        .collect()
}

/// The slots of part `part` (0 real, 1 ghost, 2 covered) of level `l`.
fn part_slots(s: &Snapshot, l: usize, part: usize) -> Vec<usize> {
    let r = s.derived.ranges[l];
    (r[part]..r[part + 1])
        .map(|k| s.patch_slots[k as usize] as usize)
        .collect()
}

fn real_slots(s: &Snapshot, l: usize) -> Vec<usize> {
    part_slots(s, l, 0)
}

/// Every slot of the snapshot from `init`: F of parity 0 rebuilt from the state, its gradients
/// and `nu~` with the parameters of the level (`compressible.md` 15.1), A of the state, E none,
/// `nu~` and the wall distance.
fn fill(
    s: &Snapshot,
    params: &[CompParams],
    storage: Storage,
    init: &Init,
    f: &mut CompStepFields,
) {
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
            let df =
                level::rebuild_cell_sa(prm, &state, &[0.0; 3], prm.sa_scale * p.nt, &src).unwrap();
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
            f.comp.nt[i] = p.nt;
            f.comp.dist[i] = stored_distance(&p, l);
        }
    }
}

/// A run on `topo` from `init`: two F buffers, or with `aa` one; `finest` the finest level
/// the run may have (the mesh's finest level when None).
fn start<E: Dev>(
    mut ex: E,
    topo: &Topology,
    p0: &CompParams,
    storage: Storage,
    init: &Init,
    finest: Option<usize>,
    aa: bool,
) -> Run<E> {
    let forest = forest_of(topo);
    load(&mut ex, &forest).unwrap();
    let d = derive(&mut ex, &forest.tbox).unwrap();
    let s = snapshot(&mut ex, &d).unwrap();
    let finest = finest.unwrap_or(d.n_levels() - 1);
    let params: Vec<CompParams> = (0..=finest)
        .map(|l| comp_level_params(p0, l).unwrap())
        .collect();
    let cap = ex.capacity(Pool::Slots).unwrap();
    let mut host = if aa {
        CompStepFields::new_aa(cap)
    } else {
        CompStepFields::new(cap)
    };
    host.comp.enable_sa();
    fill(&s, &params, storage, init, &mut host);
    let mut f = ex.make(&host);
    let mut ms = CompMultiStep::new(&mut ex, &mut f, &d, &params, finest as u8).unwrap();
    ms.set_reflux(Reflux::MassMomentum);
    ms.restrict_all(&mut ex, &mut f).unwrap();
    Run { ex, f, ms, s }
}

impl<E: Dev> Run<E> {
    fn step(&mut self) {
        self.ms.step(&mut self.ex, &mut self.f).unwrap();
    }

    fn parities(&self) -> Vec<u8> {
        (0..self.s.derived.n_levels())
            .map(|l| self.ms.parity(l))
            .collect()
    }

    fn host(&self) -> CompStepFields {
        E::host(&self.f)
    }

    /// The wall distance of every patch of the snapshot from `init`: what the caller owes
    /// the slots a regrid filled.
    fn give_distances(&mut self, init: &Init) {
        let mut slots = Vec::new();
        let mut packed = Vec::new();
        for (l, slot, key) in patches_of(&self.s) {
            slots.push(slot as u64);
            for c in 0..CELLS {
                packed.extend_from_slice(&stored_distance(&init(centre(key, c)), l).to_le_bytes());
            }
        }
        self.ex
            .comp_scatter(&mut self.f, &[CompRows::Dist], &slots, &packed)
            .unwrap();
    }
}

fn first_difference(a: &[u64], b: &[u64]) -> Option<usize> {
    assert_eq!(a.len(), b.len());
    (0..a.len()).find(|&i| a[i] != b[i])
}

fn bits_of(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The element of the F buffer that holds f_q of cell `c` of slot `s` between steps
/// (`pool_comp_step.h` `comp_state_elem`, amr_pool.md 14.16): `[s][q][c]`, except with AA at
/// parity 1 element `26 - q` of the cell at `-c_q`; None when that cell's patch is missing.
fn state_elem(nbr: &[i64], aa: bool, parity: u8, s: usize, c: usize, q: usize) -> Option<usize> {
    if !aa || parity == 0 {
        return Some((s * Q + q) * CELLS + c);
    }
    let e = [
        (q % 3) as i32 - 1,
        ((q / 3) % 3) as i32 - 1,
        (q / 9) as i32 - 1,
    ];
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

/// The first place where the real slots of a level differ in `a` and `b`: the logical F of
/// the level's parity (`pa`, `pb`; with AA at parity 1 partly held by the neighbouring
/// slots), M, A, E, the remainders, the fluxes and `nu~`.
fn real_difference(
    s: &Snapshot,
    pa: &[u8],
    a: &CompStepFields,
    pb: &[u8],
    b: &CompStepFields,
) -> Option<String> {
    for l in 0..s.derived.n_levels() {
        let (fa, fb) = (a.f(pa[l]), b.f(pb[l]));
        for slot in real_slots(s, l) {
            let at = format!("level {l} slot {slot}");
            for q in 0..Q {
                for c in 0..CELLS {
                    let x = state_elem(&s.nbr, a.aa(), pa[l], slot, c, q).map(|i| fa[i]);
                    let y = state_elem(&s.nbr, b.aa(), pb[l], slot, c, q).map(|i| fb[i]);
                    if x != y {
                        return Some(format!("{at} F[{q}] cell {c} differs"));
                    }
                }
            }
            let mr = slot * M_ROWS * CELLS..(slot + 1) * M_ROWS * CELLS;
            if let Some(i) = first_difference(
                &bits_of(&a.comp.m[mr.clone()]),
                &bits_of(&b.comp.m[mr.clone()]),
            ) {
                let j = mr.start + i;
                return Some(format!(
                    "{at} M[{}] cell {}: {} vs {}",
                    i / CELLS,
                    i % CELLS,
                    a.comp.m[j],
                    b.comp.m[j]
                ));
            }
            for c in 0..CELLS {
                let i = slot * CELLS + c;
                if a.comp.a[i].to_bits() != b.comp.a[i].to_bits() {
                    return Some(format!(
                        "{at} A cell {c}: {} vs {}",
                        a.comp.a[i], b.comp.a[i]
                    ));
                }
                if a.comp.e[i] != b.comp.e[i] {
                    return Some(format!(
                        "{at} E cell {c}: {} vs {}",
                        a.comp.e[i], b.comp.e[i]
                    ));
                }
                if a.comp.r[i] != b.comp.r[i] {
                    return Some(format!(
                        "{at} r cell {c}: {} vs {}",
                        a.comp.r[i], b.comp.r[i]
                    ));
                }
                if a.comp.nt[i].to_bits() != b.comp.nt[i].to_bits() {
                    return Some(format!(
                        "{at} nu~ cell {c}: {:e} vs {:e}",
                        a.comp.nt[i], b.comp.nt[i]
                    ));
                }
            }
            let xr = slot * 3 * CELLS..(slot + 1) * 3 * CELLS;
            if a.flux[xr.clone()] != b.flux[xr] {
                return Some(format!("{at}: fluxes differ"));
            }
        }
    }
    None
}

/// The real slots of every level hold the same bits in `a` and `b` ([`real_difference`]).
fn same_real(
    s: &Snapshot,
    pa: &[u8],
    a: &CompStepFields,
    pb: &[u8],
    b: &CompStepFields,
    what: &str,
) {
    if let Some(d) = real_difference(s, pa, a, pb, b) {
        panic!("{what}: {d}");
    }
}

/// Every slot below the mark holds the same bits in `a` and `b` (every buffer and field).
fn same_all(s: &Snapshot, a: &CompStepFields, b: &CompStepFields, what: &str) {
    let n = s.slot_live.len();
    for p in 0..2 {
        assert_eq!(a.f[p].len(), b.f[p].len(), "{what}: F{p} buffers");
        let k = (n * Q * CELLS).min(a.f[p].len());
        if let Some(i) = first_difference(&a.f[p][..k], &b.f[p][..k]) {
            panic!(
                "{what}: F{p} slot {} F[{}] cell {} differs",
                i / (Q * CELLS),
                (i / CELLS) % Q,
                i % CELLS
            );
        }
    }
    let bits = |v: &[f64], k: usize| -> Vec<u64> { bits_of(&v[..n * k * CELLS]) };
    assert!(
        bits(&a.comp.m, M_ROWS) == bits(&b.comp.m, M_ROWS),
        "{what}: M differs"
    );
    assert!(
        bits(&a.comp.a, 1) == bits(&b.comp.a, 1),
        "{what}: A differs"
    );
    assert!(
        a.comp.e[..n * CELLS] == b.comp.e[..n * CELLS],
        "{what}: E differs"
    );
    assert!(
        a.comp.r[..n * CELLS] == b.comp.r[..n * CELLS],
        "{what}: r differs"
    );
    assert!(
        a.flux[..n * 3 * CELLS] == b.flux[..n * 3 * CELLS],
        "{what}: fluxes differ"
    );
    if let Some(i) = first_difference(&bits(&a.comp.nt, 1), &bits(&b.comp.nt, 1)) {
        panic!(
            "{what}: nu~ of slot {} cell {}: {:e} vs {:e}",
            i / CELLS,
            i % CELLS,
            a.comp.nt[i],
            b.comp.nt[i]
        );
    }
    let dist = |f: &CompStepFields| -> Vec<u32> {
        f.comp.dist[..n * CELLS]
            .iter()
            .map(|d| d.to_bits())
            .collect()
    };
    assert!(dist(a) == dist(b), "{what}: wall distances differ");
}

/// Smallest and largest stored `nu~` of the real cells, over `nu`.
fn chi_range(s: &Snapshot, f: &CompStepFields) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for l in 0..s.derived.n_levels() {
        for slot in real_slots(s, l) {
            for c in 0..CELLS {
                let v = f.comp.nt[slot * CELLS + c] / NU;
                assert!(
                    v.is_finite(),
                    "nu~ of level {l} slot {slot} cell {c} is not finite"
                );
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
    }
    (lo, hi)
}

// ------------------------------------------------------------------ S1

/// S1: one periodic level of the pool against `CompLevel` with the pool's neighbour table: F,
/// M (its eighth value is `nu~` before the step), A, E and `nu~`, bit for bit after every
/// step; fp64 and the integer path, both F layouts.
#[test]
fn single_level_is_the_level_kernels() {
    const STEPS: usize = 4;
    let topo = Topology::uniform(Domain::new([3, 2, 4], [true; 3]).unwrap()).unwrap();
    let init = pulse(len_of(&topo));
    for (name, prm, storage) in sets() {
        for aa in [false, true] {
            let what = format!("{name}, {}", if aa { "AA" } else { "two buffers" });
            let mut run = start(
                CpuTree::new(1, 1, Split::serial()).unwrap(),
                &topo,
                &prm,
                storage,
                &init,
                None,
                aa,
            );
            assert_eq!(run.s.derived.n_levels(), 1);
            let slots = real_slots(&run.s, 0);
            let np = slots.len();
            let of_slot: HashMap<usize, usize> =
                slots.iter().enumerate().map(|(p, &s)| (s, p)).collect();
            let layout = if aa {
                CompLayout::Aa
            } else {
                CompLayout::TwoBuffers
            };
            let mut lv = CompLevel::new(np, storage, layout).unwrap();
            for (p, &slot) in slots.iter().enumerate() {
                for q in 0..Q {
                    lv.nbr_mut()[p * Q + q] = of_slot[&(run.s.nbr[slot * Q + q] as usize)] as _;
                }
            }
            let host = run.host();
            let (mut nt, mut dist) = (vec![0.0; np * CELLS], vec![0f32; np * CELLS]);
            for (p, &slot) in slots.iter().enumerate() {
                lv.f_src_bits_mut()[p * Q * CELLS..(p + 1) * Q * CELLS]
                    .copy_from_slice(&host.f[0][slot * Q * CELLS..(slot + 1) * Q * CELLS]);
                lv.a_mut()[p * CELLS..(p + 1) * CELLS]
                    .copy_from_slice(&host.comp.a[slot * CELLS..(slot + 1) * CELLS]);
                lv.e_mut()[p * CELLS..(p + 1) * CELLS]
                    .copy_from_slice(&host.comp.e[slot * CELLS..(slot + 1) * CELLS]);
                nt[p * CELLS..(p + 1) * CELLS]
                    .copy_from_slice(&host.comp.nt[slot * CELLS..(slot + 1) * CELLS]);
                dist[p * CELLS..(p + 1) * CELLS]
                    .copy_from_slice(&host.comp.dist[slot * CELLS..(slot + 1) * CELLS]);
            }
            let start_nt = nt.clone();
            lv.set_sa(Some((nt, dist))).unwrap();
            let mut moved = 0usize;
            for k in 0..STEPS {
                lv.step(&prm, 1).unwrap();
                run.step();
                let f = run.host();
                let fp = f.f(run.ms.parity(0));
                let at = format!("{what}, step {}", k + 1);
                let lnt = lv.nu_tilde().unwrap();
                for (p, &slot) in slots.iter().enumerate() {
                    let a = &lv.f_src_bits()[p * Q * CELLS..(p + 1) * Q * CELLS];
                    let b = &fp[slot * Q * CELLS..(slot + 1) * Q * CELLS];
                    if let Some(i) = first_difference(a, b) {
                        panic!(
                            "{at}: patch {p} F[{}] cell {}: level {:#x} pool {:#x}",
                            i / CELLS,
                            i % CELLS,
                            a[i],
                            b[i]
                        );
                    }
                    for i in 0..M_ROWS * CELLS {
                        let (x, y) = (
                            lv.m()[p * M_ROWS * CELLS + i],
                            f.comp.m[slot * M_ROWS * CELLS + i],
                        );
                        assert!(
                            x.to_bits() == y.to_bits(),
                            "{at}: patch {p} M[{}] cell {}: {x} vs {y}",
                            i / CELLS,
                            i % CELLS
                        );
                    }
                    for c in 0..CELLS {
                        let (x, y) = (lv.a()[p * CELLS + c], f.comp.a[slot * CELLS + c]);
                        assert!(
                            x.to_bits() == y.to_bits(),
                            "{at}: patch {p} A cell {c}: {x} vs {y}"
                        );
                        let (x, y) = (lv.e()[p * CELLS + c], f.comp.e[slot * CELLS + c]);
                        assert!(x == y, "{at}: patch {p} E cell {c}: {x} vs {y}");
                        let (x, y) = (lnt[p * CELLS + c], f.comp.nt[slot * CELLS + c]);
                        assert!(
                            x.to_bits() == y.to_bits(),
                            "{at}: patch {p} nu~ cell {c}: {x:e} vs {y:e}"
                        );
                    }
                }
                if k + 1 == STEPS {
                    moved = (0..np * CELLS)
                        .filter(|&i| lnt[i].to_bits() != start_nt[i].to_bits())
                        .count();
                }
            }
            assert_eq!(run.host().range_record(), 0, "{what}: the range record");
            assert!(
                2 * moved > np * CELLS,
                "{what}: nu~ moved in {moved} of {} cells only",
                np * CELLS
            );
            let (lo, hi) = chi_range(&run.s, &run.host());
            println!(
                "{what}: {np} patches, {STEPS} steps: bits of the level kernels; nu~ moved in {moved} cells, nu~/nu {lo:.3} to {hi:.3}"
            );
        }
    }
}

// ------------------------------------------------------------------ S2

/// S2: a uniform state with a velocity and a uniform `nu~` stay uniform on nested levels: the
/// interpolation of the ghosts and the mean of the covered cells round, nothing else moves
/// (far from any wall the model's wall terms vanish, and a uniform stream has no vorticity).
#[test]
fn uniform_state_stays() {
    const STEPS: usize = 3;
    let init = uniform();
    let p0 = init([0.0; 3]);
    let want = [p0.drho, p0.u[0], p0.u[1], p0.u[2], p0.theta];
    for mesh in meshes() {
        for (name, prm, storage) in sets() {
            let what = format!("{} {name}", mesh.name);
            let mut run = start(
                CpuTree::new(1, 1, Split::serial()).unwrap(),
                &mesh.topo,
                &prm,
                storage,
                &init,
                None,
                true,
            );
            let nl = run.s.derived.n_levels();
            let (mut worst, mut worst_nt) = (0.0f64, 0.0f64);
            for _ in 0..STEPS {
                run.step();
                run.ms.macro_all(&mut run.ex, &mut run.f).unwrap();
                let f = run.host();
                for l in 0..nl {
                    for slot in real_slots(&run.s, l) {
                        for c in 0..CELLS {
                            for (row, v) in want.iter().enumerate() {
                                worst = worst
                                    .max((f.comp.m[(slot * M_ROWS + row) * CELLS + c] - v).abs());
                            }
                            let nt = f.comp.nt[slot * CELLS + c];
                            assert!(
                                nt.is_finite(),
                                "{what}: nu~ of level {l} slot {slot} cell {c}"
                            );
                            worst_nt = worst_nt.max((nt / p0.nt - 1.0).abs());
                            let seen = f.comp.m[(slot * M_ROWS + comp::COMP_M_NT) * CELLS + c];
                            assert!(
                                seen.to_bits() == nt.to_bits(),
                                "{what}: M does not hold nu~ of level {l} slot {slot} cell {c}"
                            );
                        }
                    }
                }
            }
            println!(
                "{what}: {nl} levels, {STEPS} steps: drho, u, theta within {worst:.1e}, nu~ within {worst_nt:.1e} relative"
            );
            // the fixed-point distributions of the integer path round at 2^-60 per value
            let tol = if storage == Storage::Fp64 {
                1e-15
            } else {
                1e-13
            };
            assert!(worst <= tol, "{what}: the uniform state moved by {worst:e}");
            assert!(
                worst_nt <= 1e-13,
                "{what}: the uniform nu~ moved by {worst_nt:e} relative"
            );
        }
    }
}

// ------------------------------------------------------------------ S3

/// Fills with NaN or garbage what the rebuild of `slots` (of a level at `parity`) must write
/// before anything reads it, `nu~` included: with two buffers both F buffers of the slots,
/// with AA the logical F of their cells (at parity 1 partly in the neighbouring slots).
fn poison(snap: &Snapshot, f: &mut CompStepFields, parity: u8, slots: &[usize]) {
    let aa = f.aa();
    for &s in slots {
        if aa {
            for q in 0..Q {
                for c in 0..CELLS {
                    if let Some(at) = state_elem(&snap.nbr, true, parity, s, c, q) {
                        f.f[0][at] = f64::NAN.to_bits();
                    }
                }
            }
        } else {
            for fp in f.f.iter_mut().take(2) {
                fp[s * Q * CELLS..(s + 1) * Q * CELLS].fill(f64::NAN.to_bits());
            }
        }
        f.comp.m[s * M_ROWS * CELLS..(s + 1) * M_ROWS * CELLS].fill(f64::NAN);
        f.comp.a[s * CELLS..(s + 1) * CELLS].fill(f64::NAN);
        f.comp.e[s * CELLS..(s + 1) * CELLS].fill(0x2545_f491_4f6c_dd1d);
        f.comp.r[s * CELLS..(s + 1) * CELLS].fill(0x9e37_79b9);
        f.flux[s * 3 * CELLS..(s + 1) * 3 * CELLS].fill(0x5bd1_e995_1234_5678);
        // a NaN would end as zero in a step of nu~ (its floor): a large value shows as well
        for (c, v) in f.comp.nt[s * CELLS..(s + 1) * CELLS].iter_mut().enumerate() {
            *v = if c % 2 == 0 { f64::NAN } else { 1.0e3 };
        }
    }
}

/// S3: the ghost slots of a level poisoned right before their prolongation, the covered slots
/// right before their restriction: the real cells keep the bits of the clean run, `nu~`
/// included. So no real cell reads `nu~` of a ghost or covered cell that its own rebuild or
/// the steps inside the valid range did not write (the depth rule, turbulence.md 9.5).
#[test]
fn rebuilt_slots_do_not_leak() {
    const STEPS: usize = 2;
    for mesh in meshes() {
        let init = pulse(len_of(&mesh.topo));
        for aa in [false, true] {
            let what = format!("{} {}", mesh.name, if aa { "AA" } else { "two buffers" });
            let prm = air(Storage::Fp64);
            let cpu = || CpuTree::new(1, 1, Split::serial()).unwrap();
            let mut clean = start(cpu(), &mesh.topo, &prm, Storage::Fp64, &init, None, aa);
            let mut dirty = start(cpu(), &mesh.topo, &prm, Storage::Fp64, &init, None, aa);
            let (mut ghosts, mut covered) = (0usize, 0usize);
            for k in 0..STEPS {
                clean.step();
                for op in dirty.ms.schedule() {
                    match op {
                        StepOp::Prolong(l) => {
                            let slots = part_slots(&dirty.s, l, 1);
                            ghosts += slots.len();
                            let parity = dirty.ms.parity(l);
                            assert!(!aa || parity == 0, "{what}: a ghost rebuild at parity 1");
                            poison(&dirty.s, &mut dirty.f, parity, &slots);
                        }
                        StepOp::Restrict(l) => {
                            let slots = part_slots(&dirty.s, l, 2);
                            covered += slots.len();
                            let parity = dirty.ms.parity(l);
                            poison(&dirty.s, &mut dirty.f, parity, &slots);
                        }
                        _ => {}
                    }
                    dirty.ms.run(&mut dirty.ex, &mut dirty.f, op).unwrap();
                }
                dirty.ms.end_step(&mut dirty.ex, &mut dirty.f).unwrap();
                assert_eq!(clean.parities(), dirty.parities());
                same_real(
                    &clean.s,
                    &clean.parities(),
                    &clean.f,
                    &dirty.parities(),
                    &dirty.f,
                    &format!("{what} step {}", k + 1),
                );
            }
            assert_eq!(
                clean.ms.fallback_cells(),
                dirty.ms.fallback_cells(),
                "{what}: fallback cells"
            );
            assert!(ghosts > 0 && covered > 0, "{what}: nothing poisoned");
            println!(
                "{what}: {ghosts} ghost and {covered} covered patch rebuilds poisoned: real cells unchanged, nu~ included"
            );
        }
    }
}

// ------------------------------------------------------------------ S4

/// S4: the CPU with 1, 5 and 64 threads and the GPU give the same bits in every slot, fp64
/// and the integer path, both F layouts.
#[test]
fn cpu_splits_and_gpu_agree() {
    const STEPS: usize = 3;
    let gpu = gpu_ok();
    for mesh in meshes() {
        let init = pulse(len_of(&mesh.topo));
        for (name, prm, storage) in sets() {
            for aa in [false, true] {
                let what = format!(
                    "{} {name} {}",
                    mesh.name,
                    if aa { "AA" } else { "two buffers" }
                );
                let run_cpu = |split: Split| {
                    let mut r = start(
                        CpuTree::new(1, 1, split).unwrap(),
                        &mesh.topo,
                        &prm,
                        storage,
                        &init,
                        None,
                        aa,
                    );
                    for _ in 0..STEPS {
                        r.step();
                    }
                    r
                };
                let serial = run_cpu(Split::serial());
                assert_eq!(serial.f.range_record(), 0, "{what}: the range record");
                for threads in [5, 64] {
                    let r = run_cpu(Split { threads, grain: 1 });
                    assert_eq!(serial.parities(), r.parities());
                    assert_eq!(serial.ms.fallback_cells(), r.ms.fallback_cells());
                    same_all(
                        &serial.s,
                        &serial.f,
                        &r.f,
                        &format!("{what}: CPU {threads} threads"),
                    );
                }
                if gpu {
                    let mut r = start(
                        GpuTree::new(0, 1, 1).unwrap(),
                        &mesh.topo,
                        &prm,
                        storage,
                        &init,
                        None,
                        aa,
                    );
                    for _ in 0..STEPS {
                        r.step();
                    }
                    assert_eq!(serial.parities(), r.parities());
                    assert_eq!(
                        serial.ms.fallback_cells(),
                        r.ms.fallback_cells(),
                        "{what}: GPU fallback cells"
                    );
                    same_all(&serial.s, &serial.f, &r.host(), &format!("{what}: GPU"));
                }
                let (lo, hi) = chi_range(&serial.s, &serial.f);
                println!(
                    "{what}: CPU 1, 5, 64 threads{} same bits; fallback cells {}, nu~/nu {lo:.3} to {hi:.3}",
                    if gpu { " and the GPU" } else { "" },
                    serial.ms.fallback_cells()
                );
            }
        }
    }
}

// ------------------------------------------------------------------ S7

/// S7: a uniform stream with noise of relative size 1e-6 in every quantity and an eddy
/// viscosity of 0.1 on the finest level. With the heat conduction or the diffusion of `nu~` by
/// the differences between neighbours alone the shortest waves change their sign every step
/// and grow (the run of 2026-12-17 ended so at 0.0626, `docs/spec/turbulence.md` 13.4); with
/// the part above the diffusion number 1 / 12 on the differences over two cells
/// (`compressible.md` 6.4, `turbulence.md` 5.2) they die out. One level and two, fp64 and the
/// integer path; the GPU gives the bits of the CPU.
#[test]
fn noise_dies_out_at_a_high_eddy_viscosity() {
    const STEPS: usize = 120;
    const NOISE: f64 = 1e-6;
    let gpu = gpu_ok();
    let one = Mesh {
        name: "1 level, 4^3 periodic",
        topo: nested([4, 4, 4], &[]),
    };
    let two = meshes().swap_remove(0);
    for (mesh, fine) in [(one, 0usize), (two, 1)] {
        for (name, mut prm, storage) in sets() {
            let what = format!("{} {name}", mesh.name);
            // the case of the run: theta 0.57, the wake's speed, nu of its finest level
            prm.nu = 6.2748e-5 / (1u64 << fine) as f64;
            prm.sa_far = FREE * prm.nu;
            let base = [-0.015, 0.378, -0.0137, 0.0, 0.57];
            let nt = 0.1 / (1u64 << fine) as f64;
            let init: Init = Box::new(move |x| {
                // a value of the cell alone, the same on every call
                let mut rng = Rng(x.iter().fold(77, |h, v| h * 4096 + (v * 4.0) as u64));
                let mut noise = || {
                    rng.next_u64();
                    NOISE * (rng.next_u64() as f64 / u64::MAX as f64 * 2.0 - 1.0)
                };
                Point {
                    drho: base[0] + noise(),
                    u: [base[1] + noise(), base[2] + noise(), base[3] + noise()],
                    theta: base[4] + noise(),
                    nt: nt * (1.0 + noise()),
                    dist: None,
                    ..Point::default()
                }
            });
            let cpu = CpuTree::new(1, 1, Split { threads: 8, grain: 1 }).unwrap();
            let mut run = start(cpu, &mesh.topo, &prm, storage, &init, None, true);
            for _ in 0..STEPS {
                run.step();
            }
            assert_eq!(run.f.range_record(), 0, "{what}: the range record");
            if gpu {
                let ex = GpuTree::new(0, 1, 1).unwrap();
                let mut r = start(ex, &mesh.topo, &prm, storage, &init, None, true);
                for _ in 0..STEPS {
                    r.step();
                }
                same_all(&run.s, &run.f, &r.host(), &format!("{what}: GPU"));
            }
            run.ms.macro_all(&mut run.ex, &mut run.f).unwrap();
            let f = run.host();
            let (mut worst, mut worst_nt) = (0.0f64, 0.0f64);
            for l in 0..run.s.derived.n_levels() {
                for slot in real_slots(&run.s, l) {
                    for c in 0..CELLS {
                        for (row, v) in base.iter().enumerate() {
                            let d = f.comp.m[(slot * M_ROWS + row) * CELLS + c] - v;
                            assert!(d.is_finite(), "{what}: level {l} slot {slot} cell {c}");
                            worst = worst.max(d.abs());
                        }
                        let d = f.comp.nt[slot * CELLS + c] / nt - 1.0;
                        assert!(d.is_finite(), "{what}: nu~ of level {l} slot {slot} cell {c}");
                        worst_nt = worst_nt.max(d.abs());
                    }
                }
            }
            println!(
                "{what}: noise of {NOISE:.0e} after {STEPS} steps: {worst:.1e}, nu~ {worst_nt:.1e} relative{}",
                if gpu { "; the GPU the same bits" } else { "" }
            );
            assert!(worst < 0.2 * NOISE, "{what}: the noise is {worst:e}");
            assert!(worst_nt < NOISE, "{what}: the noise of nu~ is {worst_nt:e}");
        }
    }
}

// ------------------------------------------------------------------ S5: regrids between steps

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

/// Random requests on the real leaves: `n_refine` refinement seeds and merge requests with
/// probability `p_merge`.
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

/// The (level, Morton code) of every patch of part `part` (0 real, 1 ghost, 2 covered).
fn keys_of(s: &Snapshot, part: usize) -> HashSet<(u8, u64)> {
    let mut out = HashSet::new();
    for r in &s.derived.ranges {
        for k in r[part]..r[part + 1] {
            let node = s.patches[k as usize] as usize;
            out.insert((s.nodes.level[node], s.nodes.key[node]));
        }
    }
    out
}

/// The slot of every patch, by (level, Morton code).
fn slot_map(s: &Snapshot) -> HashMap<(u8, u64), usize> {
    let mut map = HashMap::new();
    for k in 0..s.patches.len() {
        let node = s.patches[k] as usize;
        let key = (s.nodes.level[node], s.nodes.key[node]);
        assert!(
            map.insert(key, s.patch_slots[k] as usize).is_none(),
            "two patches at {key:?}"
        );
    }
    map
}

/// What the regrids of a chain did to `nu~`.
#[derive(Clone, Debug, Default)]
struct Moves {
    /// The first real cell a regrid without requests changed, if any.
    idle_difference: Option<String>,
    /// Cells of new children, and of merged patches whose eight children were real.
    child_cells: usize,
    merged_cells: usize,
    /// Smallest and largest `nu~` of a new child cell over that of its parent cell.
    ratio: [f64; 2],
    /// Largest `|mean of the eight children / parent - 1|` of a refined cell.
    mean_off: f64,
    /// Largest relative distance of a merged cell from the mass-weighted mean of its children.
    merge_off: f64,
    /// Regrids without requests.
    idle_regrids: usize,
}

/// The cell of a patch at `(i, j, k)`.
fn cell_at(ijk: [usize; 3]) -> usize {
    ijk[0] + 4 * ijk[1] + 16 * ijk[2]
}

/// `nu~` of the patches that became real, against the state `old` before the regrid.
fn measure(
    old_s: &Snapshot,
    old: &CompStepFields,
    new_s: &Snapshot,
    new: &CompStepFields,
    out: &mut Moves,
) {
    let (old_slots, new_slots) = (slot_map(old_s), slot_map(new_s));
    let (real0, real1) = (keys_of(old_s, 0), keys_of(new_s, 0));
    for &(l, code) in real1.difference(&real0) {
        let key = PatchKey::from_morton(l, code);
        let slot = new_slots[&(l, code)];
        if let Some(parent) = key
            .parent()
            .filter(|p| real0.contains(&(p.level, p.morton())))
        {
            // a new child: octant `o` of its parent patch
            let ps = old_slots[&(parent.level, parent.morton())];
            let o = [0, 1, 2].map(|a| (key.coords[a] & 1) as usize);
            for pk in 0..2 {
                for pj in 0..2 {
                    for pi in 0..2 {
                        // the parent cell under the child cells (2 pi + di, ...)
                        let pc = cell_at([2 * o[0] + pi, 2 * o[1] + pj, 2 * o[2] + pk]);
                        let pv = old.comp.nt[ps * CELLS + pc];
                        let mut sum = 0.0;
                        for d in 0..8usize {
                            let c = cell_at([
                                2 * pi + (d & 1),
                                2 * pj + ((d >> 1) & 1),
                                2 * pk + (d >> 2),
                            ]);
                            let v = new.comp.nt[slot * CELLS + c];
                            assert!(v.is_finite() && v >= 0.0, "nu~ {v:e} of a new child");
                            out.ratio[0] = out.ratio[0].min(v / pv);
                            out.ratio[1] = out.ratio[1].max(v / pv);
                            sum += v;
                            out.child_cells += 1;
                        }
                        out.mean_off = out.mean_off.max((sum / 8.0 / pv - 1.0).abs());
                    }
                }
            }
        } else {
            // a merged patch: its eight children of the old tree
            let kids: Vec<Option<usize>> = (0..8u32)
                .map(|o| {
                    let c = [0, 1, 2].map(|a| 2 * key.coords[a] + ((o >> a) & 1));
                    let k = PatchKey::new(l + 1, c[0], c[1], c[2]);
                    real0
                        .contains(&(k.level, k.morton()))
                        .then(|| old_slots[&(k.level, k.morton())])
                })
                .collect();
            if kids.iter().any(|k| k.is_none()) {
                continue;
            }
            for c in 0..CELLS {
                let ijk = [c & 3, (c >> 2) & 3, c >> 4];
                let o = (ijk[0] / 2) | (ijk[1] / 2) << 1 | (ijk[2] / 2) << 2;
                let ks = kids[o].unwrap();
                let (mut mass, mut mass_nt) = (0.0, 0.0);
                for d in 0..8usize {
                    let cc = cell_at([
                        2 * (ijk[0] % 2) + (d & 1),
                        2 * (ijk[1] % 2) + ((d >> 1) & 1),
                        2 * (ijk[2] % 2) + (d >> 2),
                    ]);
                    let rho = 1.0 + old.comp.m[ks * M_ROWS * CELLS + cc];
                    mass += rho;
                    mass_nt += rho * old.comp.nt[ks * CELLS + cc];
                }
                let v = new.comp.nt[slot * CELLS + c];
                out.merge_off = out.merge_off.max((v / (mass_nt / mass) - 1.0).abs());
                out.merged_cells += 1;
            }
        }
    }
}

/// The plan of the chains: after every two level-0 steps (the AA layout regrids at parity 0,
/// C-D16) a regrid with random requests (refinement seeds and the merge probability; (0, 0)
/// a regrid without requests), or none.
type Plan = Option<(usize, f64)>;
const PLAN: [Plan; 7] = [
    Some((2, 0.0)),
    None,
    Some((0, 0.0)),
    Some((0, 1.0)),
    Some((1, 0.3)),
    Some((1, 1.0)),
    None,
];

/// A chain on `topo` from the pulse with `PLAN`; `measure_moves`: what the regrids did to
/// `nu~` (host copies of the fields around every regrid).
fn chain<E: Dev>(
    ex: E,
    topo: &Topology,
    prm: &CompParams,
    storage: Storage,
    seed: u64,
    measure_moves: bool,
) -> (Run<E>, Moves) {
    let init = pulse(len_of(topo));
    let mut run = start(ex, topo, prm, storage, &init, Some(L_MAX as usize), true);
    let tbox = forest_of(topo).tbox;
    let mut rng = Rng(seed);
    let mut moves = Moves {
        ratio: [f64::INFINITY, f64::NEG_INFINITY],
        ..Moves::default()
    };
    for p in PLAN {
        run.step();
        run.step();
        let Some((n_refine, p_merge)) = p else {
            continue;
        };
        run.ms.regrid_begin(&mut run.ex, &mut run.f).unwrap();
        let idle = n_refine == 0 && p_merge == 0.0;
        let before = (measure_moves || idle).then(|| (run.host(), run.parities()));
        if !idle {
            request(&mut run.ex, &mut rng, n_refine, p_merge);
            decide(&mut run.ex, &run.s.derived, &OPTS).unwrap();
        }
        run.ex.save_rows().unwrap();
        restructure(&mut run.ex).unwrap();
        let d2 = derive(&mut run.ex, &tbox).unwrap();
        run.ms
            .regrid_move(&mut run.ex, &mut run.f, &d2, true)
            .unwrap();
        finish(&mut run.ex).unwrap();
        run.ms.regrid_end(&mut run.ex, &mut run.f, &d2).unwrap();
        let old_s = std::mem::replace(&mut run.s, snapshot(&mut run.ex, &d2).unwrap());
        // the caller owes the wall distance of the slots the regrid filled
        run.give_distances(&init);
        if let Some((old, old_parities)) = before {
            let new = run.host();
            if idle {
                moves.idle_regrids += 1;
                assert_eq!(
                    slot_map(&old_s),
                    slot_map(&run.s),
                    "a regrid without requests moved patches"
                );
                if let Some(d) = real_difference(&old_s, &old_parities, &old, &run.parities(), &new)
                {
                    moves.idle_difference.get_or_insert(d);
                }
            } else if measure_moves {
                measure(&old_s, &old, &run.s, &new, &mut moves);
            }
        }
    }
    (run, moves)
}

/// S5: chains of steps and regrids (refinements, merges, a regrid without requests) with the
/// AA layout. The CPU with 1 and 5 threads and the GPU take the same regrids and hold the
/// same bits in every slot; a regrid without requests changes no bit of a real cell; a new
/// child cell holds the interpolant of its parent's neighbourhood (the eight children of a
/// cell average to the parent within the curvature of the bump); a merged cell holds the
/// mass-weighted mean of its children to rounding.
#[test]
fn regrid_chains() {
    let gpu = gpu_ok();
    let mesh = &meshes()[0];
    for (name, prm, storage) in sets() {
        let what = format!("{} {name}", mesh.name);
        let (serial, moves) = chain(
            CpuTree::new(1, 1, Split::serial()).unwrap(),
            &mesh.topo,
            &prm,
            storage,
            0x51a2,
            true,
        );
        assert_eq!(serial.f.range_record(), 0, "{what}: the range record");
        let (threads, _) = chain(
            CpuTree::new(
                1,
                1,
                Split {
                    threads: 5,
                    grain: 1,
                },
            )
            .unwrap(),
            &mesh.topo,
            &prm,
            storage,
            0x51a2,
            false,
        );
        assert_eq!(
            slot_map(&serial.s),
            slot_map(&threads.s),
            "{what}: CPU 5 threads: patches and slots"
        );
        assert_eq!(serial.parities(), threads.parities());
        same_all(
            &serial.s,
            &serial.f,
            &threads.f,
            &format!("{what}: CPU 5 threads"),
        );
        if gpu {
            let (g, _) = chain(
                GpuTree::new(0, 1, 1).unwrap(),
                &mesh.topo,
                &prm,
                storage,
                0x51a2,
                false,
            );
            assert_eq!(
                slot_map(&serial.s),
                slot_map(&g.s),
                "{what}: GPU: patches and slots"
            );
            assert_eq!(serial.parities(), g.parities());
            assert_eq!(
                serial.ms.fallback_cells(),
                g.ms.fallback_cells(),
                "{what}: GPU fallback cells"
            );
            same_all(&serial.s, &serial.f, &g.host(), &format!("{what}: GPU"));
        }
        let (lo, hi) = chi_range(&serial.s, &serial.f);
        println!(
            "{what}: {} steps with regrids, CPU 1, 5 threads{} same bits; {} levels, nu~/nu {lo:.3} to {hi:.3}",
            2 * PLAN.len(),
            if gpu { " and the GPU" } else { "" },
            serial.s.derived.n_levels()
        );
        println!(
            "  new child cells {}: nu~ over the parent's {:.4} to {:.4}, mean of eight off by up to {:.2e}; merged cells {}: off the mass-weighted mean by up to {:.1e}; regrids without requests {}",
            moves.child_cells,
            moves.ratio[0],
            moves.ratio[1],
            moves.mean_off,
            moves.merged_cells,
            moves.merge_off,
            moves.idle_regrids
        );
        assert!(
            moves.child_cells > 0 && moves.merged_cells > 0 && moves.idle_regrids > 0,
            "{what}: a kind of regrid did not happen"
        );
        assert!(
            moves.idle_difference.is_none(),
            "{what}: a regrid without requests changed a real cell: {:?}",
            moves.idle_difference
        );
        // the bump is smooth: a child differs from its parent by the slope over a quarter of
        // a cell (at most some 0.12 of the value per direction where the bump is steep and
        // low), the mean of the eight by the curvature: the cubic interpolant's mean is the
        // parent plus h^2 / 32 of the Laplacian, at the foot of the starting bump
        // 20 (k^2 / 2) / 32 of nu~ = 3 nu, 0.016 for k = 2 pi / 16 cells. The flow has
        // moved and sheared the bump by the time of the regrids: twice that as the bound.
        let k = 2.0 * std::f64::consts::PI
            / len_of(&mesh.topo).into_iter().fold(f64::INFINITY, f64::min);
        let foot = 20.0 * 0.5 * k * k / 32.0 / FREE;
        assert!(
            moves.ratio[0] > 0.8 && moves.ratio[1] < 1.25,
            "{what}: a new child far from its parent: {:?}",
            moves.ratio
        );
        assert!(
            moves.mean_off < 2.0 * foot,
            "{what}: the children of a cell average {:.3e} off the parent (curvature estimate {foot:.3e})",
            moves.mean_off
        );
        assert!(
            moves.merge_off < 1e-13,
            "{what}: a merged cell is {:.3e} off the mean of its children",
            moves.merge_off
        );
    }
}

// ------------------------------------------------------------------ S6

/// `nu~` on the level-0 cells of the box, index `x + nx (y + ny z)`: the value of a real
/// level-0 cell, or the mean of the eight real level-1 cells in it (covered patches away from
/// real ones have no slot, so the covered cells are not read).
fn level0_nt(s: &Snapshot, f: &CompStepFields, n0: [u32; 3]) -> Vec<f64> {
    let n = n0.map(|v| 4 * v as usize);
    let mut sum = vec![0.0; n[0] * n[1] * n[2]];
    let mut count = vec![0u32; sum.len()];
    assert!(s.derived.n_levels() <= 2);
    let real: HashSet<(u8, u64)> = keys_of(s, 0);
    for (l, slot, key) in patches_of(s) {
        if !real.contains(&(key.level, key.morton())) {
            continue;
        }
        for c in 0..CELLS {
            let x = [0, 1, 2]
                .map(|a| (4 * key.coords[a] as usize + [c & 3, (c >> 2) & 3, c >> 4][a]) >> l);
            let i = x[0] + n[0] * (x[1] + n[1] * x[2]);
            let v = f.comp.nt[slot * CELLS + c];
            assert!(
                v.is_finite() && v >= 0.0,
                "nu~ {v:e} of level {l} slot {slot} cell {c}"
            );
            sum[i] += v;
            count[i] += 1;
        }
    }
    assert!(
        count.iter().all(|&k| k == 1 || k == 8),
        "a level-0 cell without real cells"
    );
    sum.iter().zip(&count).map(|(v, &k)| v / k as f64).collect()
}

/// S6: a bump of `nu~` in a uniform stream crosses a refined slab (in through one level
/// boundary and out through the other). The same run on the coarse level alone and on the
/// fine level alone bound what the discretisation does: on the level-0 cells the two-level
/// run must be no farther from the fine run than the coarse run is, so the level boundaries
/// add no error of their own (ghost interpolation, the held `nu~` of the outer ghost cells,
/// the mean of the covered cells, turbulence.md 9.5).
#[test]
fn a_bump_of_nu_tilde_crosses_a_refined_slab() {
    const N0: [u32; 3] = [8, 4, 4];
    const STEPS: usize = 200;
    let len = N0.map(|n| 4.0 * n as f64);
    // the slab: level-0 cells 12 to 24 along x; the bump starts at 6 and ends near 26
    let init = carried_bump(len, 6.0);
    let prm = air_int();
    let run_on = |topo: &Topology| {
        let split = Split {
            threads: 16,
            grain: 1,
        };
        let mut r = start(
            CpuTree::new(1, 1, split).unwrap(),
            topo,
            &prm,
            FX60,
            &init,
            None,
            true,
        );
        for _ in 0..STEPS {
            r.step();
        }
        assert_eq!(r.f.range_record(), 0, "the range record");
        level0_nt(&r.s, &r.f, N0)
    };
    let coarse = run_on(&nested(N0, &[]));
    let fine = run_on(&nested(N0, &[([0, 0, 0], N0)]));
    let two = run_on(&nested(N0, &[([3, 0, 0], [6, 4, 4])]));
    let peak = 20.0 * NU;
    let dist = |a: &[f64], b: &[f64]| -> (f64, f64) {
        let mut worst = 0.0f64;
        let mut sum = 0.0;
        for i in 0..a.len() {
            let d = (a[i] - b[i]).abs() / peak;
            worst = worst.max(d);
            sum += d * d;
        }
        (worst, (sum / a.len() as f64).sqrt())
    };
    let span = |a: &[f64]| -> (f64, f64) {
        (
            a.iter().cloned().fold(f64::INFINITY, f64::min) / NU,
            a.iter().cloned().fold(f64::NEG_INFINITY, f64::max) / NU,
        )
    };
    let (cf, tf, tc) = (dist(&coarse, &fine), dist(&two, &fine), dist(&two, &coarse));
    println!(
        "{STEPS} level-0 steps, bump of nu~ = 3 to 23 nu carried 20 cells through the slab; nu~/nu at the end:"
    );
    println!(
        "  coarse {:.3} to {:.3}, fine {:.3} to {:.3}, two levels {:.3} to {:.3}",
        span(&coarse).0,
        span(&coarse).1,
        span(&fine).0,
        span(&fine).1,
        span(&two).0,
        span(&two).1
    );
    println!(
        "  distance over the bump's height, largest (rms): coarse to fine {:.4} ({:.5}), two levels to fine {:.4} ({:.5}), two levels to coarse {:.4} ({:.5})",
        cf.0, cf.1, tf.0, tf.1, tc.0, tc.1
    );
    assert!(
        tf.0 <= cf.0 && tf.1 <= cf.1,
        "the level boundaries add an error: two levels to fine {tf:?}, coarse to fine {cf:?}"
    );
}
