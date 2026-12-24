//! The open boundaries and layers of the compressible kernels on the step on the pool
//! (`docs/spec/amr_pool.md` 14.23, tests O1 to O3 and O5; O4, with walls, is in
//! `comp_walls.rs`). One level of a `PaddedBox` is the single-level kernels with their open
//! stages bit for bit, fp64 and the integer path, two buffers and AA, the matched layer's
//! integrals and the counters included; on the integer path the values the open stages write
//! out of range are recorded in the pool's range word like the level kernels' (O1). On two
//! levels the CPU with any split and the GPU give the same bits, AA those of two buffers, the
//! total energy follows the energy counters exactly and the mass the mass counters to
//! rounding (O2). Regrid chains that lock the boundary patches keep them in their slots and
//! keep the balances (O3). What 14.23 leaves out is refused (O5). On the same box the
//! indicator computed where the fields live is that of a host copy (14.25).

use std::collections::HashMap;

use lbm_kernels::comp::{self, CompCellState, CompLayout, CompLevel, CompParams, ENERGY_NONE, level};
use lbm_kernels::comp_open::{CompOpen as RefOpen, target};
use lbm_kernels::ffi::LBM_RANGE_VALUE;
use lbm_kernels::{KernelError, Storage, cell};
use lbm_mesh::{Domain, PatchKey, Topology};
use lbm_pool::comp_indicate::CompIndicateExec;
use lbm_pool::comp_open::{CompOpen, CompOpenExec, Counters, FACES, Face, Layer, OpenParams, OpenSnapshot, OpenTables, PaddedBox};
use lbm_pool::comp_step::{CompHook, CompMultiStep, CompStepFields, GpuCompStepFields, M_ROWS, comp_level_params};
use lbm_pool::data_move::{MoveExec, Moved};
use lbm_pool::indicator::{IndicatorParams, LevelFields, PatchIndicator, cpu_indicator};
use lbm_pool::multi::{Cuts, Placement};
use lbm_pool::step::Reflux;
use lbm_pool::tree::{
    self, DecideOptions, Derived, Forest, List, Pool, Snapshot, Table, TreeBox, TreeExec, decide, derive, finish, load,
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

fn air_int() -> CompParams {
    air(FX60).with_int_arithmetic()
}

/// The arithmetic of a run: its name, level-0 parameters and slot type.
fn arithmetics() -> [(&'static str, CompParams, Storage); 2] {
    [("fp64", air(Storage::Fp64), Storage::Fp64), ("integer path", air_int(), FX60)]
}

// ------------------------------------------------------------------ boxes

/// A box of `n` cells with faces and layers (the cases of `lbm-comp`'s `kernels_open.rs`).
#[derive(Clone)]
struct Case {
    name: &'static str,
    n: [usize; 3],
    faces: [Face; FACES],
    absorbing: Vec<Layer>,
    matched: Vec<Layer>,
    /// The target of both layers: density, velocity, temperature ratio.
    target: (f64, [f64; 3], f64),
}

const FLOW: [f64; 3] = [0.05, 0.0, 0.0];

/// Every open kind and symmetry, absorbing z+, matched x+ and y+ (a corner of two matched
/// bands), every axis open.
fn corner(n: [usize; 3]) -> Case {
    Case {
        name: "all open kinds, symmetry, absorbing z+, matched x+ and y+",
        n,
        faces: [
            Face::velocity(FLOW, 1.0, 0.0),
            Face::pressure(1.0 / 3.0, [0.0; 3]),
            Face::symmetry(),
            Face::outflow(0.0, [0.0; 3]),
            Face::farfield(1.0, FLOW, 1.0),
            Face::farfield(1.0, FLOW, 1.0),
        ],
        absorbing: vec![Layer { face: 5, thickness: 3.0, sigma_max: 0.3 }],
        matched: vec![
            Layer { face: 1, thickness: 4.0, sigma_max: 0.1 },
            Layer { face: 3, thickness: 4.0, sigma_max: 0.1 },
        ],
        target: (1.0, FLOW, 1.0),
    }
}

/// x periodic, face gradients, two absorbing layers that overlap in an edge, a matched layer.
fn periodic_x() -> Case {
    Case {
        name: "x periodic, face gradients, absorbing y- and z+, matched y+",
        n: [8, 12, 12],
        faces: [
            Face::periodic(),
            Face::periodic(),
            Face::farfield(1.02, FLOW, 0.98),
            Face::pressure(1.0 / 3.0, [0.001, 0.0, -0.0005]),
            Face::symmetry(),
            Face::velocity([0.05, 0.0, 0.01], 1.0, 0.001),
        ],
        absorbing: vec![
            Layer { face: 2, thickness: 3.0, sigma_max: 0.25 },
            Layer { face: 5, thickness: 3.0, sigma_max: 0.25 },
        ],
        matched: vec![Layer { face: 3, thickness: 4.0, sigma_max: 0.15 }],
        target: (1.0, FLOW, 1.0),
    }
}

impl Case {
    fn periodic(&self) -> [bool; 3] {
        [0, 1, 2].map(|a| self.faces[2 * a].is_periodic())
    }

    /// Level-0 patches along each axis, boundary patches included.
    fn np(&self) -> [u32; 3] {
        let p = self.periodic();
        [0, 1, 2].map(|a| (self.n[a] / 4 + if p[a] { 0 } else { 2 }) as u32)
    }

    fn op(&self) -> OpenParams {
        let mut op = OpenParams::new(self.faces);
        let (r, u, t) = self.target;
        op.absorb_target = target(r, u, t);
        op.match_target = target(r, u, t);
        op
    }

    /// The box with its patches in lexicographic order (the pool's tables are built on it).
    fn padded(&self) -> PaddedBox {
        PaddedBox::new(self.n, self.periodic(), false).unwrap()
    }

    fn tables(&self) -> OpenTables {
        OpenTables::build(&self.padded(), &self.faces, &self.absorbing, &self.matched).unwrap()
    }

    /// The level-0 patches of the box (boundary patches included), `refine` (level-0 patch
    /// coordinates) refined once.
    fn topo(&self, refine: Option<([u32; 3], [u32; 3])>) -> Topology {
        nested(self.np(), self.periodic(), refine.as_slice())
    }

    /// The box in level-0 cells, boundary patches included.
    fn len(&self) -> [f64; 3] {
        self.np().map(|n| 4.0 * n as f64)
    }
}

/// Level-0 patches `n0` (periodic axes `periodic`); `boxes[l]` (patch coordinates of level
/// `l`) is refined.
fn nested(n0: [u32; 3], periodic: [bool; 3], boxes: &[([u32; 3], [u32; 3])]) -> Topology {
    let domain = Domain::new(n0, periodic).unwrap();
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

// ------------------------------------------------------------------ states

/// The state of a point in level-0 cell units; gradients per level-0 cell.
#[derive(Clone, Copy, Default)]
struct Point {
    drho: f64,
    u: [f64; 3],
    theta: f64,
    grad: [f64; 9],
    grho: [f64; 3],
    gtheta: [f64; 3],
}

type Init = Box<dyn Fn([f64; 3]) -> Point>;

/// A smooth bump of density and temperature in a sheared flow along x on a box of `len`
/// level-0 cells (comp_step.rs's `pulse`).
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

/// The slot of every real patch by (level, Morton code).
fn real_slot_map(s: &Snapshot) -> HashMap<(u8, u64), usize> {
    let mut map = HashMap::new();
    for (l, r) in s.derived.ranges.iter().enumerate() {
        for k in r[0]..r[1] {
            let node = s.patches[k as usize] as usize;
            map.insert((l as u8, s.nodes.key[node]), s.patch_slots[k as usize] as usize);
        }
    }
    map
}

/// Every slot of the snapshot from `init`: F0 rebuilt from the state with the level's
/// parameters, A of the state, E none (comp_int.rs's `fill`).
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

// ------------------------------------------------------------------ runs

/// A device the tests run on: how its fields are made and read back.
trait Dev: CompOpenExec + Sized {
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

fn cpu(threads: usize) -> CpuTree {
    let split = if threads == 1 { Split::serial() } else { Split { threads, grain: 1 } };
    CpuTree::new(1, 1, split).unwrap()
}

fn gpu() -> GpuTree {
    GpuTree::new(0, 1, 1).unwrap()
}

struct Run<E: Dev> {
    ex: E,
    f: E::CompStepFields,
    ms: CompMultiStep,
    open: CompOpen<E::CompOpen>,
    s: Snapshot,
    aa: bool,
}

/// What a run needs besides the device.
struct Setup<'a> {
    case: &'a Case,
    refine: Option<([u32; 3], [u32; 3])>,
    p0: CompParams,
    storage: Storage,
    finest: usize,
    aa: bool,
}

/// The pool of the box of `u.case` with its open boundaries, every cell from a pulse.
fn start<E: Dev>(mut ex: E, u: &Setup) -> Run<E> {
    let topo = u.case.topo(u.refine);
    let forest = forest_of(&topo);
    load(&mut ex, &forest).unwrap();
    let d = derive(&mut ex, &forest.tbox).unwrap();
    let s = snapshot(&mut ex, &d).unwrap();
    let params: Vec<CompParams> = (0..=u.finest).map(|l| comp_level_params(&u.p0, l).unwrap()).collect();
    let cap = ex.capacity(Pool::Slots).unwrap();
    let mut host = if u.aa { CompStepFields::new_aa(cap) } else { CompStepFields::new(cap) };
    fill(&s, &params, u.storage, &pulse(u.case.len()), &mut host);
    if u.p0.sa != comp::SA_OFF {
        fill_sa(&s, u.p0.nu, u.case.len(), &mut host);
    }
    let mut f = ex.make(&host);
    let c = u.case;
    let open = CompOpen::new(&mut ex, &mut f, &forest.tbox, &d, &c.faces, &c.absorbing, &c.matched, &c.op()).unwrap();
    let mut ms = CompMultiStep::new(&mut ex, &mut f, &d, &params, u.finest as u8).unwrap();
    ms.set_reflux(Reflux::MassMomentum);
    ms.restrict_all(&mut ex, &mut f).unwrap();
    Run { ex, f, ms, open, s, aa: u.aa }
}

impl<E: Dev> Run<E> {
    fn try_step(&mut self) -> Result<(), KernelError> {
        let hooks: &mut [&mut dyn CompHook<E>] = &mut [&mut self.open as &mut dyn CompHook<E>];
        self.ms.step_hooks(&mut self.ex, &mut self.f, hooks)
    }

    fn step(&mut self) {
        self.try_step().unwrap();
    }

    fn host(&self) -> CompStepFields {
        E::host(&self.f)
    }

    fn parities(&self) -> Vec<u8> {
        (0..self.s.derived.n_levels()).map(|l| self.ms.parity(l)).collect()
    }

    fn snap(&mut self) -> OpenSnapshot {
        self.open.snapshot(&mut self.ex, &mut self.f).unwrap()
    }

    fn counters(&mut self) -> Counters {
        self.open.counters(&mut self.ex, &mut self.f).unwrap()
    }

    fn range(&mut self) -> u32 {
        self.ms.range_record(&mut self.ex, &mut self.f).unwrap()
    }
}

// ------------------------------------------------------------------ comparisons

fn first_diff<T: PartialEq>(a: &[T], b: &[T]) -> Option<usize> {
    if a.len() != b.len() {
        return Some(a.len().min(b.len()));
    }
    (0..a.len()).find(|&i| a[i] != b[i])
}

fn same_f64(a: &[f64], b: &[f64], what: &str) {
    let (x, y): (Vec<u64>, Vec<u64>) = (a.iter().map(|v| v.to_bits()).collect(), b.iter().map(|v| v.to_bits()).collect());
    if let Some(i) = first_diff(&x, &y) {
        panic!("{what}: entry {i} of {}: {:?} vs {:?}", a.len(), a.get(i), b.get(i));
    }
}

fn same_snapshot(a: &OpenSnapshot, b: &OpenSnapshot, what: &str) {
    same_f64(&a.integral, &b.integral, &format!("{what}: matched integrals"));
    same_f64(&a.edge_tally, &b.edge_tally, &format!("{what}: edge counters"));
    same_f64(&a.band_tally, &b.band_tally, &format!("{what}: band counters"));
    assert!(a.edge_energy == b.edge_energy, "{what}: edge energy counters");
    assert!(a.band_energy == b.band_energy, "{what}: band energy counters");
}

/// Every buffer of every slot is the same.
fn same_all(a: &CompStepFields, b: &CompStepFields, what: &str) {
    for k in 0..2 {
        if let Some(i) = first_diff(&a.f[k], &b.f[k]) {
            panic!("{what}: F{k} slot {} q {} cell {}", i / (Q * CELLS), (i / CELLS) % Q, i % CELLS);
        }
    }
    same_f64(&a.comp.m, &b.comp.m, &format!("{what}: M"));
    same_f64(&a.comp.a, &b.comp.a, &format!("{what}: A"));
    for (name, x, y) in [("E", &a.comp.e, &b.comp.e), ("flux", &a.flux, &b.flux)] {
        if let Some(i) = first_diff(x, y) {
            panic!("{what}: {name} entry {i}: {} vs {}", x[i], y[i]);
        }
    }
    if let Some(i) = first_diff(&a.comp.r, &b.comp.r) {
        panic!("{what}: r entry {i}");
    }
    if let Some(i) = first_diff(&a.comp.flags, &b.comp.flags) {
        panic!("{what}: flags entry {i}");
    }
    // the fields of the Spalart-Allmaras model (empty without it)
    same_f64(&a.comp.nt, &b.comp.nt, &format!("{what}: nu~"));
    if let Some(i) = first_diff(&a.comp.dist, &b.comp.dist) {
        panic!("{what}: wall distance entry {i}");
    }
    assert_eq!(a.wall_mask(), b.wall_mask(), "{what}: masks");
}

/// The element of the F buffer that holds f_q of cell `c` of slot `s` between steps (14.16).
fn state_elem(nbr: &[i64], aa: bool, parity: u8, s: usize, c: usize, q: usize) -> usize {
    if !aa || parity == 0 {
        return (s * Q + q) * CELLS + c;
    }
    let e = [(q % 3) as i32 - 1, ((q / 3) % 3) as i32 - 1, (q / 9) as i32 - 1];
    let x = (c & 3) as i32 - e[0];
    let y = ((c >> 2) & 3) as i32 - e[1];
    let z = (c >> 4) as i32 - e[2];
    let k = ((x >> 2) + 1) + 3 * ((y >> 2) + 1) + 9 * ((z >> 2) + 1);
    let p = nbr[s * Q + k as usize];
    assert!(p >= 0, "slot {s} cell {c} q {q}: the cell at -c_q has no patch");
    let cn = ((x & 3) + 4 * (y & 3) + 16 * (z & 3)) as usize;
    (p as usize * Q + (Q - 1 - q)) * CELLS + cn
}

/// The real cells of the box (fluid cells of the real patches) of `b` (AA) hold the state of
/// `a` (two buffers): logical F, M, A, E, r and the fluxes.
fn same_real_aa(s: &Snapshot, a: &CompStepFields, pa: &[u8], b: &CompStepFields, pb: &[u8], what: &str) {
    for l in 0..s.derived.n_levels() {
        for slot in real_slots(s, l) {
            for c in 0..CELLS {
                let i = slot * CELLS + c;
                if a.comp.flags[i] != 0 {
                    continue;
                }
                for q in 0..Q {
                    let x = a.f(pa[l])[state_elem(&s.nbr, false, pa[l], slot, c, q)];
                    let y = b.f(pb[l])[state_elem(&s.nbr, true, pb[l], slot, c, q)];
                    assert!(x == y, "{what}: level {l} slot {slot} cell {c} F[{q}]: {} vs {}", f64::from_bits(x), f64::from_bits(y));
                }
                for k in 0..M_ROWS {
                    let j = (slot * M_ROWS + k) * CELLS + c;
                    assert!(a.comp.m[j].to_bits() == b.comp.m[j].to_bits(), "{what}: level {l} slot {slot} cell {c} M[{k}]");
                }
                assert!(a.comp.a[i].to_bits() == b.comp.a[i].to_bits(), "{what}: level {l} slot {slot} cell {c} A");
                assert!(a.comp.e[i] == b.comp.e[i], "{what}: level {l} slot {slot} cell {c} E");
                assert!(a.comp.r[i] == b.comp.r[i], "{what}: level {l} slot {slot} cell {c} r");
                for k in 0..3 {
                    let j = (slot * 3 + k) * CELLS + c;
                    assert!(a.flux[j] == b.flux[j], "{what}: level {l} slot {slot} cell {c} flux {k}");
                }
            }
        }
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

/// The mass deviation of the fluid cells of the real patches (`sum f`, level-0 cell volumes;
/// fp64 slots) and the total energy `sum (E N_l + r)` (None while a cell has none).
fn totals<E: Dev>(run: &Run<E>) -> (f64, Option<i128>) {
    let host = run.host();
    let finest = run.ms.finest() as usize;
    let mut mass = Sum::default();
    let mut energy = Some(0i128);
    for l in 0..run.s.derived.n_levels() {
        let vol = 1.0 / (1u64 << (3 * l)) as f64;
        let n = level::energy_subunits((finest - l) as u32) as i128;
        let p = run.ms.parity(l);
        for slot in real_slots(&run.s, l) {
            for c in 0..CELLS {
                let i = slot * CELLS + c;
                if host.comp.flags[i] != 0 {
                    continue;
                }
                let mut m = Sum::default();
                for q in 0..Q {
                    m.add(f64::from_bits(host.f(p)[state_elem(&run.s.nbr, run.aa, p, slot, c, q)]));
                }
                mass.add(vol * m.value());
                energy = match energy {
                    Some(s) if host.comp.e[i] != ENERGY_NONE => Some(s + host.comp.e[i] as i128 * n + host.comp.r[i] as i128),
                    _ => None,
                };
            }
        }
    }
    (mass.value(), energy)
}

/// The counters' mass (level-0 cell volumes) and energy (units of level-0 E) of the faces and
/// the layers together.
fn counted(c: &Counters) -> (f64, i128) {
    let mut m = Sum::default();
    let mut e = c.absorbed.energy;
    m.add(c.absorbed.mass.value());
    for t in &c.faces {
        m.add(t.mass.value());
        e += t.energy;
    }
    (m.value(), e)
}

// ------------------------------------------------------------------ O1

/// The single-level kernels with their open stages on the box's patches (the reference of
/// O1): patch `p` of the box is pool slot `slot[p]`.
struct Reference {
    lv: CompLevel,
    open: RefOpen,
    slot: Vec<usize>,
}

fn reference<E: Dev>(run: &Run<E>, case: &Case, storage: Storage) -> Reference {
    let bx = case.padded();
    let layout = if run.aa { CompLayout::Aa } else { CompLayout::TwoBuffers };
    let mut lv = bx.level(storage, layout).unwrap();
    let map = real_slot_map(&run.s);
    let pad = case.periodic().map(|p| if p { 0 } else { 4 });
    let slot: Vec<usize> = (0..bx.n_patches())
        .map(|p| {
            let x = bx.position(p, 0);
            let c = [0, 1, 2].map(|a| ((x[a] + pad[a]) / 4) as u32);
            map[&(0, PatchKey::new(0, c[0], c[1], c[2]).morton())]
        })
        .collect();
    let host = run.host();
    for (p, &s) in slot.iter().enumerate() {
        lv.f_src_bits_mut()[p * Q * CELLS..(p + 1) * Q * CELLS].copy_from_slice(&host.f[0][s * Q * CELLS..(s + 1) * Q * CELLS]);
        lv.a_mut()[p * CELLS..(p + 1) * CELLS].copy_from_slice(&host.comp.a[s * CELLS..(s + 1) * CELLS]);
        lv.e_mut()[p * CELLS..(p + 1) * CELLS].copy_from_slice(&host.comp.e[s * CELLS..(s + 1) * CELLS]);
    }
    Reference { lv, open: RefOpen::new(case.tables()), slot }
}

fn same_as_reference(r: &Reference, host: &CompStepFields, parity: u8, what: &str) {
    let fp = host.f(parity);
    for (p, &slot) in r.slot.iter().enumerate() {
        let a = &r.lv.f_src_bits()[p * Q * CELLS..(p + 1) * Q * CELLS];
        let b = &fp[slot * Q * CELLS..(slot + 1) * Q * CELLS];
        if let Some(i) = first_diff(a, b) {
            panic!("{what}: patch {p} F[{}] cell {}: level {:#x} pool {:#x}", i / CELLS, i % CELLS, a[i], b[i]);
        }
        same_f64(
            &r.lv.m()[p * M_ROWS * CELLS..(p + 1) * M_ROWS * CELLS],
            &host.comp.m[slot * M_ROWS * CELLS..(slot + 1) * M_ROWS * CELLS],
            &format!("{what}: patch {p} M"),
        );
        same_f64(&r.lv.a()[p * CELLS..(p + 1) * CELLS], &host.comp.a[slot * CELLS..(slot + 1) * CELLS], &format!("{what}: patch {p} A"));
        assert!(r.lv.e()[p * CELLS..(p + 1) * CELLS] == host.comp.e[slot * CELLS..(slot + 1) * CELLS], "{what}: patch {p} E");
        assert!(
            r.lv.flux()[p * 3 * CELLS..(p + 1) * 3 * CELLS] == host.flux[slot * 3 * CELLS..(slot + 1) * 3 * CELLS],
            "{what}: patch {p} fluxes"
        );
    }
}

/// O1 on one device: `steps` steps of the pool and the reference from the same start, the
/// fields, the open state and the range records compared after each. Returns the range record
/// at the end.
fn o1_case<E: Dev>(ex: E, case: &Case, p0: &CompParams, storage: Storage, aa: bool, steps: usize, what: &str) -> u32 {
    let u = Setup { case, refine: None, p0: *p0, storage, finest: 0, aa };
    let mut run = start(ex, &u);
    let mut r = reference(&run, case, storage);
    let op = case.op();
    let prm = *run.ms.params(0);
    same_as_reference(&r, &run.host(), 0, &format!("{what}, start"));
    for k in 0..steps {
        let at = format!("{what}, step {}", k + 1);
        r.open.step(&mut r.lv, &prm, &op, 1).unwrap();
        run.step();
        let p = run.ms.parity(0);
        if aa {
            assert_eq!(r.lv.odd(), p == 1, "{at}: parities");
        }
        same_as_reference(&r, &run.host(), p, &at);
        same_snapshot(&r.open.snapshot(), &run.snap(), &at);
        assert_eq!(r.open.counters(), run.counters(), "{at}: counters");
        assert_eq!(run.range(), r.lv.range_record(), "{at}: range records");
    }
    let n = run.open.boundary_slots().len();
    println!(
        "{what}: {} patches ({n} boundary), {} guarded, {steps} steps: bits of the level kernels with open stages, \
         integrals and counters, range record {:#x}",
        r.slot.len(),
        run.open.guarded_slots().len(),
        r.lv.range_record()
    );
    run.range()
}

/// O1: one level of a `PaddedBox` is the single-level kernels with their open stages: fp64
/// and the integer path, two buffers and AA, CPU 1 and 5 threads and GPU.
#[test]
fn one_level_is_the_level_kernels_with_open_boundaries() {
    const STEPS: usize = 4;
    let gpu_on = gpu_ok();
    for case in [corner([16, 12, 8]), periodic_x()] {
        for (arith, p0, storage) in arithmetics() {
            for aa in [false, true] {
                let layout = if aa { "AA" } else { "two buffers" };
                for threads in [1usize, 5] {
                    let what = format!("{}, {arith}, {layout}, CPU {threads}", case.name);
                    let range = o1_case(cpu(threads), &case, &p0, storage, aa, STEPS, &what);
                    assert_eq!(range, 0, "{what}: range record");
                }
                if gpu_on {
                    let what = format!("{}, {arith}, {layout}, GPU", case.name);
                    let range = o1_case(gpu(), &case, &p0, storage, aa, STEPS, &what);
                    assert_eq!(range, 0, "{what}: range record");
                }
            }
        }
    }
}

/// O1, the range word (14.23, the integer path): a hot inflow (entropy variable 3 on the
/// velocity face, about 3 times the box's temperature) makes the populations the open stages
/// write into the boundary cells leave R5: the pool records it in its range word like the
/// level kernels, on the CPU with any split and on the GPU; the mild faces of the same box
/// record nothing.
#[test]
fn int_open_stages_record_values_out_of_range() {
    let gpu_on = gpu_ok();
    let mut hot = corner([16, 12, 8]);
    hot.faces[0] = Face::velocity(FLOW, 3.0, 0.0);
    let p0 = air_int();
    for aa in [false, true] {
        let layout = if aa { "AA" } else { "two buffers" };
        let mild = o1_case(cpu(1), &corner([16, 12, 8]), &p0, FX60, aa, 1, &format!("mild faces, {layout}"));
        assert_eq!(mild, 0, "mild faces, {layout}: range record");
        let mut records = vec![("CPU 1", o1_case(cpu(1), &hot, &p0, FX60, aa, 1, &format!("hot inflow, {layout}, CPU 1")))];
        records.push(("CPU 5", o1_case(cpu(5), &hot, &p0, FX60, aa, 1, &format!("hot inflow, {layout}, CPU 5"))));
        if gpu_on {
            records.push(("GPU", o1_case(gpu(), &hot, &p0, FX60, aa, 1, &format!("hot inflow, {layout}, GPU"))));
        }
        for (dev, r) in &records {
            assert!(r & LBM_RANGE_VALUE != 0, "hot inflow, {layout}, {dev}: no R5 bit in {r:#x}");
            assert_eq!(*r, records[0].1, "hot inflow, {layout}, {dev}: range records differ");
        }
        println!("hot inflow, {layout}: range record {:#x} (R5 set) on every device, the level kernels' record", records[0].1);
    }
}

// ------------------------------------------------------------------ O2

/// The box of O2 and O3: 32^3 cells (10^3 level-0 patches with the boundary patches), every
/// open kind; the boundary, edge and band patches and their neighbours are those with a
/// coordinate in 0..3 or 7..10.
fn o2_case() -> Case {
    corner([32; 3])
}

/// Level 1 over level-0 patches [4, 6)^3: level-1 cells [32, 48)^3.
const O2_REFINE: ([u32; 3], [u32; 3]) = ([4; 3], [6; 3]);

/// What a run gives after each step.
struct Record {
    host: CompStepFields,
    parity: Vec<u8>,
    snap: OpenSnapshot,
    totals: (f64, Option<i128>),
    counted: (f64, i128),
}

fn record<E: Dev>(run: &mut Run<E>) -> Record {
    let c = run.counters();
    Record {
        host: run.host(),
        parity: run.parities(),
        snap: run.snap(),
        totals: totals(run),
        counted: counted(&c),
    }
}

fn o2_steps<E: Dev>(ex: E, aa: bool, steps: usize) -> (Run<E>, Vec<Record>) {
    let case = o2_case();
    let u = Setup { case: &case, refine: Some(O2_REFINE), p0: air(Storage::Fp64), storage: Storage::Fp64, finest: 1, aa };
    let mut run = start(ex, &u);
    let mut out = Vec::new();
    for _ in 0..steps {
        run.step();
        out.push(record(&mut run));
    }
    (run, out)
}

/// The balances of a run from its first step on: the total energy changes by `N_0` times the
/// energy counters exactly, the mass by the mass counters to rounding. Returns the largest
/// mass difference.
fn balances(rs: &[Record], n0: i128, what: &str) -> f64 {
    let (m1, e1) = (rs[0].totals.0, rs[0].totals.1.expect("energy after a step"));
    let (cm1, ce1) = rs[0].counted;
    let mut worst = 0f64;
    for (k, r) in rs.iter().enumerate() {
        let e = r.totals.1.expect("energy after a step");
        assert_eq!(e - e1, n0 * (r.counted.1 - ce1), "{what}: energy balance after step {}", k + 1);
        worst = worst.max(((r.totals.0 - m1) - (r.counted.0 - cm1)).abs());
    }
    worst
}

/// O2: two levels, level 1 in the middle of the box: CPU 1, 5, 64 threads and GPU give the
/// same bits in every slot and the same open state, AA those of two buffers in the real
/// cells, the total energy follows the counters exactly, the mass to rounding.
#[test]
fn two_levels_agree_and_balance() {
    const STEPS: usize = 4;
    let gpu_on = gpu_ok();
    let (run, serial) = o2_steps(cpu(1), false, STEPS);
    for threads in [5usize, 64] {
        let (_, r) = o2_steps(cpu(threads), false, STEPS);
        for (k, (x, y)) in serial.iter().zip(&r).enumerate() {
            let what = format!("CPU {threads} threads, step {}", k + 1);
            assert_eq!(x.parity, y.parity);
            same_all(&x.host, &y.host, &what);
            same_snapshot(&x.snap, &y.snap, &what);
        }
    }
    if gpu_on {
        let (_, r) = o2_steps(gpu(), false, STEPS);
        for (k, (x, y)) in serial.iter().zip(&r).enumerate() {
            let what = format!("GPU, step {}", k + 1);
            same_all(&x.host, &y.host, &what);
            same_snapshot(&x.snap, &y.snap, &what);
        }
    }
    let mut aa_runs = vec![("CPU", o2_steps(cpu(1), true, STEPS).1)];
    if gpu_on {
        aa_runs.push(("GPU", o2_steps(gpu(), true, STEPS).1));
    }
    for (dev, r) in &aa_runs {
        for (k, (x, y)) in serial.iter().zip(r).enumerate() {
            let what = format!("AA {dev}, step {}", k + 1);
            same_real_aa(&run.s, &x.host, &x.parity, &y.host, &y.parity, &what);
            same_snapshot(&x.snap, &y.snap, &what);
            assert_eq!(x.totals.1, y.totals.1, "{what}: total energy");
        }
    }
    let n0 = level::energy_subunits(run.ms.finest() as u32) as i128;
    let drift = balances(&serial, n0, "O2");
    let last = serial.last().unwrap();
    let e_change = last.totals.1.unwrap() - serial[0].totals.1.unwrap();
    println!(
        "O2: {} level-0 patches ({} guarded), {STEPS} steps: CPU 1/5/64{} same bits, AA = two buffers; \
         energy change {e_change} = N_0 x counters exactly, mass balance to {drift:.3e}",
        run.s.derived.ranges[0][1] - run.s.derived.ranges[0][0],
        run.open.guarded_slots().len(),
        if gpu_on { " and GPU" } else { "" },
    );
    assert!(e_change != 0, "O2: the counters saw no energy cross the faces");
    assert!(drift < 1e-10, "O2: mass balance {drift:e}");
}

// ------------------------------------------------------------------ O3

const L_MAX: u8 = 2;

const OPTS: DecideOptions = DecideOptions {
    max_level: L_MAX,
    min_level: 1,
    buffer: 1,
    locked: true,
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
/// probability `p_merge`; every lock cleared.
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

/// After level-0 step k + 1, a regrid with random requests (refinement seeds, merge
/// probability) or none; regrids after even steps only, as AA needs (C-D16).
type Plan = Option<(usize, f64)>;
const PLAN: [Plan; 6] = [None, Some((40, 0.0)), None, Some((30, 1.0)), None, Some((30, 0.4))];

struct Regrid {
    before: (f64, Option<i128>),
    after: (f64, Option<i128>),
    moved: Moved,
    levels: usize,
}

struct Chain<E: Dev> {
    run: Run<E>,
    regrids: Vec<Regrid>,
    steps: Vec<Record>,
}

/// A regrid of `run` with random requests, the boundary patches locked.
fn regrid<E: Dev>(run: &mut Run<E>, tbox: &TreeBox, rng: &mut Rng, n_refine: usize, p_merge: f64) -> Result<(Moved, usize), KernelError> {
    run.open.regrid_begin(&run.ms)?;
    run.ms.regrid_begin(&mut run.ex, &mut run.f)?;
    request(&mut run.ex, rng, n_refine, p_merge);
    run.open.lock_band(&mut run.ex)?;
    decide(&mut run.ex, &run.s.derived, &OPTS)?;
    run.ex.save_rows()?;
    restructure(&mut run.ex)?;
    let d2 = derive(&mut run.ex, tbox)?;
    let moved = run.ms.regrid_move(&mut run.ex, &mut run.f, &d2, true)?;
    finish(&mut run.ex)?;
    run.ms.regrid_end(&mut run.ex, &mut run.f, &d2)?;
    run.open.regrid_end(&mut run.ex, &run.ms)?;
    run.s = snapshot(&mut run.ex, &d2)?;
    Ok((moved, d2.n_levels()))
}

/// A chain on the mesh of O2 (finest level L_MAX) with the boundary patches locked.
fn chain<E: Dev>(ex: E, aa: bool, seed: u64) -> Chain<E> {
    let case = o2_case();
    let u = Setup { case: &case, refine: Some(O2_REFINE), p0: air(Storage::Fp64), storage: Storage::Fp64, finest: L_MAX as usize, aa };
    let mut run = start(ex, &u);
    let tbox = forest_of(&case.topo(Some(O2_REFINE))).tbox;
    let guarded = run.open.guarded_slots();
    let mut rng = Rng(seed);
    let mut regrids = Vec::new();
    let mut steps = Vec::new();
    for p in PLAN {
        run.step();
        steps.push(record(&mut run));
        let Some((n_refine, p_merge)) = p else { continue };
        let before = totals(&run);
        let (moved, levels) = regrid(&mut run, &tbox, &mut rng, n_refine, p_merge).unwrap();
        assert_eq!(run.open.guarded_slots(), guarded, "the boundary patches and their neighbours keep their slots");
        let after = totals(&run);
        regrids.push(Regrid { before, after, moved, levels });
    }
    Chain { run, regrids, steps }
}

/// O3: chains of random refinements and merges with the boundary patches locked: the
/// boundary, edge and band patches and their neighbours keep their slots, the regrids keep
/// the total energy exactly and the mass to rounding, the balances against the counters hold
/// through the chain, the CPU with 5 threads and the GPU give the same bits, AA those of two
/// buffers.
#[test]
fn regrid_chains_keep_the_boundaries() {
    let gpu_on = gpu_ok();
    let seed = 57;
    let base = chain(cpu(1), false, seed);
    let n0 = level::energy_subunits(L_MAX as u32) as i128;
    let drift = balances(&base.steps, n0, "O3");
    assert!(drift < 1e-10, "O3: mass balance {drift:e}");
    let mut moved = 0;
    for (i, r) in base.regrids.iter().enumerate() {
        assert_eq!(r.before.1, r.after.1, "regrid {i}: total energy");
        assert!((r.before.0 - r.after.0).abs() < 1e-10, "regrid {i}: mass {:e}", r.after.0 - r.before.0);
        moved += r.moved.patches;
    }
    assert!(moved > 0, "the chain moved nothing");
    let host = base.run.host();
    let last = &base.steps.last().unwrap().snap;
    let mut c = chain(cpu(5), false, seed);
    same_all(&host, &c.run.host(), "chain, CPU 5 threads");
    same_snapshot(last, &c.run.snap(), "chain, CPU 5 threads");
    if gpu_on {
        let mut c = chain(gpu(), false, seed);
        same_all(&host, &c.run.host(), "chain, GPU");
        same_snapshot(last, &c.run.snap(), "chain, GPU");
    }
    let mut c = chain(cpu(1), true, seed);
    let pa = base.run.parities();
    same_real_aa(&base.run.s, &host, &pa, &c.run.host(), &c.run.parities(), "chain, AA");
    same_snapshot(last, &c.run.snap(), "chain, AA");
    let summary: Vec<String> = base
        .regrids
        .iter()
        .map(|r| format!("{} moved / {} levels", r.moved.patches, r.levels))
        .collect();
    println!(
        "O3: {} regrids ({}), boundary patches in place, energy = N_0 x counters exactly, mass balance to {drift:.3e}, \
         CPU 5 threads{} same bits, AA = two buffers",
        base.regrids.len(),
        summary.join(", "),
        if gpu_on { " and GPU" } else { "" }
    );
}

// ------------------------------------------------------------------ O5

fn refused<T>(r: Result<T, KernelError>, what: &str, needle: &str) {
    match r {
        Ok(_) => panic!("{what}: accepted"),
        Err(e) => {
            let msg = e.to_string();
            assert!(msg.contains(needle), "{what}: refused for another reason: {msg}");
            println!("{what}: refused ({msg})");
        }
    }
}

/// A pool on `topo` up to its fields (no step yet), for the refusals.
fn bare(topo: &Topology) -> (CpuTree, CompStepFields, tree::Derived, TreeBox, Vec<CompParams>) {
    let mut ex = cpu(1);
    let forest = forest_of(topo);
    load(&mut ex, &forest).unwrap();
    let d = derive(&mut ex, &forest.tbox).unwrap();
    let s = snapshot(&mut ex, &d).unwrap();
    let params: Vec<CompParams> = (0..d.n_levels()).map(|l| comp_level_params(&air(Storage::Fp64), l).unwrap()).collect();
    let cap = ex.capacity(Pool::Slots).unwrap();
    let mut host = CompStepFields::new(cap);
    fill(&s, &params, Storage::Fp64, &pulse([32.0; 3]), &mut host);
    (ex, host, d, forest.tbox, params)
}

/// O5: several devices, refinement next to the boundary patches (C-D29), domains that are no
/// `PaddedBox` of the faces, face values of other kinds, a step without the open boundaries
/// on a box with boundary patches (C-D28), a regrid without the locks, a step during a regrid.
#[test]
fn refusals() {
    let case = corner([16, 12, 8]);
    let c = &case;

    // several devices
    let (mut ex, mut f, d, tbox, _) = bare(&case.topo(None));
    let cuts = Cuts::new(2, vec![vec![64]]).unwrap();
    ex.set_placement(Placement { device: 0, cuts, old: None }).unwrap();
    refused(CompOpen::new(&mut ex, &mut f, &tbox, &d, &c.faces, &c.absorbing, &c.matched, &c.op()), "two devices", "one device");

    // level 1 next to the edge patches
    let big = o2_case();
    let (mut ex, mut f, d, tbox, _) = bare(&big.topo(Some(([2; 3], [4; 3]))));
    let b = &big;
    refused(CompOpen::new(&mut ex, &mut f, &tbox, &d, &b.faces, &b.absorbing, &b.matched, &b.op()), "refinement next to the boundary", "C-D29");

    // a periodic domain: no open faces; an axis too short for its boundary patches
    let (mut ex, mut f, d, tbox, _) = bare(&nested([4, 3, 2], [true; 3], &[]));
    refused(CompOpen::new(&mut ex, &mut f, &tbox, &d, &c.faces, &c.absorbing, &c.matched, &c.op()), "periodic domain", "no open faces");
    let (mut ex, mut f, d, tbox, _) = bare(&nested([6, 5, 2], [false; 3], &[]));
    refused(CompOpen::new(&mut ex, &mut f, &tbox, &d, &c.faces, &c.absorbing, &c.matched, &c.op()), "two patches on an open axis", "boundary patches take");
    // periodic faces on an axis the domain does not wrap
    let px = periodic_x();
    let (mut ex, mut f, d, tbox, _) = bare(&nested([4, 5, 5], [false; 3], &[]));
    refused(CompOpen::new(&mut ex, &mut f, &tbox, &d, &px.faces, &px.absorbing, &px.matched, &px.op()), "periodic faces on an open axis", "periodic");

    // the step without the open boundaries on a box with boundary patches
    let (mut ex, mut f, d, _, params) = bare(&case.topo(None));
    refused(CompMultiStep::new(&mut ex, &mut f, &d, &params, 0), "step without the open boundaries", "C-D28");

    // face values of another kind
    let u = Setup { case: c, refine: None, p0: air(Storage::Fp64), storage: Storage::Fp64, finest: 0, aa: false };
    let mut run = start(cpu(1), &u);
    let mut op = c.op();
    op.face[1] = Face::outflow(0.0, [0.0; 3]);
    refused(run.open.set_params(&op), "face values of another kind", "the tables were built for");

    // a regrid that refines a neighbour of an edge patch, without the locks
    let big = o2_case();
    let u = Setup { case: &big, refine: Some(O2_REFINE), p0: air(Storage::Fp64), storage: Storage::Fp64, finest: 1, aa: false };
    let mut run = start(cpu(1), &u);
    let tbox = forest_of(&big.topo(Some(O2_REFINE))).tbox;
    run.step();
    run.step();
    let near = real_slot_map(&run.s)[&(0, PatchKey::new(0, 2, 5, 5).morton())];
    assert!(run.open.guarded_slots().contains(&(near as u64)), "patch (2, 5, 5) is guarded");
    let k = (0..run.s.patch_slots.len()).find(|&k| run.s.patch_slots[k] as usize == near).unwrap();
    let node = run.s.patches[k] as usize;
    run.open.regrid_begin(&run.ms).unwrap();
    refused(run.try_step(), "step during a regrid", "regrid is open");
    run.ms.regrid_begin(&mut run.ex, &mut run.f).unwrap();
    let g = run.ex.hwm(Pool::Groups).unwrap();
    let mut nodes = run.ex.get_groups(0, g).unwrap();
    for i in 0..nodes.state.len() {
        nodes.dec[i] = 0;
        nodes.lock[i] = 0;
    }
    nodes.dec[node] |= tree::DEC_SEED;
    run.ex.put_groups(&nodes, 0).unwrap();
    decide(&mut run.ex, &run.s.derived, &OPTS).unwrap();
    run.ex.save_rows().unwrap();
    restructure(&mut run.ex).unwrap();
    let d2 = derive(&mut run.ex, &tbox).unwrap();
    run.ms.regrid_move(&mut run.ex, &mut run.f, &d2, true).unwrap();
    finish(&mut run.ex).unwrap();
    run.ms.regrid_end(&mut run.ex, &mut run.f, &d2).unwrap();
    refused(run.open.regrid_end(&mut run.ex, &run.ms), "regrid without the locks", "C-D29");
}

// ------------------------------------------------------------------ the indicator (14.25)

/// The indicator of the patches of the box of O2 after four steps (M of the present state,
/// ghosts rebuilt) where the fields live, and from `cpu_indicator` on a host copy of the fields
/// (what a regrid of `lbm run` read back before 14.25).
fn indicate<E: Dev + CompIndicateExec>(ex: E, aa: bool, ind: &IndicatorParams) -> (Vec<PatchIndicator>, Vec<PatchIndicator>, Derived) {
    let case = o2_case();
    let u = Setup { case: &case, refine: Some(O2_REFINE), p0: air(Storage::Fp64), storage: Storage::Fp64, finest: 1, aa };
    let mut run = start(ex, &u);
    for _ in 0..4 {
        run.step();
    }
    run.ms.macro_all(&mut run.ex, &mut run.f).unwrap();
    run.ms.refresh_ghosts(&mut run.ex, &mut run.f).unwrap();
    let d = run.ms.derived().clone();
    let here = run.ex.comp_indicate(&mut run.f, &d, ind).unwrap();
    let used = run.ex.hwm(Pool::Slots).unwrap() as usize;
    let nbr = run.ex.get_table(Table::Nbr, 0, (used * Q) as u64).unwrap();
    let slots = run.ex.get_list(List::PatchSlots, 0, d.n_patches()).unwrap();
    let host = run.host();
    let level = LevelFields {
        m: &host.comp.m[..used * M_ROWS * CELLS],
        flags: &host.comp.flags[..used * CELLS],
        nbr: &nbr,
        n_macro: M_ROWS,
    };
    let copy = cpu_indicator(&level, ind, Some(&slots), 0, Split::serial()).unwrap();
    (here, copy, d)
}

fn same_indicator(a: &[PatchIndicator], b: &[PatchIndicator], at: impl Iterator<Item = usize>, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: patches");
    for k in at {
        let (x, y) = (&a[k], &b[k]);
        let same = x.eta.to_bits() == y.eta.to_bits()
            && x.d2.to_bits() == y.d2.to_bits()
            && x.amp2.to_bits() == y.amp2.to_bits()
            && x.j == y.j
            && x.shock == y.shock;
        assert!(same, "{what}: patch {k}: {x:?} vs {y:?}");
    }
}

/// The positions of the real patches of every level in the patch list.
fn real_positions(d: &Derived) -> Vec<usize> {
    d.ranges.iter().flat_map(|r| r[0] as usize..r[1] as usize).collect()
}

/// 14.25: `comp_indicate` gives the bits of `cpu_indicator` on a host copy of the fields for
/// every patch of the list, on the CPU (1 and 5 threads) and the GPU, two buffers and AA; the
/// devices agree with each other, AA with two buffers on the real patches.
#[test]
fn indicator_where_the_fields_live() {
    let gpu_on = gpu_ok();
    let ind = IndicatorParams {
        amp_min: IndicatorParams::amp_for(4e-4, 1.0, 0.05),
        cells_per_wave: 16.0,
        comp: air(Storage::Fp64),
        ..IndicatorParams::default()
    };
    let (base, copy, d) = indicate(cpu(1), false, &ind);
    let all = 0..base.len();
    same_indicator(&base, &copy, all.clone(), "CPU 1 thread, two buffers, vs its host copy");
    let mut runs = vec![("CPU 5 threads", false, indicate(cpu(5), false, &ind)), ("CPU AA", true, indicate(cpu(1), true, &ind))];
    if gpu_on {
        runs.push(("GPU", false, indicate(gpu(), false, &ind)));
        runs.push(("GPU AA", true, indicate(gpu(), true, &ind)));
    }
    let real = real_positions(&d);
    for (what, aa, (here, copy, _)) in &runs {
        same_indicator(here, copy, all.clone(), &format!("{what} vs its host copy"));
        if *aa {
            same_indicator(&base, here, real.iter().copied(), &format!("{what} vs two buffers, real patches"));
        } else {
            same_indicator(&base, here, all.clone(), what);
        }
    }
    let flow = base.iter().filter(|x| x.eta > 0.0).count();
    let loud = base.iter().filter(|x| x.amp2 > 0.0).count();
    let shock = base.iter().filter(|x| x.shock != 0).count();
    println!(
        "14.25: {} patches ({} real): eta > 0 on {flow}, acoustic amplitude on {loud}, shock band on {shock}; \
         CPU 1/5{} and AA give the bits of the host copy",
        base.len(),
        real.len(),
        if gpu_on { " and GPU" } else { "" }
    );
    assert!(flow > 0 && loud > 0, "the indicator saw nothing");
}
// ------------------------------------------------------------------ the Spalart-Allmaras model

/// `p` with the Spalart-Allmaras model (turbulence.md 9.2): level 0, free-stream value 3 nu.
fn with_model(mut p: CompParams) -> CompParams {
    p.sa = comp::SA_RANS;
    p.sa_scale = 1.0;
    p.sa_far = 3.0 * p.nu;
    p
}

/// `nu~` (lattice units of level 0) and the wall distance (level-0 cells) the model's runs
/// start from at `x` of a box of `len` level-0 cells: a bump of up to 6 nu on the free-stream
/// value, and a made-up distance of 2 to 10 cells, so that every term of the model is at work
/// (no wall stands there).
fn sa_start(nu: f64, len: [f64; 3], x: [f64; 3]) -> (f64, f64) {
    let k: [f64; 3] = std::array::from_fn(|a| 2.0 * std::f64::consts::PI / len[a]);
    let c = [0.37 * len[0], 0.52 * len[1], 0.45 * len[2]];
    let g: f64 = (0..3).map(|a| 0.5 + 0.5 * (k[a] * (x[a] - c[a])).cos()).product();
    (nu * (3.0 + 6.0 * g), 6.0 + 4.0 * (k[1] * x[1]).cos())
}

/// The model's fields of every patch of `s` from [`sa_start`]; the distance in cells of the
/// patch's level.
fn fill_sa(s: &Snapshot, nu: f64, len: [f64; 3], f: &mut CompStepFields) {
    f.comp.enable_sa();
    for (l, slot, key) in patches_of(s) {
        for c in 0..CELLS {
            let (nt, d) = sa_start(nu, len, centre(key, c));
            f.comp.nt[slot * CELLS + c] = nt;
            f.comp.dist[slot * CELLS + c] = (d * (1u64 << l) as f64) as f32;
        }
    }
}

/// The rows of `v` (`[slot][64]`) in the order of the reference's patches.
fn by_patch<T: Copy>(slot: &[usize], v: &[T]) -> Vec<T> {
    slot.iter().flat_map(|&s| v[s * CELLS..(s + 1) * CELLS].iter().copied()).collect()
}

/// O1 with the model: as [`o1_case`], and `nu~` of every patch is the level kernels' after
/// each step. Returns the number of cells whose `nu~` has changed.
fn o1_sa_case<E: Dev>(ex: E, case: &Case, p0: &CompParams, storage: Storage, aa: bool, steps: usize, what: &str) -> usize {
    let u = Setup { case, refine: None, p0: with_model(*p0), storage, finest: 0, aa };
    let mut run = start(ex, &u);
    let mut r = reference(&run, case, storage);
    let first = run.host();
    let nt0 = by_patch(&r.slot, &first.comp.nt);
    r.lv.set_sa(Some((nt0.clone(), by_patch(&r.slot, &first.comp.dist)))).unwrap();
    let op = case.op();
    let prm = *run.ms.params(0);
    same_as_reference(&r, &first, 0, &format!("{what}, start"));
    for k in 0..steps {
        let at = format!("{what}, step {}", k + 1);
        r.open.step(&mut r.lv, &prm, &op, 1).unwrap();
        run.step();
        let p = run.ms.parity(0);
        if aa {
            assert_eq!(r.lv.odd(), p == 1, "{at}: parities");
        }
        let host = run.host();
        same_as_reference(&r, &host, p, &at);
        same_f64(r.lv.nu_tilde().unwrap(), &by_patch(&r.slot, &host.comp.nt), &format!("{at}: nu~"));
        same_snapshot(&r.open.snapshot(), &run.snap(), &at);
        assert_eq!(r.open.counters(), run.counters(), "{at}: counters");
        assert_eq!(run.range(), r.lv.range_record(), "{at}: range records");
    }
    assert_eq!(run.range(), 0, "{what}: range record");
    let moved = nt0.iter().zip(r.lv.nu_tilde().unwrap()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    println!(
        "{what}: {} patches, {steps} steps: bits of the level kernels with open stages and the model, nu~ among \
         them (changed in {moved} cells), integrals and counters, range record 0",
        r.slot.len()
    );
    moved
}

/// O1 with the Spalart-Allmaras model (turbulence.md 9.6): one level of a `PaddedBox` with the
/// model is the single-level kernels with their open stages and the model: fp64 and the
/// integer path, two buffers and AA, CPU 1 and 5 threads and GPU. `nu~` changes in more than
/// half of the box's cells.
#[test]
fn one_level_with_the_model_is_the_level_kernels_with_open_boundaries() {
    const STEPS: usize = 4;
    let gpu_on = gpu_ok();
    for case in [corner([16, 12, 8]), periodic_x()] {
        let box_cells = case.n[0] * case.n[1] * case.n[2];
        for (arith, p0, storage) in arithmetics() {
            for aa in [false, true] {
                let layout = if aa { "AA" } else { "two buffers" };
                for threads in [1usize, 5] {
                    let what = format!("{} with the model, {arith}, {layout}, CPU {threads}", case.name);
                    let moved = o1_sa_case(cpu(threads), &case, &p0, storage, aa, STEPS, &what);
                    assert!(2 * moved > box_cells, "{what}: nu~ changed in {moved} of {box_cells} cells");
                }
                if gpu_on {
                    let what = format!("{} with the model, {arith}, {layout}, GPU", case.name);
                    let moved = o1_sa_case(gpu(), &case, &p0, storage, aa, STEPS, &what);
                    assert!(2 * moved > box_cells, "{what}: nu~ changed in {moved} of {box_cells} cells");
                }
            }
        }
    }
}

fn o2_sa_steps<E: Dev>(ex: E, aa: bool, int: bool, steps: usize) -> (Run<E>, Vec<Record>) {
    let case = o2_case();
    let (p0, storage) = if int { (air_int(), FX60) } else { (air(Storage::Fp64), Storage::Fp64) };
    let u = Setup { case: &case, refine: Some(O2_REFINE), p0: with_model(p0), storage, finest: 1, aa };
    let mut run = start(ex, &u);
    let mut out = Vec::new();
    for _ in 0..steps {
        run.step();
        out.push(record(&mut run));
    }
    (run, out)
}

/// O2 with the Spalart-Allmaras model (turbulence.md 9.5 and 9.6): two levels inside open
/// faces, level 1 in the middle of the box, fp64 and the integer path, two buffers and AA:
/// CPU 1 and 5 threads and the GPU give the same bits in every slot (`nu~` among them) and the
/// same open state, the range record stays empty, and `nu~` changes in more than half of the
/// real cells of each level inside the box.
#[test]
fn two_levels_with_the_model_agree() {
    const STEPS: usize = 4;
    let gpu_on = gpu_ok();
    for int in [false, true] {
        for aa in [false, true] {
            let name = format!("O2 with the model, {}, {}", if int { "integer path" } else { "fp64" }, if aa { "AA" } else { "two buffers" });
            let (start, _) = o2_sa_steps(cpu(1), aa, int, 0);
            let first = start.host();
            let (mut run, serial) = o2_sa_steps(cpu(1), aa, int, STEPS);
            let mut others = vec![("CPU 5 threads", o2_sa_steps(cpu(5), aa, int, STEPS).1)];
            if gpu_on {
                others.push(("GPU", o2_sa_steps(gpu(), aa, int, STEPS).1));
            }
            for (dev, r) in &others {
                for (k, (x, y)) in serial.iter().zip(r).enumerate() {
                    let what = format!("{name}: {dev}, step {}", k + 1);
                    assert_eq!(x.parity, y.parity, "{what}: parities");
                    same_all(&x.host, &y.host, &what);
                    same_snapshot(&x.snap, &y.snap, &what);
                }
            }
            assert_eq!(run.range(), 0, "{name}: range record");
            let last = &serial.last().unwrap().host;
            let moved: Vec<usize> = (0..2)
                .map(|l| {
                    real_slots(&run.s, l)
                        .into_iter()
                        .flat_map(|s| s * CELLS..(s + 1) * CELLS)
                        .filter(|&i| first.comp.nt[i].to_bits() != last.comp.nt[i].to_bits())
                        .count()
                })
                .collect();
            // 8^3 patches of the box less the 2^3 covered ones; 4^3 patches of level 1
            let inside = [(512 - 8) * CELLS, 64 * CELLS];
            println!(
                "{name}: CPU 1/5{} same bits in every slot and the same open state over {STEPS} steps, range record 0, \
                 nu~ changed in {} of {} real cells of level 0 inside the box and {} of {} of level 1",
                if gpu_on { " and GPU" } else { "" },
                moved[0],
                inside[0],
                moved[1],
                inside[1]
            );
            for l in 0..2 {
                assert!(2 * moved[l] > inside[l], "{name}: nu~ of level {l} changed in {} cells", moved[l]);
            }
        }
    }
}
