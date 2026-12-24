//! The open boundaries on several devices (`docs/spec/amr_pool.md` 14.29, test O6): each device
//! runs the boundary cells, faces, edge and band patches of the patches it owns, and the step
//! exchanges what they read and write (M again after the boundary cells' M, the pushed and
//! merged post-collision values after the boundary cells' and the layers' rounds). Against
//! one device stepping with `CompMultiStep::step_hooks`, every patch a device owns holds the
//! same bits after every step, the counters of the parts join into the same counters, and
//! the range records OR to the same word, on the integer path and fp64, with two buffers and
//! AA, for one device through the device driver, a CPU and a GPU, and three CPU devices with
//! random cuts. The copies no exchange writes hold poison.

use std::collections::{HashMap, HashSet};

use lbm_kernels::comp::{self, CompCellState, CompParams, ENERGY_NONE, level};
use lbm_kernels::comp_open::target;
use lbm_kernels::{Storage, cell};
use lbm_mesh::{Domain, PatchKey, Topology};
use lbm_pool::comp_devices::{self, CompDevice, CompLinks, CompStepDevice};
use lbm_pool::comp_open::{
    CompOpen, CompOpenExec, FACES, Face, Layer, OpenParams, OpenSnapshot, join_snapshots,
};
use lbm_pool::comp_step::{
    CompHook, CompMultiStep, CompStepFields, GpuCompStepFields, M_ROWS, comp_level_params,
};
use lbm_pool::multi::{Cuts, NEED_OWN, Placement};
use lbm_pool::step::Reflux;
use lbm_pool::tree::{Derived, Forest, Pool, Snapshot, TreeBox, derive, load, snapshot};
use lbm_pool::{CpuTree, GpuTree, Split};

const CELLS: usize = 64;
const Q: usize = 27;
const FX60: Storage = Storage::Fx64 { frac: 60 };
const STEPS: usize = 4;
/// What a copy holds before an exchange writes it (as `comp_devices.rs`).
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

// ------------------------------------------------------------------ parameters (as comp_open.rs)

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

/// The arithmetic of a run: its name, level-0 parameters and slot type; the integer path
/// first (the runs use it).
fn arithmetics() -> [(&'static str, CompParams, Storage); 2] {
    [
        ("integer path", air(FX60).with_int_arithmetic(), FX60),
        ("fp64", air(Storage::Fp64), Storage::Fp64),
    ]
}

// ------------------------------------------------------------------ boxes

/// A box of `n` cells with faces and absorbing layers (no matched layer: it stays on one
/// device), level-0 patches `refine` refined once.
struct Case {
    name: &'static str,
    n: [usize; 3],
    faces: [Face; FACES],
    absorbing: Vec<Layer>,
    target: (f64, [f64; 3], f64),
    refine: Option<([u32; 3], [u32; 3])>,
}

const FLOW: [f64; 3] = [0.05, 0.0, 0.0];

/// Every open kind and symmetry; absorbing x+ and z+ (an edge of two bands); level 1 in the
/// middle (as O2): two rounds after the collision.
fn layered() -> Case {
    Case {
        name: "open kinds, symmetry y-, absorbing x+ and z+, two levels",
        n: [32; 3],
        faces: [
            Face::velocity(FLOW, 1.0, 0.0),
            Face::pressure(1.0 / 3.0, [0.0; 3]),
            Face::symmetry(),
            Face::outflow(0.0, [0.0; 3]),
            Face::farfield(1.0, FLOW, 1.0),
            Face::farfield(1.0, FLOW, 1.0),
        ],
        absorbing: vec![
            Layer {
                face: 1,
                thickness: 3.0,
                sigma_max: 0.3,
            },
            Layer {
                face: 5,
                thickness: 3.0,
                sigma_max: 0.3,
            },
        ],
        target: (1.0, FLOW, 1.0),
        refine: Some(([4; 3], [6; 3])),
    }
}

/// x periodic, face gradients, absorbing y- and z+, symmetry z-.
fn periodic_x() -> Case {
    Case {
        name: "x periodic, face gradients, absorbing y- and z+",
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
            Layer {
                face: 2,
                thickness: 3.0,
                sigma_max: 0.25,
            },
            Layer {
                face: 5,
                thickness: 3.0,
                sigma_max: 0.25,
            },
        ],
        target: (1.0, FLOW, 1.0),
        refine: None,
    }
}

/// Open faces and symmetry without layers: one round after the collision.
fn bare_faces() -> Case {
    Case {
        name: "open kinds and symmetry, no layers",
        n: [16, 12, 8],
        faces: [
            Face::velocity(FLOW, 1.0, 0.0),
            Face::outflow(0.0, [0.0; 3]),
            Face::farfield(1.0, FLOW, 1.0),
            Face::symmetry(),
            Face::symmetry(),
            Face::pressure(1.0 / 3.0, [0.0; 3]),
        ],
        absorbing: Vec::new(),
        target: (1.0, FLOW, 1.0),
        refine: None,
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

    fn topo(&self) -> Topology {
        nested(self.np(), self.periodic(), self.refine.as_slice())
    }

    /// The box in level-0 cells, boundary patches included.
    fn len(&self) -> [f64; 3] {
        self.np().map(|n| 4.0 * n as f64)
    }

    fn finest(&self) -> usize {
        usize::from(self.refine.is_some())
    }
}

/// Level-0 patches `n0` (periodic axes `periodic`); `boxes[l]` (patch coordinates of level
/// `l`) is refined.
fn nested(n0: [u32; 3], periodic: [bool; 3], boxes: &[([u32; 3], [u32; 3])]) -> Topology {
    let domain = Domain::new(n0, periodic).unwrap();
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

/// Random cuts: per level of the mesh, `n - 1` Morton codes of its patches (sorted; a device
/// may own nothing on a level).
fn random_cuts(t: &Topology, n: usize, rng: &mut Rng) -> Cuts {
    let keys: Vec<Vec<u64>> = (0..t.num_levels())
        .map(|l| {
            let mut codes: Vec<u64> = t.level_range(l).map(|k| t.morton()[k as usize]).collect();
            codes.sort_unstable();
            let mut cut: Vec<u64> = (1..n)
                .map(|_| codes[rng.below(codes.len() as u64) as usize])
                .collect();
            cut.sort_unstable();
            cut
        })
        .collect();
    Cuts::new(n as u32, keys).unwrap()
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

/// A smooth bump of density and temperature in a sheared flow along x on a box of `len`
/// level-0 cells (as `comp_open.rs`).
fn pulse(len: [f64; 3], x: [f64; 3]) -> Point {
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

/// Cell centre in level-0 cell units.
fn centre(key: PatchKey, c: usize) -> [f64; 3] {
    let h = 1.0 / (1u64 << key.level) as f64;
    let ijk = [c & 3, (c >> 2) & 3, c >> 4];
    std::array::from_fn(|a| (4.0 * key.coords[a] as f64 + ijk[a] as f64 + 0.5) * h)
}

/// The fields of the slots of a device: the patches it owns (every one when `single`) from
/// the pulse, the copies poisoned; flags clear everywhere (the open boundaries set theirs).
fn fields_for(
    s: &Snapshot,
    cap: u64,
    params: &[CompParams],
    storage: Storage,
    len: [f64; 3],
    single: bool,
    aa: bool,
) -> CompStepFields {
    let mut f = if aa {
        CompStepFields::new_aa(cap)
    } else {
        CompStepFields::new(cap)
    };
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
        f.comp.flags[rows(1)].fill(0);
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
        }
    }
    f
}

// ------------------------------------------------------------------ devices

type Open<E> = CompOpen<<E as CompOpenExec>::CompOpen>;

#[derive(Clone, Copy, Debug)]
enum Kind {
    Cpu(Split),
    Gpu,
}

enum Dev {
    Cpu(CompDevice<CpuTree, Open<CpuTree>>),
    Gpu(CompDevice<GpuTree, Open<GpuTree>>),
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
}

fn dyns(devs: &mut [Dev]) -> Vec<&mut dyn CompStepDevice> {
    devs.iter_mut().map(|d| d.as_dyn()).collect()
}

/// How a run is set up.
struct Setup<'a> {
    case: &'a Case,
    p0: CompParams,
    storage: Storage,
    aa: bool,
}

/// A device of the run at `place`: the tree of the case's mesh, its fields, its open
/// boundaries (made before the step, which accepts the masked boundary patches), the step.
fn make_dev<E: CompOpenExec>(
    mut ex: E,
    forest: &Forest,
    place: Placement,
    u: &Setup,
    upload: impl FnOnce(&CompStepFields) -> E::CompStepFields,
) -> CompDevice<E, Open<E>> {
    let single = place.cuts.n_devices() == 1;
    ex.set_placement(place).unwrap();
    load(&mut ex, forest).unwrap();
    let d = derive(&mut ex, &forest.tbox).unwrap();
    let s = snapshot(&mut ex, &d).unwrap();
    let finest = u.case.finest();
    let params: Vec<CompParams> = (0..=finest)
        .map(|l| comp_level_params(&u.p0, l).unwrap())
        .collect();
    let cap = ex.capacity(Pool::Slots).unwrap();
    let host = fields_for(&s, cap, &params, u.storage, u.case.len(), single, u.aa);
    let mut f = upload(&host);
    let c = u.case;
    let open = CompOpen::new(
        &mut ex,
        &mut f,
        &forest.tbox,
        &d,
        &c.faces,
        &c.absorbing,
        &[],
        &c.op(),
    )
    .unwrap();
    let mut ms = CompMultiStep::new(&mut ex, &mut f, &d, &params, finest as u8).unwrap();
    ms.set_reflux(Reflux::MassMomentum);
    CompDevice {
        ex,
        f,
        ms,
        hook: open,
    }
}

fn make(kind: Kind, forest: &Forest, place: Placement, u: &Setup) -> Dev {
    match kind {
        Kind::Cpu(split) => {
            let ex = CpuTree::new(forest.nodes.groups(), 1, split).unwrap();
            Dev::Cpu(make_dev(ex, forest, place, u, |h| h.clone()))
        }
        Kind::Gpu => {
            let ex = GpuTree::new(0, forest.nodes.groups(), 1).unwrap();
            Dev::Gpu(make_dev(ex, forest, place, u, |h| {
                GpuCompStepFields::upload(0, h).unwrap()
            }))
        }
    }
}

/// One device stepping with `step_hooks` and devices stepping with the device driver.
struct Run {
    reference: CompDevice<CpuTree, Open<CpuTree>>,
    devs: Vec<Dev>,
    links: CompLinks,
    /// The boundary cells of the tables (box cell positions): the cells outside the box whose
    /// M the step writes.
    ghost_cells: HashSet<[i64; 3]>,
    periodic: [bool; 3],
}

fn start(u: &Setup, kinds: &[Kind], cuts: Option<&Cuts>) -> Run {
    let forest = forest_of(&u.case.topo());
    let mut reference = make_dev(
        CpuTree::new(forest.nodes.groups(), 1, Split::serial()).unwrap(),
        &forest,
        Placement::single(),
        u,
        |h| h.clone(),
    );
    reference
        .ms
        .restrict_all(&mut reference.ex, &mut reference.f)
        .unwrap();
    let mut devs: Vec<Dev> = kinds
        .iter()
        .enumerate()
        .map(|(d, &k)| {
            let place = match cuts {
                Some(c) => Placement::new(d as u32, c.clone()).unwrap(),
                None => Placement::single(),
            };
            make(k, &forest, place, u)
        })
        .collect();
    for (d, dev) in devs.iter().enumerate() {
        let derived = on!(dev, |x| x.ms.derived().clone());
        assert!(
            &derived == reference.ms.derived(),
            "{}: device {d} derived another patch list",
            u.case.name
        );
    }
    let links = comp_devices::links(&mut dyns(&mut devs)).unwrap();
    comp_devices::restrict_all(&mut dyns(&mut devs), &links).unwrap();
    let bx = reference.hook.padded_box();
    let ghost_cells = reference
        .hook
        .tables()
        .ghosts()
        .iter()
        .map(|g| bx.position(g.patch as usize, g.cell as usize))
        .collect();
    Run {
        reference,
        devs,
        links,
        ghost_cells,
        periodic: u.case.periodic(),
    }
}

impl Run {
    fn step(&mut self) {
        let r = &mut self.reference;
        let hooks: &mut [&mut dyn CompHook<CpuTree>] =
            &mut [&mut r.hook as &mut dyn CompHook<CpuTree>];
        r.ms.step_hooks(&mut r.ex, &mut r.f, hooks).unwrap();
        comp_devices::step(&mut dyns(&mut self.devs), &self.links).unwrap();
    }
}

// ------------------------------------------------------------------ comparisons

/// The slot and the need bits of every patch this device keeps, by (level, Morton code).
fn slot_map(s: &Snapshot) -> HashMap<(u8, u64), (usize, u8)> {
    let mut map = HashMap::new();
    for k in 0..s.patches.len() {
        let slot = s.patch_slots[k];
        if slot == u64::MAX {
            continue;
        }
        let node = s.patches[k] as usize;
        map.insert(
            (s.nodes.level[node], s.nodes.key[node]),
            (slot as usize, s.nodes.need[node]),
        );
    }
    map
}

/// The role of every patch of the patch list: real, ghost or covered.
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

/// The element of the F buffer that holds f_q of cell `c` of slot `s` between steps (14.16):
/// with AA at parity 1 element `26 - q` of the cell at `-c_q`, None when that cell has no
/// patch on the device.
fn state_elem(nbr: &[i64], swapped: bool, s: usize, c: usize, q: usize) -> Option<usize> {
    if !swapped {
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

fn same_f64(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    if let Some(i) = (0..a.len()).find(|&i| a[i].to_bits() != b[i].to_bits()) {
        panic!("{what}: entry {i} of {}: {:?} vs {:?}", a.len(), a[i], b[i]);
    }
}

fn same_snapshot(a: &OpenSnapshot, b: &OpenSnapshot, what: &str) {
    same_f64(
        &a.integral,
        &b.integral,
        &format!("{what}: matched integrals"),
    );
    same_f64(
        &a.edge_tally,
        &b.edge_tally,
        &format!("{what}: edge counters"),
    );
    same_f64(
        &a.band_tally,
        &b.band_tally,
        &format!("{what}: band counters"),
    );
    assert!(
        a.edge_energy == b.edge_energy,
        "{what}: edge energy counters"
    );
    assert!(
        a.band_energy == b.band_energy,
        "{what}: band energy counters"
    );
}

/// Every patch a device owns against the reference: real patches F of their level's state
/// (with AA at parity 1 where the next step reads it; cells of the boundary patches without a
/// place left out), M, A, E, r and the face fluxes; covered patches F, A, E and r. Ghosts are
/// left out. Then the joined counters and the range records. Returns the patches compared.
fn check(run: &mut Run, what: &str) -> usize {
    let derived: Derived = run.reference.ms.derived().clone();
    let rs = snapshot(&mut run.reference.ex, &derived).unwrap();
    let (rmap, roles) = (slot_map(&rs), role_map(&rs));
    let rh = run.reference.f.clone();
    let aa = rh.aa();
    let nl = derived.n_levels();
    let parity: Vec<u8> = (0..nl).map(|l| run.reference.ms.parity(l)).collect();
    let mut owned: HashMap<(u8, u64), usize> = HashMap::new();
    let mut compared = 0;
    for (d, dev) in run.devs.iter_mut().enumerate() {
        dev.as_dyn().sync().unwrap();
        let h = dev.host();
        let (s, par) = on!(dev, |x| {
            let s = snapshot(&mut x.ex, &derived).unwrap();
            let p: Vec<u8> = (0..nl).map(|l| x.ms.parity(l)).collect();
            (s, p)
        });
        assert_eq!(par, parity, "{what}: device {d} parities");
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
            let swapped = aa && p == 1;
            // F where the next step reads it: the state of the active cells (the boundary
            // cells' own F is never read; the step writes their post-collision values)
            for c in 0..CELLS {
                let active = h.comp.flags[sa * CELLS + c] == 0;
                if !active {
                    continue;
                }
                for q in 0..Q {
                    match (
                        state_elem(&s.nbr, swapped, sa, c, q),
                        state_elem(&rs.nbr, swapped, sb, c, q),
                    ) {
                        (Some(i), Some(j)) => assert!(
                            h.f(p)[i] == rh.f(p)[j],
                            "{tag}: f[{q}] cell {c}: {:?} vs one device {:?}",
                            f64::from_bits(h.f(p)[i]),
                            f64::from_bits(rh.f(p)[j])
                        ),
                        (x, y) => assert!(
                            !active || role == "covered",
                            "{tag}: f[{q}] of active cell {c} has no place ({x:?} on the device, {y:?} on one device)"
                        ),
                    }
                }
            }
            let rows = |n: usize, slot: usize| slot * n * CELLS..(slot + 1) * n * CELLS;
            same_f64(
                &h.comp.a[rows(1, sa)],
                &rh.comp.a[rows(1, sb)],
                &format!("{tag}: A"),
            );
            assert!(h.comp.e[rows(1, sa)] == rh.comp.e[rows(1, sb)], "{tag}: E");
            assert!(h.comp.r[rows(1, sa)] == rh.comp.r[rows(1, sb)], "{tag}: r");
            assert!(
                h.comp.flags[rows(1, sa)] == rh.comp.flags[rows(1, sb)],
                "{tag}: flags"
            );
            if role == "real" {
                // M of the active cells and of the boundary cells the step writes (the
                // deeper boundary cells' M comes from F no step reads)
                let k = PatchKey::from_morton(l, key);
                for c in 0..CELLS {
                    let local = [c & 3, (c >> 2) & 3, c >> 4];
                    let pos: [i64; 3] = std::array::from_fn(|a| {
                        4 * i64::from(k.coords[a]) + local[a] as i64 - if run.periodic[a] { 0 } else { 4 }
                    });
                    let used = h.comp.flags[sa * CELLS + c] == 0 || (l == 0 && run.ghost_cells.contains(&pos));
                    if !used {
                        continue;
                    }
                    for r in 0..M_ROWS {
                        let (i, j) = ((sa * M_ROWS + r) * CELLS + c, (sb * M_ROWS + r) * CELLS + c);
                        assert!(
                            h.comp.m[i].to_bits() == rh.comp.m[j].to_bits(),
                            "{tag}: M[{r}] cell {c}: {} vs one device {}",
                            h.comp.m[i],
                            rh.comp.m[j]
                        );
                    }
                }
                assert!(
                    h.flux[rows(3, sa)] == rh.flux[rows(3, sb)],
                    "{tag}: face fluxes"
                );
            }
        }
    }
    assert_eq!(owned.len(), rmap.len(), "{what}: owned patches");
    assert!(
        owned.values().all(|&n| n == 1),
        "{what}: a patch with two owners"
    );

    // the counters of the parts joined, and the range records
    let reference = {
        let r = &mut run.reference;
        r.hook.snapshot(&mut r.ex, &mut r.f).unwrap()
    };
    let parts: Vec<_> = run
        .devs
        .iter_mut()
        .map(|dev| {
            on!(dev, |x| (
                x.hook.part().clone(),
                x.hook.snapshot(&mut x.ex, &mut x.f).unwrap()
            ))
        })
        .collect();
    let refs: Vec<_> = parts.iter().map(|(t, s)| (t, s)).collect();
    let joined = join_snapshots(run.reference.hook.tables(), &refs).unwrap();
    same_snapshot(&joined, &reference, &format!("{what}: counters"));
    let range = {
        let r = &mut run.reference;
        r.ms.range_record(&mut r.ex, &mut r.f).unwrap()
    };
    assert_eq!(
        comp_devices::range_record(&mut dyns(&mut run.devs)).unwrap(),
        range,
        "{what}: range records"
    );
    compared
}

// ------------------------------------------------------------------ O6

/// O6: on every case, both arithmetics and both layouts, one device through the device
/// driver, a GPU and a CPU (two CPUs without a GPU) and three CPU devices with random cuts
/// give the bits of one device after every step; so do the counters joined.
#[test]
fn several_devices_step_like_one() {
    let gpu = gpu_ok();
    let mut rng = Rng(0x0006_0e2a_51de_0001);
    let mut runs = 0;
    for case in [layered(), periodic_x(), bare_faces()] {
        let topo = case.topo();
        for (name, p0, storage) in arithmetics() {
            for aa in [false, true] {
                let u = Setup {
                    case: &case,
                    p0,
                    storage,
                    aa,
                };
                let pair = if gpu {
                    vec![
                        Kind::Gpu,
                        Kind::Cpu(Split {
                            threads: 5,
                            grain: 1,
                        }),
                    ]
                } else {
                    vec![
                        Kind::Cpu(Split {
                            threads: 5,
                            grain: 1,
                        }),
                        Kind::Cpu(Split {
                            threads: 64,
                            grain: 1,
                        }),
                    ]
                };
                let triple = vec![
                    Kind::Cpu(Split::serial()),
                    Kind::Cpu(Split {
                        threads: 64,
                        grain: 1,
                    }),
                    Kind::Cpu(Split {
                        threads: 5,
                        grain: 1,
                    }),
                ];
                let sets: Vec<(String, Vec<Kind>, Option<Cuts>)> = vec![
                    (
                        "one device through the driver".to_string(),
                        vec![Kind::Cpu(Split::serial())],
                        None,
                    ),
                    (
                        format!("{:?}", pair),
                        pair.clone(),
                        Some(random_cuts(&topo, 2, &mut rng)),
                    ),
                    (
                        "three CPUs".to_string(),
                        triple,
                        Some(random_cuts(&topo, 3, &mut rng)),
                    ),
                ];
                for (set, kinds, cuts) in &sets {
                    let mut run = start(&u, kinds, cuts.as_ref());
                    let mut compared = 0;
                    for k in 0..STEPS {
                        run.step();
                        let what = format!(
                            "{}, {name}, {}, {set}, step {}",
                            case.name,
                            if aa { "AA" } else { "two buffers" },
                            k + 1
                        );
                        compared = check(&mut run, &what);
                    }
                    let parts: Vec<String> = run
                        .devs
                        .iter()
                        .map(|dev| {
                            on!(dev, |x| {
                                let t = x.hook.part();
                                format!("{}/{}", t.edge_index().len(), t.band_index().len())
                            })
                        })
                        .collect();
                    println!(
                        "{}, {name}, {}, {set}: {STEPS} steps, {compared} patches like one device; edge/band patches per device {}",
                        case.name,
                        if aa { "AA" } else { "two buffers" },
                        parts.join(" ")
                    );
                    runs += 1;
                }
            }
        }
    }
    println!("O6: {runs} runs");
}
