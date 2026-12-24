//! A uniform flow accelerated by a start-up ramp of the body force on nested levels
//! (`docs/spec/force.md` F-T3): every level starts at the same state `V = U0` with no previous
//! force, and each level-0 step `n` adds `a_n` to the velocity of time t, `V = pend(w)`, on
//! every level, whose own force is `a_l = a_n / 2^l` (`force.md` 2.1, 4); after the step the
//! velocity of M is `kick(w) = V + a_l / 2`. The level coupling moves `V` (`force.md` 3):
//! real, covered and ghost cells of every level hold `V + a_l / 2` to rounding, the
//! temperature stays where it was, the momentum `sum rho V` of the real cells grows by the
//! mass times `a_n`, and the CPU and the GPU give the same bits. With fp64 slots, Fx64 slots
//! and the integer path, without refluxing and with it: the faces carry the fluxes of the
//! middle of the step on both levels, so the former `rho a_0 / 4` per face and step (FV-6) is
//! gone; the refluxing keeps the mass, a correction of the second order on faces and one of
//! the first at the edges and corners of a refined box (F-T3, `coupling.md` 7.2).

use lbm_kernels::comp::{self, CompCellState, CompParams, ENERGY_NONE, level};
use lbm_kernels::{Storage, cell};
use lbm_mesh::{Domain, PatchKey, Topology};
use lbm_pool::comp_step::{
    CompMultiStep, CompStepExec, CompStepFields, GpuCompStepFields, M_ROWS, comp_level_params,
};
use lbm_pool::step::Reflux;
use lbm_pool::tree::{Forest, Pool, Snapshot, TreeBox, derive, load, snapshot};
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

/// Air with the defaults of the proposal (as `tests/comp_step.rs`), no body force.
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

/// The slots of part `part` (0 real, 1 ghost, 2 covered) of level `l`.
fn part_slots(s: &Snapshot, l: usize, part: usize) -> Vec<usize> {
    let r = s.derived.ranges[l];
    (r[part]..r[part + 1])
        .map(|k| s.patch_slots[k as usize] as usize)
        .collect()
}

/// The uniform state: density deviation, velocity, temperature ratio.
const DRHO: f64 = 0.01;
const U0: [f64; 3] = [0.05, -0.03, 0.02];
const THETA: f64 = 1.05;

/// Every slot: F of parity 0 rebuilt from the uniform state with the level's parameters (no
/// force, so `V = U0` on every level), A of the state, E none.
fn fill(s: &Snapshot, params: &[CompParams], storage: Storage, f: &mut CompStepFields) {
    for k in 0..s.patches.len() {
        let node = s.patches[k] as usize;
        let l = s.nodes.level[node] as usize;
        let slot = s.patch_slots[k] as usize;
        let prm = &params[l];
        let state = CompCellState {
            drho: DRHO,
            u: U0,
            theta: THETA,
            grad: [0.0; 9],
            grho: [0.0; 3],
            gtheta: [0.0; 3],
        };
        let src = level::defect_source(prm, &state).unwrap();
        let df = level::rebuild_cell_at(prm, &state, &[0.0; 3], &src).unwrap();
        let mut bits = [0u64; Q];
        cell::encode(storage, &df, &mut bits).unwrap();
        let rho = 1.0 + DRHO;
        for c in 0..CELLS {
            for q in 0..Q {
                f.f[0][(slot * Q + q) * CELLS + c] = bits[q];
            }
            let i = slot * CELLS + c;
            f.comp.a[i] = THETA / rho.powf(prm.gamma - 1.0);
            f.comp.e[i] = ENERGY_NONE;
            f.comp.r[i] = 0;
            f.comp.flags[i] = 0;
        }
    }
}

struct Run<E: Dev> {
    ex: E,
    f: E::CompStepFields,
    ms: CompMultiStep,
    s: Snapshot,
    storage: Storage,
}

fn start<E: Dev>(
    mut ex: E,
    topo: &Topology,
    p0: &CompParams,
    storage: Storage,
    reflux: Reflux,
) -> Run<E> {
    let forest = forest_of(topo);
    load(&mut ex, &forest).unwrap();
    let d = derive(&mut ex, &forest.tbox).unwrap();
    let s = snapshot(&mut ex, &d).unwrap();
    let params: Vec<CompParams> = (0..d.n_levels())
        .map(|l| comp_level_params(p0, l).unwrap())
        .collect();
    let cap = ex.capacity(Pool::Slots).unwrap();
    let mut host = CompStepFields::new(cap);
    fill(&s, &params, storage, &mut host);
    let mut f = ex.make(&host);
    let mut ms =
        CompMultiStep::new(&mut ex, &mut f, &d, &params, (d.n_levels() - 1) as u8).unwrap();
    ms.set_reflux(reflux);
    ms.restrict_all(&mut ex, &mut f).unwrap();
    Run {
        ex,
        f,
        ms,
        s,
        storage,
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

/// Mass deviation and momentum `sum rho V` of the real cells in level-0 cell volumes, where
/// the stored distributions carry the half step of the uniform force `a0 / 2^l` (the force of
/// the last step: `rho V = j + rho a_l / 2`, `docs/spec/force.md` 2.1).
fn totals(run: &Run<impl Dev>, f: &CompStepFields, a0: [f64; 3]) -> [f64; 4] {
    let mut t = [Sum::default(); 4];
    for l in 0..run.s.derived.n_levels() {
        let vol = 1.0 / (1u64 << (3 * l)) as f64;
        let s = (1u64 << l) as f64;
        let fp = f.f(run.ms.parity(l));
        for slot in part_slots(&run.s, l, 0) {
            for c in 0..CELLS {
                let bits: [u64; Q] = std::array::from_fn(|q| fp[(slot * Q + q) * CELLS + c]);
                let mut df = [0.0; Q];
                cell::decode(run.storage, &bits, &mut df).unwrap();
                let mut cell = [Sum::default(); 4];
                for (q, v) in df.iter().enumerate() {
                    let e = [
                        (q % 3) as f64 - 1.0,
                        ((q / 3) % 3) as f64 - 1.0,
                        (q / 9) as f64 - 1.0,
                    ];
                    cell[0].add(*v);
                    for a in 0..3 {
                        cell[1 + a].add(e[a] * v);
                    }
                }
                let rho = 1.0 + cell[0].value();
                t[0].add(vol * cell[0].value());
                for a in 0..3 {
                    t[1 + a].add(vol * (cell[1 + a].value() + rho * (0.5 * (a0[a] / s))));
                }
            }
        }
    }
    t.map(|x| x.value())
}

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// The force of level-0 step `n` of a ramp of `n_ramp` steps that changes the velocity by
/// `du`: `du (s((n + 1) / n_ramp) - s(n / n_ramp))`, zero after it.
fn ramp(du: [f64; 3], n: usize, n_ramp: usize) -> [f64; 3] {
    let (a, b) = (
        smooth(n as f64 / n_ramp as f64),
        smooth((n + 1) as f64 / n_ramp as f64),
    );
    du.map(|d| d * (b - a))
}

const PARTS: [&str; 3] = ["real", "ghost", "covered"];

/// Largest distance of drho, u and theta of M from the uniform flow, per level and part:
/// `v` is the momentum per mass every level stores, `a0` the force of the step.
fn distances(
    run: &Run<impl Dev>,
    f: &CompStepFields,
    v: [f64; 3],
    a0: [f64; 3],
) -> Vec<[[f64; 3]; 3]> {
    let nl = run.s.derived.n_levels();
    (0..nl)
        .map(|l| {
            let s = (1u64 << l) as f64;
            let want_u: [f64; 3] = std::array::from_fn(|a| v[a] + 0.5 * (a0[a] / s));
            std::array::from_fn(|part| {
                let mut d = [0.0f64; 3];
                for slot in part_slots(&run.s, l, part) {
                    for c in 0..CELLS {
                        let m = |row: usize| f.comp.m[(slot * M_ROWS + row) * CELLS + c];
                        d[0] = d[0].max((m(0) - DRHO).abs());
                        for a in 0..3 {
                            d[1] = d[1].max((m(1 + a) - want_u[a]).abs());
                        }
                        d[2] = d[2].max((m(4) - THETA).abs());
                    }
                }
                d
            })
        })
        .collect()
}

/// What one ramp gave.
struct Outcome {
    /// Largest distance per part (real, ghost, covered) of drho, u, theta.
    worst: [[f64; 3]; 3],
    /// Largest distance of the momentum growth from the mass times the force, per level-0 cell.
    momentum: f64,
    /// Largest distance of the mass from its start, per level-0 cell.
    mass: f64,
    /// drho of the level-0 real cells after the first step.
    step1_drho0: f64,
    /// The largest force component of the ramp.
    max_a: f64,
}

impl Outcome {
    fn all(&self) -> f64 {
        self.worst.iter().flatten().fold(0.0f64, |m, &v| m.max(v))
    }
}

/// The ramp `du` on `topo` with the parameters `p0`, on the CPU and (if `gpu`) the GPU, which
/// must give the same bits.
#[allow(clippy::too_many_arguments)]
fn ramp_run(
    what: &str,
    topo: &Topology,
    p0: &CompParams,
    storage: Storage,
    reflux: Reflux,
    du: [f64; 3],
    gpu: bool,
    verbose: bool,
) -> Outcome {
    const N_RAMP: usize = 8;
    const STEPS: usize = 11;
    let mut cpu = start(
        CpuTree::new(1, 1, Split::serial()).unwrap(),
        topo,
        p0,
        storage,
        reflux,
    );
    let mut dev = gpu.then(|| start(GpuTree::new(0, 1, 1).unwrap(), topo, p0, storage, reflux));
    let nl = cpu.s.derived.n_levels();
    let volume = 64.0 * topo.domain().n0.iter().map(|&n| n as f64).product::<f64>();
    let mut v = U0;
    let mut before = totals(&cpu, &CpuTree::host(&cpu.f), [0.0; 3]);
    let mass0 = before[0];
    let mut out = Outcome {
        worst: [[0.0; 3]; 3],
        momentum: 0.0,
        mass: 0.0,
        step1_drho0: 0.0,
        max_a: 0.0,
    };
    for n in 0..STEPS {
        let a = ramp(du, n, N_RAMP);
        out.max_a = a.iter().fold(out.max_a, |m, &x| m.max(x.abs()));
        cpu.ms.set_force(&lbm_kernels::force::Force::uniform(a)).unwrap();
        cpu.ms.step(&mut cpu.ex, &mut cpu.f).unwrap();
        cpu.ms.macro_all(&mut cpu.ex, &mut cpu.f).unwrap();
        cpu.ms.refresh_ghosts(&mut cpu.ex, &mut cpu.f).unwrap();
        for k in 0..3 {
            v[k] += a[k];
        }
        let host = CpuTree::host(&cpu.f);
        let d = distances(&cpu, &host, v, a);
        if n == 0 {
            out.step1_drho0 = d[0][0][0];
        }
        for (l, parts) in d.iter().enumerate() {
            if verbose {
                let line: Vec<String> = (0..3)
                    .filter(|&p| !part_slots(&cpu.s, l, p).is_empty())
                    .map(|p| {
                        format!(
                            "{} u {:.1e} theta {:.1e} drho {:.1e}",
                            PARTS[p], parts[p][1], parts[p][2], parts[p][0]
                        )
                    })
                    .collect();
                println!("{what} step {} level {l}: {}", n + 1, line.join(", "));
            }
            for p in 0..3 {
                for q in 0..3 {
                    out.worst[p][q] = out.worst[p][q].max(parts[p][q]);
                }
            }
        }
        // the momentum of the real cells against the mass times the force
        let now = totals(&cpu, &host, a);
        out.mass = out.mass.max((now[0] - mass0).abs() / volume);
        let mass = volume + now[0];
        for k in 0..3 {
            let got = now[1 + k] - before[1 + k];
            out.momentum = out.momentum.max((got - mass * a[k]).abs() / volume);
        }
        before = now;
        if let Some(g) = &mut dev {
            g.ms.set_force(&lbm_kernels::force::Force::uniform(a)).unwrap();
            g.ms.step(&mut g.ex, &mut g.f).unwrap();
            g.ms.macro_all(&mut g.ex, &mut g.f).unwrap();
            g.ms.refresh_ghosts(&mut g.ex, &mut g.f).unwrap();
            let gh = GpuTree::host(&g.f);
            for l in 0..nl {
                let (fa, fb) = (host.f(cpu.ms.parity(l)), gh.f(g.ms.parity(l)));
                for p in 0..3 {
                    for slot in part_slots(&cpu.s, l, p) {
                        let fr = slot * Q * CELLS..(slot + 1) * Q * CELLS;
                        assert!(
                            fa[fr.clone()] == fb[fr],
                            "{what} step {}: level {l} {} slot {slot}: F differs on the GPU",
                            n + 1,
                            PARTS[p]
                        );
                        let mr = slot * M_ROWS * CELLS..(slot + 1) * M_ROWS * CELLS;
                        let same = host.comp.m[mr.clone()]
                            .iter()
                            .zip(&gh.comp.m[mr])
                            .all(|(x, y)| x.to_bits() == y.to_bits());
                        assert!(
                            same,
                            "{what} step {}: level {l} {} slot {slot}: M differs on the GPU",
                            n + 1,
                            PARTS[p]
                        );
                        let er = slot * CELLS..(slot + 1) * CELLS;
                        assert!(
                            host.comp.e[er.clone()] == gh.comp.e[er],
                            "{what} step {}: level {l} {} slot {slot}: E differs on the GPU",
                            n + 1,
                            PARTS[p]
                        );
                    }
                }
            }
        }
    }
    let w = &out.worst;
    println!(
        "{what}: {nl} levels, ramp of {N_RAMP} steps then {} without force, largest force {:.2e}: drho within real {:.1e}, ghost {:.1e}, covered {:.1e}; u within {:.1e}, {:.1e}, {:.1e}; theta within {:.1e}, {:.1e}, {:.1e}; momentum growth off by {:.1e} per level-0 cell{}",
        STEPS - N_RAMP,
        out.max_a,
        w[0][0],
        w[1][0],
        w[2][0],
        w[0][1],
        w[1][1],
        w[2][1],
        w[0][2],
        w[1][2],
        w[2][2],
        out.momentum,
        if gpu {
            "; the GPU gives the same bits"
        } else {
            ""
        }
    );
    out
}

/// R1: the ramp on two and three levels with the integer path, Fx64 slots and fp64 slots, on
/// the CPU and the GPU (`docs/spec/force.md` F-T3). Without refluxing every part of every
/// level holds the uniform flow to rounding and the momentum grows by the mass times the force
/// to rounding. With refluxing the mass stays to rounding and the distance is of the second
/// order in the force (the momentum flux of two fine steps against that of the coarse step's
/// middle velocity), on the edges and corners of a box as on a slab (faces only): the timing of
/// `coupling.md` 7.2 charges a change in time to both fine steps alike. The momentum grows by
/// the mass times the force up to the kicks of the mass the refluxing moves within a step.
#[test]
fn a_ramp_accelerates_a_uniform_flow_alike_on_every_level() {
    let du = [0.02, -0.01, 0.015];
    let meshes = [
        (
            "2 levels, 4^3 periodic, a slab (faces only)",
            nested([4, 4, 4], &[([1, 0, 0], [3, 4, 4])]),
        ),
        (
            "2 levels, 4^3 periodic",
            nested([4, 4, 4], &[([1, 1, 1], [3, 3, 3])]),
        ),
        (
            "3 levels, 6^3 periodic",
            nested([6, 6, 6], &[([1, 1, 1], [5, 5, 5]), ([4, 4, 4], [6, 7, 6])]),
        ),
    ];
    let sets = [
        ("integer path", air(FX60).with_int_arithmetic(), FX60),
        ("fx64", air(FX60), FX60),
        ("fp64", air(Storage::Fp64), Storage::Fp64),
    ];
    let gpu = gpu_ok();
    for (mesh_name, topo) in &meshes {
        for (set_name, p0, storage) in &sets {
            let what = format!("{mesh_name}, {set_name}");
            for (reflux_name, reflux) in [("no refluxing", Reflux::Off), ("refluxing", Reflux::MassMomentum)] {
                let out = ramp_run(
                    &format!("{what}, {reflux_name}"),
                    topo,
                    p0,
                    *storage,
                    reflux,
                    du,
                    gpu,
                    reflux == Reflux::Off,
                );
                let w = out.all();
                let a2 = out.max_a * out.max_a;
                println!(
                    "{what}, {reflux_name}: largest distance {w:.2e} ({:.1e} of the largest force, {:.2} of its square); level-0 real cells off in drho by {:.1e} after the first step; momentum off by {:.1e}, mass by {:.1e} per level-0 cell",
                    w / out.max_a,
                    w / a2,
                    out.step1_drho0,
                    out.momentum,
                    out.mass
                );
                assert!(out.mass <= 1e-15, "{what}, {reflux_name}: mass off by {:e}", out.mass);
                if reflux == Reflux::Off {
                    assert!(w <= 1e-13, "{what}, {reflux_name}: distance {w:e}");
                    assert!(out.momentum <= 1e-13, "{what}, {reflux_name}: momentum off by {:e}", out.momentum);
                } else {
                    let bound = 0.25 * a2;
                    assert!(w <= bound, "{what}, {reflux_name}: distance {w:e} above {bound:e}");
                    assert!(out.momentum <= 1e-5 * a2, "{what}, {reflux_name}: momentum off by {:e}", out.momentum);
                }
            }
        }
    }
}
