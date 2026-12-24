//! The open boundaries and layers of the model in kernel form (`lbm_kernels::comp_open`, spec
//! sections 14 and 16.2) against `CompSim` with the same faces and layers: with fp64 slots
//! the populations, entropy variables and energies of the box, the stored macroscopic values
//! of the box and of the boundary cells, and the matched layer's integrals must have the bits
//! of the reference, on the CPU with any number of threads and on the GPU, with two F buffers
//! and in the AA pattern. The face and layer counters must agree with the reference to the
//! rounding of their double-double sums (mass, momentum) and exactly (energy). With
//! fixed-point slots the CPU and the GPU must agree bit for bit, counters included.

mod support;

use lbm_comp::boundary::AbsorbingLayer;
use lbm_comp::thermo::entropy_of;
use lbm_comp::{CompParams, CompSim, FaceKind, FaceTally, ForceStep, M_LEN, ViscLaw};
use lbm_core::{PATCH_CELLS, Q};
use lbm_kernels::Storage;
use lbm_kernels::comp::{CompLayout, CompLevel, GpuCompLevel};
use lbm_kernels::comp_open::{
    CompOpen, Counters, Face, GpuCompOpen, Layer, OpenParams, OpenSnapshot, OpenTables,
    PaddedBox, Tally, target,
};
use support::{force_cases, force_step, gpu_available, kernel_params_force};

const LAYOUTS: [CompLayout; 2] = [CompLayout::TwoBuffers, CompLayout::Aa];

/// Largest difference allowed between a double-double counter of the kernels and the
/// reference's: they sum the same terms in another order.
const COUNTER_TOL: f64 = 1e-24;

fn kernel_face(k: &FaceKind) -> Face {
    match *k {
        FaceKind::Periodic => Face::periodic(),
        FaceKind::Symmetry => Face::symmetry(),
        FaceKind::Velocity { u, a, g_rho } => Face::velocity(u, a, g_rho),
        FaceKind::Pressure { p, g_u } => Face::pressure(p, g_u),
        FaceKind::Outflow { g_rho, g_u } => Face::outflow(g_rho, g_u),
        FaceKind::Farfield { rho, u, theta } => Face::farfield(rho, u, theta),
    }
}

fn kernel_layer(l: &AbsorbingLayer) -> Layer {
    Layer {
        face: l.face,
        thickness: l.thickness,
        sigma_max: l.sigma_max,
    }
}

type State = (f64, [f64; 3], f64);

/// One test case: parameters, body force, box, faces, layers, initial state, steps.
#[derive(Clone)]
struct Case {
    name: &'static str,
    par: CompParams,
    force: ForceStep,
    n: [usize; 3],
    faces: [FaceKind; 6],
    absorbing: Vec<AbsorbingLayer>,
    absorb_target: State,
    matched: Vec<AbsorbingLayer>,
    match_target: State,
    /// Mean velocity and temperature ratio of the initial state.
    u0: [f64; 3],
    theta0: f64,
    steps: usize,
}

impl Case {
    fn sim(&self) -> CompSim {
        let n = self.n;
        let mut sim = CompSim::with_faces(n[0], n[1], n[2], self.par, self.faces);
        sim.set_force(self.force);
        if !self.absorbing.is_empty() {
            sim.set_absorbing_layers(&self.absorbing, self.absorb_target);
        }
        if !self.matched.is_empty() {
            sim.set_matched_layers(&self.matched, self.match_target);
        }
        sim.set_state(initial_state(n, self.u0, self.theta0));
        sim
    }

    fn kernel(&self) -> (PaddedBox, OpenTables, OpenParams) {
        let faces = self.faces.map(|f| kernel_face(&f));
        let periodic = [0, 1, 2].map(|a| faces[2 * a].is_periodic());
        let bx = PaddedBox::new(self.n, periodic, true).expect("box");
        let absorbing: Vec<Layer> = self.absorbing.iter().map(kernel_layer).collect();
        let matched: Vec<Layer> = self.matched.iter().map(kernel_layer).collect();
        let tables = OpenTables::build(&bx, &faces, &absorbing, &matched).expect("tables");
        let mut op = OpenParams::new(faces);
        let (r, u, t) = self.absorb_target;
        op.absorb_target = target(r, u, t);
        let (r, u, t) = self.match_target;
        op.match_target = target(r, u, t);
        (bx, tables, op)
    }
}

fn initial_state(n: [usize; 3], u0: [f64; 3], theta0: f64) -> impl Fn(usize, usize, usize) -> State + Sync {
    let tau = std::f64::consts::TAU;
    move |x, y, z| {
        let (sx, sy, sz) = (
            tau * x as f64 / n[0] as f64,
            tau * y as f64 / n[1] as f64,
            tau * z as f64 / n[2] as f64,
        );
        let rho = 1.0 + 0.03 * (sx + 0.3).sin() + 0.02 * sy.cos() * sz.sin();
        let u = [
            u0[0] + 0.03 * sy.sin(),
            u0[1] + 0.02 * (sx + sz).sin(),
            u0[2] + 0.015 * sx.cos(),
        ];
        let theta = theta0 * (1.0 + 0.05 * (sx - sy).cos() + 0.03 * sz.sin());
        (rho, u, theta)
    }
}

fn cases() -> Vec<Case> {
    let air = CompParams::air(1e-3, 0.6);
    let g = air.gamma;
    let flow = [0.08, 0.0, 0.0];
    let mut out = vec![Case {
        name: "all open kinds, symmetry, absorbing z+, matched x+ and y+ (corner)",
        par: air,
        force: ForceStep::NONE,
        n: [16, 12, 8],
        faces: [
            FaceKind::velocity(flow, 1.0, 1.0, g),
            FaceKind::pressure(1.0, 1.0),
            FaceKind::Symmetry,
            FaceKind::outflow(),
            FaceKind::Farfield {
                rho: 1.0,
                u: flow,
                theta: 1.0,
            },
            FaceKind::Farfield {
                rho: 1.0,
                u: flow,
                theta: 1.0,
            },
        ],
        absorbing: vec![AbsorbingLayer {
            face: 5,
            thickness: 3.0,
            sigma_max: 0.3,
        }],
        absorb_target: (1.0, flow, 1.0),
        matched: vec![
            AbsorbingLayer {
                face: 1,
                thickness: 4.0,
                sigma_max: 0.1,
            },
            AbsorbingLayer {
                face: 3,
                thickness: 4.0,
                sigma_max: 0.1,
            },
        ],
        match_target: (1.0, flow, 1.0),
        u0: flow,
        theta0: 1.0,
        steps: 16,
    }];
    // gamma - 1 = 1/3, a body force, gradients on the faces, two absorbing layers that
    // overlap in an edge, a matched layer next to a symmetry face, x periodic
    let mut p = air;
    p.gamma = 4.0 / 3.0;
    p.visc = ViscLaw::Sutherland {
        theta_ref: 1.0,
        s: 0.4,
    };
    let g = p.gamma;
    let flow = [0.05, 0.0, 0.0];
    out.push(Case {
        name: "gamma 4/3, body force, face gradients, x periodic, absorbing y- and z+",
        par: p,
        force: ForceStep::uniform([1e-5, 0.0, 2e-6], [1e-5, 0.0, 2e-6]),
        n: [8, 12, 12],
        faces: [
            FaceKind::Periodic,
            FaceKind::Periodic,
            FaceKind::Farfield {
                rho: 1.02,
                u: flow,
                theta: 0.98,
            },
            FaceKind::Pressure {
                p: 1.0 / 3.0,
                g_u: [0.001, 0.0, -0.0005],
            },
            FaceKind::Symmetry,
            FaceKind::Velocity {
                u: [0.05, 0.0, 0.01],
                a: entropy_of(1.0, 1.0, g),
                g_rho: 0.001,
            },
        ],
        absorbing: vec![
            AbsorbingLayer {
                face: 2,
                thickness: 3.0,
                sigma_max: 0.25,
            },
            AbsorbingLayer {
                face: 5,
                thickness: 3.0,
                sigma_max: 0.25,
            },
        ],
        absorb_target: (1.0, flow, 1.0),
        matched: vec![AbsorbingLayer {
            face: 3,
            thickness: 4.0,
            sigma_max: 0.15,
        }],
        match_target: (1.0, flow, 1.0),
        u0: flow,
        theta0: 1.0,
        steps: 16,
    });
    // the entropy scheme (no total energy), outflow on both x faces with matched layers whose
    // target flows along y, symmetry on both z faces
    let mut p = air;
    p.energy = lbm_comp::EnergyScheme::Entropy;
    let flow = [0.0, 0.03, 0.0];
    out.push(Case {
        name: "entropy scheme, outflow x with matched layers, flow along y, symmetry z",
        par: p,
        force: ForceStep::NONE,
        n: [12, 8, 8],
        faces: [
            FaceKind::outflow(),
            FaceKind::Outflow {
                g_rho: 0.0,
                g_u: [0.0, 0.0005, 0.0],
            },
            FaceKind::Periodic,
            FaceKind::Periodic,
            FaceKind::Symmetry,
            FaceKind::Symmetry,
        ],
        absorbing: Vec::new(),
        absorb_target: (1.0, [0.0; 3], 1.0),
        matched: vec![
            AbsorbingLayer {
                face: 0,
                thickness: 3.0,
                sigma_max: 0.12,
            },
            AbsorbingLayer {
                face: 1,
                thickness: 3.0,
                sigma_max: 0.12,
            },
        ],
        match_target: (1.0, flow, 1.0),
        u0: flow,
        theta0: 1.0,
        steps: 16,
    });
    // force.md F-T2 and F-D2: the first box (open on five faces) in a rotating frame whose
    // rate changes, the second (x periodic) in a position field; the cell centres count the
    // boundary patch layer of an open axis
    let forces = force_cases();
    let mut framed = out[0].clone();
    framed.name = "all open kinds, symmetry, layers, rotating frame";
    framed.force = force_step(&forces[4].1, &forces[4].2, 0);
    let mut fielded = out[1].clone();
    fielded.name = "gamma 4/3, face gradients, x periodic, layers, position field";
    fielded.force = force_step(&forces[3].1, &forces[3].2, 0);
    out.push(framed);
    out.push(fielded);
    out
}

/// The kernel level of box `bx` with the populations, entropy variables and energies of `sim`.
fn level_from(sim: &CompSim, bx: &PaddedBox, storage: Storage, layout: CompLayout) -> CompLevel {
    let mut level = bx.level(storage, layout).expect("level");
    let n = sim.dims();
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let i = sim.index(x, y, z);
                let (p, c) = bx.locate([x as i64, y as i64, z as i64]).expect("box cell");
                level.set_df(p, c, &sim.populations()[i]);
                level.a_mut()[p * PATCH_CELLS + c] = sim.entropy()[i];
                level.e_mut()[p * PATCH_CELLS + c] = sim.stored_energy()[i];
            }
        }
    }
    level
}

/// Mismatching values between `sim` (after a step) and a kernel level with its open
/// boundaries: `[F, A, E, M of the box, M of the boundary cells, integrals]`, and the first.
fn mismatches(sim: &CompSim, level: &CompLevel, open: &CompOpen, bx: &PaddedBox) -> ([usize; 6], Option<String>) {
    let n = sim.dims();
    let mut count = [0usize; 6];
    let mut first: Option<String> = None;
    let mut note = |what: String| {
        if first.is_none() {
            first = Some(what);
        }
    };
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let i = sim.index(x, y, z);
                let c3 = [x as i64, y as i64, z as i64];
                let (p, c) = bx.locate(c3).expect("box cell");
                let kf = level.df(p, c);
                let rf = &sim.populations()[i];
                let bad_f = (0..Q).filter(|&q| kf[q].to_bits() != rf[q].to_bits()).count();
                let (ka, ra) = (level.a()[p * PATCH_CELLS + c], sim.entropy()[i]);
                let (ke, re) = (level.e()[p * PATCH_CELLS + c], sim.stored_energy()[i]);
                count[0] += bad_f;
                count[1] += usize::from(ka.to_bits() != ra.to_bits());
                count[2] += usize::from(ke != re);
                if bad_f > 0 || ka.to_bits() != ra.to_bits() || ke != re {
                    let q = (0..Q).find(|&q| kf[q].to_bits() != rf[q].to_bits());
                    note(format!(
                        "cell {c3:?}: f[{q:?}] kernel {:?} ref {:?}; A {ka:e} vs {ra:e}; E {ke} vs {re}",
                        q.map(|q| kf[q]),
                        q.map(|q| rf[q])
                    ));
                }
                let km = level.macro_at(p, c);
                let rm = sim.stored_macro(c3);
                let bad_m = (0..M_LEN).filter(|&j| km[j].to_bits() != rm[j].to_bits()).count();
                count[3] += bad_m;
                if bad_m > 0 {
                    note(format!("M of cell {c3:?}: kernel {km:?} ref {rm:?}"));
                }
            }
        }
    }
    for g in open.tables().ghosts() {
        let (p, c) = (g.patch as usize, g.cell as usize);
        let c3 = bx.position(p, c);
        let km = level.macro_at(p, c);
        let rm = sim.stored_macro(c3);
        let bad = (0..M_LEN).filter(|&j| km[j].to_bits() != rm[j].to_bits()).count();
        count[4] += bad;
        if bad > 0 {
            note(format!("M of boundary cell {c3:?}: kernel {km:?} ref {rm:?}"));
        }
    }
    if let Some(ri) = sim.matched_integrals() {
        let k = open.integrals();
        for (s, &p) in open.tables().band_patches().iter().enumerate() {
            for c in 0..PATCH_CELLS {
                let c3 = bx.position(p as usize, c);
                let i = sim.index(c3[0] as usize, c3[1] as usize, c3[2] as usize);
                for a in 0..3 {
                    for j in 0..5 {
                        let kv = k[(s * PATCH_CELLS + c) * 15 + a * 5 + j];
                        if kv.to_bits() != ri[i][a][j].to_bits() {
                            count[5] += 1;
                            note(format!(
                                "integral of cell {c3:?} axis {a} value {j}: kernel {kv:e} ref {:e}",
                                ri[i][a][j]
                            ));
                        }
                    }
                }
            }
        }
    }
    (count, first)
}

/// Largest difference of the double-double counters, and whether the energies agree.
fn counter_diff(r: &FaceTally, k: &Tally) -> (f64, bool) {
    let mut d = (r.mass.to_f64() - k.mass.value()).abs();
    for a in 0..3 {
        d = d.max((r.momentum[a].to_f64() - k.momentum[a].value()).abs());
    }
    (d, r.energy == k.energy)
}

fn counters_vs_reference(sim: &CompSim, k: &Counters) -> (f64, bool) {
    let mut worst = 0.0f64;
    let mut energy = true;
    for f in 0..6 {
        let (d, e) = counter_diff(&sim.tally()[f], &k.faces[f]);
        worst = worst.max(d);
        energy &= e;
    }
    let (d, e) = counter_diff(sim.absorbed(), &k.absorbed);
    (worst.max(d), energy && e)
}

fn same_level_bits(a: &CompLevel, b: &CompLevel) -> bool {
    let fa = a.f_src_bits();
    let fb = b.f_src_bits();
    fa == fb
        && a.m().iter().zip(b.m()).all(|(x, y)| x.to_bits() == y.to_bits())
        && a.a().iter().zip(b.a()).all(|(x, y)| x.to_bits() == y.to_bits())
        && a.e() == b.e()
        && a.flux() == b.flux()
        && a.odd() == b.odd()
}

fn same_snapshot_bits(a: &OpenSnapshot, b: &OpenSnapshot) -> bool {
    let f = |x: &[f64], y: &[f64]| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits());
    f(&a.integral, &b.integral)
        && f(&a.edge_tally, &b.edge_tally)
        && a.edge_energy == b.edge_energy
        && f(&a.band_tally, &b.band_tally)
        && a.band_energy == b.band_energy
}

#[test]
fn open_boxes_are_bit_identical_to_the_reference_on_cpu_and_gpu() {
    let gpu = gpu_available();
    let mut failures = Vec::new();
    for case in cases() {
        for layout in LAYOUTS {
            let mut sim = case.sim();
            let kp = kernel_params_force(&case.par, case.force, true, Storage::Fp64);
            let (bx, tables, op) = case.kernel();
            let mut one = level_from(&sim, &bx, Storage::Fp64, layout);
            let mut four = one.clone();
            let mut open1 = CompOpen::new(tables);
            let mut open4 = open1.clone();
            let mut dev = if gpu {
                let mut d = GpuCompLevel::new(0, one.n_patches(), layout).expect("GPU level");
                d.upload_from(&one).expect("upload");
                let o = GpuCompOpen::new(&mut d, &open1).expect("GPU open");
                Some((d, o, one.clone()))
            } else {
                None
            };
            let mut worst = 0.0f64;
            let mut energy_ok = true;
            let mut bad_total = [0usize; 6];
            let mut first_bad: Option<String> = None;
            let (mut threads_ok, mut gpu_ok) = (true, true);
            for step in 0..case.steps {
                sim.step();
                open1.step(&mut one, &kp, &op, 1).expect("CPU step");
                open4.step(&mut four, &kp, &op, 4).expect("CPU step, 4 threads");
                let (count, first) = mismatches(&sim, &one, &open1, &bx);
                for k in 0..6 {
                    bad_total[k] += count[k];
                }
                if first_bad.is_none() {
                    first_bad = first.map(|f| format!("step {step}: {f}"));
                }
                let (d, e) = counters_vs_reference(&sim, &open1.counters());
                worst = worst.max(d);
                energy_ok &= e;
                threads_ok &= same_level_bits(&one, &four)
                    && same_snapshot_bits(&open1.snapshot(), &open4.snapshot());
                if let Some((d, o, host)) = dev.as_mut() {
                    o.step(d, &kp, &op).expect("GPU step");
                    d.download_into(host).expect("download");
                    let snap = o.snapshot(d).expect("GPU snapshot");
                    gpu_ok &= same_level_bits(&one, host) && same_snapshot_bits(&open1.snapshot(), &snap);
                }
            }
            println!(
                "{} ({layout:?}): mismatches [F, A, E, M box, M boundary, integrals] {bad_total:?}, \
                 counters: largest difference {worst:e}, energy {}; 4 threads {}; GPU {}",
                case.name,
                if energy_ok { "exact" } else { "DIFFERS" },
                if threads_ok { "same bits" } else { "DIFFER" },
                if dev.is_none() { "skipped" } else if gpu_ok { "same bits" } else { "DIFFERS" }
            );
            if let Some(f) = &first_bad {
                println!("  first: {f}");
            }
            if bad_total != [0; 6] || worst > COUNTER_TOL || !energy_ok || !threads_ok || !gpu_ok {
                failures.push(format!("{} ({layout:?})", case.name));
            }
        }
    }
    assert!(failures.is_empty(), "failing cases: {failures:?}");
}

#[test]
fn fixed_point_open_boxes_agree_on_cpu_and_gpu() {
    let gpu = gpu_available();
    let storage = Storage::Fx64 { frac: 60 };
    let mut failures = Vec::new();
    for case in cases() {
        for layout in LAYOUTS {
            let sim = case.sim();
            let kp = kernel_params_force(&case.par, case.force, true, storage);
            let (bx, tables, op) = case.kernel();
            let mut one = level_from(&sim, &bx, storage, layout);
            let mut four = one.clone();
            let mut open1 = CompOpen::new(tables);
            let mut open4 = open1.clone();
            let mut dev = if gpu {
                let mut d = GpuCompLevel::new(0, one.n_patches(), layout).expect("GPU level");
                d.upload_from(&one).expect("upload");
                let o = GpuCompOpen::new(&mut d, &open1).expect("GPU open");
                Some((d, o, one.clone()))
            } else {
                None
            };
            let (mut threads_ok, mut gpu_ok) = (true, true);
            for _ in 0..case.steps {
                open1.step(&mut one, &kp, &op, 1).expect("CPU step");
                open4.step(&mut four, &kp, &op, 4).expect("CPU step, 4 threads");
                threads_ok &= same_level_bits(&one, &four)
                    && same_snapshot_bits(&open1.snapshot(), &open4.snapshot());
                if let Some((d, o, host)) = dev.as_mut() {
                    o.step(d, &kp, &op).expect("GPU step");
                    d.download_into(host).expect("download");
                    let snap = o.snapshot(d).expect("GPU snapshot");
                    gpu_ok &= same_level_bits(&one, host) && same_snapshot_bits(&open1.snapshot(), &snap);
                }
            }
            println!(
                "fx64 {} ({layout:?}): 4 threads {}; GPU {}",
                case.name,
                if threads_ok { "same bits" } else { "DIFFER" },
                if dev.is_none() { "skipped" } else if gpu_ok { "same bits" } else { "DIFFERS" }
            );
            if !threads_ok || !gpu_ok {
                failures.push(format!("{} ({layout:?})", case.name));
            }
        }
    }
    assert!(failures.is_empty(), "failing cases: {failures:?}");
}

/// A run restored from a snapshot of the level and the open boundaries (what a checkpoint
/// keeps) continues with the same bits as the run that was not stopped, on the CPU and on the
/// GPU.
#[test]
fn snapshots_continue_bit_for_bit() {
    let gpu = gpu_available();
    let case = &cases()[0];
    for layout in LAYOUTS {
        let sim = case.sim();
        let kp = kernel_params_force(&case.par, case.force, true, Storage::Fp64);
        let (bx, tables, op) = case.kernel();
        let mut level = level_from(&sim, &bx, Storage::Fp64, layout);
        let mut open = CompOpen::new(tables.clone());
        for _ in 0..6 {
            open.step(&mut level, &kp, &op, 2).expect("step");
        }
        let saved_level = level.clone();
        let saved = open.snapshot();
        for _ in 0..6 {
            open.step(&mut level, &kp, &op, 2).expect("step");
        }
        let mut level_b = saved_level.clone();
        let mut open_b = CompOpen::new(tables.clone());
        open_b.restore(&saved).expect("restore");
        for _ in 0..6 {
            open_b.step(&mut level_b, &kp, &op, 3).expect("step");
        }
        let cpu_ok = same_level_bits(&level, &level_b) && same_snapshot_bits(&open.snapshot(), &open_b.snapshot());
        let gpu_ok = if gpu {
            let mut d = GpuCompLevel::new(0, saved_level.n_patches(), layout).expect("GPU level");
            d.upload_from(&saved_level).expect("upload");
            let mut o = GpuCompOpen::new(&mut d, &CompOpen::new(tables.clone())).expect("GPU open");
            o.restore(&mut d, &saved).expect("GPU restore");
            for _ in 0..6 {
                o.step(&mut d, &kp, &op).expect("GPU step");
            }
            let mut host = saved_level.clone();
            d.download_into(&mut host).expect("download");
            Some(same_level_bits(&level, &host) && same_snapshot_bits(&open.snapshot(), &o.snapshot(&mut d).expect("snap")))
        } else {
            None
        };
        println!("snapshot ({layout:?}): CPU {cpu_ok}, GPU {gpu_ok:?}");
        assert!(cpu_ok && gpu_ok != Some(false));
    }
}
// ------------------------------------------------- the Spalart-Allmaras model at open faces

/// Velocity and box of the ducts of the Spalart-Allmaras tests.
const SA_FLOW: [f64; 3] = [0.1, 0.0, 0.0];
const SA_N: [usize; 3] = [48, 8, 8];

/// Ducts along x in uniform flow (density 1, temperature ratio 1) with every kind of open
/// face: entered, left and passed along.
fn sa_ducts() -> Vec<(&'static str, [FaceKind; 6])> {
    let g = CompParams::air(1e-3, 0.6).gamma;
    let far = FaceKind::Farfield {
        rho: 1.0,
        u: SA_FLOW,
        theta: 1.0,
    };
    vec![
        (
            "velocity in, outflow, symmetry and far field along y, z periodic",
            [
                FaceKind::velocity(SA_FLOW, 1.0, 1.0, g),
                FaceKind::outflow(),
                FaceKind::Symmetry,
                far,
                FaceKind::Periodic,
                FaceKind::Periodic,
            ],
        ),
        ("far field in, pressure out, far field along y and z", [far, FaceKind::pressure(1.0, 1.0), far, far, far, far]),
    ]
}

/// `nu~` of the box cells of `level` along x: the mean over y and z at each x, and the
/// largest difference of a cell from the mean of its x.
fn nt_profile(level: &CompLevel, bx: &PaddedBox) -> (Vec<f64>, f64) {
    let nt = level.nu_tilde().expect("nu~");
    let n = SA_N;
    let mut spread = 0.0f64;
    let mean = (0..n[0])
        .map(|x| {
            let mut vals = Vec::with_capacity(n[1] * n[2]);
            for z in 0..n[2] {
                for y in 0..n[1] {
                    let (p, c) = bx.locate([x as i64, y as i64, z as i64]).expect("box cell");
                    vals.push(nt[p * PATCH_CELLS + c]);
                }
            }
            let m = vals.iter().sum::<f64>() / vals.len() as f64;
            spread = vals.iter().fold(spread, |s, v| s.max((v - m).abs()));
            m
        })
        .collect();
    (mean, spread)
}

fn same_nt_bits(a: &CompLevel, b: &CompLevel) -> bool {
    let (x, y) = (a.nu_tilde().expect("nu~"), b.nu_tilde().expect("nu~"));
    x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
}

/// `docs/spec/turbulence.md` 7 and 9.6: the Spalart-Allmaras model in boxes with open faces.
/// The reference has no `nu~` at open faces, so the kernels are checked against each other
/// (one thread, four threads and the GPU give the same bits after every step, in fp64 and on
/// the integer path, on two F buffers and on one) and against what a transported quantity
/// does in uniform flow, far from walls (no production, no destruction):
///
/// - the free-stream value stays;
/// - a layer of larger `nu~` is carried out through the face the fluid leaves by, and the
///   free-stream value stays where the fluid enters;
/// - with ten times the free-stream value in the box, the free-stream value enters behind a
///   front that moves with the flow, and the cells before the front keep their value.
#[test]
fn the_model_at_open_faces_agrees_on_cpu_and_gpu_and_follows_the_flow() {
    let gpu = gpu_available();
    let par = CompParams::air(1e-3, 0.6);
    let far_nt = 3.0 * par.base.nu;
    let n = SA_N;
    // name, nu~ / free-stream value at the centre x of a cell, steps
    type Start = (&'static str, fn(f64) -> f64, usize);
    let starts: [Start; 3] = [
        ("free stream", |_| 1.0, 60),
        ("a layer leaves", |x| 1.0 + 5.0 * (-(x - 24.0) * (x - 24.0) / 18.0).exp(), 480),
        ("the free stream enters", |_| 10.0, 200),
    ];
    let mut failures = Vec::new();
    let mut report = String::new();
    for (duct, faces) in sa_ducts() {
        let case = Case {
            name: duct,
            par,
            force: ForceStep::NONE,
            n,
            faces,
            absorbing: Vec::new(),
            absorb_target: (1.0, SA_FLOW, 1.0),
            matched: Vec::new(),
            match_target: (1.0, SA_FLOW, 1.0),
            u0: SA_FLOW,
            theta0: 1.0,
            steps: 0,
        };
        let mut sim = CompSim::with_faces(n[0], n[1], n[2], par, faces);
        sim.set_state(|_, _, _| (1.0, SA_FLOW, 1.0));
        let (bx, tables, op) = case.kernel();
        let open0 = CompOpen::new(tables);
        for (storage, int) in [(Storage::Fp64, false), (Storage::Fx64 { frac: 60 }, true)] {
            let mut kp = kernel_params_force(&par, ForceStep::NONE, true, storage);
            if int {
                kp = kp.with_int_arithmetic();
            }
            kp.sa = lbm_kernels::comp::SA_RANS;
            kp.sa_scale = 1.0;
            kp.sa_far = far_nt;
            for layout in LAYOUTS {
                for (what, start, steps) in starts {
                    let mut one = level_from(&sim, &bx, storage, layout);
                    let cells = one.n_patches() * PATCH_CELLS;
                    let mut nt = vec![far_nt; cells];
                    for x in 0..n[0] {
                        for y in 0..n[1] {
                            for z in 0..n[2] {
                                let (p, c) = bx.locate([x as i64, y as i64, z as i64]).expect("box cell");
                                nt[p * PATCH_CELLS + c] = far_nt * start(x as f64 + 0.5);
                            }
                        }
                    }
                    // no wall: at this distance the wall terms of the model are zero
                    one.set_sa(Some((nt, vec![1.0e30f32; cells]))).expect("model fields");
                    let (first, _) = nt_profile(&one, &bx);
                    let mut four = one.clone();
                    let mut open1 = open0.clone();
                    let mut open4 = open0.clone();
                    let mut dev = if gpu {
                        let mut d = GpuCompLevel::new(0, one.n_patches(), layout).expect("GPU level");
                        d.upload_from(&one).expect("upload");
                        let o = GpuCompOpen::new(&mut d, &open1).expect("GPU open");
                        Some((d, o, one.clone()))
                    } else {
                        None
                    };
                    let (mut threads_ok, mut gpu_ok) = (true, true);
                    for _ in 0..steps {
                        open1.step(&mut one, &kp, &op, 1).expect("CPU step");
                        open4.step(&mut four, &kp, &op, 4).expect("CPU step, 4 threads");
                        threads_ok &= same_level_bits(&one, &four) && same_nt_bits(&one, &four);
                        if let Some((d, o, host)) = dev.as_mut() {
                            o.step(d, &kp, &op).expect("GPU step");
                            d.download_into(host).expect("download");
                            gpu_ok &= same_level_bits(&one, host) && same_nt_bits(&one, host);
                        }
                    }
                    let range = one.range_record();
                    let (last, spread) = nt_profile(&one, &bx);
                    let rel: Vec<f64> = last.iter().map(|v| v / far_nt).collect();
                    let (lo, hi) = rel.iter().fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
                    // what the flow should have done with nu~
                    let (flow_ok, note) = match what {
                        "free stream" => {
                            let off = rel.iter().fold(0.0f64, |m, v| m.max((v - 1.0).abs()));
                            (off < 1e-12 && spread < 1e-12 * far_nt, format!("largest |nu~ / free - 1| {off:.2e}"))
                        }
                        "a layer leaves" => {
                            // the layer's centre has gone 48 cells from x = 24: 24 cells past
                            // the face it leaves by
                            let left = hi - 1.0;
                            let up = rel[..16].iter().fold(0.0f64, |m, v| m.max((v - 1.0).abs()));
                            (
                                left < 0.02 * 5.0 && lo > 1.0 - 1e-6 && up < 1e-6,
                                format!("largest excess left {left:.3e} of 5, lowest {:.3e} below free, first 16 cells off by {up:.2e}", 1.0 - lo),
                            )
                        }
                        _ => {
                            // the front has gone 20 cells
                            let behind = rel[..6].iter().fold(0.0f64, |m, v| m.max((v - 1.0).abs()));
                            let ahead = rel[36..].iter().fold(0.0f64, |m, v| m.max((v - 10.0).abs()));
                            let half = rel.iter().position(|v| *v > 5.5).unwrap_or(n[0]);
                            (
                                behind < 0.05 && ahead < 0.1 && (16..=24).contains(&half) && lo > 1.0 - 1e-6 && hi < 10.0 + 1e-6,
                                format!("first 6 cells off by {behind:.2e}, cells from 36 off by {ahead:.2e} of 10, half value at x = {half}"),
                            )
                        }
                    };
                    let line = format!(
                        "{duct}, {} [{layout:?}], {what} ({steps} steps): 4 threads {}, GPU {}, range record {range:#x}, \
                         nu~ / free from {:.6} to {:.6} (start {:.6} to {:.6}), spread over y and z {:.1e}; {note}",
                        if int { "int64" } else { "fp64" },
                        if threads_ok { "same bits" } else { "DIFFER" },
                        if dev.is_none() { "skipped" } else if gpu_ok { "same bits" } else { "DIFFERS" },
                        lo,
                        hi,
                        first.iter().fold(f64::MAX, |a, v| a.min(*v)) / far_nt,
                        first.iter().fold(f64::MIN, |a, v| a.max(*v)) / far_nt,
                        spread / far_nt,
                    );
                    println!("{line}");
                    report.push_str(&line);
                    report.push('\n');
                    if what == "the free stream enters" && layout == CompLayout::TwoBuffers {
                        let row: Vec<String> = rel.iter().step_by(4).map(|v| format!("{v:.3}")).collect();
                        report.push_str(&format!("  nu~ / free at x = 0, 4, ...: {}\n", row.join(" ")));
                    }
                    if !threads_ok || !gpu_ok || range != 0 || !flow_ok || spread > 1e-9 * far_nt {
                        failures.push(format!("{duct}, {storage:?} [{layout:?}], {what}"));
                    }
                }
            }
        }
    }
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/wall/k4_sa_open.txt");
    if let Err(e) = std::fs::write(path, &report) {
        println!("could not write {path}: {e}");
    }
    assert!(failures.is_empty(), "failing cases: {failures:?}");
}

// ------------------------------------------------- the k-omega SST model at open faces

/// The stream of the tests of the k-omega SST model: `k` and `omega` that the fixed-point
/// advection of the integer path holds without rounding (eight times `k` and `omega` over 4096
/// are powers of two), so that the free stream can be held to 1e-12 on both paths. `k / omega`
/// is about the viscosity, and `omega` is so small that `k` hardly decays within a test.
const SST_K: f64 = 1.0 / (1u64 << 27) as f64;
const SST_OMEGA: f64 = 1.0 / (1u64 << 17) as f64;

/// The largest `|omega / stream - 1|` over the box cells of `level`.
fn omega_off(level: &CompLevel, bx: &PaddedBox) -> f64 {
    let fields = level.sst_fields().expect("omega");
    let n = SA_N;
    let mut off = 0.0f64;
    for x in 0..n[0] {
        for y in 0..n[1] {
            for z in 0..n[2] {
                let (p, c) = bx.locate([x as i64, y as i64, z as i64]).expect("box cell");
                let w = fields[(2 * p + lbm_kernels::comp::SST_OMEGA) * PATCH_CELLS + c];
                off = off.max((w / SST_OMEGA - 1.0).abs());
            }
        }
    }
    off
}

fn same_sst_bits(a: &CompLevel, b: &CompLevel) -> bool {
    let (x, y) = (a.sst_fields().expect("omega"), b.sst_fields().expect("omega"));
    same_nt_bits(a, b) && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
}

/// `docs/spec/turbulence.md` 14.6: the k-omega SST model in boxes with open faces, checked as
/// the Spalart-Allmaras model above. The kernels are checked against each other (one thread,
/// four threads and the GPU give the same bits of `k`, `omega` and `S F2` after every step, in
/// fp64 and on the integer path, on two F buffers and on one) and against what the model does
/// in uniform flow, far from walls (no production; the sustaining terms hold the stream):
///
/// - the stream's `k` and `omega` stay;
/// - a layer of larger `k` is carried out through the face the fluid leaves by, and the
///   stream's value stays where the fluid enters;
/// - with ten times the stream's `k` in the box, the stream's value enters behind a front that
///   moves with the flow, and the cells before the front keep their value (but for the decay
///   toward the stream's, which is small in the time of the test);
/// - `omega` stays the stream's in all three.
#[test]
fn the_sst_model_at_open_faces_agrees_on_cpu_and_gpu_and_follows_the_flow() {
    let gpu = gpu_available();
    let par = CompParams::air(1e-3, 0.6);
    let n = SA_N;
    // name, k / stream value at the centre x of a cell, steps
    type Start = (&'static str, fn(f64) -> f64, usize);
    let starts: [Start; 3] = [
        ("free stream", |_| 1.0, 60),
        ("a layer leaves", |x| 1.0 + 5.0 * (-(x - 24.0) * (x - 24.0) / 18.0).exp(), 480),
        ("the free stream enters", |_| 10.0, 200),
    ];
    let mut failures = Vec::new();
    let mut report = String::new();
    for (duct, faces) in sa_ducts() {
        let case = Case {
            name: duct,
            par,
            force: ForceStep::NONE,
            n,
            faces,
            absorbing: Vec::new(),
            absorb_target: (1.0, SA_FLOW, 1.0),
            matched: Vec::new(),
            match_target: (1.0, SA_FLOW, 1.0),
            u0: SA_FLOW,
            theta0: 1.0,
            steps: 0,
        };
        let mut sim = CompSim::with_faces(n[0], n[1], n[2], par, faces);
        sim.set_state(|_, _, _| (1.0, SA_FLOW, 1.0));
        let (bx, tables, op) = case.kernel();
        let open0 = CompOpen::new(tables);
        for (storage, int) in [(Storage::Fp64, false), (Storage::Fx64 { frac: 60 }, true)] {
            let mut kp = kernel_params_force(&par, ForceStep::NONE, true, storage);
            if int {
                kp = kp.with_int_arithmetic();
            }
            kp.sa = lbm_kernels::comp::SA_SST;
            kp.sa_scale = 1.0;
            kp.sst_k = SST_K;
            kp.sst_omega = SST_OMEGA;
            kp.sst_cd = 1.0e-20;
            for layout in LAYOUTS {
                for (what, start, steps) in starts {
                    let mut one = level_from(&sim, &bx, storage, layout);
                    let cells = one.n_patches() * PATCH_CELLS;
                    let mut k = vec![SST_K; cells];
                    for x in 0..n[0] {
                        for y in 0..n[1] {
                            for z in 0..n[2] {
                                let (p, c) = bx.locate([x as i64, y as i64, z as i64]).expect("box cell");
                                k[p * PATCH_CELLS + c] = SST_K * start(x as f64 + 0.5);
                            }
                        }
                    }
                    // omega of the stream and S F2 = 0 in every cell; no wall: at this distance
                    // the wall terms of the model are zero
                    let mut fields = vec![0.0; 2 * cells];
                    for p in 0..one.n_patches() {
                        let row = (2 * p + lbm_kernels::comp::SST_OMEGA) * PATCH_CELLS;
                        fields[row..row + PATCH_CELLS].fill(SST_OMEGA);
                    }
                    one.set_sa(Some((k, vec![1.0e30f32; cells]))).expect("model fields");
                    one.set_sst(Some(fields)).expect("fields of the SST model");
                    let (first, _) = nt_profile(&one, &bx);
                    let mut four = one.clone();
                    let mut open1 = open0.clone();
                    let mut open4 = open0.clone();
                    let mut dev = if gpu {
                        let mut d = GpuCompLevel::new(0, one.n_patches(), layout).expect("GPU level");
                        d.upload_from(&one).expect("upload");
                        let o = GpuCompOpen::new(&mut d, &open1).expect("GPU open");
                        Some((d, o, one.clone()))
                    } else {
                        None
                    };
                    let (mut threads_ok, mut gpu_ok) = (true, true);
                    for _ in 0..steps {
                        open1.step(&mut one, &kp, &op, 1).expect("CPU step");
                        open4.step(&mut four, &kp, &op, 4).expect("CPU step, 4 threads");
                        threads_ok &= same_level_bits(&one, &four) && same_sst_bits(&one, &four);
                        if let Some((d, o, host)) = dev.as_mut() {
                            o.step(d, &kp, &op).expect("GPU step");
                            d.download_into(host).expect("download");
                            gpu_ok &= same_level_bits(&one, host) && same_sst_bits(&one, host);
                        }
                    }
                    let range = one.range_record();
                    let (last, spread) = nt_profile(&one, &bx);
                    let w_off = omega_off(&one, &bx);
                    let rel: Vec<f64> = last.iter().map(|v| v / SST_K).collect();
                    let (lo, hi) = rel.iter().fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
                    // what the flow should have done with k
                    let (flow_ok, note) = match what {
                        "free stream" => {
                            let off = rel.iter().fold(0.0f64, |m, v| m.max((v - 1.0).abs()));
                            (off < 1e-12 && spread < 1e-12 * SST_K, format!("largest |k / stream - 1| {off:.2e}"))
                        }
                        "a layer leaves" => {
                            // the layer's centre has gone 48 cells from x = 24: 24 cells past
                            // the face it leaves by
                            let left = hi - 1.0;
                            let up = rel[..16].iter().fold(0.0f64, |m, v| m.max((v - 1.0).abs()));
                            (
                                left < 0.02 * 5.0 && lo > 1.0 - 1e-6 && up < 1e-6,
                                format!(
                                    "largest excess left {left:.3e} of 5, lowest {:.3e} below the stream, first 16 cells off by {up:.2e}",
                                    1.0 - lo
                                ),
                            )
                        }
                        _ => {
                            // the front has gone 20 cells
                            let behind = rel[..6].iter().fold(0.0f64, |m, v| m.max((v - 1.0).abs()));
                            let ahead = rel[36..].iter().fold(0.0f64, |m, v| m.max((v - 10.0).abs()));
                            let half = rel.iter().position(|v| *v > 5.5).unwrap_or(n[0]);
                            (
                                behind < 0.05 && ahead < 0.1 && (16..=24).contains(&half) && lo > 1.0 - 1e-6 && hi < 10.0 + 1e-6,
                                format!(
                                    "first 6 cells off by {behind:.2e}, cells from 36 off by {ahead:.2e} of 10, half value at x = {half}"
                                ),
                            )
                        }
                    };
                    let line = format!(
                        "{duct}, {} [{layout:?}], {what} ({steps} steps): 4 threads {}, GPU {}, range record {range:#x}, \
                         k / stream from {:.6} to {:.6} (start {:.6} to {:.6}), spread over y and z {:.1e}, \
                         largest |omega / stream - 1| {w_off:.1e}; {note}",
                        if int { "int64" } else { "fp64" },
                        if threads_ok { "same bits" } else { "DIFFER" },
                        if dev.is_none() { "skipped" } else if gpu_ok { "same bits" } else { "DIFFERS" },
                        lo,
                        hi,
                        first.iter().fold(f64::MAX, |a, v| a.min(*v)) / SST_K,
                        first.iter().fold(f64::MIN, |a, v| a.max(*v)) / SST_K,
                        spread / SST_K,
                    );
                    println!("{line}");
                    report.push_str(&line);
                    report.push('\n');
                    if what == "the free stream enters" && layout == CompLayout::TwoBuffers {
                        let row: Vec<String> = rel.iter().step_by(4).map(|v| format!("{v:.3}")).collect();
                        report.push_str(&format!("  k / stream at x = 0, 4, ...: {}\n", row.join(" ")));
                    }
                    let fields_ok = range == 0 && flow_ok && spread <= 1e-9 * SST_K && w_off < 1e-12;
                    if !threads_ok || !gpu_ok || !fields_ok {
                        failures.push(format!("{duct}, {storage:?} [{layout:?}], {what}"));
                    }
                }
            }
        }
    }
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/wall/s4_sst_open.txt");
    if let Err(e) = std::fs::write(path, &report) {
        println!("could not write {path}: {e}");
    }
    assert!(failures.is_empty(), "failing cases: {failures:?}");
}
