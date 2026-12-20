//! The C++ integer path (`lbm/comp_int.h`, `docs/spec/compressible.md` 17) against this
//! crate: the macroscopic pass, the collision and the carried flux sum of single cells give
//! the bits of `lbm_comp::int`; whole periodic boxes give the same bits on the CPU with any
//! number of threads and on the GPU, with two F buffers and in the AA pattern, and stay at
//! rounding distance from the fp64 reference `CompSim`.
//!
//! `cargo test -p lbm-comp --release --test kernels_int -- --ignored int_throughput` measures
//! the speed of the integer path against the fp64 kernels.

mod support;

use lbm_comp::force::forced;
use lbm_comp::int::{
    self, CellScalars, FaceScalars, IntConsts, IntForce, IntGrad, coefficients, fix, to_f64,
};
use lbm_comp::{CompParams, CompSim, DefectScheme, ENERGY_NONE, ForceStep, ViscLaw, equilibrium};
use lbm_core::{C, PATCH_CELLS, Q};
use lbm_kernels::comp::int::{IntFace, IntScalars};
use lbm_kernels::comp::{self, CompLayout, CompLevel, GpuCompLevel};
use lbm_kernels::{Storage, UniformBox};
use lbm_ref::Lattice;
use support::{
    Rng, box_origins, force_cases, force_step, gpu_available, kernel_params, kernel_params_force,
    random_centre,
};

const INT_SLOTS: Storage = Storage::Fx64 { frac: 60 };

/// A value on the grid of `2^-60` near `x`.
fn grid(x: f64) -> i64 {
    fix(x).expect("inside the range")
}

/// The kernel parameters of the integer path for `par` with the body force step `force`.
fn int_params(par: &CompParams, force: ForceStep, use_grad: bool) -> comp::CompParams {
    kernel_params_force(par, force, use_grad, INT_SLOTS).with_int_arithmetic()
}

/// Setups of the single-cell comparison: viscosity laws, WALE on and off, omega2 given.
fn setups() -> Vec<(&'static str, CompParams)> {
    let air = CompParams::air(1.255e-4, 0.6);
    let mut viscous = CompParams::air(0.05, 1.0);
    viscous.base.c_wale = 0.0;
    let mut given = CompParams::air(1e-3, 0.6);
    given.base.omega2 = Some(1.2);
    let mut suth = CompParams::air(1e-3, 0.6);
    suth.gamma = 4.0 / 3.0;
    suth.visc = ViscLaw::Sutherland { theta_ref: 0.6, s: 0.38 };
    vec![
        ("air, nu 1.255e-4, WALE", air),
        ("air, nu 0.05, no WALE", viscous),
        ("air, nu 1e-3, omega2 1.2", given),
        ("gamma 4/3, Sutherland", suth),
    ]
}

/// Stored deviations near the theta equilibrium of a random state, 60 bits; sometimes far
/// outside the range, to compare the range bits too.
fn random_df(rng: &mut Rng, lat: &Lattice<f64>, wide: bool) -> [i64; Q] {
    let s = if wide { 2.5 } else { 1.0 };
    let drho = 0.3 * s * rng.next();
    let u = [0, 1, 2].map(|_| 0.35 * s * rng.next());
    let theta = 0.6 + 0.3 * rng.next();
    let eq = equilibrium(lat, 1.0 + drho, &u, theta);
    let mut df = [0i64; Q];
    for q in 0..Q {
        df[q] = grid(eq[q] + 0.05 * s * lat.w[q] * rng.next());
    }
    df
}

#[test]
fn single_cells_are_bit_identical_to_lbm_comp_int() {
    let k = IntConsts::new();
    let lat = Lattice::<f64>::new();
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let forces = force_cases();
    for (name, par) in setups() {
        let (mut flagged, mut cells) = (0, 0);
        for i in 0..3000 {
            let wide = i % 10 == 0;
            let use_grad = i % 4 != 0;
            // every kind of force, at levels 0 to 2, at a cell centre (force.md F-T2); the
            // force values of the cell are those of the fp64 maps, rounded to 2^-60 once
            let (fname, now, prev) = &forces[i % forces.len()];
            let step = force_step(now, prev, i % 3);
            let x = random_centre(&mut rng);
            let force = IntForce::of(&step, x);
            let kp = int_params(&par, step, use_grad);
            let df = random_df(&mut rng, &lat, wide);

            // macroscopic pass, from E and from A
            let e = if i % 2 == 0 {
                ENERGY_NONE
            } else {
                grid(0.5 + 0.2 * rng.next())
            };
            let a = 0.6 + 0.2 * rng.next();
            let r = int::macros(&df, &force, e, a, &par, &k);
            let c = comp::int::macro_cell_at(&kp, &df, e, a, &x).expect("macro cell");
            assert_eq!((c.drho, c.u, c.e), (r.drho, r.u, r.e), "{name}, {fname}: macro integers");
            let fb = |v: f64| v.to_bits();
            assert_eq!(
                [c.drho_f, c.u_f[0], c.u_f[1], c.u_f[2], c.theta, c.a, c.rpow].map(fb),
                [r.drho_f, r.u_f[0], r.u_f[1], r.u_f[2], r.theta, r.a, r.rpow].map(fb),
                "{name}: macro fp64 values"
            );
            assert_eq!(c.range, u32::from(r.range), "{name}: macro range bits");

            // collision
            let mut g = [[0i64; 3]; 3];
            for row in g.iter_mut() {
                for v in row.iter_mut() {
                    *v = grid(0.03 * rng.next());
                }
            }
            let gf = g.map(|row| row.map(to_f64));
            let s = CellScalars {
                theta: r.theta,
                nu: par.base.nu * (1.0 + 0.1 * rng.next()),
                nu_t: if use_grad { 1e-4 * (rng.next() + 1.0) } else { 0.0 },
                zeta_a: if rng.next() > 0.0 { 0.05 * (rng.next() + 1.0) } else { 0.0 },
                sigma: (0.6 + 0.4 * rng.next()).min(1.0),
                source: [0, 1, 2].map(|_| 0.01 * rng.next()),
                trace: if use_grad { gf[0][0] + gf[1][1] + gf[2][2] } else { 0.0 },
            };
            let (coef, bits) = coefficients(&par, &s, &k);
            let grad = IntGrad { u: g, rho: [0; 3] };
            let out = int::collide(&df, &force, use_grad.then_some(&grad), &coef, &k);
            let flat: [i64; 9] = std::array::from_fn(|n| g[n / 3][n % 3]);
            let cs = IntScalars {
                theta: s.theta,
                nu: s.nu,
                nu_t: s.nu_t,
                zeta_a: s.zeta_a,
                sigma: s.sigma,
                source: s.source,
                trace: s.trace,
            };
            let (cf, crange, cwork) =
                comp::int::collide_cell_at(&kp, &df, &cs, use_grad.then_some(&flat), &x)
                    .expect("collide");
            assert_eq!(cf, out.f, "{name}, {fname}: post-collision values (case {i})");
            assert_eq!(crange, u32::from(bits | out.range), "{name}, {fname}: collision range bits");
            assert_eq!(cwork, out.work_e, "{name}, {fname}: work of the force (case {i})");
            if crange != 0 || c.range != 0 {
                flagged += 1;
            }
            cells += 1;
        }
        println!("{name:<28} {cells} cells bit-identical (macro, collision), {flagged} with range bits");
    }

    // the carried sum of a face
    let par = CompParams::air(1.255e-4, 0.6);
    let kp = int_params(&par, ForceStep::NONE, true);
    let mut none = 0;
    for i in 0..2000 {
        let axis = i % 3;
        let mut post = [0i64; Q * Q];
        let mut a_x = [0.0f64; Q * Q];
        for q in 0..Q {
            for o in 0..Q {
                post[Q * q + o] = grid(0.05 * lat.w[q] * rng.next());
                a_x[Q * q + o] = 0.6 + 0.4 * rng.next();
            }
        }
        // a few faces with an entropy variable that cannot be represented
        if i % 97 == 0 {
            a_x.iter_mut().for_each(|v| *v = f64::NAN);
        }
        let face = FaceScalars {
            a: 0.2 + 0.1 * rng.next(),
            c: 0.8 + 0.1 * rng.next(),
            u: [0, 1, 2].map(|_| 0.5 * rng.next()),
        };
        let r = int::carried(axis, &face, &k, |q, back| {
            let o = ((back[0] + 1) + 3 * (back[1] + 1) + 9 * (back[2] + 1)) as usize;
            (post[Q * q + o], a_x[Q * q + o])
        });
        let cface = IntFace { a: face.a, c: face.c, u: face.u };
        let c = comp::int::carried(&kp, axis, &cface, &post, &a_x).expect("carried");
        assert_eq!(c, r, "carried sum, face {i}");
        none += usize::from(c.is_none());
    }
    println!("carried sum: 2000 faces bit-identical ({none} not representable)");

    // a field at the departure point, with departures beyond the bracket too
    for i in 0..3000 {
        let speed = if i % 5 == 0 { 1.4 } else { 0.6 };
        let u = [0, 1, 2].map(|_| grid(speed * rng.next()));
        let mut g = IntGrad::default();
        g.u.iter_mut().flatten().for_each(|v| *v = grid(0.05 * rng.next()));
        let flat: [i64; 9] = std::array::from_fn(|n| g.u[n / 3][n % 3]);
        let nodes: [i64; 125] = std::array::from_fn(|_| grid(0.7 + 0.4 * rng.next()));
        let (second, clip) = (i % 3 != 0, i % 2 == 0);
        let d = int::departure(&u, second.then_some(&g));
        let r = int::advect(&d, clip, &k, |o| nodes[((o[0] + 2) + 5 * (o[1] + 2) + 25 * (o[2] + 2)) as usize]);
        let c = comp::int::advect(&u, second.then_some(&flat), &nodes, clip).expect("advect");
        assert_eq!(c, r, "advection, case {i}");
    }
    println!("advection: 3000 departure points bit-identical");
}

/// One periodic-box case of the integer path.
struct BoxCase {
    name: &'static str,
    par: CompParams,
    force: ForceStep,
    use_grad: bool,
    speed: f64,
    theta0: f64,
    steps: usize,
    /// The fp64 reference stays inside the working range (fixedpoint.md section 9): the
    /// range record must stay zero. Otherwise it must not.
    in_range: bool,
}

fn box_cases() -> Vec<BoxCase> {
    let air = CompParams::air(1e-3, 0.6);
    let mut suth = air;
    suth.gamma = 4.0 / 3.0;
    suth.visc = ViscLaw::Sutherland { theta_ref: 1.0, s: 0.4 };
    suth.defect = DefectScheme::Central;
    let mut kin = air;
    kin.visc = ViscLaw::Kinematic;
    vec![
        BoxCase { name: "air", par: air, force: ForceStep::NONE, use_grad: true, speed: 0.25, theta0: 1.0, steps: 12, in_range: true },
        BoxCase {
            name: "gamma 4/3, Sutherland, central defect, body force",
            par: suth,
            force: ForceStep::uniform([2e-5, -1e-5, 5e-6], [2e-5, -1e-5, 5e-6]),
            use_grad: true,
            speed: 0.2,
            theta0: 1.0,
            steps: 12,
            in_range: true,
        },
        // the fastest smooth flow of this box that stays inside the range: |drho| reaches
        // 0.585 (R1 5/8), |N| 0.211 (R3 1/4), the stored values 0.65 of the R5 limit
        BoxCase {
            name: "faster flow, |u| 0.32",
            par: air,
            force: ForceStep::NONE,
            use_grad: true,
            speed: 0.3,
            theta0: 1.0,
            steps: 12,
            in_range: true,
        },
        // a hot gas: the equilibrium at theta 1.3 moves the stored values past R5 (1.14 times
        // the limit at the start); R5 holds the equilibrium of theta 0.5 to 0.6 (fixedpoint.md 9)
        BoxCase {
            name: "hot gas, theta 1.3 (outside the range)",
            par: air,
            force: ForceStep::NONE,
            use_grad: true,
            speed: 0.35,
            theta0: 1.3,
            steps: 8,
            in_range: false,
        },
        // the fast-flow box of tests/kernels.rs: the fp64 reference itself leaves the range
        // (|N| 0.43 and stored values 1.1 times the R5 limit after one step, |drho| 0.74
        // after three)
        BoxCase {
            name: "fast flow of tests/kernels.rs (outside the range)",
            par: air,
            force: ForceStep::NONE,
            use_grad: true,
            speed: 0.45,
            theta0: 0.7,
            steps: 8,
            in_range: false,
        },
        BoxCase { name: "air without gradients", par: kin, force: ForceStep::NONE, use_grad: false, speed: 0.12, theta0: 1.0, steps: 12, in_range: true },
        // force.md F-T2: a position field and a rotating frame whose rate changes
        BoxCase {
            name: "air, position field",
            par: air,
            force: force_step(&force_cases()[3].1, &force_cases()[3].2, 0),
            use_grad: true,
            speed: 0.2,
            theta0: 1.0,
            steps: 12,
            in_range: true,
        },
        BoxCase {
            name: "air, rotating frame",
            par: air,
            force: force_step(&force_cases()[4].1, &force_cases()[4].2, 0),
            use_grad: true,
            speed: 0.2,
            theta0: 1.0,
            steps: 12,
            in_range: true,
        },
    ]
}

/// The smooth periodic state of `tests/kernels.rs`.
fn initial_state(n: [usize; 3], speed: f64, theta0: f64) -> impl Fn(usize, usize, usize) -> (f64, [f64; 3], f64) + Sync {
    let tau = std::f64::consts::TAU;
    move |x, y, z| {
        let (sx, sy, sz) = (
            tau * x as f64 / n[0] as f64,
            tau * y as f64 / n[1] as f64,
            tau * z as f64 / n[2] as f64,
        );
        let rho = 1.0 + 0.05 * (sx + 0.3).sin() + 0.03 * sy.cos();
        let u = [
            speed * sx.sin() + 0.02 * sz.cos(),
            0.2 * speed * (sy + sx).sin(),
            0.16 * speed * (sz + sy).cos(),
        ];
        let theta = theta0 * (1.0 + 0.15 * (sx - sy).cos() + 0.05 * sz.sin());
        (rho, u, theta)
    }
}

const NP: [usize; 3] = [3, 2, 2];
const LAYOUTS: [CompLayout; 2] = [CompLayout::TwoBuffers, CompLayout::Aa];

fn level_from(sim: &CompSim, layout: CompLayout) -> (CompLevel, UniformBox) {
    let (mut level, ub) = CompLevel::periodic_box(NP, INT_SLOTS, layout, true).expect("box");
    // the patch origins the body force reads with LBM_FORCE_FIELD (force.md 2.4)
    level
        .set_origin(Some(box_origins(ub.n_patches(), |p| ub.position(p, 0))))
        .expect("origins");
    let n = sim.dims();
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let i = sim.index(x, y, z);
                let (p, c) = ub.locate([x, y, z]);
                level.set_df(p, c, &sim.populations()[i]);
                level.a_mut()[p * PATCH_CELLS + c] = sim.entropy()[i];
                level.e_mut()[p * PATCH_CELLS + c] = sim.stored_energy()[i];
            }
        }
    }
    (level, ub)
}

fn same(a: &CompLevel, b: &CompLevel) -> bool {
    a.odd() == b.odd()
        && a.f_src_bits() == b.f_src_bits()
        && a.a().iter().zip(b.a()).all(|(x, y)| x.to_bits() == y.to_bits())
        && a.e() == b.e()
}

#[test]
fn boxes_agree_on_cpu_and_gpu_and_follow_the_fp64_reference() {
    let gpu = gpu_available();
    for case in box_cases() {
        let n = NP.map(|p| p * 4);
        let mut sim = CompSim::new(n[0], n[1], n[2], case.par);
        sim.set_force(case.force);
        sim.set_gradient_enabled(case.use_grad);
        sim.set_state(initial_state(n, case.speed, case.theta0));
        let kp = int_params(&case.par, case.force, case.use_grad);
        let mut results = Vec::new();
        let mut records = Vec::new();
        for layout in LAYOUTS {
            let (mut one, ub) = level_from(&sim, layout);
            let start = one.clone();
            let mut four = one.clone();
            let mut host = one.clone();
            let mut dev = if gpu {
                let mut d = GpuCompLevel::new(0, one.n_patches(), layout).expect("GPU level");
                d.upload_from(&one).expect("upload");
                Some(d)
            } else {
                None
            };
            for _ in 0..case.steps {
                one.step(&kp, 1).expect("CPU step");
                four.step(&kp, 4).expect("CPU step, 4 threads");
            }
            let record = one.range_record();
            assert_eq!(record == 0, case.in_range, "{} ({layout:?}): range record {record:#x}", case.name);
            assert_eq!(four.range_record(), record, "{} ({layout:?}): range record", case.name);
            if let Some(d) = dev.as_mut() {
                d.step(&kp, case.steps as u64).expect("GPU steps");
                d.download_into(&mut host).expect("download");
                assert_eq!(d.range_record().expect("range"), record, "{}: GPU range record", case.name);
            }
            records.push(record);
            assert!(same(&one, &four), "{} ({layout:?}): CPU 1 vs 4 threads", case.name);
            if gpu {
                assert!(same(&one, &host), "{} ({layout:?}): CPU vs GPU", case.name);
            }
            results.push((one, ub, start));
        }
        for _ in 0..case.steps {
            sim.step();
        }
        let (two, ub, start) = &results[0];
        let (aa, _, _) = &results[1];
        let (mut worst_f, mut worst_a, mut worst_e) = (0.0f64, 0.0f64, 0u64);
        let mut layout_diff = 0usize;
        for z in 0..n[2] {
            for y in 0..n[1] {
                for x in 0..n[0] {
                    let i = sim.index(x, y, z);
                    let (p, c) = ub.locate([x, y, z]);
                    let kf = two.df(p, c);
                    let af = aa.df(p, c);
                    let rf = &sim.populations()[i];
                    for q in 0..Q {
                        worst_f = worst_f.max((kf[q] - rf[q]).abs());
                        layout_diff += usize::from(kf[q].to_bits() != af[q].to_bits());
                    }
                    let ic = p * PATCH_CELLS + c;
                    worst_a = worst_a.max((two.a()[ic] - sim.entropy()[i]).abs());
                    worst_e = worst_e.max(two.e()[ic].abs_diff(sim.stored_energy()[i]));
                }
            }
        }
        layout_diff += two.a().iter().zip(aa.a()).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        layout_diff += two.e().iter().zip(aa.e()).filter(|(x, y)| x != y).count();
        // exact conservation of the integer path: mass and momentum sums of the slots
        let sums = |l: &CompLevel| {
            let bits = l.f_src_bits();
            let mut m = 0i64;
            let mut j = [0i64; 3];
            for (s, &b) in bits.iter().enumerate() {
                let v = b as i64;
                let q = (s / PATCH_CELLS) % Q;
                m = m.wrapping_add(v);
                for a in 0..3 {
                    j[a] = j[a].wrapping_add(i64::from(C[q][a]) * v);
                }
            }
            (m, j)
        };
        println!(
            "{}: integer path, {} steps: CPU 1 = 4 threads{} in both layouts, two buffers = AA \
             ({layout_diff} differing), range record {:#x}; against fp64 CompSim max |df| \
             {worst_f:.2e}, |A| {worst_a:.2e}, |E| {worst_e} x 2^-60 ({:.2e})",
            case.name,
            case.steps,
            if gpu { " = GPU" } else { "" },
            records[0],
            worst_e as f64 * to_f64(1)
        );
        assert_eq!(layout_diff, 0, "{}: two buffers vs AA", case.name);
        if !case.in_range {
            continue;
        }
        assert!(worst_f < 1e-12, "{}: integer path drifted from the fp64 reference", case.name);
        assert!(worst_a < 1e-11, "{}: A drifted from the fp64 reference", case.name);
        assert!(worst_e as f64 * to_f64(1) < 1e-11, "{}: E drifted from the fp64 reference", case.name);
        if !forced(&case.force) {
            // no body force: mass and momentum of the slots are those of the start, exactly
            assert_eq!(sums(start), sums(two), "{}: exact conservation", case.name);
        }
    }
}

/// Speed of the integer path against the fp64 kernels on the 128^3 box of `tests/kernels.rs`
/// (`--ignored int_throughput`).
#[test]
#[ignore = "speed measurement"]
fn int_throughput() {
    if !gpu_available() {
        println!("no GPU");
        return;
    }
    let par = CompParams::air(1.255e-4, 0.6);
    let np = [32usize, 32, 32];
    let n = np.map(|p| p * 4);
    let cells = (n[0] * n[1] * n[2]) as f64;
    let lat = Lattice::<f64>::new();
    // speed 0.3 of tests/kernels.rs compresses the box past R1 and R5 after 20 steps, in the
    // fp64 arithmetic too (`diagnose_speed_box`); 0.2 stays inside for the 22 steps
    let state = initial_state(n, 0.2, 0.6);
    println!("GPU, periodic box {}x{}x{}, air, nu 1.255e-4, speed 0.2, theta0 0.6, AA:", n[0], n[1], n[2]);
    for (label, storage, int_path) in [("fp64 slots", Storage::Fp64, false), ("fx64 slots, fp64", INT_SLOTS, false), ("integer path", INT_SLOTS, true)] {
        let mut kp = kernel_params(&par, [0.0; 3], true, storage);
        if int_path {
            kp = kp.with_int_arithmetic();
        }
        let (mut level, ub) = CompLevel::periodic_box(np, storage, CompLayout::Aa, true).expect("box");
        for z in 0..n[2] {
            for y in 0..n[1] {
                for x in 0..n[0] {
                    let (rho, u, theta) = state(x, y, z);
                    let (p, c) = ub.locate([x, y, z]);
                    level.set_df(p, c, &equilibrium(&lat, rho, &u, theta));
                    level.a_mut()[p * PATCH_CELLS + c] = theta / lbm_comp::thermo::rho_pow(rho, par.gamma);
                }
            }
        }
        let mut d = GpuCompLevel::new(0, level.n_patches(), CompLayout::Aa).expect("GPU level");
        d.upload_from(&level).expect("upload");
        d.step(&kp, 2).expect("warm-up");
        let steps = 20;
        d.timer_start().expect("timer");
        d.step(&kp, steps).expect("steps");
        let s = d.timer_stop().expect("timer");
        // the record of the 22 steps; the repeated passes below are not steps of the flow
        let stepped = d.range_record().expect("range");
        let reps = 10;
        let mut ms = [0.0f64; 4];
        for (k, t) in ms.iter_mut().enumerate() {
            d.timer_start().expect("timer");
            for _ in 0..reps {
                match k {
                    0 => d.macro_pass(&kp, true),
                    1 => d.collide_pass(&kp),
                    2 => d.flux_pass(&kp),
                    _ => d.energy_pass(&kp),
                }
                .expect("pass");
            }
            *t = d.timer_stop().expect("timer") * 1e3 / reps as f64;
        }
        println!(
            "  {label:<18} {:5.0} MLUPS ({:.2} ms/step; macro {:.2}, collide {:.2}, flux {:.2}, energy {:.2} ms), range record after the steps {stepped:#x}",
            cells * steps as f64 / s / 1e6,
            s * 1e3 / steps as f64,
            ms[0],
            ms[1],
            ms[2],
            ms[3],
        );
    }
}

/// Where the range record of each box comes from: the record after each step and the largest
/// values of the range quantities in the fp64 reference (`--ignored diagnose`).
#[test]
#[ignore = "diagnosis"]
fn diagnose_box_ranges() {
    for case in box_cases() {
        println!("{}:", case.name);
        let par = case.par;
        let n = NP.map(|p| p * 4);
        let mut sim = CompSim::new(n[0], n[1], n[2], par);
        sim.set_force(case.force);
        sim.set_gradient_enabled(case.use_grad);
        sim.set_state(initial_state(n, case.speed, case.theta0));
        let kp = int_params(&par, case.force, case.use_grad);
        let (mut level, _ub) = level_from(&sim, CompLayout::TwoBuffers);
        let gb = par.bulk_factor();
        for step in 0..case.steps {
            // quantities of R4 in the reference state before the step
            let mac = sim.macroscopic();
            let diag = sim.diagnostics().to_vec();
            let (mut nu_max, mut cb_max, mut cbt_max, mut zeta_max, mut drho_max, mut u_max) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let (mut n_max, mut r5_max) = (0.0f64, 0.0f64);
            for i in 0..sim.cells() {
                let m = mac[i];
                let rho = 1.0 + m[0];
                let theta = m[lbm_comp::M_THETA];
                let g = sim.gradient(i);
                let tr = g.u[0][0] + g.u[1][1] + g.u[2][2];
                let nu = lbm_comp::kinematic_viscosity(&par, rho, theta);
                let nu_t = lbm_ref::wale(&g.u, par.base.c_wale);
                let zeta_a = diag[i].zeta_a;
                let (_w1, w2, _) = lbm_comp::rates(&par, theta, nu + nu_t, zeta_a);
                let cb = theta * gb / w2 * (2.0 / 9.0);
                nu_max = nu_max.max(nu + nu_t);
                cb_max = cb_max.max(cb);
                cbt_max = cbt_max.max((cb * tr).abs());
                zeta_max = zeta_max.max(zeta_a);
                drho_max = drho_max.max(m[0].abs());
                u_max = u_max.max(m[1].abs().max(m[2].abs()).max(m[3].abs()));
                // pre-collision non-equilibrium second moments and stored values against R3, R5
                let df = &sim.populations()[i];
                let mut j = [0.0; 3];
                let mut pab = [[0.0; 3]; 3];
                for q in 0..Q {
                    for a in 0..3 {
                        j[a] += f64::from(C[q][a]) * df[q];
                        for b in 0..3 {
                            pab[a][b] += f64::from(C[q][a] * C[q][b]) * df[q];
                        }
                    }
                    let nz = C[q].iter().filter(|&&c| c != 0).count();
                    let lim = [0.5, 0.25, 0.125, 1.0 / 32.0][nz];
                    r5_max = r5_max.max(df[q].abs() / lim);
                }
                let u = j.map(|v| v / rho);
                for a in 0..3 {
                    for b in 0..3 {
                        let d = if a == b { 1.0 / 3.0 - rho * theta / 3.0 } else { 0.0 };
                        n_max = n_max.max((pab[a][b] + d - rho * u[a] * u[b]).abs());
                    }
                }
            }
            level.clear_range_record();
            level.step(&kp, 1).expect("step");
            sim.step();
            println!(
                "step {step}: record {:#x}; reference before the step: max nu+nu_t {nu_max:.3e}, CB {cb_max:.3}, \
                 |CB trG| {cbt_max:.3}, zeta_a {zeta_max:.3}, |drho| {drho_max:.3}, |u| {u_max:.3}, |N| {n_max:.3}, df/R5 limit {r5_max:.2}",
                level.range_record()
            );
        }
    }
}

/// The range record of the speed box step by step, with the largest `|drho|` and stored value
/// over its R5 limit of the integer path and of the fp64 arithmetic on the same slots
/// (`--ignored diagnose_speed_box`).
#[test]
#[ignore = "diagnosis"]
fn diagnose_speed_box() {
    if !gpu_available() {
        println!("no GPU");
        return;
    }
    let par = CompParams::air(1.255e-4, 0.6);
    let np = [32usize, 32, 32];
    let n = np.map(|p| p * 4);
    let lat = Lattice::<f64>::new();
    let state = initial_state(n, 0.3, 0.6);
    let fp = kernel_params(&par, [0.0; 3], true, INT_SLOTS);
    let ip = fp.with_int_arithmetic();
    let (mut level, ub) = CompLevel::periodic_box(np, INT_SLOTS, CompLayout::Aa, true).expect("box");
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let (rho, u, theta) = state(x, y, z);
                let (p, c) = ub.locate([x, y, z]);
                level.set_df(p, c, &equilibrium(&lat, rho, &u, theta));
                level.a_mut()[p * PATCH_CELLS + c] = theta / lbm_comp::thermo::rho_pow(rho, par.gamma);
            }
        }
    }
    let mut dev = [fp, ip].map(|_| {
        let mut d = GpuCompLevel::new(0, level.n_patches(), CompLayout::Aa).expect("GPU level");
        d.upload_from(&level).expect("upload");
        d
    });
    let mut host = level.clone();
    let maxima = |l: &CompLevel| {
        let (mut drho, mut r5) = (0.0f64, 0.0f64);
        for z in 0..n[2] {
            for y in 0..n[1] {
                for x in 0..n[0] {
                    let (p, c) = ub.locate([x, y, z]);
                    let df = l.df(p, c);
                    drho = drho.max(df.iter().sum::<f64>().abs());
                    for q in 0..Q {
                        let nz = C[q].iter().filter(|&&v| v != 0).count();
                        r5 = r5.max(df[q].abs() / [0.5, 0.25, 0.125, 1.0 / 32.0][nz]);
                    }
                }
            }
        }
        (drho, r5)
    };
    for step in 0..22 {
        let mut line = format!("step {step}:");
        for (d, kp) in dev.iter_mut().zip([&fp, &ip]) {
            d.step(kp, 1).expect("step");
            d.download_into(&mut host).expect("download");
            let (drho, r5) = maxima(&host);
            let rec = if kp.int_arithmetic() { format!(", record {:#x}", d.range_record().unwrap()) } else { String::new() };
            line += &format!(
                "  {} |drho| {drho:.3}, stored/R5 {r5:.2}{rec}",
                if kp.int_arithmetic() { "integer" } else { "fp64" }
            );
        }
        println!("{line}");
    }
}
