//! Open boundaries of the compressible model (`docs/spec/compressible.md` section 14).

use lbm_comp::boundary::FACES;
use lbm_comp::{
    CellExtras, CompParams, CompSim, FaceKind, M_A, M_DRHO, M_THETA, RefDist, collide_at,
    entropy_of, equilibrium,
};
use lbm_core::{C, Q};
use lbm_ref::{Dd, Lattice};

const GAMMA: f64 = 1.4;

/// A deterministic pseudo-random number in `[-1, 1)` for cell `(x, y, z)` and stream `k`.
fn noise(x: usize, y: usize, z: usize, k: u64) -> f64 {
    let mut h = (x as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add((y as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f))
        .wrapping_add((z as u64).wrapping_mul(0x1656_67b1_9e37_79f9))
        .wrapping_add(k.wrapping_mul(0x27d4_eb2f_1656_67c5));
    h ^= h >> 31;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 29;
    (h >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// The populations a uniformly accelerated cell holds after the collision are
/// `rho g(u, theta)` with `u` the collision velocity (spec 14.3, `docs/spec/boundary.md`
/// validation 2 with theta; `docs/spec/force.md` [C]: with the Strang split the stored
/// distribution of a uniformly accelerated cell is the equilibrium of the velocity it carries,
/// with no force part).
#[test]
fn reference_distribution_is_the_fixed_point_of_an_accelerated_cell() {
    let lat = Lattice::<f64>::new();
    let par = CompParams::air(0.05, 0.6);
    let accel = [3e-4, -2e-4, 1e-4];
    let theta = 0.6;
    let mut f = equilibrium(&lat, 1.02, &[0.05, 0.02, -0.03], theta);
    let ex = CellExtras {
        theta,
        nu: 0.05,
        source: [0.0; 3],
        zeta_a: 0.0,
        sigma: par.base.sigma,
    };
    let mut worst = 0.0f64;
    for step in 0..200 {
        let out = collide_at(&lat, &f, &ex, None, &lbm_comp::ForceStep::uniform(accel, accel), [0.0; 3], &par);
        if step >= 150 {
            let g = RefDist::new(&out.u, theta).units();
            let rho = 1.0 + out.drho;
            for q in 0..Q {
                worst = worst.max((rho * g[q] - lat.w[q] - out.f[q]).abs());
            }
        }
        f = out.f;
    }
    // g carries mass 1 and momentum u: the momentum of the distribution is rho u
    let u = [0.04, 0.06, -0.02];
    let g = RefDist::new(&u, theta).units();
    let mut mass = 0.0;
    let mut mom = [0.0; 3];
    for q in 0..Q {
        mass += g[q];
        for a in 0..3 {
            mom[a] += g[q] * f64::from(C[q][a]);
        }
    }
    let dmom = (0..3).map(|a| (mom[a] - u[a]).abs()).fold(0.0, f64::max);
    println!(
        "accelerated cell, theta {theta}, collisions 150 to 200: max |f* - rho g| = {worst:.3e} \
         (limit 1e-15); g: mass - 1 = {:.1e}, momentum - u = {dmom:.1e}",
        mass - 1.0
    );
    assert!(worst < 1e-15);
    assert!((mass - 1.0).abs() < 1e-15 && dmom < 1e-16);
}

/// Largest change of `drho`, `u` and `theta` from the uniform state over the box.
fn drift(sim: &CompSim, rho: f64, u: [f64; 3], theta: f64) -> [f64; 3] {
    let mut d = [0.0f64; 3];
    for m in sim.macroscopic() {
        d[0] = d[0].max((m[M_DRHO] - (rho - 1.0)).abs());
        for a in 0..3 {
            d[1] = d[1].max((m[1 + a] - u[a]).abs());
        }
        d[2] = d[2].max((m[M_THETA] - theta).abs());
    }
    d
}

/// A uniform oblique flow passes every kind of face unchanged (`docs/spec/boundary.md`
/// validation 4 with the compressible state).
#[test]
fn uniform_oblique_flow_is_kept() {
    let (rho, theta) = (1.02, 0.6);
    let a = entropy_of(rho, theta, GAMMA);
    let vel = |u: [f64; 3]| FaceKind::Velocity { u, a, g_rho: 0.0 };
    let pres = FaceKind::pressure(rho, theta);
    let far = |u: [f64; 3]| FaceKind::Farfield { rho, u, theta };
    let out = FaceKind::outflow();
    let oblique = [0.08, -0.06, 0.05];
    let flat = [0.08, -0.06, 0.0];
    let cases: [(&str, [f64; 3], [FaceKind; FACES]); 4] = [
        (
            "x velocity/pressure, y farfield/outflow, z periodic",
            oblique,
            [vel(oblique), pres, far(oblique), out, FaceKind::Periodic, FaceKind::Periodic],
        ),
        (
            "x outflow/farfield, y pressure/velocity, z velocity/pressure",
            oblique,
            [out, far(oblique), pres, vel(oblique), vel(oblique), pres],
        ),
        (
            "x farfield/farfield, y outflow/outflow, z pressure/velocity",
            oblique,
            [far(oblique), far(oblique), out, out, pres, vel(oblique)],
        ),
        (
            "x velocity/outflow, y farfield/pressure, z symmetry/symmetry",
            flat,
            [vel(flat), out, far(flat), pres, FaceKind::Symmetry, FaceKind::Symmetry],
        ),
    ];
    for (name, u, faces) in cases {
        let mut sim = CompSim::with_faces(10, 9, 8, CompParams::air(1e-3, 0.6), faces);
        sim.set_state(|_, _, _| (rho, u, theta));
        sim.run(300);
        let d = drift(&sim, rho, u, theta);
        println!(
            "{name}: after 300 steps max |d drho| {:.1e}, |d u| {:.1e}, |d theta| {:.1e} (limit 2e-14)",
            d[0], d[1], d[2]
        );
        assert!(d.iter().all(|&v| v < 2e-14), "{name}");
    }
}

/// A random state in a box with velocity, pressure, farfield, outflow and symmetry faces.
fn open_box() -> CompSim {
    let (rho, theta) = (1.0, 0.6);
    let a = entropy_of(rho, theta, GAMMA);
    let u0 = [0.05, 0.01, 0.0];
    let faces = [
        FaceKind::Velocity { u: u0, a, g_rho: 0.0 },
        FaceKind::pressure(rho, theta),
        FaceKind::Farfield { rho, u: u0, theta },
        FaceKind::outflow(),
        FaceKind::Symmetry,
        FaceKind::Farfield { rho, u: u0, theta },
    ];
    let mut sim = CompSim::with_faces(10, 9, 8, CompParams::air(2e-3, 0.6), faces);
    sim.set_state(|x, y, z| {
        (
            rho + 0.01 * noise(x, y, z, 0),
            [0, 1, 2].map(|k| u0[k] + 0.02 * noise(x, y, z, 1 + k as u64)),
            theta * (1.0 + 0.02 * noise(x, y, z, 4)),
        )
    });
    sim
}

fn sums(sim: &CompSim) -> (Dd, [Dd; 3]) {
    let mut mass = Dd::ZERO;
    let mut mom = [Dd::ZERO; 3];
    for f in sim.populations() {
        for q in 0..Q {
            let v = Dd::from(f[q]);
            mass = mass + v;
            for a in 0..3 {
                if C[q][a] != 0 {
                    mom[a] = mom[a] + v * Dd::from(f64::from(C[q][a]));
                }
            }
        }
    }
    (mass, mom)
}

/// The face counters close the balances: the change of the box's mass and momentum equals
/// what crossed the faces (to rounding of the collisions), and the change of the summed
/// total energy equals the energy fluxes through the faces exactly (spec 14.5).
#[test]
fn face_counters_close_the_balances() {
    let mut sim = open_box();
    let cells = sim.cells() as f64;
    let (mut worst_m, mut worst_j) = (0.0f64, 0.0f64);
    for _ in 0..100 {
        let (m0, j0) = sums(&sim);
        let e0 = sim.energy_fixed().expect("total energy");
        sim.reset_tally();
        sim.step();
        let (m1, j1) = sums(&sim);
        let e1: i128 = sim.stored_energy().iter().map(|&v| i128::from(v)).sum();
        let t = sim.tally();
        let (mut tm, mut tj, mut te) = (Dd::ZERO, [Dd::ZERO; 3], 0i128);
        for f in t.iter() {
            tm = tm + f.mass;
            for a in 0..3 {
                tj[a] = tj[a] + f.momentum[a];
            }
            te += f.energy;
        }
        assert!(sim.stored_energy().iter().all(|&v| v != lbm_comp::ENERGY_NONE));
        assert_eq!(e1 - e0, te, "energy change equals the face fluxes");
        worst_m = worst_m.max((m1 - m0 - tm).to_f64().abs());
        for a in 0..3 {
            worst_j = worst_j.max((j1[a] - j0[a] - tj[a]).to_f64().abs());
        }
    }
    let total: f64 = sim.tally().iter().map(|f| f.mass.to_f64()).sum();
    println!(
        "100 steps, 720 cells: mass balance error {:.1e} per cell and step, momentum {:.1e} \
         (limit 1e-17); energy exact; mass in through the faces {total:.3e}",
        worst_m / cells,
        worst_j / cells
    );
    assert!(worst_m / cells < 1e-17);
    assert!(worst_j / cells < 1e-17);
}

/// The boundary cells hold the states of spec 14.2: checked on both layers of every face
/// and on an edge, after a step of the random open box.
#[test]
fn boundary_cells_follow_the_rules() {
    let mut sim = open_box();
    sim.run(3);
    let n = sim.dims().map(|v| v as i64);
    let rho0 = 1.0;
    let theta0 = 0.6;
    let a0 = entropy_of(rho0, theta0, GAMMA);
    let mut checked = 0;
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-15 * (1.0 + a.abs());
    for y in 0..n[1] {
        for z in 0..n[2] {
            for k in 1..=2i64 {
                // x-: velocity, entropy variable on the face, density mirrored
                let (b, m) = (sim.stored_macro([-k, y, z]), sim.stored_macro([k - 1, y, z]));
                assert_eq!(b[M_DRHO], m[M_DRHO]);
                assert!(close(b[1] + m[1], 0.1) && close(b[2] + m[2], 0.02));
                assert!(close(b[M_A] + m[M_A], 2.0 * a0));
                assert!(close(b[M_THETA], b[M_A] * sim.rho_pow(1.0 + b[M_DRHO])));
                // x+: pressure on the face, isentropic image
                let (b, m) = (sim.stored_macro([n[0] - 1 + k, y, z]), sim.stored_macro([n[0] - k, y, z]));
                let p = |s: &[f64; 6]| (1.0 + s[M_DRHO]) * s[M_THETA] / 3.0;
                assert!(close((p(&b) + p(&m)) * 0.5, rho0 * theta0 / 3.0));
                assert_eq!(b[M_A], m[M_A]);
                assert!(close(b[M_THETA], b[M_A] * sim.rho_pow(1.0 + b[M_DRHO])));
                assert_eq!([b[1], b[2], b[3]], [m[1], m[2], m[3]]);
                checked += 2;
            }
        }
    }
    for x in 0..n[0] {
        for y in 0..n[1] {
            for k in 1..=2i64 {
                // z-: symmetry
                let (b, m) = (sim.stored_macro([x, y, -k]), sim.stored_macro([x, y, k - 1]));
                assert_eq!(b, [m[0], m[1], m[2], -m[3], m[4], m[5]]);
                checked += 1;
            }
        }
    }
    // y+: outflow without gradients copies density, velocity and entropy variable
    let (b, m) = (sim.stored_macro([3, n[1] + 1, 2]), sim.stored_macro([3, n[1] - 2, 2]));
    assert_eq!(b, m);
    // edge beyond x- (velocity) and y- (farfield): the velocity face owns it
    let (b, m) = (sim.stored_macro([-1, -2, 4]), sim.stored_macro([0, 1, 4]));
    assert!(close(b[1] + m[1], 0.1) && b[M_DRHO] == m[M_DRHO]);
    // edge beyond y- (farfield) and z- (symmetry): farfield
    let b = sim.stored_macro([4, -1, -2]);
    assert_eq!(b[M_DRHO], 0.0);
    assert_eq!([b[1], b[2], b[3], b[M_THETA]], [0.05, 0.01, 0.0, theta0]);
    println!("{checked} boundary cells and three edge cells follow the rules");
}

/// A box with two symmetry planes on each of two axes behaves like the periodic box twice as
/// large holding the mirrored state (`docs/spec/boundary.md` validation 14).
#[test]
fn symmetry_planes_match_the_mirrored_box() {
    let (nx, ny, nz) = (8usize, 6usize, 5usize);
    let par = CompParams::air(5e-3, 0.6);
    let state = |x: usize, y: usize, z: usize| {
        (
            1.0 + 0.01 * noise(x, y, z, 0),
            [0, 1, 2].map(|k| 0.03 * noise(x, y, z, 1 + k as u64)),
            0.6 * (1.0 + 0.02 * noise(x, y, z, 4)),
        )
    };
    let s = FaceKind::Symmetry;
    let mut half = CompSim::with_faces(
        nx,
        ny,
        nz,
        par,
        [s, s, s, s, FaceKind::Periodic, FaceKind::Periodic],
    );
    half.set_state(state);
    let mut full = CompSim::new(2 * nx, 2 * ny, nz, par);
    let mirror = |v: usize, n: usize| if v < n { (v, false) } else { (2 * n - 1 - v, true) };
    full.set_state(|x, y, z| {
        let ((hx, fx), (hy, fy)) = (mirror(x, nx), mirror(y, ny));
        let (rho, mut u, theta) = state(hx, hy, z);
        if fx {
            u[0] = -u[0];
        }
        if fy {
            u[1] = -u[1];
        }
        (rho, u, theta)
    });
    half.run(300);
    full.run(300);
    let (mh, mf) = (half.macroscopic(), full.macroscopic());
    let mut worst = 0.0f64;
    for z in 0..nz {
        for y in 0..2 * ny {
            for x in 0..2 * nx {
                let ((hx, fx), (hy, fy)) = (mirror(x, nx), mirror(y, ny));
                let h = mh[half.index(hx, hy, z)];
                let f = mf[full.index(x, y, z)];
                let want = [
                    h[0],
                    if fx { -h[1] } else { h[1] },
                    if fy { -h[2] } else { h[2] },
                    h[3],
                    h[4],
                    h[5],
                ];
                for k in 0..6 {
                    worst = worst.max((want[k] - f[k]).abs());
                }
            }
        }
    }
    println!("two symmetry planes on x and y vs the mirrored periodic box, 300 steps: max diff {worst:.1e} (limit 1e-13)");
    assert!(worst < 1e-13);
}

/// The absorbing layers leave a fluid in their target state alone, act only inside their
/// bands, and their counter closes the balances with the faces (spec 14.8).
#[test]
fn absorbing_layers_keep_the_target_and_close_the_balances() {
    use lbm_comp::boundary::AbsorbingLayer;
    let (rho, u, theta) = (1.0, [0.06, -0.02, 0.0], 0.55);
    let far = FaceKind::Farfield { rho, u, theta };
    let mut sim = CompSim::with_faces(
        24,
        10,
        6,
        CompParams::air(1e-3, 0.6),
        [far, far, far, far, FaceKind::Periodic, FaceKind::Periodic],
    );
    let layers = [
        AbsorbingLayer { face: 0, thickness: 6.0, sigma_max: 0.2 },
        AbsorbingLayer { face: 1, thickness: 8.0, sigma_max: 0.3 },
        AbsorbingLayer { face: 3, thickness: 4.0, sigma_max: 0.1 },
    ];
    sim.set_absorbing_layers(&layers, (rho, u, theta));
    let sigma = sim.absorbing_strength().expect("layers").to_vec();
    let inside = sigma.iter().filter(|&&s| s > 0.0).count();
    assert_eq!(sigma[sim.index(12, 3, 2)], 0.0);
    sim.set_state(|_, _, _| (rho, u, theta));
    sim.run(200);
    let d = drift(&sim, rho, u, theta);
    println!(
        "target state under the layers ({inside} of {} cells inside), 200 steps: max |d drho| \
         {:.1e}, |d u| {:.1e}, |d theta| {:.1e} (limit 1e-14)",
        sim.cells(),
        d[0],
        d[1],
        d[2]
    );
    assert!(d.iter().all(|&v| v < 1e-14));

    // a disturbed state: mass, momentum and energy balances with the layers' counter
    sim.set_state(|x, y, z| {
        (
            rho + 0.01 * noise(x, y, z, 0),
            [0, 1, 2].map(|k| u[k] + 0.02 * noise(x, y, z, 1 + k as u64)),
            theta * (1.0 + 0.02 * noise(x, y, z, 4)),
        )
    });
    let cells = sim.cells() as f64;
    let mut worst_m = 0.0f64;
    let mut absorbed = 0i128;
    for _ in 0..100 {
        let (m0, _) = sums(&sim);
        let e0 = sim.energy_fixed().expect("total energy");
        sim.reset_tally();
        sim.step();
        let (m1, _) = sums(&sim);
        let e1: i128 = sim.stored_energy().iter().map(|&v| i128::from(v)).sum();
        let faces: i128 = sim.tally().iter().map(|f| f.energy).sum();
        let a = sim.absorbed();
        assert_eq!(e1 - e0, faces + a.energy, "energy change = faces + layers");
        absorbed += a.energy;
        let tm = sim.tally().iter().fold(a.mass, |acc, f| acc + f.mass);
        worst_m = worst_m.max((m1 - m0 - tm).to_f64().abs());
    }
    println!(
        "disturbed state, 100 steps: mass balance error {:.1e} per cell and step (limit 1e-17), \
         energy exact; energy taken by the layers {:.3e}",
        worst_m / cells,
        absorbed as f64 * (2.0f64).powi(-60)
    );
    assert!(worst_m / cells < 1e-17);
    assert_ne!(absorbed, 0);
}

/// Reflection of a plane sound pulse at normal incidence on each kind of face, and on a
/// farfield face behind absorbing bands of several thicknesses. Measurement for
/// `docs/reports/compressible.md`; run with `--ignored --nocapture`.
#[test]
#[ignore]
fn plane_pulse_reflection() {
    use lbm_comp::boundary::AbsorbingLayer;
    let theta0 = 0.55;
    let c0 = (GAMMA * theta0 / 3.0).sqrt();
    let nx = 480usize;
    let (x0, probe, width, eps) = (120.0, 170usize, 6.0, 1e-4);
    for mean in [0.0, 0.1] {
        let u0 = mean * c0;
        let a0 = entropy_of(1.0, theta0, GAMMA);
        let far = FaceKind::Farfield { rho: 1.0, u: [u0, 0.0, 0.0], theta: theta0 };
        let left_band = AbsorbingLayer { face: 0, thickness: 80.0, sigma_max: 1.25 / 80.0 };
        let cases: Vec<(String, FaceKind, Option<AbsorbingLayer>)> = vec![
            ("pressure".into(), FaceKind::pressure(1.0, theta0), None),
            ("velocity".into(), FaceKind::Velocity { u: [u0, 0.0, 0.0], a: a0, g_rho: 0.0 }, None),
            ("outflow".into(), FaceKind::outflow(), None),
            ("farfield".into(), far, None),
            ("farfield + band 16, s 1.25".into(), far, Some(AbsorbingLayer { face: 1, thickness: 16.0, sigma_max: 1.25 / 16.0 })),
            ("farfield + band 32, s 1.25".into(), far, Some(AbsorbingLayer { face: 1, thickness: 32.0, sigma_max: 1.25 / 32.0 })),
            ("farfield + band 64, s 1.25".into(), far, Some(AbsorbingLayer { face: 1, thickness: 64.0, sigma_max: 1.25 / 64.0 })),
            ("farfield + band 32, s 5".into(), far, Some(AbsorbingLayer { face: 1, thickness: 32.0, sigma_max: 5.0 / 32.0 })),
        ];
        println!("mean flow Mach {mean}, theta {theta0}, pulse width {width} cells, amplitude p'/p {eps:e}");
        for (name, right, band) in cases {
            let mut sim = CompSim::with_faces(
                nx,
                1,
                1,
                CompParams::air(1e-5, 0.6),
                [far, right, FaceKind::Periodic, FaceKind::Periodic, FaceKind::Periodic, FaceKind::Periodic],
            );
            let mut layers = vec![left_band];
            layers.extend(band);
            sim.set_absorbing_layers(&layers, (1.0, [u0, 0.0, 0.0], theta0));
            // a right-running simple wave: p' = rho c u', isentropic
            let p0 = theta0 / 3.0;
            sim.set_state(|x, _, _| {
                let s = ((x as f64 - x0) / width).powi(2);
                let dp = eps * p0 * (-0.5 * s).exp();
                let rho = (1.0 + dp / p0).powf(1.0 / GAMMA);
                let theta = theta0 * (1.0 + dp / p0).powf((GAMMA - 1.0) / GAMMA);
                (rho, [u0 + dp / c0, 0.0, 0.0], theta)
            });
            let steps = ((nx as f64 - x0) / (c0 + u0) + (nx - probe) as f64 / (c0 - u0) + 40.0) as usize;
            let t_mid = ((nx as f64 - probe as f64) / (c0 + u0)) as usize;
            let (mut inc, mut refl) = (0.0f64, 0.0f64);
            for t in 0..steps {
                sim.step();
                let m = sim.stored_macro([probe as i64, 0, 0]);
                let dp = ((1.0 + m[M_DRHO]) * m[M_THETA] / 3.0 - p0) / (eps * p0);
                if t < t_mid {
                    inc = inc.max(dp.abs());
                } else {
                    refl = refl.max(dp.abs());
                }
            }
            println!(
                "  {name:30} incident {inc:.4}, reflected {refl:.4}, R = {:.4} ({:.1} dB)",
                refl / inc,
                20.0 * (refl / inc).log10()
            );
        }
    }
}

/// The matched layers leave a fluid in their target state alone (with a mean flow along and
/// across the faces) and their counter closes the energy balance exactly (spec 14.9).
#[test]
fn matched_layers_keep_the_target_and_close_the_balances() {
    use lbm_comp::boundary::AbsorbingLayer;
    let (rho, u, theta) = (1.0, [0.12, -0.05, 0.03], 0.55);
    let far = FaceKind::Farfield { rho, u, theta };
    let mut sim = CompSim::with_faces(20, 18, 16, CompParams::air(1e-3, 0.6), [far; FACES]);
    let layers: Vec<AbsorbingLayer> = (0..FACES)
        .map(|face| AbsorbingLayer { face, thickness: 6.0, sigma_max: 0.2 })
        .collect();
    sim.set_matched_layers(&layers, (rho, u, theta));
    sim.set_state(|_, _, _| (rho, u, theta));
    sim.run(200);
    let d = drift(&sim, rho, u, theta);
    println!(
        "target state under matched layers on six faces, 200 steps: max |d drho| {:.1e}, \
         |d u| {:.1e}, |d theta| {:.1e} (limit 1e-14)",
        d[0], d[1], d[2]
    );
    assert!(d.iter().all(|&v| v < 1e-14));
    sim.set_state(|x, y, z| {
        (
            rho + 0.005 * noise(x, y, z, 0),
            [0, 1, 2].map(|k| u[k] + 0.01 * noise(x, y, z, 1 + k as u64)),
            theta * (1.0 + 0.01 * noise(x, y, z, 4)),
        )
    });
    let mut absorbed = 0i128;
    for _ in 0..50 {
        let e0 = sim.energy_fixed().expect("total energy");
        sim.reset_tally();
        sim.step();
        let e1: i128 = sim.stored_energy().iter().map(|&v| i128::from(v)).sum();
        let faces: i128 = sim.tally().iter().map(|f| f.energy).sum();
        assert_eq!(e1 - e0, faces + sim.absorbed().energy);
        absorbed += sim.absorbed().energy;
    }
    assert!(sim.is_finite());
    println!(
        "disturbed state, 50 steps: energy balance exact; energy taken by the layers {:.3e}",
        absorbed as f64 * (2.0f64).powi(-60)
    );
}

/// Pressure deviation from `p0` of the stored state at `(x, y, 0)`.
fn dp_at(sim: &CompSim, x: i64, y: i64, p0: f64) -> f64 {
    let m = sim.stored_macro([x, y, 0]);
    (1.0 + m[M_DRHO]) * m[M_THETA] / 3.0 - p0
}

/// Reflection of a cylindrical pulse (all angles) from farfield faces behind matched and
/// absorbing bands, against a box large enough that nothing comes back. Measurement; run
/// with `--ignored --nocapture`.
#[test]
#[ignore]
fn cylindrical_pulse_reflection() {
    use lbm_comp::boundary::AbsorbingLayer;
    let theta0 = 0.55;
    let p0 = theta0 / 3.0;
    let c0 = (GAMMA * theta0 / 3.0).sqrt();
    let (half, steps, width, eps) = (64i64, 300usize, 3.0, 1e-4);
    let big = 2 * ((c0 * steps as f64) as i64 + 40);
    for mach in [0.0, 0.3] {
        let u0 = [mach * c0, 0.0, 0.0];
        let pulse = move |dx: f64, dy: f64| {
            let dp = eps * p0 * (-(dx * dx + dy * dy) / (2.0 * width * width)).exp();
            (
                (1.0 + dp / p0).powf(1.0 / GAMMA),
                u0,
                theta0 * (1.0 + dp / p0).powf((GAMMA - 1.0) / GAMMA),
            )
        };
        let run = |n: i64, faces: [FaceKind; FACES], layers: Option<(bool, Vec<AbsorbingLayer>)>| {
            let mut sim = CompSim::with_faces(n as usize, n as usize, 1, CompParams::air(1e-5, 0.6), faces);
            if let Some((matched, l)) = layers {
                if matched {
                    sim.set_matched_layers(&l, (1.0, u0, theta0));
                } else {
                    sim.set_absorbing_layers(&l, (1.0, u0, theta0));
                }
            }
            let c = (n / 2) as f64 - 0.5;
            sim.set_state(|x, y, _| pulse(x as f64 - c, y as f64 - c));
            sim
        };
        let mut reference = run(big, [FaceKind::Periodic; FACES], None);
        let off = big / 2 - half;
        let mut series_ref = Vec::new();
        for _ in 0..steps {
            reference.step();
            let mut frame = vec![0.0; (2 * half * 2 * half) as usize];
            for y in 0..2 * half {
                for x in 0..2 * half {
                    frame[(x + 2 * half * y) as usize] = dp_at(&reference, x + off, y + off, p0);
                }
            }
            series_ref.push(frame);
        }
        let far = FaceKind::Farfield { rho: 1.0, u: u0, theta: theta0 };
        let faces = [far, far, far, far, FaceKind::Periodic, FaceKind::Periodic];
        println!("cylindrical pulse, box {}^2, theta {theta0}, mean flow Mach {mach} along x", 2 * half);
        for (name, matched, thick, smax) in [
            ("farfield only", false, 0.0, 0.0),
            ("absorbing 16, s 1.25", false, 16.0, 1.25 / 16.0),
            ("absorbing 32, s 1.25", false, 32.0, 1.25 / 32.0),
            ("matched 16, 0.2", true, 16.0, 0.2),
            ("matched 32, 0.2", true, 32.0, 0.2),
        ] {
            let layers = (thick > 0.0).then(|| {
                (matched, (0..4).map(|face| AbsorbingLayer { face, thickness: thick, sigma_max: smax }).collect())
            });
            let mut sim = run(2 * half, faces, layers);
            let inner = thick as i64;
            let (mut err, mut peak) = (0.0f64, 0.0f64);
            for frame in &series_ref {
                sim.step();
                for y in inner..2 * half - inner {
                    for x in inner..2 * half - inner {
                        let r = frame[(x + 2 * half * y) as usize];
                        peak = peak.max(r.abs());
                        err = err.max((dp_at(&sim, x, y, p0) - r).abs());
                    }
                }
            }
            let edge = {
                // incident amplitude where the wave enters the bands
                let mut v = 0.0f64;
                for frame in &series_ref {
                    for y in inner..2 * half - inner {
                        v = v.max(frame[(inner + 2 * half * y) as usize].abs());
                    }
                }
                v
            };
            println!(
                "  {name:24} max error inside {err:.3e} = {:.1} dB of the incident amplitude at the band ({edge:.2e}), finite {}",
                20.0 * (err / edge).log10(),
                sim.is_finite()
            );
            let _ = peak;
        }
    }
}

/// Noise in a 3D box with matched bands of constant strength on all six faces does not grow
/// (`docs/spec/boundary.md` validations 22 and 25 with the compressible state). Measurement;
/// run with `--ignored --nocapture`.
#[test]
#[ignore]
fn matched_layer_noise_3d() {
    use lbm_comp::boundary::AbsorbingLayer;
    let theta0 = 0.55;
    let c0 = (GAMMA * theta0 / 3.0).sqrt();
    let n = 24usize;
    for (mach, dir) in [(0.0, [1.0, 0.0, 0.0]), (0.3, [1.0, 0.0, 0.0]), (0.73, [1.0, 0.0, 0.0]), (0.3, [1.0, 1.0, 1.0])] {
        let norm = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2] as f64).sqrt();
        let u0 = [0, 1, 2].map(|k| mach * c0 * dir[k] / norm);
        let far = FaceKind::Farfield { rho: 1.0, u: u0, theta: theta0 };
        for smax in [0.05, 0.2] {
            let mut sim = CompSim::with_faces(n, n, n, CompParams::air(1e-5, 0.6), [far; FACES]);
            let layers: Vec<AbsorbingLayer> = (0..FACES)
                .map(|face| AbsorbingLayer { face, thickness: 10.0, sigma_max: smax })
                .collect();
            sim.set_matched_layers(&layers, (1.0, u0, theta0));
            sim.set_state(|x, y, z| {
                (
                    1.0 + 1e-6 * noise(x, y, z, 0),
                    [0, 1, 2].map(|k| u0[k] + 1e-6 * noise(x, y, z, 1 + k as u64)),
                    theta0 * (1.0 + 1e-6 * noise(x, y, z, 4)),
                )
            });
            let dev = |sim: &CompSim| {
                sim.macroscopic().iter().fold(0.0f64, |a, m| {
                    a.max(m[M_DRHO].abs()).max((m[M_THETA] - theta0).abs())
                        .max((0..3).map(|k| (m[1 + k] - u0[k]).abs()).fold(0.0, f64::max))
                })
            };
            let start = dev(&sim);
            let mut samples = Vec::new();
            for _ in 0..10 {
                sim.run(1000);
                samples.push(dev(&sim));
            }
            let worst = samples.iter().cloned().fold(0.0f64, f64::max);
            println!(
                "Mach {mach} along {dir:?}, matched 10 cells sigma {smax}: start {start:.2e}, \
                 every 1000 steps {:?}, worst/start {:.2e}",
                samples.iter().map(|v| format!("{v:.1e}")).collect::<Vec<_>>(),
                worst / start
            );
        }
    }
}

/// Diagnostic for the matched layer: noise in a box with matched (or absorbing) bands of
/// constant strength on the open faces, parameters from the environment (`PROBE_N=24,24,24`,
/// `PROBE_MACH`, `PROBE_DIR=1,0,0`, `PROBE_SIGMA`, `PROBE_THICK`, `PROBE_STEPS`,
/// `PROBE_EVERY`, `PROBE_KIND=matched|absorbing`, `PROBE_FACES=0,3,5`). Prints the largest deviation from the
/// target and where it is. Run with `--ignored --nocapture`.
#[test]
#[ignore]
fn matched_layer_probe() {
    use lbm_comp::boundary::AbsorbingLayer;
    let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.to_string());
    let list = |s: String| -> Vec<f64> { s.split(',').map(|v| v.trim().parse().unwrap()).collect() };
    let n: Vec<usize> = list(env("PROBE_N", "24,24,24")).iter().map(|&v| v as usize).collect();
    let mach: f64 = env("PROBE_MACH", "0.73").parse().unwrap();
    let dir = list(env("PROBE_DIR", "1,0,0"));
    let smax: f64 = env("PROBE_SIGMA", "0.2").parse().unwrap();
    let thick: f64 = env("PROBE_THICK", "10").parse().unwrap();
    let steps: usize = env("PROBE_STEPS", "1000").parse().unwrap();
    let every: usize = env("PROBE_EVERY", "50").parse().unwrap();
    let matched = env("PROBE_KIND", "matched") == "matched";
    let theta0 = 0.55;
    let c0 = (GAMMA * theta0 / 3.0).sqrt();
    let norm = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    let u0 = [0, 1, 2].map(|k| mach * c0 * dir[k] / norm);
    let far = FaceKind::Farfield { rho: 1.0, u: u0, theta: theta0 };
    let mut faces = [far; FACES];
    for a in 0..3 {
        if n[a] == 1 {
            faces[2 * a] = FaceKind::Periodic;
            faces[2 * a + 1] = FaceKind::Periodic;
        }
    }
    let mut sim = CompSim::with_faces(n[0], n[1], n[2], CompParams::air(1e-5, 0.6), faces);
    // `PROBE_FACES=0,3,5`: bands on these faces only
    let chosen: Option<Vec<usize>> = std::env::var("PROBE_FACES")
        .ok()
        .map(|s| s.split(',').map(|v| v.trim().parse().unwrap()).collect());
    let layers: Vec<AbsorbingLayer> = (0..FACES)
        .filter(|&f| faces[f] != FaceKind::Periodic)
        .filter(|f| chosen.as_ref().is_none_or(|l| l.contains(f)))
        .map(|face| AbsorbingLayer { face, thickness: thick, sigma_max: smax })
        .collect();
    if matched {
        sim.set_matched_layers(&layers, (1.0, u0, theta0));
    } else {
        sim.set_absorbing_layers(&layers, (1.0, u0, theta0));
    }
    sim.set_state(|x, y, z| {
        (
            1.0 + 1e-6 * noise(x, y, z, 0),
            [0, 1, 2].map(|k| u0[k] + 1e-6 * noise(x, y, z, 1 + k as u64)),
            theta0 * (1.0 + 1e-6 * noise(x, y, z, 4)),
        )
    });
    println!(
        "probe: box {n:?}, Mach {mach} along {dir:?}, {} bands {thick} cells sigma {smax}",
        if matched { "matched" } else { "absorbing" }
    );
    for s in 0..steps / every {
        sim.run(every);
        let mac = sim.macroscopic();
        let (mut worst, mut at, mut what) = (0.0f64, 0usize, 0usize);
        let mut nan = 0usize;
        for (i, m) in mac.iter().enumerate() {
            let d = [
                m[M_DRHO].abs(),
                (m[1] - u0[0]).abs(),
                (m[2] - u0[1]).abs(),
                (m[3] - u0[2]).abs(),
                (m[M_THETA] - theta0).abs(),
            ];
            for (k, v) in d.iter().enumerate() {
                if !v.is_finite() {
                    nan += 1;
                } else if *v > worst {
                    (worst, at, what) = (*v, i, k);
                }
            }
        }
        println!(
            "  step {:6}: max dev {worst:.3e} ({}) at {:?}, non-finite values {nan}",
            (s + 1) * every,
            ["drho", "ux", "uy", "uz", "theta"][what],
            sim.coords(at)
        );
        if nan > 0 || worst > 0.1 {
            break;
        }
    }
}

/// Matched bands on three faces meeting at an inflow corner at Mach 0.73 (the strongest
/// change per step of the matched layer) let noise decay: the boundary cells of open faces take
/// their images' populations before the layers act (spec 14.3). With the populations after the
/// layers the corner reflected with a gain above one and grew tenfold per 100 steps.
#[test]
fn matched_layers_at_an_inflow_corner_do_not_grow() {
    use lbm_comp::boundary::AbsorbingLayer;
    let theta0 = 0.55;
    let c0 = (GAMMA * theta0 / 3.0).sqrt();
    let u0 = [0.73 * c0, 0.0, 0.0];
    let far = FaceKind::Farfield { rho: 1.0, u: u0, theta: theta0 };
    let mut sim = CompSim::with_faces(12, 12, 12, CompParams::air(1e-5, 0.6), [far; FACES]);
    let layers: Vec<AbsorbingLayer> = [0, 3, 5]
        .iter()
        .map(|&face| AbsorbingLayer { face, thickness: 6.0, sigma_max: 0.2 })
        .collect();
    sim.set_matched_layers(&layers, (1.0, u0, theta0));
    sim.set_state(|x, y, z| {
        (
            1.0 + 1e-6 * noise(x, y, z, 0),
            [0, 1, 2].map(|k| u0[k] + 1e-6 * noise(x, y, z, 1 + k as u64)),
            theta0 * (1.0 + 1e-6 * noise(x, y, z, 4)),
        )
    });
    sim.run(400);
    let worst = sim.macroscopic().iter().fold(0.0f64, |a, m| {
        a.max(m[M_DRHO].abs())
            .max((m[M_THETA] - theta0).abs())
            .max((0..3).map(|k| (m[1 + k] - u0[k]).abs()).fold(0.0, f64::max))
    });
    println!("Mach 0.73, matched bands on x-, y+, z+ (sigma 0.2): after 400 steps max deviation {worst:.2e} (start 1e-6, limit 1e-7)");
    assert!(sim.is_finite() && worst < 1e-7);
}
