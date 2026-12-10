//! Flow checks of the box simulator: three-dimensional Taylor-Green vortex decay, plane
//! Couette and Poiseuille flow between half-way bounce-back walls, and the equivalence of the
//! parallel step with the push rule written cell by cell.

mod common;

use std::f64::consts::PI;

use common::*;
use lbm_ref::{Fx64, Params, Sim};

fn params(nu: f64, sigma: f64) -> Params<f64> {
    Params {
        nu,
        bulk_ratio: 0.6,
        omega2: None,
        sigma,
        c_wale: 0.0,
        galilean_correction: true,
        fd_defect: true,
        momentum_closure: false,
        rest_from_sum: false,
        post_correction: true,
    }
}

/// Which of the operators the drift checks compare.
#[derive(Clone, Copy)]
enum Variant {
    /// Section 6 alone.
    Open,
    /// Sections 6 and 6.1: the operator of the spec.
    Spec,
    /// Section 6 with the closing lines that were section 6.1 until 2026-12-06.
    Closed,
}

/// The parameters of the two drift checks at the end of section 6 (`momentum_drift` and
/// `sound_drift` in `tools/check_collision_spec.py`): nu = 1e-3, omega2 = 1, no blending.
fn drift_params(variant: Variant) -> Params<f64> {
    Params {
        omega2: Some(1.0),
        post_correction: matches!(variant, Variant::Spec),
        momentum_closure: matches!(variant, Variant::Closed),
        ..params(1e-3, 1.0)
    }
}

/// Change of the total momentum per cell and step in a periodic 4 x 4 x 1 box with a uniform
/// flow and a small perturbation, 300 steps, divided by `2^-54 u`.
fn momentum_drift(variant: Variant) -> [f64; 3] {
    let (n, steps) = (4usize, 300usize);
    let u0 = [0.046, 0.028, 0.021];
    let mut sim = Sim::<f64>::new(n, n, 1, drift_params(variant)).unwrap();
    sim.set_gradient_enabled(false);
    let k = 2.0 * PI / n as f64;
    sim.set_equilibrium(|x, y, _| {
        let e = 1e-3 * (k * x as f64).sin() * (k * y as f64).cos();
        (1.0 + e, [u0[0] + e, u0[1] - e, u0[2] + e])
    });
    let (_, start) = sim.totals();
    sim.run(steps);
    let (_, end) = sim.totals();
    let per = (sim.cells() * steps) as f64;
    [0, 1, 2].map(|a| (end[a] - start[a]).to_f64() / per / (2f64.powi(-54) * u0[a]))
}

#[test]
fn correction_removes_the_momentum_drift_of_the_rounded_line_constants() {
    let open = momentum_drift(Variant::Open);
    let spec = momentum_drift(Variant::Spec);
    println!(
        "momentum change per cell and step in units of 2^-54 u (4x4x1 box, 300 steps):
           correction off  x {:+.3}  y {:+.3}  z {:+.3}   (expected 0, -1, -1 within 0.1)
           correction on   x {:+.3}  y {:+.3}  z {:+.3}   (limit 0.05 in size)",
        open[0], open[1], open[2], spec[0], spec[1], spec[2]
    );
    assert!(open[0].abs() < 0.1 && (open[1] + 1.0).abs() < 0.1 && (open[2] + 1.0).abs() < 0.1);
    assert!(spec.iter().all(|v| v.abs() < 0.05));
}

/// Change of mass and momentum per cell and step of a sound wave of amplitude 1e-3 along x
/// on a uniform flow of Mach 0.1 in the direction (0.8, 0.6, 0), in a 32 x 1 x 1 box without
/// gradients, 512 steps: mass in units of `2^-54`, x and y momentum in units of `2^-54 u`.
/// The velocity across the wave is the same number in every cell and step, so the rounding
/// errors of the coefficients built from it do not average out.
fn sound_drift(variant: Variant) -> [f64; 3] {
    let (n, steps) = (32usize, 512usize);
    let cs = 1.0 / 3f64.sqrt();
    let flow = [0.08 * cs, 0.06 * cs];
    let mut sim = Sim::<f64>::new(n, 1, 1, drift_params(variant)).unwrap();
    sim.set_gradient_enabled(false);
    let k = 2.0 * PI / n as f64;
    sim.set_equilibrium(|x, _, _| {
        let e = 1e-3 * (k * x as f64).sin();
        (1.0 + e, [flow[0] + cs * e, flow[1], 0.0])
    });
    let (mass0, mom0) = sim.totals();
    sim.run(steps);
    let (mass1, mom1) = sim.totals();
    let unit = 2f64.powi(-54) * (sim.cells() * steps) as f64;
    [
        (mass1 - mass0).to_f64() / unit,
        (mom1[0] - mom0[0]).to_f64() / (unit * flow[0]),
        (mom1[1] - mom0[1]).to_f64() / (unit * flow[1]),
    ]
}

#[test]
fn correction_removes_the_drift_of_a_sound_wave_on_a_uniform_flow() {
    let open = sound_drift(Variant::Open);
    let spec = sound_drift(Variant::Spec);
    let closed = sound_drift(Variant::Closed);
    println!(
        "change per cell and step, mass in 2^-54, momentum in 2^-54 u (32x1x1 box, 512 steps):
           correction off               mass {:+.4}  x {:+.4}  y {:+.4}   (y: -1 within 0.1)
           correction on (the spec)     mass {:+.4}  x {:+.4}  y {:+.4}   (limit 0.05 in size)
           closing lines, not the spec  mass {:+.4}  x {:+.4}  y {:+.4}   (x: above 0.2 in size)",
        open[0], open[1], open[2], spec[0], spec[1], spec[2], closed[0], closed[1], closed[2]
    );
    assert!((open[2] + 1.0).abs() < 0.1);
    assert!(spec.iter().all(|v| v.abs() < 0.05));
    // The closing lines keep the momentum across the wave and lose it along the wave. The
    // comparison in `docs/reports/fixedpoint.md` rests on this switch, so its effect is pinned.
    assert!(closed[1].abs() > 0.2 && closed[2].abs() < 0.1);
}

/// Kinetic energy `sum |u|^2 / 2` over the box.
fn kinetic_energy(sim: &Sim<f64>) -> f64 {
    sim.macroscopic()
        .iter()
        .map(|m| 0.5 * (m[1] * m[1] + m[2] * m[2] + m[3] * m[3]))
        .sum()
}

/// Taylor-Green vortex in a periodic `n^3` box with velocity amplitude `u0`.
fn taylor_green(n: usize, u0: f64, par: Params<f64>) -> Sim<f64> {
    let k = 2.0 * PI / n as f64;
    let mut sim = Sim::<f64>::new(n, n, n, par).unwrap();
    sim.set_equilibrium(|x, y, z| {
        let (x, y, z) = (k * x as f64, k * y as f64, k * z as f64);
        let p = u0 * u0 / 16.0 * ((2.0 * x).cos() + (2.0 * y).cos()) * ((2.0 * z).cos() + 2.0);
        (
            1.0 + 3.0 * p,
            [
                u0 * x.sin() * y.cos() * z.cos(),
                -u0 * x.cos() * y.sin() * z.cos(),
                0.0,
            ],
        )
    });
    sim
}

#[test]
fn taylor_green_vortex_decays_at_the_viscous_rate() {
    // At low Reynolds number every mode of the initial field has |k|^2 = 3 k^2 and the
    // kinetic energy decays like exp(-2 nu 3 k^2 t).
    let (n, nu, u0) = (24usize, 0.05, 1e-3);
    let k = 2.0 * PI / n as f64;
    for sigma in [1.0, 0.98] {
        let mut sim = taylor_green(n, u0, params(nu, sigma));
        let (mass0, _) = sim.totals();
        let (t1, t2) = (60, 240);
        sim.run(t1);
        let e1 = kinetic_energy(&sim);
        sim.run(t2 - t1);
        let e2 = kinetic_energy(&sim);
        let ratio = -(e2 / e1).ln() / (2.0 * 3.0 * k * k * (t2 - t1) as f64) / nu;
        let (mass, mom) = sim.totals();
        let dm = (mass - mass0).abs().to_f64();
        let dj = mom.iter().map(|v| v.abs().to_f64()).fold(0.0, f64::max);
        println!(
            "Taylor-Green n={n} Re={:.2} sigma={sigma}: nu_measured / nu = {ratio:.5} \
             (expected 1 +- 0.01); mass drift {dm:.2e}, |momentum| {dj:.2e} (tolerance 1e-12)",
            u0 * n as f64 / (2.0 * PI * nu)
        );
        assert!((ratio - 1.0).abs() < 0.01, "sigma {sigma}: {ratio}");
        assert!(dm < 1e-12 && dj < 1e-12);
    }
}

#[test]
fn taylor_green_vortex_at_mach_0_05_loses_energy_monotonically() {
    // The setup of the fixed-point experiment: 16^3, Mach 0.05, nu = 2^-10. At this Reynolds
    // number vortex stretching raises the dissipation well above the initial viscous rate.
    let (n, nu) = (16usize, 1.0 / 1024.0);
    let u0 = 0.05 / 3f64.sqrt();
    let k = 2.0 * PI / n as f64;
    let mut sim = taylor_green(n, u0, params(nu, 63.0 / 64.0));
    let e0 = kinetic_energy(&sim);
    let mut last = e0;
    let mut monotone = true;
    for _ in 0..10 {
        sim.run(100);
        let e = kinetic_energy(&sim);
        monotone &= e < last;
        last = e;
    }
    let viscous_only = (-2.0 * nu * 3.0 * k * k * 1000.0).exp();
    let drho = sim
        .macroscopic()
        .iter()
        .map(|m| m[0].abs())
        .fold(0.0, f64::max);
    println!(
        "Taylor-Green n={n} Mach 0.05 Re={:.0}: E(1000) / E(0) = {:.5} (initial viscous rate \
         alone would give {viscous_only:.5}), monotone {monotone}, max |drho| = {drho:.3e} \
         (expected: monotone decay below the viscous-only value, |drho| < 1e-2)",
        u0 / (k * nu),
        last / e0
    );
    assert!(monotone && last < viscous_only * e0 && last > 0.01 * e0);
    assert!(drho < 1e-2);
}

/// A channel along x between solid layers at `y = 0` and `y = n + 1`; the walls lie half a
/// cell inside those layers, at `y = 1/2` and `y = n + 1/2`.
fn channel(n: usize, par: Params<f64>, u_top: f64) -> Sim<f64> {
    let mut sim = Sim::<f64>::new(2, n + 2, 2, par).unwrap();
    let top = sim.add_wall([u_top, 0.0, 0.0]).unwrap();
    for x in 0..2 {
        for z in 0..2 {
            sim.set_flag(x, 0, z, 1).unwrap();
            sim.set_flag(x, n + 1, z, top).unwrap();
        }
    }
    sim
}

/// Steady Couette flow: largest deviation of the velocity from the linear profile and of
/// `G[y][x]` from `U / H`, both relative, and the largest density deviation.
fn couette(n: usize, nu: f64, sigma: f64, u_top: f64) -> (f64, f64, f64) {
    let mut sim = channel(n, params(nu, sigma), u_top);
    let (mass0, _) = sim.totals();
    sim.run(4000);
    let mac = sim.macroscopic();
    let (mut err, mut err_grad, mut drho) = (0.0f64, 0.0f64, 0.0f64);
    for y in 1..=n {
        let i = sim.index(1, y, 1);
        let exact = u_top * (y as f64 - 0.5) / n as f64;
        err = err
            .max((mac[i][1] - exact).abs())
            .max(mac[i][2].abs())
            .max(mac[i][3].abs());
        // d u_x / d y, with the one-sided formula next to the walls
        err_grad = err_grad.max((sim.gradient(i).u[1][0] - u_top / n as f64).abs());
        drho = drho.max(mac[i][0].abs());
    }
    let dm = (sim.totals().0 - mass0).abs().to_f64();
    assert!(dm < 1e-13, "mass drift {dm:e}");
    (err / u_top, err_grad / (u_top / n as f64), drho)
}

#[test]
fn couette_flow_is_linear_between_the_walls() {
    let (n, nu) = (8usize, 0.1);
    for sigma in [1.0, 0.9] {
        // Slow wall: the linear profile is reproduced to rounding.
        let (err, err_grad, drho) = couette(n, nu, sigma, 1e-6);
        println!(
            "Couette n={n} sigma={sigma} U=1e-6: max |u - exact| / U = {err:.3e}, max |G_yx - U/H| \
             / (U/H) = {err_grad:.3e} (tolerance 1e-12), max |drho| = {drho:.3e}"
        );
        assert!(err < 1e-12 && err_grad < 1e-12);
        // Fast wall: the cell next to the moving wall loses a little density, of second
        // order in the wall velocity, and the momentum fed in by the wall drops with it.
        let (err, err_grad, drho) = couette(n, nu, sigma, 0.05);
        println!(
            "Couette n={n} sigma={sigma} U=0.05: max |u - exact| / U = {err:.3e}, max |G_yx - U/H| \
             / (U/H) = {err_grad:.3e} (tolerances 1e-5, 1e-4), max |drho| = {drho:.3e}"
        );
        assert!(err < 1e-5 && err_grad < 1e-4 && drho < 1e-5);
    }
}

/// Steady Poiseuille flow driven by the acceleration `a`: `(u - exact) / a` in every cell
/// across the channel, where `exact` is the parabola with walls at `y = 1/2` and
/// `y = n + 1/2`.
fn poiseuille(n: usize, nu: f64, sigma: f64, steps: usize) -> Vec<f64> {
    let a = 1e-6;
    let mut sim = channel(n, params(nu, sigma), 0.0);
    sim.set_force(lbm_core::force::Force::uniform([a, 0.0, 0.0])).unwrap();
    sim.run(steps);
    let mac = sim.macroscopic();
    (1..=n)
        .map(|y| {
            let t = y as f64 - 0.5;
            let exact = a / (2.0 * nu) * t * (n as f64 - t);
            (mac[sim.index(0, y, 0)][1] - exact) / a
        })
        .collect()
}

#[test]
fn poiseuille_flow_is_a_parabola_with_a_uniform_slip() {
    // With half-way bounce-back the steady profile is the exact parabola plus the same slip
    // velocity in every cell. Measured here: slip = a (3/2 - 1 / (8 nu)), which vanishes at
    // nu = 1/12 and is (12 nu - 1) / n^2 of the peak velocity, so it converges at second
    // order.
    let n = 8;
    println!("Poiseuille n={n}, sigma=1: slip / a, measured and a (3/2 - 1/(8 nu))");
    for (nu, steps) in [
        (1.0 / 12.0, 6000usize),
        (0.125, 4000),
        (0.25, 4000),
        (0.02, 20000),
    ] {
        let slip = poiseuille(n, nu, 1.0, steps);
        let want = 1.5 - 1.0 / (8.0 * nu);
        let worst = slip.iter().map(|v| (v - want).abs()).fold(0.0, f64::max);
        let peak = (n * n) as f64 / (8.0 * nu);
        println!(
            "  nu={nu:.5}: slip / a = {:+.6} in the middle, expected {want:+.6}; max deviation \
             over the channel {worst:.2e} (tolerance 1e-6); slip / u_max = {:+.3e}",
            slip[n / 2],
            slip[n / 2] / peak
        );
        assert!(worst < 1e-6, "nu {nu}: {slip:?}");
    }

    // With the gradient blend the kinetic stress next to the wall is partly replaced by the
    // finite-difference one and the slip changes; it stays second order.
    println!("Poiseuille with gradient blend, nu=0.02: slip / u_max in the middle and at the wall");
    let mut mid = Vec::new();
    for (n, sigma, steps) in [
        (8usize, 0.98, 20000usize),
        (8, 0.9, 20000),
        (16, 0.9, 80000),
    ] {
        let slip = poiseuille(n, 0.02, sigma, steps);
        let peak = (n * n) as f64 / (8.0 * 0.02);
        println!(
            "  n={n:>2} sigma={sigma}: middle {:+.4e}, wall cell {:+.4e} (sigma=1: {:+.4e})",
            slip[n / 2] / peak,
            slip[0] / peak,
            (1.5 - 1.0 / 0.16) / peak
        );
        assert!(slip[n / 2].abs() / peak < 0.03);
        mid.push(slip[n / 2] / peak);
    }
    let order = (mid[1] / mid[2]).log2();
    println!("  order of the slip from n=8 to n=16 at sigma=0.9: {order:.3} (expected 2 +- 0.05)");
    assert!((order - 2.0).abs() < 0.05);
}

/// A box with a solid block, a moving lid, a body force and random initial deviations.
fn cluttered_box<R: lbm_ref::Real>() -> Sim<R> {
    let par: Params<R> = Params {
        nu: R::from_ratio(1, 64),
        bulk_ratio: R::from_ratio(5, 8),
        omega2: None,
        sigma: R::from_ratio(15, 16),
        c_wale: R::from_ratio(21, 64),
        galilean_correction: true,
        fd_defect: true,
        momentum_closure: false,
        rest_from_sum: false,
        post_correction: true,
    };
    let (nx, ny, nz) = (7, 6, 5);
    let mut sim = Sim::<R>::new(nx, ny, nz, par).unwrap();
    let lid = sim
        .add_wall([R::from_ratio(1, 32), R::zero(), R::from_ratio(-1, 64)])
        .unwrap();
    for x in 0..nx {
        for z in 0..nz {
            sim.set_flag(x, 0, z, lid).unwrap();
        }
    }
    for (x, y, z) in [(2, 2, 2), (3, 2, 2), (2, 3, 2), (3, 3, 2), (5, 4, 1)] {
        sim.set_flag(x, y, z, 1).unwrap();
    }
    let accel = [R::from_ratio(1, 4096), R::zero(), R::from_ratio(-1, 8192)];
    sim.set_force(lbm_core::force::Force::uniform(accel.map(R::to_f64))).unwrap();
    let mut rng = Rng::new(7);
    let flags: Vec<u8> = (0..sim.cells()).map(|i| sim.flag(i)).collect();
    for (cell, flag) in sim.populations_mut().iter_mut().zip(flags) {
        let df = random_df(&mut rng, 1.0 / 64.0);
        if flag == 0 {
            *cell = conv(&df);
        }
    }
    sim
}

#[test]
fn parallel_step_equals_the_serial_push_rule() {
    fn compare<R: lbm_ref::Real>(name: &str) {
        let mut a = cluttered_box::<R>();
        let mut b = cluttered_box::<R>();
        for _ in 0..25 {
            a.step();
            b.step_push_serial();
        }
        let same = a.populations() == b.populations();
        let fluid = (0..a.cells()).filter(|&i| a.flag(i) == 0).count();
        println!(
            "{name}: 25 steps, {fluid} fluid cells of {}: parallel == serial push: {same}",
            a.cells()
        );
        assert!(same);
    }
    compare::<f64>("f64");
    compare::<f32>("f32");
    compare::<Fx64<56>>("fx64.56");
    assert!(!lbm_ref::fx::take_overflow());
}

#[test]
fn walls_at_rest_conserve_mass() {
    let mut sim = cluttered_box::<f64>();
    // all walls at rest and no force: mass is conserved, momentum is not
    let lid_cells: Vec<usize> = (0..sim.cells()).filter(|&i| sim.flag(i) == 2).collect();
    for i in lid_cells {
        let [x, y, z] = sim.coords(i);
        sim.set_flag(x, y, z, 1).unwrap();
    }
    sim.set_force(lbm_core::force::Force::uniform([0.0; 3])).unwrap();
    let (mass0, _) = sim.totals();
    sim.run(200);
    let (mass, _) = sim.totals();
    let drift = (mass - mass0).abs().to_f64();
    println!("box with walls at rest, 200 steps: mass drift {drift:.3e} (tolerance 1e-13)");
    assert!(drift < 1e-13);
}
