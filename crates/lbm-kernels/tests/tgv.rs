//! Three-dimensional Taylor-Green vortex in a periodic box: the kinetic energy must decay at
//! the analytic initial rate dE/dt = -6 nu k^2 E.

mod common;

use std::f64::consts::PI;

use common::BoxSim;
use lbm_core::PATCH_CELLS;
use lbm_kernels::{AxisBc, Params};

fn kinetic_energy(sim: &BoxSim) -> f64 {
    let mut e = 0.0;
    for p in 0..sim.level.n_patches() {
        for c in 0..PATCH_CELLS {
            let m = sim.level.macro_at(p, c);
            e += 0.5 * (m[1] * m[1] + m[2] * m[2] + m[3] * m[3]);
        }
    }
    e
}

/// Viscosity measured from the energy decay between the steps `t1` and `t2`, over the set one.
fn tgv_viscosity(n: usize, u0: f64, params: Params, t1: usize, t2: usize, threads: usize) -> f64 {
    let k = 2.0 * PI / n as f64;
    let mut sim = BoxSim::new([n / 4; 3], [AxisBc::Periodic; 3], vec![], params, threads);
    sim.init(|x| {
        let (x, y, z) = (
            k * (x[0] as f64 + 0.5),
            k * (x[1] as f64 + 0.5),
            k * (x[2] as f64 + 0.5),
        );
        let u = [
            u0 * x.sin() * y.cos() * z.cos(),
            -u0 * x.cos() * y.sin() * z.cos(),
            0.0,
        ];
        // pressure of the incompressible solution; drho = 3 p
        let p = u0 * u0 / 16.0 * ((2.0 * x).cos() + (2.0 * y).cos()) * ((2.0 * z).cos() + 2.0);
        (1.0 + 3.0 * p, u)
    });
    let mut e1 = 0.0;
    for step in 0..t2 {
        if step == t1 {
            sim.macros();
            e1 = kinetic_energy(&sim);
        }
        sim.step();
    }
    sim.macros();
    let e2 = kinetic_energy(&sim);
    -(e2 / e1).ln() / (6.0 * k * k * (t2 - t1) as f64) / params.nu
}

#[test]
fn taylor_green_energy_decays_at_the_analytic_rate() {
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(16);
    let nu = 0.02;
    let mut plain = Params::without_gradient(nu, 0.6);
    plain.omega2 = Some(1.0);

    // Reynolds number 0.25: the flow stays the decaying initial mode (the transfer to
    // harmonics adds to the decay in proportion to Re^2), and the measured viscosity
    // converges to the set one at second order. Diffusive scaling: twice the resolution at
    // half the velocity and four times the steps, so the window covers the same part of
    // the decay. It starts after the start-up transient of the equilibrium initial state.
    println!(
        "3D Taylor-Green vortex, nu = {nu}, nu_measured / nu from the kinetic energy decay ({threads} threads):"
    );
    let mut errors = Vec::new();
    for (n, u0, t1, t2) in [(32usize, 0.001, 30usize, 90usize), (64, 0.0005, 120, 360)] {
        let k = 2.0 * PI / n as f64;
        let re = u0 / (nu * k);
        let ratio = tgv_viscosity(n, u0, plain, t1, t2, threads);
        println!("  cumulant only, {n}^3, U0 = {u0}, Re = {re:.2}, steps {t1}..{t2}: {ratio:.5}");
        errors.push(ratio - 1.0);
    }
    let order = (errors[0] / errors[1]).abs().log2();
    println!(
        "  error {:+.5} at 32^3, {:+.5} at 64^3: order {order:.2} (accepted 1.7..2.3), limit at 64^3: 2e-3",
        errors[0], errors[1]
    );
    assert!(errors[1].abs() < 2e-3);
    assert!((1.7..2.3).contains(&order));

    // Reynolds numbers 2.5 and 10 in an early window: the nonlinear transfer now shows, and
    // with the specification defaults (blend and WALE on) the subgrid viscosity adds to the
    // molecular one. The decay rate has to stay within 1 % of the analytic initial rate
    // without the subgrid model, and may be up to 10 % above it with the model.
    let k = 2.0 * PI / 64.0;
    for u0 in [0.005, 0.02] {
        let re = u0 / (nu * k);
        let ratio_plain = tgv_viscosity(64, u0, plain, 40, 240, threads);
        let ratio_default = tgv_viscosity(64, u0, Params::new(nu, 0.6), 40, 240, threads);
        println!(
            "  64^3, U0 = {u0}, Re = {re:.1}, steps 40..240: cumulant only {ratio_plain:.5} (limit 0.99..1.01), default (sigma 0.98, WALE) {ratio_default:.5} (limit 0.99..1.10)"
        );
        assert!((ratio_plain - 1.0).abs() < 0.01);
        assert!((0.99..1.10).contains(&ratio_default));
    }
}
