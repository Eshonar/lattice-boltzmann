//! What the reconstruction is worth at the start of a run (`docs/DESIGN.md` section 4.10):
//! a Taylor-Green vortex started from the analytic fields, and developed solutions whose
//! populations are discarded and rebuilt from density and velocity alone.

mod common;

use std::f64::consts::PI;

use common::*;
use lbm_ref::Sim;

/// Largest difference of the density deviation and of the velocity between two runs.
fn differences(a: &Sim<f64>, b: &Sim<f64>) -> (f64, f64) {
    let (ma, mb) = (a.macroscopic(), b.macroscopic());
    let mut d = (0.0f64, 0.0f64);
    for (x, y) in ma.iter().zip(&mb) {
        d.0 = d.0.max((x[0] - y[0]).abs());
        for k in 1..4 {
            d.1 = d.1.max((x[k] - y[k]).abs());
        }
    }
    d
}

struct TgvStart {
    /// Largest rms difference of the density to the incompressible analytic solution.
    rms_density_error: f64,
    /// Largest error of the decay rate of the kinetic energy from one step to the next,
    /// relative to the analytic rate.
    step_rate_error: f64,
    /// Error of the decay rate over the first 100 steps.
    mean_rate_error: f64,
    density: Vec<Vec<f64>>,
}

fn tgv_start(n: usize, nu: f64, u0: f64, equilibrium_only: bool, steps: usize) -> TgvStart {
    let flow = Flow::TaylorGreen { u0, base: [0.0; 3] };
    let k = 2.0 * PI / n as f64;
    let par = params(nu, 0.98);
    let target = lbm_init::Target::dense_box([n, n, 1], [0.0; 3], 1.0, [true; 3]);
    let mac0 = flow_macros(flow, n, &target);
    let mut sim = sim_from_macros([n, n, 1], &mac0, par, equilibrium_only);
    let e0 = kinetic_energy(&sim.macroscopic());
    let mut out = TgvStart {
        rms_density_error: 0.0,
        step_rate_error: 0.0,
        mean_rate_error: 0.0,
        density: Vec::new(),
    };
    let mut e_prev = e0;
    for step in 1..=steps {
        sim.step();
        let mac = sim.macroscopic();
        let decay = (-4.0 * nu * k * k * step as f64).exp();
        let mut s2 = 0.0;
        for (m, m0) in mac.iter().zip(&mac0) {
            let d = m[0] - m0[0] * decay;
            s2 += d * d;
        }
        out.rms_density_error = out.rms_density_error.max((s2 / mac.len() as f64).sqrt());
        let e = kinetic_energy(&mac);
        let rate = -(e / e_prev).ln() / (4.0 * nu * k * k);
        out.step_rate_error = out.step_rate_error.max((rate - 1.0).abs());
        if step == 100 {
            out.mean_rate_error = -(e / e0).ln() / (4.0 * nu * k * k * 100.0) - 1.0;
        }
        e_prev = e;
        out.density.push(mac.iter().map(|m| m[0]).collect());
    }
    out
}

#[test]
fn taylor_green_vortex_from_the_analytic_fields() {
    let (nu, u0, steps) = (0.001, 0.02, 300);
    println!(
        "Taylor-Green vortex, 2D, from the analytic incompressible fields; nu = {nu}, u0 = {u0} \
         (Mach {:.3}), sigma = 0.98, first {steps} steps",
        u0 / CS
    );
    println!(
        "    cells  start          rms density error   step-to-step decay rate error   \
         decay rate error over 100 steps"
    );
    for n in [32usize, 64] {
        let eq = tgv_start(n, nu, u0, true, steps);
        let rec = tgv_start(n, nu, u0, false, steps);
        for (name, r) in [("equilibrium  ", &eq), ("reconstructed", &rec)] {
            println!(
                "    {n:>5}  {name}  {:>17.3e}   {:>29.3e}   {:>+31.3e}",
                r.rms_density_error, r.step_rate_error, r.mean_rate_error
            );
        }
        // What the missing non-equilibrium part adds: the difference of the two runs.
        let mut between = 0.0f64;
        for (a, b) in eq.density.iter().zip(&rec.density) {
            let s2: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
            between = between.max((s2 / a.len() as f64).sqrt());
        }
        let amplitude = 1.5 * u0 * u0;
        println!(
            "           rms density difference between the two runs {between:.3e}; density \
             amplitude of the vortex {amplitude:.3e}"
        );
        println!(
            "           accepted: step rate error of the reconstruction below 1/100 of the \
             equilibrium start, rate error over 100 steps below 5 % and below 1/10; density error not larger"
        );
        assert!(rec.step_rate_error < 0.01 * eq.step_rate_error);
        assert!(rec.rms_density_error <= 1.02 * eq.rms_density_error);
        assert!(
            rec.mean_rate_error.abs() < 0.05
                && rec.mean_rate_error.abs() < 0.1 * eq.mean_rate_error.abs()
        );
    }
}

/// Develops `flow`, then continues three ways: untouched, with the populations rebuilt from
/// density and velocity by the reconstruction, and rebuilt as equilibrium only. Prints the
/// differences to the untouched run step by step and returns the largest density
/// differences of the two rebuilt runs relative to `scale`.
fn interrupt(
    name: &str,
    flow: Flow,
    dims: [usize; 3],
    nu: f64,
    develop: usize,
    scale: f64,
) -> (f64, f64) {
    let par = params(nu, 0.98);
    let mut reference = sim_from_flow(dims, flow, par);
    reference.run(develop);
    let mac = reference.macroscopic();
    let mut rebuilt = sim_from_macros(dims, &mac, par, false);
    let mut equilibrium = sim_from_macros(dims, &mac, par, true);
    // The rebuilt states carry exactly the density and velocity of the reference.
    let (d0, v0) = differences(&reference, &rebuilt);
    println!(
        "{name}: {} x {} x {} cells, nu = {nu}, sigma = 0.98, interrupted after {develop} steps",
        dims[0], dims[1], dims[2]
    );
    println!(
        "    at the interruption the rebuilt state differs by {d0:.1e} in density and {v0:.1e} \
         in velocity (tolerance 1e-15)"
    );
    assert!(d0 < 1e-15 && v0 < 1e-15);
    println!(
        "    density differences are given relative to {scale:.3e}, the density amplitude of the flow"
    );
    println!(
        "    steps after   reconstructed: density   velocity     equilibrium: density   velocity"
    );
    let mut worst = (0.0f64, 0.0f64);
    let marks = [1usize, 2, 3, 5, 10, 20, 50, 100, 200];
    for step in 1..=200 {
        reference.step();
        rebuilt.step();
        equilibrium.step();
        let (dr, vr) = differences(&reference, &rebuilt);
        let (de, ve) = differences(&reference, &equilibrium);
        worst.0 = worst.0.max(dr / scale);
        worst.1 = worst.1.max(de / scale);
        if marks.contains(&step) {
            println!(
                "    {step:>11}   {:>22.3e}   {vr:>8.2e}     {:>20.3e}   {ve:>8.2e}",
                dr / scale,
                de / scale
            );
        }
    }
    println!(
        "    largest density difference over 200 steps: reconstructed {:.3e}, equilibrium {:.3e} \
         (ratio {:.0})",
        worst.0,
        worst.1,
        worst.1 / worst.0
    );
    worst
}

#[test]
fn interrupted_vortex_continues_close_to_the_uninterrupted_run() {
    let u0 = 0.02;
    let flow = Flow::TaylorGreen {
        u0,
        base: [0.08, 0.05, 0.0],
    };
    for n in [32usize, 64] {
        let (rec, eq) = interrupt(
            "Taylor-Green vortex, 2D, on the flow (0.08, 0.05)",
            flow,
            [n, n, 1],
            0.001,
            600,
            1.5 * u0 * u0,
        );
        println!("    accepted: reconstructed below 1/10 of equilibrium");
        assert!(rec < 0.1 * eq, "{rec} vs {eq}");
    }
}

#[test]
fn interrupted_sound_wave_continues_close_to_the_uninterrupted_run() {
    let eps = 1e-4;
    for (n, u0) in [(32usize, 0.0), (32, 0.15), (64, 0.0)] {
        let flow = Flow::Sound {
            eps,
            base: [u0, 0.0, 0.0],
        };
        let (rec, eq) = interrupt(
            &format!("plane sound wave on the flow {u0}"),
            flow,
            [n, 1, 1],
            0.001,
            600,
            eps,
        );
        println!("    accepted: reconstructed below 1/10 of equilibrium");
        assert!(rec < 0.1 * eq, "{rec} vs {eq}");
    }
}
