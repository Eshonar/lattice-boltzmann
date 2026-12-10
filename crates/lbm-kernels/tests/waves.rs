//! Periodic wave tests of the full step (macro pass, gradients, collision, push): shear-wave
//! viscosity and plane sound waves, as required by `docs/spec/collision.md` sections 4.3,
//! 4.4 and 9. The set-ups repeat `tools/check_collision_spec.py`, whose printed numbers are
//! the expected values here; the kernels must reproduce them, not merely come close to the
//! theory.

mod common;

use std::f64::consts::PI;

use common::{BoxSim, Cplx, project};
use lbm_kernels::{AxisBc, Params};

const PERIODIC: [AxisBc; 3] = [AxisBc::Periodic; 3];

/// Viscosity measured from the decay of one shear mode in a periodic n x n x 4 box,
/// divided by the set viscosity. `omega2` is fixed at 1 as in the reference script.
fn shear_decay(n: usize, steps: usize, nu: f64, u0: f64, diagonal: bool, sigma: f64) -> f64 {
    let eps = 1e-4;
    let k = 2.0 * PI / n as f64;
    let phase = move |x: [usize; 3]| {
        if diagonal {
            k * (x[0] + x[1]) as f64
        } else {
            k * x[0] as f64
        }
    };
    let mut params = Params::without_gradient(nu, 0.6);
    params.omega2 = Some(1.0);
    params.sigma = sigma;
    let mut sim = BoxSim::new([n / 4, n / 4, 1], PERIODIC, vec![], params, 4);
    sim.init(|x| {
        let s = eps * phase(x).sin();
        (
            1.0,
            if diagonal {
                [u0 + s, -s, 0.0]
            } else {
                [u0, s, 0.0]
            },
        )
    });
    let k2 = if diagonal { 2.0 * k * k } else { k * k };
    let amplitude = |sim: &BoxSim| {
        project(
            &sim.grid,
            &sim.level,
            |_, m| if diagonal { m[1] - m[2] } else { m[2] },
            phase,
        )
        .abs()
    };
    let (t1, t2) = (steps / 4, steps);
    let mut a1 = 0.0;
    for step in 0..t2 {
        if step == t1 {
            sim.macros();
            a1 = amplitude(&sim);
        }
        sim.step();
    }
    sim.macros();
    let a2 = amplitude(&sim);
    -(a2 / a1).ln() / (k2 * (t2 - t1) as f64) / nu
}

#[test]
fn shear_wave_viscosity_matches_reference_script() {
    // expected values: output of tools/check_collision_spec.py (5 printed decimals)
    const TOL: f64 = 2e-5;
    let nu = 0.02;
    let axis = shear_decay(24, 240, nu, 0.0, false, 1.0);
    let axis_blend = shear_decay(24, 240, nu, 0.0, false, 0.9);
    println!("axis shear wave, n=24, nu=0.02 (nu_measured / nu):");
    println!("  cumulant only        {axis:.5}   reference 1.00443   (tolerance {TOL:.0e})");
    println!("  blend sigma = 0.9    {axis_blend:.5}   reference 1.01122   (tolerance {TOL:.0e})");
    assert!((axis - 1.00443).abs() < TOL);
    assert!((axis_blend - 1.01122).abs() < TOL);

    let want = [(0.0, 0.99771), (0.1, 0.99919), (0.2, 0.99243)];
    let got: Vec<f64> = want
        .iter()
        .map(|&(u0, _)| shear_decay(12, 160, nu, u0, true, 1.0))
        .collect();
    println!("diagonal shear wave over a background flow, n=12, nu=0.02 (nu_measured / nu):");
    for (g, (u0, w)) in got.iter().zip(want) {
        println!("  U0 = {u0:.1}   {g:.5}   reference {w:.5}   (tolerance {TOL:.0e})");
        assert!((g - w).abs() < TOL);
    }
    let spread = (got[2] - got[0]).abs();
    println!(
        "  spread over U0 = 0..0.2: {spread:.5} (reference: 0.00528 with the Galilean correction, \
         0.08431 without it)"
    );
    assert!(spread < 0.01);
}

#[test]
fn shear_wave_viscosity_converges_at_second_order() {
    // Spec section 9: the measured viscosity approaches the set one as k^2. The run length
    // scales with n^2, so every resolution covers the same part of the decay.
    let nu = 0.02;
    println!("axis shear wave, grid convergence of the viscosity error (nu = 0.02):");
    // The blend adds the truncation error of the central difference, so its error constant
    // is about 2.5 times larger; the order is the same.
    for (label, sigma, limit) in [
        ("cumulant only", 1.0, 1e-3),
        ("blend sigma = 0.9", 0.9, 2e-3),
    ] {
        let mut errors = Vec::new();
        for n in [16usize, 32, 64] {
            let steps = 240 * n * n / (24 * 24);
            let err = shear_decay(n, steps, nu, 0.0, false, sigma) - 1.0;
            errors.push(err);
            println!("  {label:<18} n = {n:<3} steps = {steps:<5} nu_measured/nu - 1 = {err:+.6}");
        }
        let o1 = (errors[0] / errors[1]).abs().log2();
        let o2 = (errors[1] / errors[2]).abs().log2();
        println!(
            "  {label:<18} observed order {o1:.2} (16 -> 32), {o2:.2} (32 -> 64); expected 2, accepted 1.8..2.2"
        );
        assert!((1.8..2.2).contains(&o1) && (1.8..2.2).contains(&o2));
        println!(
            "  {label:<18} error at n = 64: {:.6} (limit {limit:.0e})",
            errors[2].abs()
        );
        assert!(errors[2].abs() < limit, "error at n = 64 is {}", errors[2]);
    }
}

/// Right-running plane sound wave in a periodic n x 4 x 4 box over a background flow u0.
/// Returns (phase speed relative to the flow / c_s, damping coefficient Gamma).
fn acoustic_wave(n: usize, steps: usize, params: Params, u0: f64) -> (f64, f64) {
    let eps = 1e-5;
    let k = 2.0 * PI / n as f64;
    let cs = 1.0 / 3.0f64.sqrt();
    let mut sim = BoxSim::new([n / 4, 1, 1], PERIODIC, vec![], params, 2);
    sim.init(|x| {
        let s = eps * (k * x[0] as f64).sin();
        (1.0 + s, [u0 + cs * s, 0.0, 0.0])
    });
    let right_running = |sim: &BoxSim| {
        project(
            &sim.grid,
            &sim.level,
            |_, m| m[0] + (m[1] - u0) / cs,
            |x| k * x[0] as f64,
        )
    };
    let (t1, t2) = (steps / 4, steps);
    let mut unwrapped = 0.0;
    let mut prev: Option<Cplx> = None;
    let (mut r1, mut r2) = (0.0, 0.0);
    for step in 0..=t2 {
        sim.macros();
        let r = right_running(&sim);
        if let Some(p) = prev
            && step > t1
        {
            unwrapped += r.div(p).arg();
        }
        prev = Some(r);
        if step == t1 {
            r1 = r.abs();
        }
        if step == t2 {
            r2 = r.abs();
            break;
        }
        sim.finish_step();
    }
    let speed = -unwrapped / (k * (t2 - t1) as f64) - u0;
    let gamma = -(r2 / r1).ln() / (k * k * (t2 - t1) as f64);
    (speed / cs, gamma)
}

#[test]
fn sound_wave_speed_and_damping_match_reference_script() {
    // (omega2, U0, sigma) -> (speed / c_s, Gamma / theory) printed by the reference script
    const TOL_SPEED: f64 = 2e-5;
    const TOL_GAMMA: f64 = 2e-4;
    let nu = 0.02;
    let cases = [
        (1.0, 0.0, 1.0, 0.99976, 0.9982),
        (1.0, 0.1, 1.0, 0.99959, 0.9952),
        (1.6, 0.0, 1.0, 0.99898, 0.9999),
        (1.0, 0.0, 0.9, 0.99977, 0.9991),
    ];
    println!(
        "plane sound wave, n=32, nu=0.02, 400 steps (theory: speed 1/sqrt(3), Gamma = 2nu/3 + zeta/2):"
    );
    for (omega2, u0, sigma, want_speed, want_gamma) in cases {
        let mut p = Params::without_gradient(nu, 0.6);
        p.omega2 = Some(omega2);
        p.sigma = sigma;
        let (speed, gamma) = acoustic_wave(32, 400, p, u0);
        let theory = 2.0 * nu / 3.0 + (1.0 / 9.0) * (1.0 / omega2 - 0.5);
        let ratio = gamma / theory;
        println!(
            "  omega2={omega2:.1} U0={u0:.1} sigma={sigma:.1}: speed/c_s {speed:.5} (reference {want_speed:.5}, \
             tolerance {TOL_SPEED:.0e}), Gamma {gamma:.5} = {ratio:.4} of theory (reference {want_gamma:.4}, \
             tolerance {TOL_GAMMA:.0e})"
        );
        assert!((speed - want_speed).abs() < TOL_SPEED);
        assert!((ratio - want_gamma).abs() < TOL_GAMMA);
    }
}

#[test]
fn sound_wave_over_a_flow_with_blend_keeps_its_damping() {
    // Spec section 4.3, required check: with the lattice defect terms in the finite-difference
    // stress the damping does not depend on the background flow. Without them the wave is
    // amplified at U0 = +-0.173 (the reference script measures Gamma / theory = -0.26 and -0.02).
    const TOL: f64 = 2e-4;
    let nu = 1e-3;
    let r_zeta = 0.6;
    let theory = 2.0 * nu / 3.0 + r_zeta * nu / 2.0;
    let mut p = Params::without_gradient(nu, r_zeta);
    p.sigma = 0.9;
    let want = [(0.0, 1.0872), (0.173, 1.0644), (-0.173, 1.0612)];
    println!("sound wave over a flow with blend sigma=0.9, n=32, nu=0.001, r_zeta=0.6, 600 steps:");
    let mut ratios = Vec::new();
    for (u0, w) in want {
        let (speed, gamma) = acoustic_wave(32, 600, p, u0);
        let ratio = gamma / theory;
        println!(
            "  U0 = {u0:+.3}: Gamma / theory = {ratio:.4} (reference {w:.4}, tolerance {TOL:.0e}), speed/c_s {speed:.5}"
        );
        assert!((ratio - w).abs() < TOL);
        ratios.push(ratio);
    }
    let spread = ratios
        .iter()
        .map(|r| (r - ratios[0]).abs())
        .fold(0.0, f64::max);
    println!("  spread over U0: {spread:.4} (limit 0.05)");
    assert!(spread < 0.05);
}

#[test]
fn sound_wave_with_default_parameters() {
    // DESIGN.md section 4.5 quotes the single-level baseline at wavelength 32: speed within
    // 0.02 % and damping within 0.5 % of theory. Here with the specification defaults
    // (sigma = 0.98, WALE on) and the physical bulk viscosity of air.
    let nu = 0.02;
    let r_zeta = 0.6;
    let p = Params::new(nu, r_zeta);
    let theory = 2.0 * nu / 3.0 + r_zeta * nu / 2.0;
    println!(
        "plane sound wave with default parameters (sigma=0.98, C_w=0.325), nu=0.02, r_zeta=0.6:"
    );
    for (n, steps) in [(32usize, 400usize), (64, 1600)] {
        let (speed, gamma) = acoustic_wave(n, steps, p, 0.0);
        let ratio = gamma / theory;
        println!(
            "  n = {n}: speed/c_s {speed:.5}, Gamma {gamma:.6} = {ratio:.4} of theory {theory:.6}"
        );
        if n == 32 {
            assert!((speed - 1.0).abs() < 1.5e-3, "speed off by {}", speed - 1.0);
            assert!((ratio - 1.0).abs() < 0.02, "damping off by {}", ratio - 1.0);
        } else {
            assert!((speed - 1.0).abs() < 4e-4, "speed off by {}", speed - 1.0);
            assert!(
                (ratio - 1.0).abs() < 0.005,
                "damping off by {}",
                ratio - 1.0
            );
        }
    }
}
