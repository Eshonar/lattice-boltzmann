//! Shear-wave and sound-wave checks of `docs/spec/collision.md` (the "필수 검증" items of
//! sections 4.3, 4.4 and 9). The setups are those of `tools/check_collision_spec.py`, and the
//! expected numbers are the ones that script prints (run of 2026-12-05).

use std::f64::consts::PI;

use lbm_ref::{Params, Sim};

const CS: f64 = 0.577_350_269_189_625_8; // 1 / sqrt(3)

fn params(nu: f64, omega2: f64, sigma: f64, correction: bool, defect: bool) -> Params<f64> {
    Params {
        nu,
        bulk_ratio: 0.0, // unused: omega2 is given
        omega2: Some(omega2),
        sigma,
        c_wale: 0.0,
        galilean_correction: correction,
        fd_defect: defect,
        momentum_closure: false,
        rest_from_sum: false,
        post_correction: true,
    }
}

/// Viscosity measured from the decay of one shear mode in a periodic `n x n x 1` box.
/// Axis-aligned: `u_y = eps sin(k x)`; diagonal: `(u_x, u_y) = (U0 + s, -s)` with
/// `s = eps sin(k (x + y))`.
fn shear_decay(
    n: usize,
    steps: usize,
    nu: f64,
    u0: f64,
    diagonal: bool,
    sigma: f64,
    correction: bool,
) -> f64 {
    let eps = 1e-4;
    let k = 2.0 * PI / n as f64;
    let phase = move |x: usize, y: usize| {
        if diagonal {
            k * (x + y) as f64
        } else {
            k * x as f64
        }
    };
    let mut sim = Sim::<f64>::new(n, n, 1, params(nu, 1.0, sigma, correction, true)).unwrap();
    sim.set_gradient_enabled(sigma < 1.0);
    sim.set_equilibrium(|x, y, _| {
        let s = eps * phase(x, y).sin();
        (
            1.0,
            if diagonal {
                [u0 + s, -s, 0.0]
            } else {
                [u0, s, 0.0]
            },
        )
    });
    let amplitude = |sim: &Sim<f64>| {
        let (mut re, mut im) = (0.0, 0.0);
        for (i, m) in sim.macroscopic().iter().enumerate() {
            let [x, y, _] = sim.coords(i);
            let v = if diagonal { m[1] - m[2] } else { m[2] };
            re += v * phase(x, y).cos();
            im -= v * phase(x, y).sin();
        }
        f64::hypot(re, im)
    };
    let (t1, t2) = (steps / 4, steps);
    sim.run(t1);
    let a1 = amplitude(&sim);
    sim.run(t2 - t1);
    let a2 = amplitude(&sim);
    let k2 = if diagonal { 2.0 * k * k } else { k * k };
    -(a2 / a1).ln() / (k2 * (t2 - t1) as f64)
}

/// Right-running plane sound wave in a periodic `n x 1 x 1` box over the background flow
/// `u0`. Returns the phase speed relative to the flow and the damping coefficient `Gamma`
/// of `exp(-Gamma k^2 t)`.
fn acoustic_wave(n: usize, steps: usize, par: Params<f64>, u0: f64) -> (f64, f64) {
    let eps = 1e-5;
    let k = 2.0 * PI / n as f64;
    let mut sim = Sim::<f64>::new(n, 1, 1, par).unwrap();
    sim.set_gradient_enabled(par.sigma < 1.0);
    sim.set_equilibrium(|x, _, _| {
        let s = eps * (k * x as f64).sin();
        (1.0 + s, [u0 + CS * s, 0.0, 0.0])
    });
    // complex amplitude of the right-running characteristic (drho + (u - u0) / cs) / 2
    let right_running = |sim: &Sim<f64>| {
        let (mut re, mut im) = (0.0, 0.0);
        for (x, m) in sim.macroscopic().iter().enumerate() {
            let v = m[0] + (m[1] - u0) / CS;
            re += v * (k * x as f64).cos();
            im -= v * (k * x as f64).sin();
        }
        (re / 2.0, im / 2.0)
    };
    let (t1, t2) = (steps / 4, steps);
    let mut unwrapped = 0.0;
    let mut prev = right_running(&sim);
    let mut r1 = prev;
    for step in 1..=t2 {
        sim.step();
        let r = right_running(&sim);
        if step > t1 {
            // phase of r / prev
            unwrapped += (r.1 * prev.0 - r.0 * prev.1).atan2(r.0 * prev.0 + r.1 * prev.1);
        }
        if step == t1 {
            r1 = r;
        }
        prev = r;
    }
    let r2 = prev;
    let dt = (t2 - t1) as f64;
    let speed = -unwrapped / (k * dt) - u0;
    let gamma = -(f64::hypot(r2.0, r2.1) / f64::hypot(r1.0, r1.1)).ln() / (k * k * dt);
    (speed, gamma)
}

fn expect(name: &str, measured: f64, want: f64, tol: f64) {
    println!("{name:<58} measured {measured:.5}   expected {want:.5} +- {tol:.0e}");
    assert!(
        (measured - want).abs() <= tol,
        "{name}: measured {measured}, expected {want} +- {tol}"
    );
}

#[test]
fn axis_shear_wave_viscosity() {
    let nu = 0.02;
    let plain = shear_decay(24, 240, nu, 0.0, false, 1.0, true) / nu;
    expect(
        "axis shear wave n=24: nu_measured / nu",
        plain,
        1.00443,
        1.5e-5,
    );
    let blend = shear_decay(24, 240, nu, 0.0, false, 0.9, true) / nu;
    expect("  with gradient blend sigma = 0.9", blend, 1.01122, 1.5e-5);
    assert!((plain - 1.0).abs() < 0.02 && (blend - 1.0).abs() < 0.03);
}

#[test]
fn shear_viscosity_converges_at_second_order() {
    // The same wave on three grids, run to the same viscous time nu k^2 t.
    let nu = 0.02;
    let mut errs = Vec::new();
    for n in [16usize, 32, 64] {
        let steps = 240 * n * n / (24 * 24);
        let e = (shear_decay(n, steps, nu, 0.0, false, 1.0, true) / nu - 1.0).abs();
        println!("axis shear wave n={n:>2}, {steps:>4} steps: |nu_measured / nu - 1| = {e:.3e}");
        errs.push(e);
    }
    let orders = [(errs[0] / errs[1]).log2(), (errs[1] / errs[2]).log2()];
    println!(
        "observed order of convergence: {:.3} (16 -> 32), {:.3} (32 -> 64); expected 2 +- 0.15",
        orders[0], orders[1]
    );
    for o in orders {
        assert!((o - 2.0).abs() < 0.15, "order {o}");
    }
}

#[test]
fn galilean_correction_removes_the_flow_dependence() {
    // Diagonal shear wave over a background flow, n = 12, 160 steps.
    let nu = 0.02;
    let flows = [0.0, 0.05, 0.1, 0.2];
    let run = |corr: bool| flows.map(|u0| shear_decay(12, 160, nu, u0, true, 1.0, corr) / nu);
    let on = run(true);
    let off = run(false);
    println!("diagonal shear wave n=12, nu_measured / nu at U0 = 0, 0.05, 0.1, 0.2");
    println!(
        "  correction on : {:.5} {:.5} {:.5} {:.5}",
        on[0], on[1], on[2], on[3]
    );
    println!(
        "  correction off: {:.5} {:.5} {:.5} {:.5}",
        off[0], off[1], off[2], off[3]
    );
    // numbers printed by tools/check_collision_spec.py for U0 = 0, 0.1, 0.2
    expect("correction on,  U0 = 0.0", on[0], 0.99771, 1.5e-5);
    expect("correction on,  U0 = 0.1", on[2], 0.99919, 1.5e-5);
    expect("correction on,  U0 = 0.2", on[3], 0.99243, 1.5e-5);
    expect("correction off, U0 = 0.0", off[0], 0.99771, 1.5e-5);
    expect("correction off, U0 = 0.1", off[2], 0.97739, 1.5e-5);
    expect("correction off, U0 = 0.2", off[3], 0.91340, 1.5e-5);
    let spread = |v: &[f64; 4], i: usize| (v[i] - v[0]).abs();
    println!(
        "  spread over U0 = 0..0.2: on {:.5}, off {:.5} (required: on < off / 4)",
        spread(&on, 3),
        spread(&off, 3)
    );
    println!(
        "  spread over U0 = 0..0.1 (the range named in section 4.4): on {:.5}, off {:.5}",
        spread(&on, 2).max(spread(&on, 1)),
        spread(&off, 2).max(spread(&off, 1))
    );
    assert!(spread(&on, 3) < 0.25 * spread(&off, 3));
    assert!(spread(&on, 2).max(spread(&on, 1)) < 0.25 * spread(&off, 2).max(spread(&off, 1)));
}

#[test]
fn sound_wave_speed_and_damping() {
    // n = 32, nu = 0.02, 400 steps; (omega2, U0, sigma, speed / cs, Gamma / theory)
    let nu = 0.02;
    let cases = [
        (1.0, 0.0, 1.0, 0.99976, 0.9982),
        (1.0, 0.1, 1.0, 0.99959, 0.9952),
        (1.6, 0.0, 1.0, 0.99898, 0.9999),
        (1.0, 0.0, 0.9, 0.99977, 0.9991),
    ];
    for (omega2, u0, sigma, want_speed, want_gamma) in cases {
        let (speed, gamma) = acoustic_wave(32, 400, params(nu, omega2, sigma, true, true), u0);
        let theory = 2.0 * nu / 3.0 + (1.0 / 9.0) * (1.0 / omega2 - 0.5);
        let tag = format!("omega2={omega2} U0={u0} sigma={sigma}");
        expect(
            &format!("sound wave {tag}: speed / cs"),
            speed / CS,
            want_speed,
            1.5e-5,
        );
        expect(
            &format!("sound wave {tag}: Gamma / theory"),
            gamma / theory,
            want_gamma,
            1.5e-4,
        );
        assert!((speed / CS - 1.0).abs() < 0.01 && (gamma / theory - 1.0).abs() < 0.05);
    }
}

#[test]
fn blended_sound_wave_damping_does_not_depend_on_the_flow() {
    // Section 4.3: n = 32, nu = 0.001, r_zeta = 0.6, sigma = 0.9, 600 steps.
    let nu = 1e-3;
    let par = |defect: bool| Params {
        nu,
        bulk_ratio: 0.6,
        omega2: None,
        sigma: 0.9,
        c_wale: 0.0,
        galilean_correction: true,
        fd_defect: defect,
        momentum_closure: false,
        rest_from_sum: false,
        post_correction: true,
    };
    let theory = 2.0 * nu / 3.0 + 0.6 * nu / 2.0;
    let ratio = |defect: bool, u0: f64| acoustic_wave(32, 600, par(defect), u0).1 / theory;
    let on = [ratio(true, 0.0), ratio(true, 0.173), ratio(true, -0.173)];
    let off = [ratio(false, 0.173), ratio(false, -0.173)];
    println!("sound wave with blend sigma=0.9, n=32, nu=0.001, r_zeta=0.6: Gamma / theory");
    expect("defect terms on,  U0 =  0", on[0], 1.0872, 1.5e-4);
    expect("defect terms on,  U0 = +0.173", on[1], 1.0644, 1.5e-4);
    expect("defect terms on,  U0 = -0.173", on[2], 1.0612, 1.5e-4);
    expect("defect terms off, U0 = +0.173", off[0], -0.2622, 1.5e-4);
    expect("defect terms off, U0 = -0.173", off[1], -0.0202, 1.5e-4);
    let spread = (on[1] - on[0]).abs().max((on[2] - on[0]).abs());
    println!("  spread over U0 with the terms: {spread:.4} (limit 0.05)");
    assert!(spread < 0.05);
    assert!(
        off[0] < 0.0 && off[1] < 0.0,
        "without the defect terms the wave must grow"
    );
}
