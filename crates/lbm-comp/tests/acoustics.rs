//! Linear waves of the compressible model (report section 5): adiabatic sound speed,
//! attenuation with shear, bulk and thermal parts, Doppler shift in a moving fluid, and the
//! decay of an entropy (temperature) wave by heat conduction.

use std::f64::consts::PI;

use lbm_comp::{CompParams, CompSim, M_DRHO, M_THETA, Sensor};

fn params(nu: f64, sigma: f64, prandtl: f64) -> CompParams {
    let mut p = CompParams::air(nu, 0.6);
    p.base.sigma = sigma;
    p.base.c_wale = 0.0;
    p.prandtl = prandtl;
    p.sensor = Sensor::OFF;
    // fixed blend factor: the schedule would lower sigma at rest
    p.sigma_schedule = None;
    p
}

/// Plane sound wave running in direction `dir` (+1 or -1) over the background flow `u0` in a
/// periodic `n x 1 x 1` box at temperature ratio `theta0`. Returns the lab-frame phase speed
/// and the damping coefficient `Gamma` of `exp(-Gamma k^2 t)`.
fn sound_wave(
    n: usize,
    steps: usize,
    par: CompParams,
    theta0: f64,
    u0: f64,
    dir: f64,
) -> (f64, f64) {
    let eps = 1e-6;
    let g = par.gamma;
    let c = (g * theta0 / 3.0).sqrt();
    let k = 2.0 * PI / n as f64;
    let mut sim = CompSim::new(n, 1, 1, par);
    sim.set_state(|x, _, _| {
        let s = eps * (k * x as f64).sin();
        let rho = 1.0 + s;
        (
            rho,
            [u0 + dir * c * s, 0.0, 0.0],
            theta0 * lbm_comp::rho_pow(rho, g),
        )
    });
    let amp = |sim: &CompSim| {
        let (mut re, mut im) = (0.0, 0.0);
        for (x, m) in sim.macroscopic().iter().enumerate() {
            let v = c * m[M_DRHO] + dir * (m[1] - u0);
            re += v * (k * x as f64).cos();
            im -= v * (k * x as f64).sin();
        }
        (re, im)
    };
    let (t1, t2) = (steps / 4, steps);
    let mut prev = amp(&sim);
    let mut r1 = prev;
    let mut unwrapped = 0.0;
    for step in 1..=t2 {
        sim.step();
        let r = amp(&sim);
        if step > t1 {
            unwrapped += (r.1 * prev.0 - r.0 * prev.1).atan2(r.0 * prev.0 + r.1 * prev.1);
        }
        if step == t1 {
            r1 = r;
        }
        prev = r;
    }
    let dt = (t2 - t1) as f64;
    let speed = -unwrapped / (k * dt);
    let gamma = -(f64::hypot(prev.0, prev.1) / f64::hypot(r1.0, r1.1)).ln() / (k * k * dt);
    (speed, gamma)
}

/// Standing temperature wave at uniform pressure; returns the measured diffusivity of
/// `exp(-chi k^2 t)`.
fn entropy_wave_decay(n: usize, steps: usize, par: CompParams, theta0: f64) -> f64 {
    let eps = 1e-4;
    let k = 2.0 * PI / n as f64;
    let mut sim = CompSim::new(n, 1, 1, par);
    // p = rho theta / 3 uniform
    sim.set_state(|x, _, _| {
        let th = theta0 * (1.0 + eps * (k * x as f64).cos());
        (theta0 / th, [0.0; 3], th)
    });
    let amp = |sim: &CompSim| {
        let mut s = 0.0;
        for (x, m) in sim.macroscopic().iter().enumerate() {
            s += (m[M_THETA] - theta0) * (k * x as f64).cos();
        }
        s
    };
    let t1 = steps / 4;
    sim.run(t1);
    let a1 = amp(&sim);
    sim.run(steps - t1);
    let a2 = amp(&sim);
    -(a2 / a1).ln() / (k * k * (steps - t1) as f64)
}

#[test]
fn sound_speed_and_attenuation_follow_theory() {
    let nu = 0.005;
    let n = 32;
    let steps = 2000;
    let mut worst_c = 0.0f64;
    let mut worst_g = 0.0f64;
    println!(
        "{:>6} {:>7} {:>4} {:>6} | {:>9} {:>9} {:>9} | {:>10} {:>10} {:>8}",
        "theta",
        "u0",
        "dir",
        "sigma",
        "c meas",
        "c theory",
        "rel err",
        "Gamma meas",
        "Gamma th",
        "ratio"
    );
    for &sigma in &[1.0, 0.98] {
        for &theta0 in &[0.8, 1.0, 1.25] {
            for &(u0, dir) in &[(0.0, 1.0), (0.15, 1.0), (0.15, -1.0), (-0.15, 1.0)] {
                let par = params(nu, sigma, 0.71);
                let g = par.gamma;
                let c = (g * theta0 / 3.0).sqrt();
                let (speed, gam) = sound_wave(n, steps, par, theta0, u0, dir);
                let c_rel = dir * (speed - u0);
                let gamma_th = 0.5 * (4.0 / 3.0 * nu + 0.6 * nu + (g - 1.0) * nu / 0.71);
                let err_c = c_rel / c - 1.0;
                let ratio = gam / gamma_th;
                println!(
                    "{theta0:>6.2} {u0:>7.3} {dir:>4.0} {sigma:>6.2} | {c_rel:>9.6} {c:>9.6} {err_c:>+9.2e} | {gam:>10.3e} {gamma_th:>10.3e} {ratio:>8.4}"
                );
                if sigma == 1.0 {
                    worst_c = worst_c.max(err_c.abs());
                    worst_g = worst_g.max((ratio - 1.0).abs());
                }
            }
        }
    }
    println!(
        "sigma = 1: worst sound-speed error {worst_c:.2e} (tol 2e-3), worst attenuation error {worst_g:.3} (tol 0.03)"
    );
    assert!(worst_c < 2e-3);
    assert!(worst_g < 0.03);
}

#[test]
fn heat_conduction_damps_sound_and_entropy_waves() {
    let nu = 0.005;
    // sound: the thermal part of the attenuation
    let theta0 = 1.0;
    let (_, with) = sound_wave(32, 2000, params(nu, 1.0, 0.71), theta0, 0.0, 1.0);
    let (_, without) = sound_wave(32, 2000, params(nu, 1.0, 1e12), theta0, 0.0, 1.0);
    let thermal = with - without;
    let want = 0.5 * 0.4 * nu / 0.71;
    println!(
        "thermal part of the sound attenuation: measured {thermal:.4e}, theory (gamma-1) nu / (2 Pr) = {want:.4e}, ratio {:.4} (tol 0.05)",
        thermal / want
    );
    assert!((thermal / want - 1.0).abs() < 0.05);
    // entropy wave at rest: diffusivity nu / Pr at constant pressure. The transport of the
    // entropy that the total energy follows (spec 6.4) adds the fourth-order damping
    // theta k^4 / 24 of its modified equation, a diffusivity theta k^2 / 24 at wavenumber k:
    // the measurement at 32 and 64 cells per wavelength gives both parts.
    let want = nu / 0.71;
    for &theta0 in &[0.8, 1.0, 1.25] {
        let chi32 = entropy_wave_decay(32, 4000, params(nu, 1.0, 0.71), theta0);
        let chi64 = entropy_wave_decay(64, 16000, params(nu, 1.0, 0.71), theta0);
        let physical = (4.0 * chi64 - chi32) / 3.0;
        let k = 2.0 * PI / 32.0;
        let numerical = chi32 - physical;
        let predicted = theta0 * k * k / 24.0;
        println!(
            "entropy wave, theta {theta0}: diffusivity at 32 / 64 cells {chi32:.4e} / {chi64:.4e}; extrapolated {physical:.4e}, theory nu / Pr = {want:.4e}, ratio {:.4} (tol 0.01); numerical part at 32 cells {numerical:.3e}, theta k^2 / 24 = {predicted:.3e}, ratio {:.3} (tol 0.05)",
            physical / want,
            numerical / predicted
        );
        assert!((physical / want - 1.0).abs() < 0.01);
        assert!((numerical / predicted - 1.0).abs() < 0.05);
    }
}

/// Attenuation of a sound wave over a moving fluid for the ways of correcting the D3Q27 defect
/// (report section 3): the kinetic Galilean correction of `collision.md` 4.4 leaves an error
/// that grows like `U0^3`; the finite-difference source of the whole defect does not.
#[test]
fn defect_variants_compared_over_moving_fluid() {
    use lbm_comp::DefectScheme;
    let nu = 0.005;
    let variants: [(&str, f64, DefectScheme, bool); 6] = [
        (
            "gamma 1, collision.md (kinetic)",
            1.0,
            DefectScheme::Off,
            false,
        ),
        (
            "gamma 1, FD whole defect",
            1.0,
            DefectScheme::Characteristic,
            true,
        ),
        ("gamma 1.4, no source", 1.4, DefectScheme::Off, false),
        (
            "gamma 1.4, kinetic cubic + central",
            1.4,
            DefectScheme::Central,
            false,
        ),
        (
            "gamma 1.4, FD whole defect, central",
            1.4,
            DefectScheme::Central,
            true,
        ),
        (
            "gamma 1.4, FD whole defect, charact.",
            1.4,
            DefectScheme::Characteristic,
            true,
        ),
    ];
    let speeds = [-0.3, -0.15, 0.0, 0.15, 0.3];
    print!("{:<38}", "attenuation ratio meas/theory, U0 =");
    for u0 in speeds {
        print!(" {u0:>+8.2}");
    }
    println!();
    let mut worst_fd = 0.0f64;
    for (name, gamma, defect, cubic) in variants {
        print!("{name:<38}");
        for u0 in speeds {
            let mut par = params(nu, 1.0, 0.71);
            par.gamma = gamma;
            par.defect = defect;
            par.cubic_fd = cubic;
            if gamma == 1.0 {
                par.entropy = false;
            }
            let (_, gam) = sound_wave(32, 2000, par, 1.0, u0, 1.0);
            let th = 0.5 * (4.0 / 3.0 * nu + 0.6 * nu + (gamma - 1.0) * nu / 0.71);
            let ratio = gam / th;
            print!(" {ratio:>8.4}");
            if cubic {
                worst_fd = worst_fd.max((ratio - 1.0).abs());
            }
        }
        println!();
    }
    println!("FD whole defect: worst attenuation error {worst_fd:.4} (tol 0.02)");
    assert!(worst_fd < 0.02);
}

/// Sound at the operating point (report 4.4): the lower blend factor that stability needs adds
/// numerical attenuation. theta 0.55, nu 1.3e-4; at rest with fixed sigma, and over the moving
/// fluid (Mach 0.3 and 0.75, both directions) with the default schedule. About 90 s.
#[test]
#[ignore]
fn attenuation_at_the_operating_point() {
    let nu = 1.3e-4;
    let theta = 0.55;
    let c = (1.4 * theta / 3.0f64).sqrt();
    let th = 0.5 * (4.0 / 3.0 * nu + 0.6 * nu + 0.4 * nu / 0.71);
    println!("theta {theta}, nu {nu:.1e}: attenuation measured / physical, sound-speed error");
    for n in [32usize, 64] {
        let steps = 1200 * n;
        let mut line = String::new();
        for sigma in [0.98, 0.9, 0.5, 0.0] {
            let par = params(nu, sigma, 0.71);
            let (speed, gam) = sound_wave(n, steps, par, theta, 0.0, 1.0);
            line += &format!(
                "  sigma {sigma}: {:.2} ({:+.1e})",
                gam / th,
                speed / c - 1.0
            );
        }
        println!("  rest, {n} cells per wavelength:{line}");
    }
    let mut worst_c = 0.0f64;
    for n in [32usize, 64] {
        let steps = 1200 * n;
        let mut line = String::new();
        for mach in [0.3, 0.75] {
            for dir in [1.0, -1.0] {
                let mut par = params(nu, 0.98, 0.71);
                par.sigma_schedule = Some(lbm_comp::SigmaSchedule::DEFAULT);
                let u0 = mach * c;
                let (speed, gam) = sound_wave(n, steps, par, theta, u0, dir);
                let err = dir * (speed - u0) / c - 1.0;
                if n == 64 {
                    worst_c = worst_c.max(err.abs());
                }
                line += &format!("  M {mach} dir {dir:+}: {:.2} ({err:+.1e})", gam / th);
            }
        }
        println!("  schedule, {n} cells per wavelength:{line}");
    }
    println!("schedule, 64 cells: worst sound-speed error {worst_c:.2e} (tol 5e-3)");
    assert!(worst_c < 5e-3);
}

/// Sound waves over the moving fluid for the upwind switch variants of the defect source
/// (spec 4.2), written to `runs/comp/upwind_switch_sound.txt`: theta 0.55, nu 1.3e-4, the
/// default blend schedule, 64 cells per wavelength, Mach 0.3 to 1.2 (about two minutes).
#[test]
#[ignore]
fn upwind_switch_sound() {
    use std::io::Write;
    std::fs::create_dir_all("../../runs/comp").unwrap();
    let mut out = std::fs::File::create("../../runs/comp/upwind_switch_sound.txt").unwrap();
    let nu = 1.3e-4;
    let n = 64;
    writeln!(out, "plane sound wave, {n} cells per wavelength, nu {nu:.1e}, default schedule; attenuation measured / physical (sound-speed error)").unwrap();
    for (name, sw) in [
        ("ramp M 0.9 -> 1.1", [0.9, 1.1]),
        ("ramp M 0.8 -> 0.9", [0.8, 0.9]),
        ("upwind along u everywhere", [0.0, 0.0]),
    ] {
        let mut line = String::new();
        for (theta, mach) in [(0.55, 0.0), (0.55, 0.3), (0.55, 0.75), (0.5, 0.95), (0.48, 1.2)] {
            let c = (1.4 * theta / 3.0f64).sqrt();
            let th = 0.5 * (4.0 / 3.0 * nu + 0.6 * nu + 0.4 * nu / 0.71);
            for dir in [1.0, -1.0] {
                let mut par = params(nu, 0.98, 0.71);
                par.sigma_schedule = Some(lbm_comp::SigmaSchedule::DEFAULT);
                par.upwind_mach = sw;
                let u0 = mach * c;
                let (speed, gam) = sound_wave(n, 1200 * n, par, theta, u0, dir);
                let err = dir * (speed - u0) / c - 1.0;
                line += &format!("  M {mach} {dir:+}: {:.2} ({err:+.1e})", gam / th);
            }
        }
        writeln!(out, "{name}\n {line}").unwrap();
        out.flush().unwrap();
    }
}

/// Damping of a temperature wave at uniform pressure carried by the uniform flow `u0` along
/// the wave (periodic `n x 1 x 1` box); returns the diffusivity of `exp(-chi k^2 t)` from the
/// modulus of the wave's Fourier coefficient.
fn moving_entropy_wave(n: usize, steps: usize, par: CompParams, theta0: f64, u0: f64) -> f64 {
    let eps = 1e-4;
    let k = 2.0 * PI / n as f64;
    let mut sim = CompSim::new(n, 1, 1, par);
    sim.set_state(|x, _, _| {
        let th = theta0 * (1.0 + eps * (k * x as f64).cos());
        (theta0 / th, [u0, 0.0, 0.0], th)
    });
    let amp = |sim: &CompSim| {
        let (mut re, mut im) = (0.0, 0.0);
        for (x, m) in sim.macroscopic().iter().enumerate() {
            re += (m[M_THETA] - theta0) * (k * x as f64).cos();
            im += (m[M_THETA] - theta0) * (k * x as f64).sin();
        }
        f64::hypot(re, im)
    };
    let t1 = steps / 4;
    sim.run(t1);
    let a1 = amp(&sim);
    sim.run(steps - t1);
    let a2 = amp(&sim);
    -(a2 / a1).ln() / (k * k * (steps - t1) as f64)
}

/// Numerical damping of temperature waves for the two energy variables (report section 7):
/// the entropy equation (semi-Lagrangian, none at rest) and the total energy (the lattice's
/// own transport of the entropy, `theta k^4 / 24` at rest), at rest and in a flow of 0.3,
/// 32, 64 and 128 cells per wavelength (about 90 seconds).
#[test]
#[ignore]
fn entropy_wave_damping_by_energy_scheme() {
    use lbm_comp::EnergyScheme;
    let nu = 0.005;
    let want = nu / 0.71;
    let theta0 = 0.8;
    println!("temperature wave, theta {theta0}, nu {nu}, Pr 0.71: measured diffusivity / (nu / Pr)");
    for scheme in [EnergyScheme::Entropy, EnergyScheme::Total] {
        for u0 in [0.0, 0.3] {
            let mut line = format!("{:<8} u0 {u0}:", format!("{scheme:?}"));
            for (n, steps) in [(32usize, 4000usize), (64, 16000), (128, 64000)] {
                let mut par = params(nu, 1.0, 0.71);
                par.energy = scheme;
                let chi = moving_entropy_wave(n, steps, par, theta0, u0);
                line.push_str(&format!("  n {n}: {:.4}", chi / want));
            }
            println!("{line}");
        }
    }
}
