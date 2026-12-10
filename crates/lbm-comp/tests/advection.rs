//! Smooth flows (report section 5): entropy-wave and isentropic-vortex advection at Mach 0.3,
//! 0.5 and 0.75 with the free-stream temperature ratio of the proposal, and the low-Mach
//! Taylor-Green vortex against `lbm_ref`. The sensor must stay exactly zero in all of them.

use std::f64::consts::PI;

use lbm_comp::{CompParams, CompSim, M_A, M_DRHO, M_THETA, ViscLaw};
use lbm_ref::{Params, Sim};

const THETA_INF: f64 = 0.55;
const GAMMA: f64 = 1.4;
const NU: f64 = 1.3e-4;

fn sound(theta: f64) -> f64 {
    (GAMMA * theta / 3.0).sqrt()
}

/// Runs `steps` steps and returns the largest sensor value seen after any step.
fn run_watching_sensor(sim: &mut CompSim, steps: usize) -> f64 {
    let mut psi = 0.0f64;
    for _ in 0..steps {
        sim.step();
        psi = sim.diagnostics().iter().map(|d| d.psi).fold(psi, f64::max);
    }
    psi
}

/// Temperature wave `theta = theta_inf (1 + eps sin(k (x + y)))` at uniform pressure, carried
/// along x for one period of the box. Returns (relative L2 error of theta, amplitude ratio
/// over the exact decay, phase error in cells, largest pressure disturbance over eps p,
/// largest sensor value).
fn entropy_wave(n: usize, mach: f64) -> (f64, f64, f64, f64, f64) {
    let eps = 0.01;
    let u = mach * sound(THETA_INF);
    let k = 2.0 * PI / n as f64;
    let par = CompParams::air(NU, 0.6);
    let mut sim = CompSim::new(n, n, 1, par);
    let shape = |x: f64, y: f64| (k * (x + y)).sin();
    sim.set_state(|x, y, _| {
        let th = THETA_INF * (1.0 + eps * shape(x as f64, y as f64));
        (THETA_INF / th, [u, 0.0, 0.0], th)
    });
    let steps = (n as f64 / u).round() as usize;
    let psi = run_watching_sensor(&mut sim, steps);
    let shift = u * steps as f64;
    // diffusivity at constant pressure nu / Pr, wavenumber k sqrt 2
    let decay = (-(NU / 0.71) * 2.0 * k * k * steps as f64).exp();
    let mac = sim.macroscopic();
    let (mut err2, mut ref2, mut re, mut im) = (0.0, 0.0, 0.0, 0.0);
    let mut pmax = 0.0f64;
    let p0 = THETA_INF / 3.0;
    for (i, m) in mac.iter().enumerate() {
        let (x, y) = ((i % n) as f64, (i / n) as f64);
        let exact = THETA_INF * eps * decay * shape(x - shift, y);
        let d = m[M_THETA] - THETA_INF;
        err2 += (d - exact).powi(2);
        ref2 += exact.powi(2);
        let ph = k * (x - shift + y);
        re += d * ph.sin();
        im += d * ph.cos();
        pmax = pmax.max(((1.0 + m[M_DRHO]) * m[M_THETA] / 3.0 - p0).abs());
    }
    let amp = (re * re + im * im).sqrt() / (0.5 * (n * n) as f64 * THETA_INF * eps);
    let phase = im.atan2(re) / k;
    (
        (err2 / ref2).sqrt(),
        amp / decay,
        phase,
        pmax / (eps * p0),
        psi,
    )
}

#[test]
fn entropy_wave_is_carried_at_mach_0_3_to_0_75() {
    println!(
        "diagonal temperature wave (1 %), one period along x, theta_inf {THETA_INF}, nu {NU:.1e}"
    );
    let mut worst = 0.0f64;
    let mut psi_max = 0.0f64;
    for mach in [0.3, 0.5, 0.75] {
        for n in [32, 64] {
            let (l2, amp, phase, p, psi) = entropy_wave(n, mach);
            println!(
                "  M {mach:.2} n {n:>3}: L2 error {l2:.3e}, amplitude/exact {amp:.5}, phase error {phase:+.4} cells, pressure disturbance {p:.2e} eps p, sensor max {psi}"
            );
            if n == 64 {
                worst = worst.max(l2);
            }
            psi_max = psi_max.max(psi);
        }
    }
    println!("n 64: worst L2 error {worst:.3e} (tol 0.02); sensor max {psi_max} (tol 0)");
    assert!(worst < 0.02);
    assert_eq!(psi_max, 0.0);
}

/// Isentropic vortex (Shu's, strength `beta` in units of `sqrt(p/rho)` of the free stream,
/// radius `r0` cells) at `(x, y)` relative to its centre: `(rho, du, dv, theta)`.
fn vortex(dx: f64, dy: f64, r0: f64, beta: f64) -> (f64, f64, f64, f64) {
    let (x, y) = (dx / r0, dy / r0);
    let r2 = x * x + y * y;
    let scale = (THETA_INF / 3.0).sqrt();
    let f = beta / (2.0 * PI) * (0.5 * (1.0 - r2)).exp() * scale;
    let t = 1.0 - (GAMMA - 1.0) * beta * beta / (8.0 * GAMMA * PI * PI) * (1.0 - r2).exp();
    let rho = t.powf(1.0 / (GAMMA - 1.0));
    (rho, -y * f, x * f, THETA_INF * t)
}

struct VortexResult {
    steps: usize,
    u_err: f64,
    rho_err: f64,
    drift: f64,
    entropy_dev: f64,
    psi: f64,
    finite: bool,
}

fn vortex_run(n: usize, mach: f64, beta: f64) -> VortexResult {
    vortex_run_with(n, mach, beta, CompParams::air(NU, 0.6))
}

fn vortex_run_with(n: usize, mach: f64, beta: f64, par: CompParams) -> VortexResult {
    let u = mach * sound(THETA_INF);
    let r0 = n as f64 / 10.0;
    let c = n as f64 / 2.0;
    let mut sim = CompSim::new(n, n, 1, par);
    sim.set_state(|x, y, _| {
        let (rho, du, dv, th) = vortex(x as f64 - c, y as f64 - c, r0, beta);
        (rho, [u + du, dv, 0.0], th)
    });
    let a_inf = lbm_comp::entropy_of(1.0, THETA_INF, GAMMA);
    let steps = (n as f64 / u).round() as usize;
    let psi = run_watching_sensor(&mut sim, steps);
    let finite = sim.is_finite();
    let cx = c + u * steps as f64 - n as f64;
    let mac = sim.macroscopic();
    let umax = beta / (2.0 * PI) * (THETA_INF / 3.0).sqrt();
    let rho_dev = 1.0 - vortex(0.0, 0.0, r0, beta).0;
    let (mut eu, mut er, mut w, mut wx, mut wy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut sdev = 0.0f64;
    for (i, m) in mac.iter().enumerate() {
        let (x, y) = ((i % n) as f64, (i / n) as f64);
        let (rho, du, dv, _) = vortex(x - cx, y - c, r0, beta);
        eu += (m[1] - u - du).powi(2) + (m[2] - dv).powi(2);
        er += (1.0 + m[M_DRHO] - rho).powi(2);
        // centre of the density deficit
        let d = (1.0 - (1.0 + m[M_DRHO])).max(0.0);
        w += d;
        wx += d * x;
        wy += d * y;
        sdev = sdev.max((m[M_A] / a_inf - 1.0).abs());
    }
    let cells = (n * n) as f64;
    VortexResult {
        steps,
        u_err: (eu / cells).sqrt() / umax,
        rho_err: (er / cells).sqrt() / rho_dev,
        drift: ((wx / w - cx).powi(2) + (wy / w - c).powi(2)).sqrt(),
        entropy_dev: sdev,
        psi,
        finite,
    }
}

#[test]
fn isentropic_vortex_is_carried_at_mach_0_3_to_0_75() {
    let beta = 1.0;
    println!(
        "isentropic vortex, strength {beta}, radius n/10, one period along x, theta_inf {THETA_INF}, nu {NU:.1e}"
    );
    let mut ok = true;
    for mach in [0.3, 0.5, 0.75] {
        let mut prev: Option<f64> = None;
        for n in [64, 128] {
            let r = vortex_run(n, mach, beta);
            let order = prev.map_or(String::from("-"), |p| {
                format!("{:.2}", (p / r.u_err).log2())
            });
            println!(
                "  M {mach:.2} n {n:>3} ({} steps): rms velocity error {:.3e} of the peak, order {order}; rms density error {:.3e} of the deficit; centre off by {:.3} cells; entropy variable off by {:.2e}; sensor max {}; finite {}",
                r.steps, r.u_err, r.rho_err, r.drift, r.entropy_dev, r.psi, r.finite
            );
            ok &= r.finite && r.psi == 0.0 && r.u_err < 0.05;
            prev = Some(r.u_err);
        }
    }
    println!("tolerances: rms velocity error < 0.05 of the peak, sensor exactly 0, finite");
    assert!(ok);
}

/// A stronger vortex (strength 2: local Mach up to about 1 at M 0.75), n 128 (about 20 s).
#[test]
#[ignore]
fn strong_isentropic_vortex() {
    for mach in [0.3, 0.5, 0.75] {
        let r = vortex_run(128, mach, 2.0);
        println!(
            "strength 2, M {mach:.2} n 128 ({} steps): rms velocity error {:.3e}; rms density error {:.3e}; centre off by {:.3} cells; entropy off by {:.2e}; sensor max {}; finite {}",
            r.steps, r.u_err, r.rho_err, r.drift, r.entropy_dev, r.psi, r.finite
        );
    }
}

/// Taylor-Green vortex at low Mach number: the compressible model (gamma 1.4, theta 1) against
/// the isothermal operator of `lbm_ref`, both against the decay `exp(-2 nu k^2 t)`.
#[test]
fn low_mach_taylor_green_matches_lbm_ref() {
    let n = 32;
    let nu = 0.005;
    let k = 2.0 * PI / n as f64;
    let steps = (1.0 / (2.0 * nu * k * k)).round() as usize;
    println!("Taylor-Green 32 x 32, nu {nu}, {steps} steps (one e-folding); errors relative to u0");
    println!(
        "{:>6} | {:>12} {:>12} {:>12} | {:>12} {:>12}",
        "u0", "ref - exact", "comp - exact", "comp - ref", "comp(def.) - ref", "Ma = u0/c"
    );
    let mut diffs = Vec::new();
    for u0 in [0.01, 0.02, 0.04] {
        let pfield = |x: usize, y: usize| {
            -u0 * u0 / 4.0 * ((2.0 * k * x as f64).cos() + (2.0 * k * y as f64).cos())
        };
        let vel = |x: usize, y: usize| {
            let (x, y) = (k * x as f64, k * y as f64);
            [u0 * x.sin() * y.cos(), -u0 * x.cos() * y.sin(), 0.0]
        };
        let mut base = Params::new(nu, 0.6);
        base.c_wale = 0.0;
        let mut reference = Sim::<f64>::new(n, n, 1, base).unwrap();
        reference.set_equilibrium(|x, y, _| (1.0 + 3.0 * pfield(x, y), vel(x, y)));
        reference.run(steps);
        let run_comp = |schedule: bool| {
            let mut par = CompParams::air(nu, 0.6);
            par.base.c_wale = 0.0;
            par.visc = ViscLaw::Kinematic;
            if !schedule {
                par.sigma_schedule = None;
            }
            let mut sim = CompSim::new(n, n, 1, par);
            sim.set_state(|x, y, _| {
                let rho = 1.0 + 3.0 * pfield(x, y) / GAMMA;
                (rho, vel(x, y), lbm_comp::rho_pow(rho, GAMMA))
            });
            let psi = run_watching_sensor(&mut sim, steps);
            assert_eq!(psi, 0.0, "sensor must stay zero");
            sim.macroscopic()
        };
        let comp = run_comp(false);
        let comp_def = run_comp(true);
        let refm = reference.macroscopic();
        let decay = (-2.0 * nu * k * k * steps as f64).exp();
        let (mut e_ref, mut e_comp, mut d, mut d_def) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for y in 0..n {
            for x in 0..n {
                let i = x + n * y;
                let ex = vel(x, y).map(|v| v * decay);
                for a in 0..2 {
                    e_ref = e_ref.max((refm[i][1 + a] - ex[a]).abs());
                    e_comp = e_comp.max((comp[i][1 + a] - ex[a]).abs());
                    d = d.max((comp[i][1 + a] - refm[i][1 + a]).abs());
                    d_def = d_def.max((comp_def[i][1 + a] - refm[i][1 + a]).abs());
                }
            }
        }
        println!(
            "{u0:>6} | {:>12.3e} {:>12.3e} {:>12.3e} | {:>16.3e} {:>12.4}",
            e_ref / u0,
            e_comp / u0,
            d / u0,
            d_def / u0,
            u0 / sound(1.0)
        );
        diffs.push(d / u0);
    }
    println!(
        "comp - ref (same sigma) at u0 0.02: {:.3e} (tol 5e-3); growth 0.01 -> 0.04: x{:.2}",
        diffs[1],
        diffs[2] / diffs[0]
    );
    assert!(diffs[1] < 5e-3);
}

/// Accuracy of the upwind switch variants of the defect source (spec 4.2) on the isentropic
/// vortex (strength 1 and 2) at Mach 0.5 and 0.75, written to
/// `runs/comp/upwind_switch_vortex.txt` (about two minutes).
#[test]
#[ignore]
fn upwind_switch_vortex() {
    use std::io::Write;
    std::fs::create_dir_all("../../runs/comp").unwrap();
    let mut out = std::fs::File::create("../../runs/comp/upwind_switch_vortex.txt").unwrap();
    writeln!(
        out,
        "isentropic vortex, radius n/10, one period along x, theta_inf {THETA_INF}, nu {NU:.1e}; rms velocity error of the peak (order), density error, centre offset"
    )
    .unwrap();
    for (name, sw) in [
        ("ramp M 0.9 -> 1.1", [0.9, 1.1]),
        ("ramp M 0.8 -> 0.9", [0.8, 0.9]),
        ("upwind along u everywhere", [0.0, 0.0]),
    ] {
        writeln!(out, "{name}").unwrap();
        for (mach, beta) in [(0.5, 1.0), (0.75, 1.0), (0.75, 2.0)] {
            let mut prev: Option<f64> = None;
            for n in [64, 128] {
                let mut par = CompParams::air(NU, 0.6);
                par.upwind_mach = sw;
                let r = vortex_run_with(n, mach, beta, par);
                let order = prev.map_or(String::from("   -"), |p| {
                    format!("{:.2}", (p / r.u_err).log2())
                });
                writeln!(
                    out,
                    "  M {mach:.2} strength {beta} n {n:>3}: u {:.3e} ({order}), rho {:.3e}, centre {:.3}, finite {}",
                    r.u_err, r.rho_err, r.drift, r.finite
                )
                .unwrap();
                prev = Some(r.u_err);
            }
        }
        out.flush().unwrap();
    }
}
