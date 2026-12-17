//! Stability of the default operator (report section 4): the linearised step around uniform
//! states (all wavenumbers of a 16 x 16 grid) and direct runs of disturbed uniform flows, at
//! the viscosity of the RAE 2822 case (Re 6.2e6 on a chord of 2048 cells).

use std::io::Write;

use lbm_comp::{CompParams, CompSim, M_DRHO, linear::linearise};

/// Kinematic viscosity of the RAE case at chord 2048 cells for the free-stream speed `u`.
fn rae_nu(u: f64) -> f64 {
    (u * 2048.0 / 6.2e6).max(2e-5)
}

/// Free-stream temperature ratio of the proposal and the state at the edge of the supersonic
/// pocket (isentropic from M 0.75 to M 1.35).
const THETA_INF: f64 = 0.55;
const MACH_INF: f64 = 0.75;
const MACH_POCKET: f64 = 1.35;

fn theta_pocket() -> f64 {
    THETA_INF * (1.0 + 0.2 * MACH_INF * MACH_INF) / (1.0 + 0.2 * MACH_POCKET * MACH_POCKET)
}

fn default_params(nu: f64) -> CompParams {
    let mut p = CompParams::air(nu, 0.6);
    // WALE adds nothing at a uniform state and its root is not differentiable there
    p.base.c_wale = 0.0;
    p
}

fn sound(theta: f64) -> f64 {
    (1.4 * theta / 3.0f64).sqrt()
}

/// Largest `|lambda| - 1` of the linearised step for a uniform flow at Mach `mach` in the
/// direction `angle` (degrees, in the x-y plane; `tilt` out of it).
fn growth(
    par: &CompParams,
    theta: f64,
    mach: f64,
    angle: f64,
    tilt: f64,
    dims: [usize; 3],
    m: usize,
) -> f64 {
    let u = mach * sound(theta);
    let (a, b) = (angle.to_radians(), tilt.to_radians());
    let vel = [u * a.cos() * b.cos(), u * a.sin() * b.cos(), u * b.sin()];
    linearise(par, dims, 1.0, vel, theta).scan(m).max_abs - 1.0
}

#[test]
fn rae_operating_point_is_linearly_stable() {
    let u_inf = MACH_INF * sound(THETA_INF);
    let nu = rae_nu(u_inf);
    let par = default_params(nu);
    let tp = theta_pocket();
    println!(
        "free stream theta {THETA_INF}, M {MACH_INF}, u {u_inf:.4}, nu {nu:.3e}; pocket theta {tp:.4}, M {MACH_POCKET}, u {:.4}",
        MACH_POCKET * sound(tp)
    );
    let mut worst = f64::NEG_INFINITY;
    let cases: [(&str, f64, f64, f64, f64); 9] = [
        ("rest", THETA_INF, 0.0, 0.0, 0.0),
        ("free stream, 0 deg", THETA_INF, MACH_INF, 0.0, 0.0),
        ("free stream, 2.81 deg", THETA_INF, MACH_INF, 2.81, 0.0),
        ("free stream, 22.5 deg", THETA_INF, MACH_INF, 22.5, 0.0),
        ("free stream, 45 deg", THETA_INF, MACH_INF, 45.0, 0.0),
        ("pocket, 0 deg", tp, MACH_POCKET, 0.0, 0.0),
        ("pocket, 10 deg", tp, MACH_POCKET, 10.0, 0.0),
        ("pocket, 20 deg", tp, MACH_POCKET, 20.0, 0.0),
        ("pocket, 30 deg", tp, MACH_POCKET, 30.0, 0.0),
    ];
    for (name, theta, mach, angle, tilt) in cases {
        let g = growth(&par, theta, mach, angle, tilt, [5, 5, 1], 16);
        println!("{name:<24} max |lambda| - 1 = {g:+.2e} (tol 1e-8)");
        worst = worst.max(g);
    }
    // one three-dimensional check with a spanwise component
    let g3 = growth(&par, THETA_INF, MACH_INF, 2.81, 10.0, [5, 5, 5], 8);
    println!("free stream 3D, 10 deg out of plane: max |lambda| - 1 = {g3:+.2e} (tol 1e-8)");
    worst = worst.max(g3);
    assert!(worst < 1e-8);
}

/// Pseudo-random numbers in [-1, 1) (xorshift), reproducible.
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

/// Uniform flow with random disturbances of amplitude `amp` in density, velocity and
/// temperature on a periodic `n x n` box; returns the rms disturbance of the density after
/// each of `checkpoints` (or infinity once it blows up).
fn disturbed_flow(
    par: CompParams,
    theta: f64,
    mach: f64,
    angle: f64,
    n: usize,
    amp: f64,
    checkpoints: &[usize],
) -> Vec<f64> {
    let u = mach * sound(theta);
    let a = angle.to_radians();
    let mut rng = Noise(0x9e37_79b9_7f4a_7c15);
    let cells = n * n;
    let values: Vec<[f64; 4]> = (0..cells)
        .map(|_| [rng.next(), rng.next(), rng.next(), rng.next()])
        .collect();
    let mut sim = CompSim::new(n, n, 1, par);
    sim.set_state(|x, y, _| {
        let r = values[x + n * y];
        (
            1.0 + amp * r[0],
            [
                u * a.cos() + amp * r[1] * u.max(0.1),
                u * a.sin() + amp * r[2] * u.max(0.1),
                0.0,
            ],
            theta * (1.0 + amp * r[3]),
        )
    });
    let mut out = Vec::new();
    let mut done = 0;
    for &c in checkpoints {
        sim.run(c - done);
        done = c;
        if !sim.is_finite() {
            out.push(f64::INFINITY);
            break;
        }
        let mac = sim.macroscopic();
        let mean = mac.iter().map(|m| m[M_DRHO]).sum::<f64>() / cells as f64;
        let rms =
            (mac.iter().map(|m| (m[M_DRHO] - mean).powi(2)).sum::<f64>() / cells as f64).sqrt();
        out.push(rms);
    }
    out
}

#[test]
fn disturbed_uniform_flows_decay_at_the_operating_point() {
    let tp = theta_pocket();
    let checkpoints = [100, 500, 2000];
    println!(
        "rms density disturbance (initial amplitude 1e-3) after {checkpoints:?} steps, 32 x 32 box"
    );
    let mut ok = true;
    for (name, theta, mach, angle, expect_stable) in [
        (
            "free stream theta 0.55 M 0.75",
            THETA_INF,
            MACH_INF,
            2.81,
            true,
        ),
        (
            "pocket at 45 deg (unstable map)",
            tp,
            MACH_POCKET,
            45.0,
            false,
        ),
        ("pocket theta 0.45 M 1.35", tp, MACH_POCKET, 5.0, true),
        ("theta 1.0 M 0.75 (u + c > 1)", 1.0, MACH_INF, 2.81, false),
    ] {
        let u = mach * sound(theta);
        let par = default_params(rae_nu(u));
        let r = disturbed_flow(par, theta, mach, angle, 32, 1e-3, &checkpoints);
        let last = *r.last().unwrap();
        let list: Vec<String> = r.iter().map(|v| format!("{v:.3e}")).collect();
        println!(
            "{name:<32} u {u:.3}: [{}]  expected {}",
            list.join(", "),
            if expect_stable { "decay" } else { "growth" }
        );
        if expect_stable {
            ok &= last.is_finite() && last < r[0];
        }
    }
    assert!(ok);
}

/// Stability map written to `runs/comp/stability_map.txt` (about two minutes).
#[test]
#[ignore]
fn stability_map() {
    std::fs::create_dir_all("../../runs/comp").unwrap();
    let mut out = std::fs::File::create("../../runs/comp/stability_map.txt").unwrap();
    let thetas = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0];
    let machs: Vec<f64> = (0..=32).map(|i| 0.05 * f64::from(i)).collect();
    writeln!(out, "Linear stability of uniform flows, 2D (5x5 cells, 16x16 wavenumbers), angles 0, 22.5, 45 deg,").unwrap();
    writeln!(out, "nu = u 2048 / 6.2e6 (min 2e-5). '.' stable (|lambda| - 1 < 1e-8), digit d: growth ~ 10^-d, '#' >= 0.1.").unwrap();
    writeln!(out, "Mach 0.00 .. 1.60 in steps of 0.05; 'p' marks where the equilibrium has a negative population.").unwrap();
    let variants: [(&str, Option<f64>); 3] = [
        ("default (sigma schedule, characteristic defect)", None),
        ("fixed sigma 0.98", Some(0.98)),
        ("fixed sigma 0", Some(0.0)),
    ];
    for (name, sigma) in variants {
        writeln!(out, "\n{name}").unwrap();
        for &theta in &thetas {
            let mut line = String::new();
            let mut first_unstable = None;
            for &mach in &machs {
                let u = mach * sound(theta);
                let mut par = default_params(rae_nu(u));
                if let Some(s) = sigma {
                    par.sigma_schedule = None;
                    par.base.sigma = s;
                }
                let g = [0.0, 22.5, 45.0]
                    .iter()
                    .map(|&ang| growth(&par, theta, mach, ang, 0.0, [5, 5, 1], 16))
                    .fold(f64::NEG_INFINITY, f64::max);
                let ch = if g < 1e-8 {
                    if u * u + theta / 3.0 < u { 'p' } else { '.' }
                } else if g >= 0.1 {
                    '#'
                } else {
                    char::from(b'0' + (-g.log10()).floor().clamp(1.0, 8.0) as u8)
                };
                if g >= 1e-8 && first_unstable.is_none() {
                    first_unstable = Some(mach);
                }
                line.push(ch);
            }
            let first = first_unstable.map_or("none".to_string(), |m| {
                format!("M {m:.2} (u {:.3})", m * sound(theta))
            });
            writeln!(
                out,
                "  theta {theta:<4} c {:.3} |{line}| first unstable: {first}",
                sound(theta)
            )
            .unwrap();
            out.flush().unwrap();
        }
    }
    // largest stable fixed sigma
    writeln!(
        out,
        "\nLargest stable fixed sigma (angles 0, 22.5, 45 deg) at nu 1.5e-4 and 1e-5; '-' none"
    )
    .unwrap();
    let sigmas = [0.98, 0.95, 0.9, 0.8, 0.7, 0.5, 0.3, 0.0];
    let ms = [0.0, 0.3, 0.5, 0.75, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5];
    for nu in [1.5e-4, 1e-5] {
        write!(out, "nu {nu:.1e}\n{:>6}", "theta").unwrap();
        for m in ms {
            write!(out, " {:>6}", format!("M{m}")).unwrap();
        }
        writeln!(out).unwrap();
        for &theta in &[0.4, 0.5, 0.6, 0.7, 0.8, 1.0] {
            write!(out, "{theta:>6}").unwrap();
            for &mach in &ms {
                let best = sigmas.iter().copied().find(|&s| {
                    let mut par = default_params(nu);
                    par.sigma_schedule = None;
                    par.base.sigma = s;
                    [0.0, 22.5, 45.0]
                        .iter()
                        .all(|&ang| growth(&par, theta, mach, ang, 0.0, [5, 5, 1], 16) < 1e-8)
                });
                match best {
                    Some(s) => write!(out, " {s:>6}").unwrap(),
                    None => write!(out, " {:>6}", "-").unwrap(),
                }
            }
            writeln!(out).unwrap();
            out.flush().unwrap();
        }
    }
}

/// Growth along the adiabatic curve `theta = theta_0 / (1 + 0.2 M^2)` of the RAE case (every
/// state of a steady adiabatic flow lies on it, behind the shock too), from the free stream
/// (M 0.75) into the supersonic pocket: flow angles 0..30 degrees on the curve and 5 % hotter,
/// and 45 degrees on the curve.
#[test]
fn adiabatic_path_of_the_rae_case() {
    let machs: Vec<f64> = (0..=13).map(|i| 0.75 + 0.05 * f64::from(i)).collect();
    let angles = [0.0, 10.0, 20.0, 30.0];
    println!("max |lambda| - 1 along theta_0 / (1 + 0.2 M^2); nu of the free stream");
    let mut worst = f64::NEG_INFINITY;
    for theta_inf in [0.55, 0.6] {
        let nu = rae_nu(MACH_INF * sound(theta_inf));
        let par = default_params(nu);
        println!(
            "theta_inf {theta_inf}, nu {nu:.3e}:  {:>9} {:>9} {:>9}",
            "0-30 deg", "+5% theta", "45 deg"
        );
        for &mach in &machs {
            let theta = theta_inf * (1.0 + 0.2 * MACH_INF * MACH_INF) / (1.0 + 0.2 * mach * mach);
            let c = sound(theta);
            let max_over = |th: f64, angs: &[f64]| {
                angs.iter()
                    .map(|&a| growth(&par, th, mach, a, 0.0, [5, 5, 1], 16))
                    .fold(f64::NEG_INFINITY, f64::max)
            };
            let g_on = max_over(theta, &angles);
            let g_hot = max_over(1.05 * theta, &angles);
            let g_45 = max_over(theta, &[45.0]);
            println!(
                "  M {mach:.2} theta {theta:.4} u {:.4} u+c {:.4}: {g_on:>+9.1e} {g_hot:>+9.1e} {g_45:>+9.1e}",
                mach * c,
                (mach + 1.0) * c
            );
            if theta_inf == THETA_INF {
                worst = worst.max(g_on).max(g_hot);
            }
        }
    }
    println!(
        "theta_inf {THETA_INF}, 0..30 deg, on the curve and 5 % hotter: worst growth {worst:+.2e} (tol 1e-8)"
    );
    assert!(worst < 1e-8);
}

/// Variants of the upwind switch of the defect source (spec 4.2): stability map rows and the
/// RAE adiabatic path, written to `runs/comp/upwind_switch.txt` (about three minutes).
#[test]
#[ignore]
fn upwind_switch_variants() {
    use lbm_comp::DefectScheme;
    std::fs::create_dir_all("../../runs/comp").unwrap();
    let mut out = std::fs::File::create("../../runs/comp/upwind_switch.txt").unwrap();
    let variants: [(&str, DefectScheme, [f64; 2]); 8] = [
        ("ramp M 0.9 -> 1.1", DefectScheme::Characteristic, [0.9, 1.1]),
        ("upwind from M 0.9 (switch)", DefectScheme::Characteristic, [0.9, 0.9]),
        ("ramp M 0.8 -> 0.9", DefectScheme::Characteristic, [0.8, 0.9]),
        ("ramp M 0.7 -> 0.9", DefectScheme::Characteristic, [0.7, 0.9]),
        ("ramp M 0.5 -> 0.9", DefectScheme::Characteristic, [0.5, 0.9]),
        ("upwind along u everywhere", DefectScheme::Characteristic, [0.0, 0.0]),
        ("per-axis upwind everywhere", DefectScheme::Upwind, [0.9, 1.1]),
        ("central everywhere", DefectScheme::Central, [0.9, 1.1]),
    ];
    let thetas = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0];
    let machs: Vec<f64> = (0..=32).map(|i| 0.05 * f64::from(i)).collect();
    writeln!(out, "Linear stability, 2D (5x5 cells, 16x16 wavenumbers), max over angles 0, 22.5, 45 deg,").unwrap();
    writeln!(out, "default operator except the defect difference. nu = u 2048 / 6.2e6 (min 2e-5).").unwrap();
    writeln!(out, "'.' stable (|lambda| - 1 < 1e-8), digit d: growth ~ 10^-d, '#' >= 0.1. Mach 0.00 .. 1.60 by 0.05.").unwrap();
    let with = |nu: f64, scheme: DefectScheme, sw: [f64; 2]| {
        let mut p = default_params(nu);
        p.defect = scheme;
        p.upwind_mach = sw;
        p
    };
    for (name, scheme, sw) in variants {
        writeln!(out, "\n{name}").unwrap();
        for &theta in &thetas {
            let mut line = String::new();
            let mut first = None;
            for &mach in &machs {
                let u = mach * sound(theta);
                let par = with(rae_nu(u), scheme, sw);
                let g = [0.0, 22.5, 45.0]
                    .iter()
                    .map(|&ang| growth(&par, theta, mach, ang, 0.0, [5, 5, 1], 16))
                    .fold(f64::NEG_INFINITY, f64::max);
                let ch = if g < 1e-8 {
                    '.'
                } else if g >= 0.1 {
                    '#'
                } else {
                    char::from(b'0' + (-g.log10()).floor().clamp(1.0, 8.0) as u8)
                };
                if g >= 1e-8 && first.is_none() {
                    first = Some(mach);
                }
                line.push(ch);
            }
            let f = first.map_or("none".to_string(), |m| format!("M {m:.2}"));
            writeln!(out, "  theta {theta:<4} |{line}| first unstable: {f}").unwrap();
        }
        // RAE adiabatic path: angles 0..30 on the curve and 5 % hotter, and 45 degrees
        for theta_inf in [0.55, 0.6] {
            let par = with(rae_nu(MACH_INF * sound(theta_inf)), scheme, sw);
            let mut worst_on = f64::NEG_INFINITY;
            let mut worst_hot = f64::NEG_INFINITY;
            let mut worst_45 = f64::NEG_INFINITY;
            let mut where_hot = 0.0;
            for i in 0..=13 {
                let mach = 0.75 + 0.05 * f64::from(i);
                let theta =
                    theta_inf * (1.0 + 0.2 * MACH_INF * MACH_INF) / (1.0 + 0.2 * mach * mach);
                for a in [0.0, 10.0, 20.0, 30.0] {
                    worst_on = worst_on.max(growth(&par, theta, mach, a, 0.0, [5, 5, 1], 16));
                    let gh = growth(&par, 1.05 * theta, mach, a, 0.0, [5, 5, 1], 16);
                    if gh > worst_hot {
                        worst_hot = gh;
                        where_hot = mach;
                    }
                }
                worst_45 = worst_45.max(growth(&par, theta, mach, 45.0, 0.0, [5, 5, 1], 16));
            }
            writeln!(
                out,
                "  RAE path theta_inf {theta_inf}, M 0.75..1.40: 0-30 deg {worst_on:+.1e}, 5 % hotter {worst_hot:+.1e} (M {where_hot:.2}), 45 deg {worst_45:+.1e}"
            )
            .unwrap();
        }
        out.flush().unwrap();
    }
}

/// Conduction far above what the difference between neighbours alone can do (spec 6.4): the
/// largest amplification over the corners and the middles of the wavenumber box stays 1 for an
/// eddy viscosity up to 3/16 (Pr_t 0.9), at the temperatures and speeds of a transonic wing.
/// With that difference alone it is 1.13 at 0.065 and 2.2 at 0.125.
#[test]
fn a_strong_conduction_is_stable() {
    let pi = std::f64::consts::PI;
    for theta in [0.5, 0.57, 0.65] {
        for u in [0.0f64, 0.378, 0.5] {
            for nu in [0.05, 0.1, 0.1875] {
                let mut par = CompParams::air(nu, 0.6);
                par.base.c_wale = 0.0;
                par.prandtl = 0.9;
                let g = linearise(&par, [5, 5, 5], 1.0, [u, -0.0137, 0.0], theta);
                let mut worst = 0.0f64;
                for a in [0.0, 0.5, 0.75, 1.0] {
                    for b in [0.0, 0.5, 1.0] {
                        for c in [0.0, 0.5, 1.0] {
                            worst = worst.max(g.amplification([a * pi, b * pi, c * pi]));
                        }
                    }
                }
                assert!(
                    worst < 1.0 + 1e-6,
                    "theta {theta} u {u} nu {nu}: amplification {worst}"
                );
            }
        }
    }
}
