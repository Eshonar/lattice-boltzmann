//! The blend of the cells that touch a wall (sigma_w): its stability threshold against the
//! tangential speed and the viscosity, a per-cell rule built on it, the stability of the rule
//! itself and what it costs in accuracy (`docs/reports/stability.md` section 11).
//!
//! Candidate C: sigma_w in the cells that touch a wall. Candidate D: C with the wall shift
//! (coefficient 1/12 - nu) and the cell-mean wall stencil. The user adopted C + D.

mod common;

use std::f64::consts::PI;

use common::{CS, channel_by_pressure, channel_wave, couette, deviation, measure, plug};
use lbm_stab::cavity::{Centrelines, Reference, cavity, run};
use lbm_stab::{Col, StabSim, WallBlendRule, WallGrad, linearise};

/// The threshold curve of C + D (section 11.1): the lowest threshold over the plug flows,
/// the Couette flows and the viscosities measured, as knots `(u_t, sigma*)`.
const KNOTS_CD: [(f64, f64); 5] = [
    (0.0, 0.90),
    (0.02, 0.88),
    (0.05, 0.85),
    (0.10, 0.77),
    (0.15, 0.72),
];
/// Margin below the threshold (section 11.2).
const MARGIN: f64 = 0.03;

/// The rule of C + D for the reference speed `u_ref`.
fn rule_cd(u_ref: f64) -> WallBlendRule {
    WallBlendRule::new(&KNOTS_CD, MARGIN, u_ref)
}

fn cd(s: &mut StabSim, nu: f64) {
    s.set_wall_shift(Some(1.0 / 12.0 - nu));
    s.set_wall_grad(WallGrad::CellMean);
}

/// Largest `ln |lambda|` over the wavenumbers `ks` (one value per Bloch axis).
fn rate_over(sim: &mut StabSim, axes: &[usize], ks: &[Vec<f64>]) -> (f64, f64) {
    let lin = linearise(sim, axes, 1e-6);
    let mut best = f64::NEG_INFINITY;
    for k in ks {
        best = best.max(lin.leading(k).abs().ln());
    }
    (best, lin.residual)
}

fn k_line(n: usize) -> Vec<Vec<f64>> {
    (0..=n).map(|m| vec![PI * m as f64 / n as f64]).collect()
}

fn k_plane(n: usize) -> Vec<Vec<f64>> {
    let mut v = Vec::new();
    for a in 0..=n {
        for b in 0..=n {
            v.push(vec![PI * a as f64 / n as f64, PI * b as f64 / n as f64]);
        }
    }
    v
}

const STABLE: f64 = 1e-8;

/// Largest sigma_w in [lo, hi] for which `rate(sigma_w) <= STABLE`, by bisection, assuming the
/// rate grows with sigma_w. `hi` if stable there, `lo - 1` if unstable at `lo`.
fn bisect(lo: f64, hi: f64, mut rate: impl FnMut(f64) -> f64) -> f64 {
    if rate(hi) <= STABLE {
        return hi;
    }
    if rate(lo) > STABLE {
        return lo - 1.0;
    }
    let (mut a, mut b) = (lo, hi);
    while b - a > 2e-4 {
        let m = 0.5 * (a + b);
        if rate(m) <= STABLE {
            a = m;
        } else {
            b = m;
        }
    }
    a
}

/// Threshold of the plug flow (walls moving with the fluid at `u`), sigma_w in the cells that
/// touch the walls, the rest at the spec blend. `kz`: disturbances varying along the third
/// axis too (box 5 x 8 x 5, two Bloch axes).
fn plug_threshold(u: f64, nu: f64, with_d: bool, kz: bool) -> f64 {
    let base = Col::spec(nu);
    bisect(0.2, base.sigma, |sw| {
        let n = if kz { [5, 8, 5] } else { [5, 8, 1] };
        let mut s = plug(n, u, base);
        if with_d {
            cd(&mut s, nu);
        }
        s.set_col_where(|_, d| if d == 0 { base.with_sigma(sw) } else { base });
        if kz {
            rate_over(&mut s, &[0, 2], &k_plane(8)).0
        } else {
            rate_over(&mut s, &[0], &k_line(16)).0
        }
    })
}

/// Threshold at one wall of a Couette flow between a lower wall at `u_lo` and an upper wall at
/// `u_hi`, `ny` cells: sigma_w in the cells of the wall `upper`, 0.5 in those of the other.
/// Returns the threshold and the tangential speed of the wall cell in the lattice frame.
fn couette_threshold(
    ny: usize,
    u_lo: f64,
    u_hi: f64,
    nu: f64,
    with_d: bool,
    upper: bool,
) -> (f64, f64) {
    let base = Col::spec(nu);
    let mut speed = 0.0;
    let t = bisect(0.2, base.sigma, |sw| {
        let pick = move |p: [usize; 3], d: usize| {
            if d != 0 {
                base
            } else if (p[1] + 1 == ny) == upper {
                base.with_sigma(sw)
            } else {
                base.with_sigma(0.5)
            }
        };
        let setup = |s: &mut StabSim| {
            if with_d {
                cd(s, nu);
            }
            s.set_col_where(pick);
        };
        let mut s = couette(ny, u_lo, u_hi, base, setup);
        let y = if upper { ny - 1 } else { 0 };
        speed = s.macroscopic()[s.index(0, y, 0)][1];
        rate_over(&mut s, &[0], &k_line(16)).0
    });
    (t, speed)
}

fn fit(points: &[(f64, f64)]) -> (f64, f64, f64) {
    let n = points.len() as f64;
    let (sx, sy) = points
        .iter()
        .fold((0.0, 0.0), |a, p| (a.0 + p.0, a.1 + p.1));
    let (mx, my) = (sx / n, sy / n);
    let sxx: f64 = points.iter().map(|p| (p.0 - mx).powi(2)).sum();
    let sxy: f64 = points.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    let slope = sxy / sxx;
    let icpt = my - slope * mx;
    let worst = points
        .iter()
        .map(|p| (p.1 - (icpt + slope * p.0)).abs())
        .fold(0.0, f64::max);
    (icpt, -slope, worst)
}

const SPEEDS: [f64; 9] = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35];
const VISCOSITIES: [f64; 5] = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6];

#[test]
#[ignore = "long: measurement for docs/reports/stability.md (about 3 min on 16 threads)"]
fn threshold_of_the_plug_flow() {
    for (name, with_d) in [("C", false), ("C + D", true)] {
        println!(
            "{name}: threshold sigma_w* of the plug flow (walls move with the fluid), k_z = 0"
        );
        let mut all = Vec::new();
        let mut fast = Vec::new();
        for nu in VISCOSITIES {
            let mut line = format!("  nu {nu:<6}:");
            for u in SPEEDS {
                let t = common::pool().install(|| plug_threshold(u, nu, with_d, false));
                line += &format!(" {u}: {t:.4}");
                if t < 0.98 - 1e-3 && t > 0.0 {
                    all.push((u, t));
                    if u >= 0.05 {
                        fast.push((u, t));
                    }
                }
            }
            println!("{line}");
        }
        let (a, b, w) = fit(&all);
        println!(
            "  fit over all restricted points: sigma* = {a:.4} - {b:.4} u, worst residual {w:.4}"
        );
        let (a, b, w) = fit(&fast);
        println!("  fit over u >= 0.05: sigma* = {a:.4} - {b:.4} u, worst residual {w:.4}");
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md (about 10 min on 16 threads)"]
fn threshold_with_a_varying_third_axis() {
    println!("threshold sigma_w*, plug flow, k_z = 0 against all (k_x, k_z) on a 9 x 9 grid");
    for (name, with_d) in [("C", false), ("C + D", true)] {
        for nu in [1e-3, 1e-5] {
            let mut line = format!("  {name:<5} nu {nu:<6}:");
            for u in [0.05, 0.1, 0.2, 0.3] {
                let t0 = common::pool().install(|| plug_threshold(u, nu, with_d, false));
                let t1 = common::pool().install(|| plug_threshold(u, nu, with_d, true));
                line += &format!(" {u}: {t0:.4} / {t1:.4}");
            }
            println!("{line}");
        }
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md (about 5 min on 16 threads)"]
fn threshold_of_couette_flows() {
    println!("threshold sigma_w* at one wall of a Couette flow; the other wall's cells at 0.5");
    for (name, with_d) in [("C", false), ("C + D", true)] {
        for nu in [1e-2, 1e-3, 1e-4] {
            println!("  {name}, nu {nu}");
            // wall at rest, fluid sliding past it: lower wall of a flow between 0 and u_hi
            for (ny, u_hi) in [(2usize, 0.04), (2, 0.08), (2, 0.2), (2, 0.4), (4, 0.4)] {
                let (t, sp) =
                    common::pool().install(|| couette_threshold(ny, 0.0, u_hi, nu, with_d, false));
                println!(
                    "    wall at rest, {ny} cells, other wall {u_hi}: wall cell speed {sp:+.4} (slip {sp:+.4}), sigma_w* {t:.4}"
                );
            }
            // moving wall with slip: upper wall
            for (ny, u_hi) in [(2usize, 0.2), (2, 0.4), (4, 0.2), (4, 0.4)] {
                let (t, sp) =
                    common::pool().install(|| couette_threshold(ny, 0.0, u_hi, nu, with_d, true));
                println!(
                    "    moving wall {u_hi}, {ny} cells: wall cell speed {sp:+.4} (slip {:+.4}), sigma_w* {t:.4}",
                    sp - u_hi
                );
            }
        }
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md (about 1 min)"]
fn rate_against_the_wall_blend_at_high_speed() {
    println!("growth rate of the plug flow against sigma_w (C + D)");
    for (u, nu) in [(0.35, 1e-5), (0.3, 1e-5), (0.35, 1e-3), (0.2, 1e-5)] {
        let base = Col::spec(nu);
        let mut line = format!("  u {u} nu {nu}:");
        for sw in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.98] {
            let mut s = plug([5, 8, 1], u, base);
            cd(&mut s, nu);
            s.set_col_where(|_, d| if d == 0 { base.with_sigma(sw) } else { base });
            let r = common::pool().install(|| rate_over(&mut s, &[0], &k_line(16)).0);
            line += &format!(" {sw}: {:+.1e}", if r.abs() < 1e-9 { 0.0 } else { r });
        }
        println!("{line}");
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md (about 3 min)"]
fn threshold_at_low_speed() {
    println!("threshold sigma_w* of the plug flow at low speed; channel width ny");
    for (name, with_d) in [("C", false), ("C + D", true)] {
        for nu in [1e-2, 1e-3, 1e-5] {
            for ny in [8usize, 16] {
                let mut line = format!("  {name:<5} nu {nu:<6} ny {ny:>2}:");
                for u in [0.0, 0.002, 0.005, 0.01, 0.02] {
                    let base = Col::spec(nu);
                    let t = common::pool().install(|| {
                        bisect(0.2, base.sigma, |sw| {
                            let mut s = plug([5, ny, 1], u, base);
                            if with_d {
                                cd(&mut s, nu);
                            }
                            s.set_col_where(|_, d| if d == 0 { base.with_sigma(sw) } else { base });
                            rate_over(&mut s, &[0], &k_line(16)).0
                        })
                    });
                    line += &format!(" {u}: {t:.4}");
                }
                println!("{line}");
            }
        }
    }
}

#[test]
fn rule_is_continuous_bounded_and_never_above_sigma() {
    let r = rule_cd(0.35);
    assert!((r.floor - (0.72 - MARGIN)).abs() < 1e-15);
    let mut last = r.sigma(0.98, 0.0);
    assert!((last - (0.90 - MARGIN)).abs() < 1e-15);
    for i in 1..=4000 {
        let u = i as f64 * 1e-4;
        let v = r.sigma(0.98, u);
        assert!((v - last).abs() <= 1.7 * 1e-4 + 1e-12, "jump at {u}");
        assert!(v <= last + 1e-15, "not decreasing at {u}");
        assert!(v >= r.floor);
        last = v;
    }
    // a cell whose blend is already lower keeps it
    assert_eq!(r.sigma(0.5, 0.0), 0.5);
    // a reference speed below the end of the curve raises the floor
    let r = rule_cd(0.05);
    assert!((r.sigma(0.98, 0.3) - (0.85 - MARGIN)).abs() < 1e-15);
}

/// Base state of every rule check: the plug flow and the Couette flows of the threshold scans.
fn rule_cases() -> Vec<(String, f64)> {
    let mut v = Vec::new();
    for u in SPEEDS {
        v.push((format!("plug {u}"), u));
    }
    v
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md (about 4 min on 16 threads)"]
fn rule_is_linearly_stable() {
    println!(
        "largest growth rate per step with the rule (C + D, u_ref 0.35, margin {MARGIN}); 0 = stable"
    );
    for nu in [1e-2, 1e-3, 1e-5] {
        let base = Col::spec(nu);
        let mut line = format!("  plug, nu {nu:<6}:");
        for (_, u) in rule_cases() {
            let r = common::pool().install(|| {
                let mut s = plug([5, 8, 1], u, base);
                cd(&mut s, nu);
                s.set_wall_blend_rule(Some(rule_cd(0.35)));
                rate_over(&mut s, &[0], &k_line(16)).0
            });
            line += &format!(" {u}: {:+.1e}", if r.abs() < 1e-9 { 0.0 } else { r });
        }
        println!("{line}");
        let mut line = format!("  plug k_z, nu {nu:<6}:");
        for u in [0.05, 0.1, 0.2, 0.3] {
            let r = common::pool().install(|| {
                let mut s = plug([5, 8, 5], u, base);
                cd(&mut s, nu);
                s.set_wall_blend_rule(Some(rule_cd(0.35)));
                rate_over(&mut s, &[0, 2], &k_plane(8)).0
            });
            line += &format!(" {u}: {:+.1e}", if r.abs() < 1e-9 { 0.0 } else { r });
        }
        println!("{line}");
        let mut line = format!("  Couette, nu {nu:<6}:");
        for (ny, lo, hi) in [
            (4usize, 0.0, 0.2),
            (4, 0.0, 0.4),
            (8, 0.0, 0.4),
            (2, 0.0, 0.4),
            (4, -0.2, 0.2),
            (4, 0.1, 0.3),
        ] {
            let r = common::pool().install(|| {
                let mut s = couette(ny, lo, hi, base, |s| {
                    cd(s, nu);
                    s.set_wall_blend_rule(Some(rule_cd(0.35)));
                });
                rate_over(&mut s, &[0], &k_line(16)).0
            });
            line += &format!(
                " {ny}:{lo}..{hi}: {:+.1e}",
                if r.abs() < 1e-9 { 0.0 } else { r }
            );
        }
        println!("{line}");
    }
}

/// Seeds every mode at round-off level: a fixed pseudo-random density disturbance of 1e-12.
fn seed(s: &mut StabSim, u: [f64; 3]) {
    s.set_equilibrium(|x, y, z| {
        let h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ (z as u64).wrapping_mul(0x1656_67B1_9E37_79F9);
        let r = ((h >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
        (1.0 + 1e-12 * r, u)
    });
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md (about 2 min)"]
fn rule_is_stable_in_nonlinear_parallel_and_couette_flows() {
    let steps = 40_000;
    println!(
        "largest deviation from the base state after {steps} steps, disturbance 1e-12 at the start (C + D)"
    );
    for nu in [1e-3, 1e-5] {
        let base = Col::spec(nu);
        for u in [0.05, 0.1, 0.2, 0.3, 0.35] {
            let mut out = Vec::new();
            for which in ["0.8", "rule"] {
                let mut s = plug([8, 8, 1], u, base);
                seed(&mut s, [u, 0.0, 0.0]);
                cd(&mut s, nu);
                if which == "rule" {
                    s.set_wall_blend_rule(Some(rule_cd(0.35)));
                } else {
                    s.set_col_where(|_, d| if d == 0 { base.with_sigma(0.8) } else { base });
                }
                common::pool().install(|| s.run(steps));
                out.push(deviation(&s, [u, 0.0, 0.0]));
            }
            println!(
                "  plug nu {nu:<6} u {u:<4}: fixed 0.8 {:.1e}, rule {:.1e}",
                out[0], out[1]
            );
        }
        for (ny, lo, hi) in [(4usize, 0.0, 0.4), (8, 0.0, 0.4), (4, -0.2, 0.2)] {
            let mut out = Vec::new();
            for which in ["0.8", "rule"] {
                let mut s = couette(ny, lo, hi, base, |s| {
                    cd(s, nu);
                    if which == "rule" {
                        s.set_wall_blend_rule(Some(rule_cd(0.35)));
                    } else {
                        s.set_col_where(|_, d| if d == 0 { base.with_sigma(0.8) } else { base });
                    }
                });
                let before: Vec<[f64; 4]> = s.macroscopic().to_vec();
                common::pool().install(|| s.run(steps));
                let after = s.macroscopic();
                let d = before
                    .iter()
                    .zip(after.iter())
                    .map(|(a, b)| (0..4).map(|k| (a[k] - b[k]).abs()).fold(0.0, f64::max))
                    .fold(0.0, f64::max);
                out.push(if d.is_finite() { d } else { f64::INFINITY });
            }
            println!(
                "  Couette nu {nu:<6} {ny} cells {lo}..{hi}: change, fixed 0.8 {:.1e}, rule {:.1e}",
                out[0], out[1]
            );
        }
    }
}

fn reference(name: &str, re: f64) -> Reference {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../cases/reference")
        .join(name);
    Reference::load(&path, re).expect("reference table")
}

fn cavity_line(name: &str, sim: &mut StabSim, u_lid: f64, re: f64, max_tc: usize) {
    let t0 = std::time::Instant::now();
    let out = common::pool().install(|| run(sim, u_lid, max_tc, 1e-6));
    let secs = t0.elapsed().as_secs_f64();
    if out.diverged {
        println!(
            "  {name:<34} DIVERGED at {} T_c  [{secs:.0} s]",
            out.samples.len()
        );
        return;
    }
    let worst = out.samples.iter().map(|s| s.max_speed).fold(0.0, f64::max);
    let last = *out.samples.last().unwrap();
    let extra = {
        let lines = Centrelines::extract(sim, u_lid);
        let (gu, gv) = lines.errors(&reference("ghia1982.dat", re));
        format!(
            ", Ghia u max/rms {:.4}/{:.4} v {:.4}/{:.4}",
            gu.max, gu.rms, gv.max, gv.rms
        )
    };
    println!(
        "  {name:<34} largest max|u|/U {worst:.3}, last change {:.2e}, steady at {:?}, mass {:+.1e}{extra}  [{} T_c, {secs:.0} s]",
        last.change,
        out.steady_at,
        last.mass,
        out.samples.len()
    );
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md (about 10 min on 16 threads)"]
fn cavity_with_the_rule() {
    let (n, u, re) = (64usize, 0.05, 1000.0);
    let nu = u * n as f64 / re;
    let base = Col::spec(nu);
    println!("quasi-2D cavity N = {n}, Re = {re}, U = {u}, C + D");
    let mut s = cavity(n, false, u, base);
    cd(&mut s, nu);
    s.set_col_where(|_, d| if d == 0 { base.with_sigma(0.8) } else { base });
    cavity_line("fixed sigma_w 0.8", &mut s, u, re, 200);
    let mut s = cavity(n, false, u, base);
    cd(&mut s, nu);
    s.set_wall_blend_rule(Some(rule_cd(u)));
    cavity_line("rule, u_ref = U", &mut s, u, re, 200);
    let mut s = cavity(n, false, u, base);
    cd(&mut s, nu);
    s.set_wall_blend_rule(Some(rule_cd(0.35)));
    cavity_line("rule, u_ref = 0.35", &mut s, u, re, 200);
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md (about 15 min on 16 threads)"]
fn cavity_3d_with_the_rule() {
    let (n, u, re) = (64usize, 0.05, 1000.0);
    let nu = u * n as f64 / re;
    let base = Col::spec(nu);
    let tc = std::env::var("SIGMA_W_TC")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    println!("cavity 64^3, Re = {re}, U = {u}, C + D, {tc} T_c");
    let mut s = cavity(n, true, u, base);
    cd(&mut s, nu);
    s.set_col_where(|_, d| if d == 0 { base.with_sigma(0.8) } else { base });
    cavity_line("fixed sigma_w 0.8", &mut s, u, re, tc);
    let mut s = cavity(n, true, u, base);
    cd(&mut s, nu);
    s.set_wall_blend_rule(Some(rule_cd(u)));
    cavity_line("rule, u_ref = U", &mut s, u, re, tc);
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md (about 3 min)"]
fn accuracy_with_the_rule() {
    // plane channel driven by a density drop
    let (nu, peak) = (0.05, 1e-3);
    println!("plane channel, nu = {nu}, peak velocity {peak}: flow-rate error (C + D)");
    for n in [4usize, 8, 16] {
        let g = peak * 8.0 * nu / (n * n) as f64;
        let col = Col::spec(nu);
        let fixed = measure(
            n,
            g,
            nu,
            &channel_by_pressure(n, 3.0 * g, col, |s| {
                cd(s, nu);
                s.set_col_where(|_, d| if d == 0 { col.with_sigma(0.8) } else { col });
            }),
        )
        .0;
        let rule = measure(
            n,
            g,
            nu,
            &channel_by_pressure(n, 3.0 * g, col, |s| {
                cd(s, nu);
                s.set_wall_blend_rule(Some(rule_cd(0.35)));
            }),
        )
        .0;
        let spec = measure(n, g, nu, &channel_by_pressure(n, 3.0 * g, col, |_| {})).0;
        println!("  {n:>2} cells: spec {spec:+.2e}, fixed 0.8 {fixed:+.2e}, rule {rule:+.2e}");
    }
    // sound along a wall
    let (ny, wl) = (16usize, 32.0);
    println!(
        "sound of wavelength {wl} along a channel {ny} cells wide at rest: speed error, damping per step"
    );
    for nu in [1e-2, 1e-3, 1e-4] {
        let base = Col::spec(nu);
        let omega = 2.0 * PI / wl * CS;
        let thin_c = -(nu / (2.0 * omega)).sqrt() / ny as f64;
        let thin_d = (nu * omega / 2.0).sqrt() / ny as f64
            + (2.0 / 3.0 * nu + 0.5 * base.zeta()) * (2.0 * PI / wl).powi(2);
        let (c0, d0, _) = common::pool().install(|| channel_wave(ny, 0.0, base, |_| {}, wl));
        let (c1, d1, _) = common::pool().install(|| {
            channel_wave(
                ny,
                0.0,
                base,
                |s| {
                    cd(s, nu);
                    s.set_col_where(|_, d| if d == 0 { base.with_sigma(0.8) } else { base });
                },
                wl,
            )
        });
        let (c2, d2, _) = common::pool().install(|| {
            channel_wave(
                ny,
                0.0,
                base,
                |s| {
                    cd(s, nu);
                    s.set_wall_blend_rule(Some(rule_cd(0.35)));
                },
                wl,
            )
        });
        println!(
            "  nu {nu:<6}: thin layer {thin_c:+.3e} {thin_d:.3e} | spec {c0:+.3e} {d0:.3e} | C+D 0.8 {c1:+.3e} {d1:.3e} | C+D rule {c2:+.3e} {d2:.3e}"
        );
    }
    // Couette: the profile is linear between the walls, at half a cell outside the last cells
    println!("Couette flow: largest error of the velocity against the exact linear profile");
    for nu in [1e-2, 1e-4] {
        let base = Col::spec(nu);
        for (ny, lo, hi) in [(4usize, 0.0, 0.1), (8, 0.0, 0.2), (8, -0.1, 0.1)] {
            let mut errs = Vec::new();
            for which in ["spec", "0.8", "rule"] {
                let s = couette(ny, lo, hi, base, |s| {
                    if which != "spec" {
                        cd(s, nu);
                    }
                    if which == "0.8" {
                        s.set_col_where(|_, d| if d == 0 { base.with_sigma(0.8) } else { base });
                    }
                    if which == "rule" {
                        s.set_wall_blend_rule(Some(rule_cd(0.35)));
                    }
                });
                let m = s.macroscopic();
                let mut e: f64 = 0.0;
                for y in 0..ny {
                    let exact = lo + (hi - lo) * (y as f64 + 0.5) / ny as f64;
                    e = e.max((m[s.index(0, y, 0)][1] - exact).abs());
                }
                errs.push(e);
            }
            println!(
                "  nu {nu:<6} {ny} cells {lo}..{hi}: spec {:.1e}, C+D 0.8 {:.1e}, C+D rule {:.1e}",
                errs[0], errs[1], errs[2]
            );
        }
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md (about 2 min)"]
fn wall_shift_with_an_eddy_viscosity() {
    // A constant eddy viscosity nu_t is a larger viscosity nu + nu_t for the collision. The
    // wall shift's coefficient must then be 1/12 - nu - nu_t.
    let (nu, peak, n) = (1e-5, 1e-3, 8usize);
    println!(
        "plane channel, molecular nu = {nu}, {n} cells, constant eddy viscosity nu_t: flow-rate error"
    );
    for nu_t in [1e-3, 1e-2, 5e-2] {
        let tot = nu + nu_t;
        let g = peak * 8.0 * tot / (n * n) as f64;
        let col = Col::spec(tot);
        let mut errs = Vec::new();
        for coef in [1.0 / 12.0 - nu, 1.0 / 12.0 - tot] {
            let u = channel_by_pressure(n, 3.0 * g, col, |s| {
                s.set_wall_shift(Some(coef));
                s.set_wall_grad(WallGrad::CellMean);
                s.set_wall_blend_rule(Some(rule_cd(0.35)));
            });
            errs.push(measure(n, g, tot, &u).0);
        }
        println!(
            "  nu_t {nu_t:<6}: coefficient 1/12 - nu {:+.2e}, 1/12 - nu - nu_t {:+.2e}",
            errs[0], errs[1]
        );
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md (about 1 min)"]
fn which_part_of_d_lowers_the_threshold_at_rest() {
    println!("threshold sigma_w* of the fluid at rest between walls at rest (8 cells)");
    for nu in [1e-2, 1e-3, 1e-5] {
        let base = Col::spec(nu);
        let mut line = format!("  nu {nu:<6}:");
        for (name, shift, mean) in [
            ("C", false, false),
            ("C + shift", true, false),
            ("C + cell mean", false, true),
            ("C + D", true, true),
        ] {
            let t = common::pool().install(|| {
                bisect(0.2, base.sigma, |sw| {
                    let mut s = plug([5, 8, 1], 0.0, base);
                    if shift {
                        s.set_wall_shift(Some(1.0 / 12.0 - nu));
                    }
                    if mean {
                        s.set_wall_grad(WallGrad::CellMean);
                    }
                    s.set_col_where(|_, d| if d == 0 { base.with_sigma(sw) } else { base });
                    rate_over(&mut s, &[0], &k_line(16)).0
                })
            });
            line += &format!(" {name}: {t:.4}");
        }
        println!("{line}");
    }
}
