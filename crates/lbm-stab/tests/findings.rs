//! The findings of `docs/reports/stability.md`, each as a short measurement with its limit.
//! The long measurements are in the other test files of this crate.
mod common;

use std::f64::consts::PI;

use common::{
    bulk_rate, channel, channel_by_pressure, channel_wave, couette, deviation, duct, max_rate,
    measure, periodic, plug, shear, sound,
};
use lbm_core::Q;
use lbm_ref::{Params, Sim};
use lbm_stab::{Col, Engine, StabSim, WallGrad, WallTerm, cell_moments, linearise};

/// Wall speed and viscosity of the plug flow of `docs/reports/boundary.md` section 4.8.
const U: f64 = 0.04;
const NU: f64 = 1e-3;

fn frame(s: &mut StabSim) {
    s.set_wall_term(WallTerm::Frame {
        first: true,
        second: false,
    });
}

/// Sets the blend `sigma` in the cells that touch a wall.
fn wall_blend(s: &mut StabSim, sigma: f64) {
    let base = *s.col();
    s.set_col_where(|_, d| if d == 0 { base.with_sigma(sigma) } else { base });
}

/// Largest growth rate per step of a plug flow strip; rates below 1e-9 count as zero.
fn rate(speed: f64, col: Col, setup: impl Fn(&mut StabSim)) -> f64 {
    let mut s = plug([5, 8, 1], speed, col);
    setup(&mut s);
    let (r, _, _) = max_rate(&mut s, 16);
    if r.abs() < 1e-9 { 0.0 } else { r }
}

#[test]
fn harness_agrees_with_lbm_ref_bit_for_bit() {
    let par = Params {
        c_wale: 0.0,
        ..Params::new(NU, 0.6)
    };
    let mut r = Sim::<f64>::new(16, 14, 1, par).expect("box");
    let flag = r.add_wall([U, 0.0, 0.0]).expect("wall");
    for x in 0..16 {
        r.set_flag(x, 0, 0, flag).expect("flag");
        r.set_flag(x, 13, 0, flag).expect("flag");
    }
    r.set_equilibrium(|_, _, _| (1.0, [U, 0.0, 0.0]));
    let seed = r.index(8, 7, 0);
    r.populations_mut()[seed][13] += 1e-12;
    let mut s = plug([16, 12, 1], U, Col::spec(NU));
    s.set_engine(Engine::Reference);
    let i = s.index(8, 6, 0);
    s.populations_mut()[i][13] += 1e-12;
    r.run(1000);
    s.run(1000);
    let mut differing = 0usize;
    for y in 0..12 {
        for x in 0..16 {
            let a = r.populations()[r.index(x, y + 1, 0)];
            let b = s.populations()[s.index(x, y, 0)];
            differing += (0..Q).filter(|&q| a[q].to_bits() != b[q].to_bits()).count();
        }
    }
    println!(
        "plug flow 16 x 12, 1000 steps: values that differ between lbm_ref::Sim and StabSim \
         with the reference collision: {differing} (limit 0)"
    );
    assert_eq!(differing, 0);
}

#[test]
fn wall_mode_is_a_two_cell_checkerboard_in_the_wall_rows() {
    let mut s = plug([5, 8, 1], U, Col::spec(NU));
    let (r, k, lambda) = max_rate(&mut s, 16);
    println!(
        "plug flow, U = {U}, nu = {NU}, sigma = 0.98: largest growth rate {r:+.4e} per step \
         (expected 1.694e-2, limit 3e-4) at k = {:.3} pi, amplification factor per step \
         {:+.5} {:+.1e} i",
        k / PI,
        lambda.re,
        lambda.im
    );
    assert!((r - 1.694e-2).abs() < 3e-4);
    assert!((k - PI).abs() < 1e-12, "the wavelength is two cells");
    assert!(
        lambda.re < 0.0 && lambda.im.abs() < 1e-6,
        "the sign flips every step"
    );

    let lin = linearise(&mut s, &[0], 1e-6);
    let mode = lin.mode(&[k], lambda);
    let rows: Vec<f64> = (0..8)
        .map(|y| {
            let (rho, j, p) = cell_moments(&mode.shape, y);
            j.iter()
                .chain(p.iter())
                .map(|v| v.abs())
                .fold(rho.abs(), f64::max)
        })
        .collect();
    let peak = rows.iter().copied().fold(0.0, f64::max);
    println!(
        "  largest moment of the mode by row, over the largest: {}",
        rows.iter()
            .map(|v| format!("{:.3}", v / peak))
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!("  limit: the two middle rows below 0.1");
    assert!(rows[3] / peak < 0.1 && rows[4] / peak < 0.1);

    let mut d = plug([16, 12, 1], U, Col::spec(NU));
    let i = d.index(8, 6, 0);
    d.populations_mut()[i][13] += 1e-12;
    d.run(800);
    let a = deviation(&d, [U, 0.0, 0.0]);
    d.run(300);
    let b = deviation(&d, [U, 0.0, 0.0]);
    let direct = (b / a).ln() / 300.0;
    println!(
        "  the time stepping itself, steps 800 to 1100 after a disturbance of 1e-12 in one value: {a:.2e} to {b:.2e}, {direct:+.4e} per step (limit: within 15 % of the eigenvalue)"
    );
    assert!((direct / r - 1.0).abs() < 0.15);
}

#[test]
fn the_mode_needs_tangential_speed_a_wall_and_a_weak_blend() {
    let spec = Col::spec(NU);
    let slow = rate(0.01, spec, |_| {});
    let fast = rate(0.08, spec, |_| {});
    let pure = rate(U, spec.with_sigma(1.0), |_| {});
    let blended = rate(U, spec.with_sigma(0.9), |_| {});
    let mut free = periodic([5, 8, 1], [U, 0.0, 0.0], spec);
    let (no_wall, _, _) = max_rate(&mut free, 16);
    println!("largest growth rate per step of the plug flow, nu = {NU}:");
    println!("  U = 0.01: {slow:+.3e} (limit 0);  U = 0.08: {fast:+.3e} (expected 4.51e-2)");
    println!(
        "  U = {U}, sigma = 1: {pure:+.3e} (expected 2.865e-2);  sigma = 0.9: {blended:+.3e} (limit 0)"
    );
    println!("  U = {U}, no walls (periodic): {no_wall:+.3e} (limit 1e-9)");
    assert_eq!(slow, 0.0);
    assert!((fast - 4.51e-2).abs() < 5e-4);
    assert!((pure - 2.865e-2).abs() < 3e-4);
    assert_eq!(blended, 0.0);
    assert!(no_wall < 1e-9);
}

#[test]
fn pieces_that_do_not_carry_the_mode() {
    let spec = Col::spec(NU);
    let base = rate(U, spec, |_| {});
    let cases: [(&str, f64); 4] = [
        (
            "without the Galilean correction (4.4)",
            rate(
                U,
                Col {
                    galilean: false,
                    ..spec
                },
                |_| {},
            ),
        ),
        (
            "without the lattice defect terms of the finite-difference stress (4.3)",
            rate(
                U,
                Col {
                    fd_defect: false,
                    ..spec
                },
                |_| {},
            ),
        ),
        (
            "without the correction after the collision (6.1)",
            rate(
                U,
                Col {
                    post_correction: false,
                    ..spec
                },
                |_| {},
            ),
        ),
        (
            "wall term from the odd part of the equilibrium instead of the linear one",
            rate(U, spec, |s| s.set_wall_term(WallTerm::ExactOdd)),
        ),
    ];
    println!(
        "plug flow of the spec: {base:+.5e} per step; with one piece changed (limit: within 1e-4):"
    );
    for (name, r) in cases {
        println!("  {name}: {r:+.5e}");
        assert!((r - base).abs() < 1e-4, "{name}");
    }
}

#[test]
fn reflection_in_the_frame_of_the_wall_removes_the_mode() {
    println!("plug flow, U = {U}, nu = {NU}, wall that reflects in its own frame (limit 0):");
    for sigma in [0.98, 1.0] {
        let r = rate(U, Col::spec(NU).with_sigma(sigma), frame);
        let fast = rate(0.1, Col::spec(NU).with_sigma(sigma), frame);
        println!("  sigma = {sigma}: {r:+.3e};  U = 0.1: {fast:+.3e}");
        assert_eq!(r, 0.0);
        assert_eq!(fast, 0.0);
    }
    // The fluid next to a wall still moves along it when there is shear.
    let mut s = couette(4, 0.0, 0.2, Col::spec(NU), frame);
    let lin = linearise(&mut s, &[0], 1e-6);
    let r = lin.leading(&[PI]).abs().ln();
    println!(
        "Couette flow, 4 cells, walls at 0 and 0.2 (the cells at the walls move at 0.025 against \
         their wall), same wall rule: {r:+.3e} per step (expected 7.2e-3, limit: above 3e-3)"
    );
    assert!(r > 3e-3 && r < 1.2e-2);
}

#[test]
fn blend_lowered_in_the_wall_cells_removes_the_mode() {
    let spec = Col::spec(NU);
    let a = rate(U, spec, |s| wall_blend(s, 0.9));
    let b = rate(0.1, spec, |s| wall_blend(s, 0.9));
    let c = rate(0.1, spec, |s| wall_blend(s, 0.8));
    let d = rate(0.1, spec.with_sigma(0.9), |_| {});
    let e = rate(0.2, spec, |s| wall_blend(s, 0.8));
    println!("plug flow, nu = {NU}, sigma = 0.98 except in the cells that touch a wall:");
    println!("  0.9 there, U = {U}: {a:+.3e} (limit 0);  U = 0.1: {b:+.3e}");
    println!("  0.8 there, U = 0.1: {c:+.3e} (limit 0);  U = 0.2: {e:+.3e} (limit 0)");
    println!(
        "  0.9 everywhere, U = 0.1: {d:+.3e} (expected 1.06e-2: worse than 0.9 at the wall only)"
    );
    assert_eq!(a, 0.0);
    assert_eq!(c, 0.0);
    assert_eq!(e, 0.0);
    assert!(d > b && d > 5e-3);
}

#[test]
fn third_order_rate_of_an_exact_wall_feeds_the_mode() {
    let spec = Col::spec(NU);
    let exact = spec.with_omega3(Col::omega3_for(NU, 0.125));
    let base = rate(U, spec, |_| {});
    let fed = rate(U, exact, |_| {});
    let blended = rate(U, exact, |s| wall_blend(s, 0.9));
    let framed = rate(U, exact, frame);
    println!(
        "plug flow, U = {U}, nu = {NU}: spec {base:+.3e}; third-order rate {:.5} (Lambda = 1/8): \
         {fed:+.3e} (limit: above twice the spec); with sigma 0.9 in the wall cells {blended:+.3e} \
         (limit: still above 1e-2); with the wall that reflects in its frame {framed:+.3e} (limit 0)",
        exact.omega_high[0]
    );
    assert!(fed > 2.0 * base);
    assert!(blended > 1e-2);
    assert_eq!(framed, 0.0);
}

/// The body force of `docs/spec/force.md` (Strang split): the velocity `u` of the macroscopic
/// pass is the mid-step one, half a kick above the velocity at the time level, `V = u - a/2`.
/// A force-driven channel is compared with the density drop by `V`; `u` keeps the slip of the
/// old rule, `2 Lambda - 1/4`. By `V` the force of the spec differs from the density drop by
/// `(1/omega3 - 1) g` (none at the spec's `omega3 = 1`), and none at all when the third
/// moments are relaxed about the stored velocity `w` (`Col::force_third`).
#[test]
fn slip_of_the_half_way_wall() {
    let (n, nu, peak) = (8usize, 0.05, 1e-3);
    let g = peak * 8.0 * nu / (n * n) as f64;
    // half a kick, a/2 = g/2, in units of g / (2 nu)
    let half = 0.5 * g / (g / (2.0 * nu));
    println!(
        "plane channel, {n} cells, nu = {nu}, sigma = 1: velocity extrapolated to the wall in \
         units of g / (2 nu); Lambda = 3 nu (1 / omega3 - 1/2); a force-driven channel by u and \
         by V = u - a/2 (half a kick: {half:.6}); limit 1e-5"
    );
    for (name, omega3) in [
        ("omega3 = 1 (spec)", 1.0),
        ("Lambda = 1/8", Col::omega3_for(nu, 0.125)),
        ("Lambda = 3/16", Col::omega3_for(nu, 0.1875)),
    ] {
        let lambda = 3.0 * nu * (1.0 / omega3 - 0.5);
        let col = Col::spec(nu).with_sigma(1.0).with_omega3(omega3);
        let (qp, by_pressure, _) = measure(n, g, nu, &channel_by_pressure(n, 3.0 * g, col, |_| {}));
        let (_, by_force, _) = measure(n, g, nu, &channel(n, g, col, |_| {}));
        let consistent = Col {
            force_third: true,
            ..col
        };
        let (_, by_force_third, _) = measure(n, g, nu, &channel(n, g, consistent, |_| {}));
        // the force of the spec against the density drop, by V
        let gap = (1.0 / omega3 - 1.0) * 2.0 * nu;
        println!(
            "  {name}: driven by a density drop {by_pressure:+.6} (4 Lambda / 3 - 1/4 = {:+.6}), \
             flow-rate error {qp:+.3e}; by the force of the spec: u {by_force:+.6} (2 Lambda - \
             1/4 = {:+.6}), V {:+.6} (density drop + (1/omega3 - 1) g = {:+.6}); by a force that \
             also acts on the third moments: u {by_force_third:+.6}, V {:+.6}",
            4.0 * lambda / 3.0 - 0.25,
            2.0 * lambda - 0.25,
            by_force - half,
            by_pressure + gap,
            by_force_third - half
        );
        assert!((by_pressure - (4.0 * lambda / 3.0 - 0.25)).abs() < 1e-5);
        assert!((by_force - (2.0 * lambda - 0.25)).abs() < 1e-5);
        assert!((by_force - half - (by_pressure + gap)).abs() < 1e-5);
        assert!((by_force_third - half - by_pressure).abs() < 1e-5);
    }
}

#[test]
fn wall_shift_makes_the_channel_flow_rate_exact() {
    let (nu, peak) = (0.05, 1e-3);
    println!(
        "plane channel driven by a density drop, nu = {nu}, sigma = 0.98, peak velocity {peak}: \
         flow-rate error"
    );
    for n in [4usize, 8] {
        let g = peak * 8.0 * nu / (n * n) as f64;
        let col = Col::spec(nu);
        let shifted = |s: &mut StabSim| {
            s.set_wall_shift(Some(1.0 / 12.0 - nu));
            s.set_wall_grad(WallGrad::CellMean);
        };
        let (spec, _, _) = measure(n, g, nu, &channel_by_pressure(n, 3.0 * g, col, |_| {}));
        let (blend, _, _) = measure(
            n,
            g,
            nu,
            &channel_by_pressure(n, 3.0 * g, col, |s| wall_blend(s, 0.8)),
        );
        let (shift, _, _) = measure(n, g, nu, &channel_by_pressure(n, 3.0 * g, col, shifted));
        let (both, _, _) = measure(
            n,
            g,
            nu,
            &channel_by_pressure(n, 3.0 * g, col, |s| {
                shifted(s);
                wall_blend(s, 0.8);
            }),
        );
        let rate3 = col.with_omega3(Col::omega3_for(nu, 0.125));
        let (third, _, _) = measure(
            n,
            g,
            nu,
            &channel_by_pressure(n, 3.0 * g, rate3, |s| s.set_wall_grad(WallGrad::CellMean)),
        );
        println!(
            "  {n} cells: spec {spec:+.3e} ({:+.3} / n^2); sigma 0.8 in the wall cells {blend:+.3e}; \
             wall shift and cell-mean stencil {shift:+.2e}; both {both:+.2e}; third-order rate \
             for Lambda = 1/8 and cell-mean stencil {third:+.2e} (limit for the last three 1e-8)",
            spec * (n * n) as f64
        );
        assert!(spec < -1e-3 && blend < spec);
        assert!(shift.abs() < 1e-8 && both.abs() < 1e-8 && third.abs() < 1e-8);
    }
}

#[test]
fn sound_and_shear_waves_in_the_bulk() {
    let nu = 1e-3;
    let k = 2.0 * PI / 32.0;
    println!(
        "periodic box, nu = {nu}, wavelength 32 cells, flow 0.05 along the wave: sound speed \
         error, sound damping over (2 nu / 3 + zeta / 2) k^2, shear damping over nu k^2"
    );
    let mut table = Vec::new();
    for (name, col) in [
        ("spec", Col::spec(nu)),
        ("sigma 1", Col::spec(nu).with_sigma(1.0)),
        ("sigma 0.9", Col::spec(nu).with_sigma(0.9)),
        (
            "omega3 for Lambda = 1/8",
            Col::spec(nu).with_omega3(Col::omega3_for(nu, 0.125)),
        ),
    ] {
        let mut s = periodic([5, 1, 1], [0.05, 0.0, 0.0], col);
        let lin = linearise(&mut s, &[0], 1e-6);
        let (c, d) = sound(&lin, &[k], 0.05);
        let (_, v) = shear(&lin, &[k], k * 0.05);
        let theory = (2.0 / 3.0 * nu + 0.5 * col.zeta()) * k * k;
        println!(
            "  {name}: {c:+.3e}, {:.4}, {:.4}",
            d / theory,
            v / (nu * k * k)
        );
        table.push((c, d / theory, v / (nu * k * k)));
    }
    println!(
        "  limits: speed within 2e-3; spec damping within 3 %; sigma 0.9 adds 6 to 12 %; the third-order rate leaves the sound alone"
    );
    assert!(table.iter().all(|t| t.0.abs() < 2e-3));
    assert!((table[0].1 - 1.0).abs() < 0.03 && (table[0].2 - 1.0).abs() < 0.03);
    assert!(table[2].1 > 1.06 && table[2].1 < 1.12);
    assert!((table[3].1 - table[0].1).abs() < 1e-6);
}

#[test]
fn sound_along_a_wall() {
    let (ny, nu, wl) = (16usize, 1e-2, 32.0);
    let base = Col::spec(nu);
    let (c0, d0, _) = channel_wave(ny, 0.0, base, |_| {}, wl);
    let (c1, d1, _) = channel_wave(ny, 0.0, base, |s| wall_blend(s, 0.8), wl);
    let (c2, d2, _) = channel_wave(
        ny,
        0.0,
        base,
        |s| {
            wall_blend(s, 0.8);
            s.set_wall_shift(Some(1.0 / 12.0 - nu));
            s.set_wall_grad(WallGrad::CellMean);
        },
        wl,
    );
    let (c3, d3, _) = channel_wave(
        ny,
        0.0,
        base.with_omega3(Col::omega3_for(nu, 0.1875)),
        |_| {},
        wl,
    );
    let (c4, d4, _) = channel_wave(ny, 0.05, base, |_| {}, wl);
    let (c5, d5, _) = channel_wave(ny, 0.05, base, frame, wl);
    let omega = 2.0 * PI / wl * common::CS;
    let thin_c = -(nu / (2.0 * omega)).sqrt() / ny as f64 - 1.06e-3;
    let thin_d = (nu * omega / 2.0).sqrt() / ny as f64
        + (2.0 / 3.0 * nu + 0.5 * base.zeta()) * (2.0 * PI / wl).powi(2);
    println!(
        "sound of wavelength {wl} along a channel {ny} cells wide, nu = {nu}: speed error, damping \
         per step"
    );
    println!(
        "  thin boundary layer on exact walls plus the bulk values: {thin_c:+.3e}, {thin_d:.3e}"
    );
    println!("  spec: {c0:+.3e}, {d0:.3e} (expected -2.16e-2, 1.69e-3; limits 5e-4, 5e-5)");
    println!("  sigma 0.8 in the wall cells: {c1:+.3e}, {d1:.3e}");
    println!("  the same with the wall shift and the cell-mean stencil: {c2:+.3e}, {d2:.3e}");
    println!("  third-order rate for Lambda = 3/16: {c3:+.3e}, {d3:.3e}");
    println!(
        "  walls and fluid moving at 0.05, spec: {c4:+.3e}, {d4:.3e}; wall that reflects in its frame: {c5:+.3e}, {d5:.3e}"
    );
    assert!((c0 + 2.164e-2).abs() < 5e-4 && (d0 - 1.691e-3).abs() < 5e-5);
    assert!((c1 - c0).abs() < 2e-3 && d1 > d0 && d1 < 1.3 * d0);
    assert!((c3 - thin_c).abs() < 1.5e-3);
    assert!((c5 - c4).abs() < 1e-3 && (d5 / d4 - 1.0).abs() < 0.05);
}

#[test]
fn open_duct_mode_is_an_acoustic_resonance() {
    println!(
        "duct of 16 cells between a velocity face and a pressure face, U = {U}, nu = {NU}: leading \
         amplification factor by transverse wavelength"
    );
    let mut rows = Vec::new();
    for (sigma, wl) in [
        (0.98, f64::INFINITY),
        (0.98, 32.0),
        (0.98, 24.0),
        (0.9, 32.0),
    ] {
        let mut s = duct(16, U, NU, sigma, 0.6);
        let lin = linearise(&mut s, &[1], 1e-6);
        let k = if wl.is_infinite() { 0.0 } else { 2.0 * PI / wl };
        let l = lin.leading(&[k]);
        let period = 2.0 * PI / l.arg().abs();
        println!(
            "  sigma {sigma}, wavelength {wl}: rate {:+.3e} per step, period {period:.1} steps",
            l.abs().ln()
        );
        rows.push((l.abs().ln(), period));
    }
    println!(
        "  limits: uniform across: decays; 32 cells: 7.0e-4 within 1e-4, period 50 within 2 (the \
         wall mode: 2); 24 cells: 6.6e-4 within 1e-4 (boundary report); sigma 0.9: still above 3e-4"
    );
    assert!(rows[0].0 < 0.0);
    assert!((rows[1].0 - 7.0e-4).abs() < 1e-4 && (rows[1].1 - 50.4).abs() < 2.0);
    assert!((rows[2].0 - 6.6e-4).abs() < 1e-4);
    assert!(rows[3].0 > 3e-4);
}

#[test]
fn exact_wall_rate_with_the_blend_is_unstable_without_walls() {
    // Air-like viscosity: omega1 = 2 / (1 + 6e-5).
    let nu = 1e-5;
    let lam = Col::spec(nu).with_omega3(Col::omega3_for(nu, 0.125));
    let (spec, _) = bulk_rate(Col::spec(nu), [0.0; 3], 32);
    let (pure, _) = bulk_rate(lam.with_sigma(1.0), [0.0; 3], 32);
    let (blended, k) = bulk_rate(lam, [0.0; 3], 32);
    println!(
        "periodic box, fluid at rest, nu = {nu}: largest growth rate per step over (k_x, k_y) in \
         [0, pi]^2"
    );
    println!("  spec (omega3 = 1, sigma 0.98): {spec:+.3e} (limit 1e-9)");
    println!(
        "  omega3 = {:.3e} (Lambda = 1/8), sigma 1: {pure:+.3e} (limit 1e-9)",
        lam.omega_high[0]
    );
    println!(
        "  the same, sigma 0.98: {blended:+.3e} at k = ({:.3}, {:.3}) pi (expected 2.70e-4, \
         limit above 1e-4)",
        k[0] / PI,
        k[1] / PI
    );
    assert!(spec < 1e-9 && pure < 1e-9);
    assert!(blended > 1e-4);

    // Time stepping: 15 x 15 cells hold k = 8 pi / 15 = 0.533 pi on both axes.
    let n = 15;
    let mut s = periodic([n, n, 1], [0.0; 3], lam);
    let lin = linearise(&mut periodic([5, 5, 1], [0.0; 3], lam), &[0, 1], 1e-6);
    let kk = 8.0 * PI / n as f64;
    let expected = lin.leading(&[kk, kk]).abs().ln();
    let mut seed = 12345u64;
    for cell in s.populations_mut() {
        for v in cell.iter_mut() {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v += 1e-10 * ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5);
        }
    }
    // Largest velocity deviation from the box mean (the mean is conserved).
    let spread = |s: &StabSim| {
        let mac = s.macroscopic();
        let cells = mac.len() as f64;
        let mean: [f64; 3] = [1, 2, 3].map(|a| mac.iter().map(|m| m[a]).sum::<f64>() / cells);
        mac.iter()
            .flat_map(|m| (0..3).map(move |a| (m[a + 1] - mean[a]).abs()))
            .fold(0.0, f64::max)
    };
    s.run(20000);
    let a = spread(&s);
    s.run(10000);
    let b = spread(&s);
    let direct = (b / a).ln() / 10000.0;
    println!(
        "  time stepping, {n} x {n} cells at rest, disturbance 1e-10: steps 20000 to 30000 \
         {a:.2e} to {b:.2e}, {direct:+.3e} per step; eigenvalue at k = (8 pi / 15, 8 pi / 15): \
         {expected:+.3e} (limit: within 10 %)"
    );
    assert!((direct / expected - 1.0).abs() < 0.1);
}
