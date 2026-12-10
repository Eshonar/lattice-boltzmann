//! The wall mode taken apart: the measurements behind `docs/reports/stability.md` sections 2,
//! 3 and 5. All long; the short versions with limits are in `tests/findings.rs`.
mod common;

use common::{bulk_rate, couette, deviation, line, max_rate, periodic, plug};
use lbm_core::Q;
use lbm_ref::{Params, Sim};
use lbm_stab::{Col, Engine, cell_moments, linearise};

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn plug_history_against_lbm_ref() {
    // bit comparison with lbm_ref::Sim
    let (speed, nu) = (0.04, 1e-3);
    let par = Params {
        c_wale: 0.0,
        ..Params::new(nu, 0.6)
    };
    let mut r = Sim::<f64>::new(16, 14, 1, par).unwrap();
    let flag = r.add_wall([speed, 0.0, 0.0]).unwrap();
    for x in 0..16 {
        r.set_flag(x, 0, 0, flag).unwrap();
        r.set_flag(x, 13, 0, flag).unwrap();
    }
    r.set_equilibrium(|_, _, _| (1.0, [speed, 0.0, 0.0]));
    let seed = r.index(8, 7, 0);
    r.populations_mut()[seed][13] += 1e-12;

    let mut s = plug([16, 12, 1], speed, Col::spec(nu));
    s.set_engine(Engine::Reference);
    let i = s.index(8, 6, 0);
    s.populations_mut()[i][13] += 1e-12;
    let mut o = plug([16, 12, 1], speed, Col::spec(nu));
    let i = o.index(8, 6, 0);
    o.populations_mut()[i][13] += 1e-12;

    let mut hist = (vec![], vec![]);
    for _ in 0..6 {
        r.run(1000);
        s.run(1000);
        o.run(1000);
        let mut diff = 0usize;
        for y in 0..12 {
            for x in 0..16 {
                let a = r.populations()[r.index(x, y + 1, 0)];
                let b = s.populations()[s.index(x, y, 0)];
                for q in 0..Q {
                    if a[q].to_bits() != b[q].to_bits() {
                        diff += 1;
                    }
                }
            }
        }
        println!(
            "step {}: differing slots ref vs StabSim(Reference): {diff}",
            s.steps()
        );
        hist.0.push(deviation(&s, [speed, 0.0, 0.0]));
        hist.1.push(deviation(&o, [speed, 0.0, 0.0]));
    }
    println!("reference engine: {}", line(&hist.0));
    println!("own engine:       {}", line(&hist.1));
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn plug_spectrum_and_mode_shape() {
    let (speed, nu) = (0.04, 1e-3);
    let mut s = plug([5, 12, 1], speed, Col::spec(nu));
    let lin = linearise(&mut s, &[0], 1e-6);
    println!(
        "residual {:.2e}, leak {:.2e}, order {}",
        lin.residual, lin.leak, lin.order
    );
    let mut best = (0.0, lbm_stab::C64::ZERO, 0.0);
    for m in 0..=32 {
        let k = std::f64::consts::PI * m as f64 / 32.0;
        let spec = lin.spectrum(&[k]);
        let l = spec[0];
        println!(
            "k = {:.4} (wavelength {:>6.2}): |lambda| = {:.6}, rate = {:+.3e}, arg = {:+.4}; next {:.6} {:.6}",
            k,
            if m > 0 {
                2.0 * std::f64::consts::PI / k
            } else {
                f64::INFINITY
            },
            l.abs(),
            l.abs().ln(),
            l.arg(),
            spec[1].abs(),
            spec[2].abs()
        );
        if l.abs() > best.0 {
            best = (l.abs(), l, k);
        }
    }
    let (_, l, k) = best;
    println!("most unstable: k = {k:.4}, lambda = {l:?}");
    let mode = lin.mode(&[k], l);
    println!("mode lambda {:?}", mode.lambda);
    for y in 0..12 {
        let (rho, j, p) = cell_moments(&mode.shape, y);
        println!(
            "y {y:2}: |rho| {:.3e} |jx| {:.3e} |jy| {:.3e} |Pxx| {:.3e} |Pyy| {:.3e} |Pzz| {:.3e} |Pxy| {:.3e}",
            rho.abs(),
            j[0].abs(),
            j[1].abs(),
            p[0].abs(),
            p[1].abs(),
            p[2].abs(),
            p[3].abs()
        );
    }
}

use lbm_stab::{AxisBc, StabSim, WallGrad, WallTerm};

fn report(name: &str, sim: &mut StabSim) {
    let (rate, k, l) = max_rate(sim, 16);
    println!(
        "{name:<58} rate {rate:+.3e}  k/pi {:.3}  lambda ({:+.5}, {:+.5})",
        k / std::f64::consts::PI,
        l.re,
        l.im
    );
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn switches_one_at_a_time() {
    let (u, nu) = (0.04, 1e-3);
    let n = [5, 8, 1];
    let base = Col::spec(nu);
    report("spec defaults", &mut plug(n, u, base));
    for sigma in [1.0, 0.99, 0.97, 0.95, 0.9, 0.5] {
        report(
            &format!("sigma {sigma}"),
            &mut plug(n, u, base.with_sigma(sigma)),
        );
    }
    for speed in [0.0, 0.01, 0.02, 0.08, 0.16] {
        report(&format!("U {speed}"), &mut plug(n, speed, base));
    }
    for v in [1e-2, 3e-3, 1e-4, 1e-5] {
        report(&format!("nu {v}"), &mut plug(n, u, Col::spec(v)));
    }
    for r in [0.0, 2.0 / 3.0, 2.0, 10.0, 100.0] {
        report(
            &format!("r_zeta {r}"),
            &mut plug(
                n,
                u,
                Col {
                    bulk_ratio: r,
                    ..base
                },
            ),
        );
    }
    report(
        "omega2 = 1",
        &mut plug(
            n,
            u,
            Col {
                omega2: Some(1.0),
                ..base
            },
        ),
    );
    report(
        "galilean off (defect off too)",
        &mut plug(
            n,
            u,
            Col {
                galilean: false,
                ..base
            },
        ),
    );
    report(
        "fd defect off",
        &mut plug(
            n,
            u,
            Col {
                fd_defect: false,
                ..base
            },
        ),
    );
    report(
        "post correction off",
        &mut plug(
            n,
            u,
            Col {
                post_correction: false,
                ..base
            },
        ),
    );
    report(
        "has_grad off everywhere (= sigma 1)",
        &mut plug(
            n,
            u,
            Col {
                has_grad: false,
                ..base
            },
        ),
    );
    report(
        "sigma_trace 1, sigma 0.98",
        &mut plug(
            n,
            u,
            Col {
                sigma_trace: 1.0,
                ..base
            },
        ),
    );
    report(
        "sigma_trace 0.98, sigma 1",
        &mut plug(n, u, Col { sigma: 1.0, ..base }),
    );
    report(
        "sigma_trace 0.9, sigma 0.98",
        &mut plug(
            n,
            u,
            Col {
                sigma_trace: 0.9,
                ..base
            },
        ),
    );
    report(
        "sigma_trace 0.98, sigma 0.9",
        &mut plug(n, u, Col { sigma: 0.9, ..base }),
    );
    let mut s = plug(n, u, base);
    s.set_wall_term(WallTerm::ExactOdd);
    report("wall term exact odd", &mut s);
    for g in [WallGrad::FullCell, WallGrad::FluidOnly] {
        let mut s = plug(n, u, base);
        s.set_wall_grad(g);
        report(&format!("wall gradient {g:?}"), &mut s);
    }
    for (name, oh) in [
        ("omega3 = 0.5", [0.5, 1.0, 1.0, 1.0]),
        ("omega3 = 1.5", [1.5, 1.0, 1.0, 1.0]),
        ("omega4 = 0.5", [1.0, 0.5, 1.0, 1.0]),
        ("omega4 = 1.5", [1.0, 1.5, 1.0, 1.0]),
        ("omega3 = omega4 = 0.5", [0.5, 0.5, 1.0, 1.0]),
    ] {
        report(
            name,
            &mut plug(
                n,
                u,
                Col {
                    omega_high: oh,
                    ..base
                },
            ),
        );
    }
    // wall rows only
    for rows in [1usize, 2] {
        for sw in [0.9, 0.5] {
            let mut s = plug(n, u, base);
            s.set_col_where(|_, d| if d < rows { base.with_sigma(sw) } else { base });
            report(
                &format!("sigma {sw} in the {rows} rows next to each wall"),
                &mut s,
            );
        }
        let mut s = plug(n, u, base);
        s.set_col_where(|_, d| {
            if d < rows {
                Col {
                    has_grad: false,
                    ..base
                }
            } else {
                base
            }
        });
        report(
            &format!("no gradient blend in the {rows} rows next to each wall"),
            &mut s,
        );
        let mut s = plug(n, u, base);
        s.set_col_where(|_, d| {
            if d < rows {
                Col {
                    omega2: Some(1.0),
                    ..base
                }
            } else {
                base
            }
        });
        report(
            &format!("omega2 = 1 in the {rows} rows next to each wall"),
            &mut s,
        );
    }
    // no walls at all: periodic strip, same tool
    let mut s = StabSim::new(n, [AxisBc::Periodic; 3], base);
    s.set_equilibrium(|_, _, _| (1.0, [u, 0.0, 0.0]));
    report("no walls (periodic in y)", &mut s);
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn wall_term_taken_apart() {
    let (u, nu) = (0.04, 1e-3);
    let n = [5, 8, 1];
    for sigma in [1.0, 0.98] {
        let base = Col::spec(nu).with_sigma(sigma);
        println!("sigma = {sigma}");
        report("  flow U, wall term U (the scheme)", &mut plug(n, u, base));
        let mut s = plug(n, u, base);
        s.set_wall_term_scale(0.0);
        report_nofix("  flow U, wall term 0", &mut s);
        let mut s = plug(n, u, base);
        s.set_equilibrium(|_, _, _| (1.0, [0.0; 3]));
        report_nofix("  flow 0, wall term U", &mut s);
        let mut s = plug(n, u, base);
        s.set_wall_term(WallTerm::LinearRho1);
        report("  wall term with rho = 1", &mut s);
        for (first, second) in [(true, false), (false, true), (true, true)] {
            let mut s = plug(n, u, base);
            s.set_wall_term(WallTerm::Frame { first, second });
            report(
                &format!("  frame reflection: first {first}, second {second}"),
                &mut s,
            );
        }
    }
}

fn report_nofix(name: &str, sim: &mut StabSim) {
    let lin = linearise(sim, &[0], 1e-6);
    let mut best = (f64::NEG_INFINITY, 0.0, lbm_stab::C64::ZERO);
    for m in 0..=16 {
        let k = std::f64::consts::PI * m as f64 / 16.0;
        let l = lin.leading(&[k]);
        if l.abs().ln() > best.0 {
            best = (l.abs().ln(), k, l);
        }
    }
    println!(
        "{name:<58} rate {:+.3e}  k/pi {:.3}  lambda ({:+.5}, {:+.5})  [residual {:.1e}]",
        best.0,
        best.1 / std::f64::consts::PI,
        best.2.re,
        best.2.im,
        lin.residual
    );
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn three_dimensional_scan() {
    let pi = std::f64::consts::PI;
    for (u, nu, sigma) in [
        (0.04, 1e-3, 0.98),
        (0.05, 0.0032, 0.98),
        (0.05, 0.0048, 0.98),
        (0.05, 0.0064, 0.98),
    ] {
        let col = Col::spec(nu).with_sigma(sigma);
        let mut s = plug([5, 6, 5], u, col);
        let lin = linearise(&mut s, &[0, 2], 1e-6);
        println!(
            "U {u} nu {nu} sigma {sigma}: residual {:.1e} leak {:.1e} order {}",
            lin.residual, lin.leak, lin.order
        );
        let nk = 8;
        let mut best = (f64::NEG_INFINITY, 0.0, 0.0);
        for a in 0..=nk {
            let mut row = String::new();
            for b in 0..=nk {
                let (kx, kz) = (pi * a as f64 / nk as f64, pi * b as f64 / nk as f64);
                let r = lin.leading(&[kx, kz]).abs().ln();
                row.push_str(&format!("{:+.4} ", r));
                if r > best.0 {
                    best = (r, kx, kz);
                }
            }
            println!("  kx/pi {:.3}: {row}", a as f64 / nk as f64);
        }
        println!(
            "  largest rate {:+.4e} at kx/pi {:.3}, kz/pi {:.3}",
            best.0,
            best.1 / pi,
            best.2 / pi
        );
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn wall_direction_and_gap() {
    // wall moving along z in a strip whose Bloch axis is x: the mode then needs kz
    let (u, nu) = (0.04, 1e-3);
    for ny in [2usize, 3, 4, 6, 8, 12, 16] {
        let mut s = plug([5, ny, 1], u, Col::spec(nu));
        let (rate, k, l) = max_rate(&mut s, 16);
        println!(
            "ny {ny:2}: rate {rate:+.4e} k/pi {:.3} lambda ({:+.5},{:+.5})",
            k / std::f64::consts::PI,
            l.re,
            l.im
        );
    }
    // one wall moving, the other at rest is not a fixed point; instead: only the lower wall, upper periodic is impossible.
    // oblique wall velocity
    for (ux, uz) in [(0.04, 0.0), (0.0283, 0.0283), (0.0, 0.04)] {
        let w = [ux, 0.0, uz];
        let bc = [
            AxisBc::Periodic,
            AxisBc::Walls { lo: w, hi: w },
            AxisBc::Periodic,
        ];
        let mut s = StabSim::new([5, 6, 5], bc, Col::spec(nu));
        s.set_equilibrium(|_, _, _| (1.0, w));
        let lin = linearise(&mut s, &[0, 2], 1e-6);
        let pi = std::f64::consts::PI;
        let mut best = (f64::NEG_INFINITY, 0.0, 0.0);
        for a in 0..=8 {
            for b in -8..=8i32 {
                let (kx, kz) = (pi * a as f64 / 8.0, pi * b as f64 / 8.0);
                let r = lin.leading(&[kx, kz]).abs().ln();
                if r > best.0 {
                    best = (r, kx, kz);
                }
            }
        }
        println!(
            "wall velocity ({ux}, 0, {uz}): largest rate {:+.4e} at kx/pi {:.3}, kz/pi {:.3}",
            best.0,
            best.1 / pi,
            best.2 / pi
        );
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn couette_base_flows() {
    let nu = 0.0032;
    let col = Col::spec(nu);
    let ny = 8;
    println!("Couette base, ny = {ny}, nu = {nu}, sigma 0.98: upper wall (lid) at 0.05");
    for u_lo in [0.05, 0.04, 0.03, 0.02, 0.0, -0.05] {
        let mut s = couette(ny, u_lo, 0.05, col, |_| {});
        let m = s.macroscopic();
        let top = m[s.index(0, ny - 1, 0)][1];
        let bot = m[s.index(0, 0, 0)][1];
        let lin = linearise(&mut s, &[0], 1e-6);
        let mut best = (f64::NEG_INFINITY, 0.0, lbm_stab::C64::ZERO);
        for mm in 0..=16 {
            let k = std::f64::consts::PI * mm as f64 / 16.0;
            let l = lin.leading(&[k]);
            if l.abs().ln() > best.0 {
                best = (l.abs().ln(), k, l);
            }
        }
        // where does the mode live
        let mode = lin.mode(&[best.1], best.2);
        let amp: Vec<f64> = (0..ny)
            .map(|y| {
                mode.shape[y * Q..(y + 1) * Q]
                    .iter()
                    .map(|v| v.norm_sqr())
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        println!(
            "  lower wall {u_lo:+.3}: shear {:.5}/cell, u(top row) {top:.5}, u(bottom row) {bot:.5}, residual {:.1e}: rate {:+.4e} at k/pi {:.3}, lambda ({:+.5},{:+.5}); |mode| per row {}",
            (0.05 - u_lo) / ny as f64,
            lin.residual,
            best.0,
            best.1 / std::f64::consts::PI,
            best.2.re,
            best.2.im,
            line(&amp)
        );
    }
    println!("lid at rest, the other wall moves (is a wall at rest ever unstable?)");
    for u_lo in [0.05, 0.1, 0.2] {
        let mut s = couette(ny, u_lo, 0.0, col, |_| {});
        let lin = linearise(&mut s, &[0], 1e-6);
        let mut best = (f64::NEG_INFINITY, 0.0, lbm_stab::C64::ZERO);
        for mm in 0..=16 {
            let k = std::f64::consts::PI * mm as f64 / 16.0;
            let l = lin.leading(&[k]);
            if l.abs().ln() > best.0 {
                best = (l.abs().ln(), k, l);
            }
        }
        let mode = lin.mode(&[best.1], best.2);
        let amp: Vec<f64> = (0..ny)
            .map(|y| {
                mode.shape[y * Q..(y + 1) * Q]
                    .iter()
                    .map(|v| v.norm_sqr())
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        println!(
            "  lower wall {u_lo:+.3}, upper wall at rest: residual {:.1e}: rate {:+.4e} at k/pi {:.3}; |mode| per row {}",
            lin.residual,
            best.0,
            best.1 / std::f64::consts::PI,
            line(&amp)
        );
    }
}

use lbm_stab::cavity::{Centrelines, Reference, cavity, run};

fn reference(name: &str, re: f64) -> Reference {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../cases/reference")
        .join(name);
    Reference::load(&path, re).expect("reference table")
}

fn cavity_report(name: &str, sim: &mut StabSim, u_lid: f64, re: f64, max_tc: usize) {
    let t0 = std::time::Instant::now();
    let out = common::pool().install(|| run(sim, u_lid, max_tc, 1e-6));
    let secs = t0.elapsed().as_secs_f64();
    if out.diverged {
        // The speeds are not finite: the maxima below would read as zero.
        println!(
            "{name:<44} DIVERGED (values not finite) at {} T_c, mass {:+.1e}  [{secs:.0} s]",
            out.samples.len(),
            out.samples.last().map_or(f64::NAN, |s| s.mass)
        );
        return;
    }
    let lines = Centrelines::extract(sim, u_lid);
    let (gu, gv) = lines.errors(&reference("ghia1982.dat", re));
    let first = out.samples[0];
    let last = *out.samples.last().unwrap();
    let worst = out.samples.iter().map(|s| s.max_speed).fold(0.0, f64::max);
    println!(
        "{name:<44} first max|u|/U {:.3}, largest {:.3}, last change {:.2e}, steady at {:?}, mass {:+.1e}, Ghia u max/rms {:.4}/{:.4} v {:.4}/{:.4}  [{} T_c, {secs:.0} s]",
        first.max_speed,
        worst,
        last.change,
        out.steady_at,
        last.mass,
        gu.max,
        gu.rms,
        gv.max,
        gv.rms,
        out.samples.len()
    );
    if re == 1000.0 {
        let (bu, bv) = lines.errors(&reference("botella_peyret1998.dat", re));
        println!(
            "{:<44} Botella-Peyret u max/rms {:.4}/{:.4} v {:.4}/{:.4}",
            "", bu.max, bu.rms, bv.max, bv.rms
        );
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn cavity_of_the_spec() {
    let (n, u, re) = (64usize, 0.05, 1000.0);
    let nu = u * n as f64 / re;
    let mut s = cavity(n, false, u, Col::spec(nu));
    s.set_engine(Engine::Reference);
    cavity_report("spec, reference engine, 10 T_c", &mut s, u, re, 10);
    let mut s = cavity(n, false, u, Col::spec(nu));
    s.set_wall_term(WallTerm::Frame {
        first: true,
        second: false,
    });
    cavity_report("frame reflection (first moment)", &mut s, u, re, 150);
}

fn couette_rate(
    name: &str,
    ny: usize,
    u_lo: f64,
    u_hi: f64,
    col: Col,
    setup: impl Fn(&mut StabSim) + Copy,
) {
    let mut s = couette(ny, u_lo, u_hi, col, setup);
    let lin = linearise(&mut s, &[0], 1e-6);
    let mut best = (f64::NEG_INFINITY, 0.0, lbm_stab::C64::ZERO);
    for mm in 0..=16 {
        let k = std::f64::consts::PI * mm as f64 / 16.0;
        let l = lin.leading(&[k]);
        if l.abs().ln() > best.0 {
            best = (l.abs().ln(), k, l);
        }
    }
    println!(
        "{name:<60} walls {u_lo:+.3}/{u_hi:+.3}: residual {:.1e}, rate {:+.4e} at k/pi {:.3}, lambda ({:+.5},{:+.5})",
        lin.residual,
        best.0,
        best.1 / std::f64::consts::PI,
        best.2.re,
        best.2.im
    );
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn frame_reflection_on_couette() {
    let nu = 0.0032;
    let frame = |s: &mut StabSim| {
        s.set_wall_term(WallTerm::Frame {
            first: true,
            second: false,
        })
    };
    let frame2 = |s: &mut StabSim| {
        s.set_wall_term(WallTerm::Frame {
            first: true,
            second: true,
        })
    };
    for sigma in [0.98, 1.0] {
        let col = Col::spec(nu).with_sigma(sigma);
        println!("sigma {sigma}");
        for u_lo in [0.05, 0.03, 0.0, -0.05] {
            couette_rate("  linear", 8, u_lo, 0.05, col, |_| {});
            couette_rate("  frame, first", 8, u_lo, 0.05, col, frame);
            couette_rate("  frame, first and second", 8, u_lo, 0.05, col, frame2);
        }
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn cavity_frame_reflection_trace() {
    let (n, u, re) = (64usize, 0.05, 1000.0);
    let nu = u * n as f64 / re;
    let mut s = cavity(n, false, u, Col::spec(nu));
    s.set_wall_term(WallTerm::Frame {
        first: true,
        second: false,
    });
    for block in 0..40 {
        common::pool().install(|| s.run(320));
        let mac = s.macroscopic();
        let mut best = (0.0, 0usize);
        for (i, m) in mac.iter().enumerate() {
            let v = (m[1] * m[1] + m[2] * m[2]).sqrt() / u;
            if v > best.0 {
                best = (v, i);
            }
        }
        let c = s.coords(best.1);
        let m = mac[best.1];
        println!(
            "step {:6}: max |u|/U {:.4} at ({}, {}), u/U = ({:+.3}, {:+.3}), drho {:+.2e}",
            (block + 1) * 320,
            best.0,
            c[0],
            c[1],
            m[1] / u,
            m[2] / u,
            m[0]
        );
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn cavity_cures() {
    let (n, u, re) = (64usize, 0.05, 1000.0);
    let nu = u * n as f64 / re;
    let base = Col::spec(nu);
    let mut s = cavity(n, false, u, base);
    s.set_wall_term(WallTerm::Frame {
        first: true,
        second: false,
    });
    s.set_frame_skips_corners(true);
    cavity_report(
        "frame (first), linear term in corner cells",
        &mut s,
        u,
        re,
        150,
    );
    let mut s = cavity(n, false, u, base);
    s.set_col_where(|_, d| if d == 0 { base.with_sigma(0.9) } else { base });
    cavity_report(
        "sigma 0.9 in the cells that touch a wall",
        &mut s,
        u,
        re,
        150,
    );
    let mut s = cavity(n, false, u, base.with_sigma(0.9));
    cavity_report("sigma 0.9 everywhere", &mut s, u, re, 150);
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn third_order_rate_and_the_wall_mode() {
    let n = [5, 8, 1];
    println!("plug flow U = 0.04, largest growth rate per step (k scan)");
    for nu in [1e-2, 1e-3, 1e-4] {
        for sigma in [1.0, 0.98] {
            let base = Col::spec(nu).with_sigma(sigma);
            for (name, w3) in [
                ("omega3 = 1 (spec)", 1.0),
                ("Lambda = 1/8 (parabola exact)", Col::omega3_for(nu, 0.125)),
                (
                    "Lambda = 1/12 (flow rate exact)",
                    Col::omega3_for(nu, 1.0 / 12.0),
                ),
                ("Lambda = 3/16", Col::omega3_for(nu, 0.1875)),
                ("Lambda = 1/4", Col::omega3_for(nu, 0.25)),
            ] {
                let col = base.with_omega3(w3);
                let mut s = plug(n, 0.04, col);
                let (rate, k, l) = max_rate(&mut s, 16);
                let mut f = plug(n, 0.04, col);
                f.set_wall_term(WallTerm::Frame {
                    first: true,
                    second: false,
                });
                let (rf, kf, _) = max_rate(&mut f, 16);
                // walls at rest, fluid at rest
                let mut r = plug(n, 0.0, col);
                let (rr, kr, _) = max_rate(&mut r, 16);
                println!(
                    "nu {nu:<6} sigma {sigma:<4} {name:<32} omega3 {w3:.5}: linear wall {rate:+.3e} (k/pi {:.2}, lambda {:+.4}{:+.4}i) | frame wall {rf:+.3e} (k/pi {:.2}) | at rest {rr:+.3e} (k/pi {:.2})",
                    k / std::f64::consts::PI,
                    l.re,
                    l.im,
                    kf / std::f64::consts::PI,
                    kr / std::f64::consts::PI
                );
            }
        }
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn shear_limit_and_wall_blend_threshold() {
    let frame = |s: &mut StabSim| {
        s.set_wall_term(WallTerm::Frame {
            first: true,
            second: false,
        })
    };
    println!("(a) wall at rest under strong shear; the moving wall reflects in its own frame");
    for sigma in [0.98, 1.0] {
        for (ny, u_hi) in [(4usize, 0.1), (4, 0.2), (4, 0.4), (2, 0.2)] {
            let col = Col::spec(1e-3).with_sigma(sigma);
            couette_rate(
                &format!("  sigma {sigma} frame on the moving wall"),
                ny,
                0.0,
                u_hi,
                col,
                frame,
            );
            couette_rate(
                &format!("  sigma {sigma} linear"),
                ny,
                0.0,
                u_hi,
                col,
                |_| {},
            );
        }
    }
    println!("(b) sigma only in the cells that touch the wall (elsewhere 0.98), plug flow");
    for nu in [1e-3, 1e-5] {
        for u in [0.02, 0.05, 0.1, 0.2] {
            let base = Col::spec(nu);
            let mut line = format!("  nu {nu:<6} U {u:<5}:");
            for sw in [0.98, 0.95, 0.9, 0.85, 0.8, 0.7, 0.5] {
                let mut s = plug([5, 8, 1], u, base);
                s.set_col_where(|_, d| if d == 0 { base.with_sigma(sw) } else { base });
                let (rate, _, _) = max_rate(&mut s, 16);
                line += &format!(" {sw}: {:+.2e}", if rate.abs() < 1e-9 { 0.0 } else { rate });
            }
            println!("{line}");
        }
    }
    println!("(c) third-order rate for Lambda = 1/8 with the cell-mean stencil, plug flow U 0.04");
    for nu in [1e-3, 1e-4] {
        let lam = Col::spec(nu).with_omega3(Col::omega3_for(nu, 0.125));
        let base = Col::spec(nu);
        type Setup = Box<dyn Fn(&mut StabSim)>;
        let cases: Vec<(&str, Col, Setup)> = vec![
            ("spec", base, Box::new(|_| {})),
            (
                "cell-mean stencil only",
                base,
                Box::new(|s| s.set_wall_grad(WallGrad::CellMean)),
            ),
            (
                "Lambda 1/8 + cell-mean",
                lam,
                Box::new(|s| s.set_wall_grad(WallGrad::CellMean)),
            ),
            (
                "Lambda 1/8 + cell-mean + frame",
                lam,
                Box::new(|s| {
                    s.set_wall_grad(WallGrad::CellMean);
                    s.set_wall_term(WallTerm::Frame {
                        first: true,
                        second: false,
                    });
                }),
            ),
            (
                "Lambda 1/8 + cell-mean + sigma 0.9 in the wall row",
                lam,
                Box::new(move |s| {
                    s.set_wall_grad(WallGrad::CellMean);
                    s.set_col_where(|_, d| if d == 0 { lam.with_sigma(0.9) } else { lam });
                }),
            ),
            (
                "Lambda 1/8 + cell-mean + sigma 0.5 in the wall row",
                lam,
                Box::new(move |s| {
                    s.set_wall_grad(WallGrad::CellMean);
                    s.set_col_where(|_, d| if d == 0 { lam.with_sigma(0.5) } else { lam });
                }),
            ),
            (
                "Lambda 1/8 + cell-mean + sigma 0.9 everywhere",
                lam.with_sigma(0.9),
                Box::new(|s| s.set_wall_grad(WallGrad::CellMean)),
            ),
            (
                "Lambda 1/8 in the bulk, omega3 = 1 in the wall row",
                lam,
                Box::new(move |s| {
                    s.set_col_where(|_, d| if d == 0 { lam.with_omega3(1.0) } else { lam });
                }),
            ),
        ];
        for (name, col, setup) in cases {
            let mut s = plug([5, 8, 1], 0.04, col);
            setup(&mut s);
            let (rate, k, _) = max_rate(&mut s, 16);
            println!(
                "  nu {nu:<6} {name:<52} rate {:+.3e} at k/pi {:.2}",
                if rate.abs() < 1e-9 { 0.0 } else { rate },
                k / std::f64::consts::PI
            );
        }
    }
}

/// Flow-rate error and largest profile error (over the peak) of a channel driven by a density
/// drop, `n` cells across, peak velocity about `peak`.
fn pressure_channel(
    n: usize,
    nu: f64,
    peak: f64,
    col: Col,
    setup: &dyn Fn(&mut StabSim),
) -> (f64, f64) {
    let rest = AxisBc::Walls {
        lo: [0.0; 3],
        hi: [0.0; 3],
    };
    let mut s = StabSim::new([1, n, 1], [AxisBc::Periodic, rest, AxisBc::Periodic], col);
    setup(&mut s);
    let g = peak * 8.0 * nu / (n * n) as f64;
    s.set_density_drop([3.0 * g, 0.0, 0.0]);
    let a = g / (2.0 * nu);
    let nf = n as f64;
    s.set_equilibrium(|_, y, _| {
        (
            1.0,
            [a * (y as f64 + 0.5) * (nf - y as f64 - 0.5), 0.0, 0.0],
        )
    });
    let block = (0.25 * nf * nf / nu).ceil() as usize;
    let mut last = f64::NAN;
    for _ in 0..200 {
        s.run(block);
        let q: f64 = s.macroscopic().iter().map(|m| (1.0 + m[0]) * m[1]).sum();
        if ((q - last) / q).abs() < 1e-13 {
            break;
        }
        last = q;
    }
    let mac = s.macroscopic();
    let q: f64 = mac.iter().map(|m| (1.0 + m[0]) * m[1]).sum();
    let worst = (0..n)
        .map(|y| (mac[y][1] - a * (y as f64 + 0.5) * (nf - y as f64 - 0.5)).abs())
        .fold(0.0, f64::max);
    (q / (g * nf.powi(3) / (12.0 * nu)) - 1.0, worst / peak)
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn cures_on_plug_couette_channel() {
    type Setup = Box<dyn Fn(&mut StabSim)>;
    let variants = |nu: f64| -> Vec<(&'static str, Col, Setup)> {
        let base = Col::spec(nu);
        let row = |sw: f64| -> Setup {
            Box::new(move |s: &mut StabSim| {
                s.set_col_where(|_, d| if d == 0 { base.with_sigma(sw) } else { base })
            })
        };
        vec![
            ("spec", base, Box::new(|_| {})),
            (
                "frame wall",
                base,
                Box::new(|s| {
                    s.set_wall_term(WallTerm::Frame {
                        first: true,
                        second: false,
                    });
                    s.set_frame_skips_corners(true);
                }),
            ),
            ("sigma 0.9 in the wall row", base, row(0.9)),
            ("sigma 0.8 in the wall row", base, row(0.8)),
            (
                "sigma 0.9 everywhere",
                base.with_sigma(0.9),
                Box::new(|_| {}),
            ),
            (
                "wall shift 1/12 - nu, cell-mean stencil",
                base,
                Box::new(move |s| {
                    s.set_wall_shift(Some(1.0 / 12.0 - nu));
                    s.set_wall_grad(WallGrad::CellMean);
                }),
            ),
            (
                "the same with sigma 0.8 in the wall row",
                base,
                Box::new(move |s| {
                    s.set_wall_shift(Some(1.0 / 12.0 - nu));
                    s.set_wall_grad(WallGrad::CellMean);
                    s.set_col_where(|_, d| if d == 0 { base.with_sigma(0.8) } else { base });
                }),
            ),
        ]
    };
    println!("(a) plug flow U = 0.04 and 0.1: largest growth rate per step");
    for nu in [1e-3, 1e-4] {
        for (name, col, setup) in variants(nu) {
            let mut line = format!("  nu {nu:<6} {name:<42}");
            for u in [0.04, 0.1] {
                let mut s = plug([5, 8, 1], u, col);
                setup(&mut s);
                let (rate, k, _) = max_rate(&mut s, 16);
                line += &format!(
                    " U {u}: {:+.3e} (k/pi {:.2})",
                    if rate.abs() < 1e-9 { 0.0 } else { rate },
                    k / std::f64::consts::PI
                );
            }
            println!("{line}");
        }
    }
    println!(
        "(b) Couette flow, 8 cells, walls at 0 and 0.05, nu = 0.01: largest deviation from the straight line over the wall speed"
    );
    for (name, col, setup) in variants(0.01) {
        let s = couette(8, 0.0, 0.05, col, &setup);
        let mac = s.macroscopic();
        let worst = (0..8)
            .map(|y| (mac[s.index(0, y, 0)][1] - 0.05 * (y as f64 + 0.5) / 8.0).abs())
            .fold(0.0, f64::max);
        println!("  {name:<42} {:.2e}", worst / 0.05);
    }
    println!(
        "(c) channel driven by a density drop, 16 cells, peak 0.01: flow-rate error, largest profile error over the peak"
    );
    for nu in [0.05, 0.01, 0.002] {
        for (name, col, setup) in variants(nu) {
            let (q, p) = pressure_channel(16, nu, 0.01, col, &setup);
            println!("  nu {nu:<6} {name:<42} flow {q:+.3e}  profile {p:.3e}");
        }
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn cavity_more_cures() {
    let (n, u, re) = (64usize, 0.05, 1000.0);
    let nu = u * n as f64 / re;
    let base = Col::spec(nu);
    let mut s = cavity(n, false, u, base);
    s.set_col_where(|_, d| if d == 0 { base.with_sigma(0.8) } else { base });
    cavity_report("sigma 0.8 in the wall cells", &mut s, u, re, 150);
    let mut s = cavity(n, false, u, base);
    s.set_col_where(|_, d| if d == 0 { base.with_sigma(0.8) } else { base });
    s.set_wall_shift(Some(1.0 / 12.0 - nu));
    s.set_wall_grad(WallGrad::CellMean);
    cavity_report(
        "sigma 0.8 in the wall cells, wall shift, cell-mean stencil",
        &mut s,
        u,
        re,
        150,
    );
    let mut s = cavity(n, false, u, base);
    s.set_wall_term(WallTerm::Frame {
        first: true,
        second: false,
    });
    s.set_frame_skips_corners(true);
    s.set_wall_shift(Some(1.0 / 12.0 - nu));
    s.set_wall_grad(WallGrad::CellMean);
    cavity_report("frame, wall shift, cell-mean stencil", &mut s, u, re, 150);
    let mut s = cavity(n, false, u, base.with_sigma(0.95));
    cavity_report("sigma 0.95 everywhere", &mut s, u, re, 150);
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn cavity_wall_shift() {
    let (n, u, re) = (64usize, 0.05, 1000.0);
    let nu = u * n as f64 / re;
    let base = Col::spec(nu);
    let mut s = cavity(n, false, u, base);
    s.set_col_where(|_, d| if d == 0 { base.with_sigma(0.8) } else { base });
    s.set_wall_shift(Some(1.0 / 12.0 - nu));
    s.set_wall_grad(WallGrad::CellMean);
    cavity_report(
        "sigma 0.8 in the wall cells, wall shift, cell-mean stencil",
        &mut s,
        u,
        re,
        150,
    );
    let mut s = cavity(n, false, u, base);
    s.set_col_where(|_, d| if d == 0 { base.with_sigma(0.8) } else { base });
    s.set_wall_grad(WallGrad::CellMean);
    cavity_report(
        "sigma 0.8 in the wall cells, cell-mean stencil",
        &mut s,
        u,
        re,
        150,
    );
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md (about 1 min)"]
fn lambda_rule_with_a_lower_wall_blend() {
    println!(
        "(a) third-order rate for Lambda = 1/8, cell-mean stencil, blend sigma_w in the cells \
         that touch a wall (0.98 elsewhere): largest growth rate per step of the plug flow"
    );
    for nu in [1e-3, 1e-4, 1e-5] {
        let lam = Col::spec(nu).with_omega3(Col::omega3_for(nu, 0.125));
        for u in [0.0, 0.04, 0.1] {
            let mut text = format!("  nu {nu:<6} U {u:<5}:");
            for sw in [0.98, 0.5, 0.3, 0.1, 0.0] {
                let mut s = plug([5, 8, 1], u, lam);
                s.set_wall_grad(WallGrad::CellMean);
                s.set_col_where(|_, d| if d == 0 { lam.with_sigma(sw) } else { lam });
                let (rate, k, _) = max_rate(&mut s, 16);
                text += &format!(
                    " {sw}: {:+.2e} (k/pi {:.2})",
                    if rate.abs() < 1e-9 { 0.0 } else { rate },
                    k / std::f64::consts::PI
                );
            }
            println!("{text}");
        }
    }
    println!(
        "(b) the same with sigma_w everywhere (no wall row distinction), nu 1e-4, U 0.04: \
         largest growth rate per step"
    );
    let nu = 1e-4;
    let lam = Col::spec(nu).with_omega3(Col::omega3_for(nu, 0.125));
    let mut text = String::from(" ");
    for sw in [0.5, 0.0] {
        let mut s = plug([5, 8, 1], 0.04, lam.with_sigma(sw));
        s.set_wall_grad(WallGrad::CellMean);
        let (rate, k, _) = max_rate(&mut s, 16);
        text += &format!(
            " {sw}: {:+.2e} (k/pi {:.2})",
            if rate.abs() < 1e-9 { 0.0 } else { rate },
            k / std::f64::consts::PI
        );
    }
    println!("{text}");
    println!(
        "(c) channel driven by a density drop, 16 cells, peak 0.01, Lambda = 1/8 and cell-mean \
         stencil: flow-rate error, largest profile error over the peak"
    );
    for nu in [0.05, 0.01] {
        let lam = Col::spec(nu).with_omega3(Col::omega3_for(nu, 0.125));
        for sw in [0.98, 0.0] {
            let setup = move |s: &mut StabSim| {
                s.set_wall_grad(WallGrad::CellMean);
                s.set_col_where(|_, d| if d == 0 { lam.with_sigma(sw) } else { lam });
            };
            let (q, p) = pressure_channel(16, nu, 0.01, lam, &setup);
            println!("  nu {nu:<5} sigma_w {sw:<4}: flow {q:+.3e}  profile {p:.3e}");
        }
    }
    println!(
        "(d) no walls: periodic box 5 x 8, the same rates, sigma everywhere: largest growth rate \
         per step"
    );
    for nu in [1e-3, 1e-4, 1e-5] {
        for (name, w3) in [
            ("omega3 = 1 (spec)", 1.0),
            ("Lambda = 1/8", Col::omega3_for(nu, 0.125)),
        ] {
            let mut text = format!("  nu {nu:<6} {name:<18}");
            for u in [0.0, 0.04] {
                for sigma in [0.98, 0.5, 0.0] {
                    let col = Col::spec(nu).with_omega3(w3).with_sigma(sigma);
                    let mut s = periodic([5, 8, 1], [u, 0.0, 0.0], col);
                    let (rate, k, _) = max_rate(&mut s, 16);
                    text += &format!(
                        " U {u} s {sigma}: {:+.2e} (k/pi {:.2})",
                        if rate.abs() < 1e-9 { 0.0 } else { rate },
                        k / std::f64::consts::PI
                    );
                }
            }
            println!("{text}");
        }
    }
    println!("(e) walls and fluid at rest, sigma 0.98 everywhere: largest growth rate per step");
    for nu in [1e-4, 1e-5] {
        for (name, w3) in [
            ("omega3 = 1 (spec)", 1.0),
            ("Lambda = 1/8", Col::omega3_for(nu, 0.125)),
        ] {
            let col = Col::spec(nu).with_omega3(w3);
            let mut s = plug([5, 8, 1], 0.0, col);
            let (rate, k, _) = max_rate(&mut s, 32);
            println!(
                "  nu {nu:<6} {name:<18} {:+.2e} (k/pi {:.3})",
                if rate.abs() < 1e-9 { 0.0 } else { rate },
                k / std::f64::consts::PI
            );
        }
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md (about 1 min)"]
fn lambda_rule_in_the_bulk() {
    println!(
        "periodic box, fluid at rest and at 0.04 along x, two-dimensional modes: largest growth \
         rate per step over a 32 x 32 grid of (k_x, k_y) in [0, pi]^2 (0: none above 1e-9)"
    );
    for nu in [1e-3, 1e-4, 1e-5, 1e-6] {
        for (name, lambda) in [
            ("omega3 = 1 (spec)", None),
            ("Lambda = 1/8", Some(0.125)),
            ("Lambda = 3/16", Some(0.1875)),
        ] {
            let w3 = lambda.map_or(1.0, |l| Col::omega3_for(nu, l));
            let mut text = format!("  nu {nu:<6} {name:<18} omega3 {w3:.2e}:");
            for u in [0.0, 0.04] {
                for sigma in [1.0, 0.98, 0.9, 0.5] {
                    let col = Col::spec(nu).with_omega3(w3).with_sigma(sigma);
                    let (r, k) = bulk_rate(col, [u, 0.0, 0.0], 32);
                    text += &format!(
                        " | U {u} s {sigma}: {:+.2e} ({:.2}, {:.2})",
                        if r.abs() < 1e-9 { 0.0 } else { r },
                        k[0] / std::f64::consts::PI,
                        k[1] / std::f64::consts::PI
                    );
                }
            }
            println!("{text}");
        }
    }
}
