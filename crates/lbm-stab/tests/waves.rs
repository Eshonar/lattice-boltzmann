//! What the candidate cures do to sound and to shear waves: the measurements behind
//! `docs/reports/stability.md` section 5. Long.
mod common;

use common::{CS, channel_wave, periodic, shear, sound};
use lbm_stab::{Col, StabSim, WallGrad, WallTerm, linearise};
use std::f64::consts::PI;

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn bulk_sound_and_shear_waves() {
    for nu in [1e-2, 1e-3] {
        let variants: Vec<(String, Col)> = vec![
            ("spec (sigma 0.98, omega3 1)".into(), Col::spec(nu)),
            ("sigma 1".into(), Col::spec(nu).with_sigma(1.0)),
            ("sigma 0.95".into(), Col::spec(nu).with_sigma(0.95)),
            ("sigma 0.9".into(), Col::spec(nu).with_sigma(0.9)),
            ("sigma 0.5".into(), Col::spec(nu).with_sigma(0.5)),
            (
                "r_zeta 2".into(),
                Col {
                    bulk_ratio: 2.0,
                    ..Col::spec(nu)
                },
            ),
            (
                "r_zeta 10".into(),
                Col {
                    bulk_ratio: 10.0,
                    ..Col::spec(nu)
                },
            ),
            (
                "omega2 = 1".into(),
                Col {
                    omega2: Some(1.0),
                    ..Col::spec(nu)
                },
            ),
            (
                "omega3: Lambda 3/16".into(),
                Col::spec(nu).with_omega3(Col::omega3_for(nu, 0.1875)),
            ),
            (
                "omega3: Lambda 1/8".into(),
                Col::spec(nu).with_omega3(Col::omega3_for(nu, 0.125)),
            ),
            ("omega3 0.5".into(), Col::spec(nu).with_omega3(0.5)),
        ];
        for (name, col) in variants {
            for u in [0.0, 0.05, 0.1] {
                let mut along = periodic([5, 1, 1], [u, 0.0, 0.0], col);
                let la = linearise(&mut along, &[0], 1e-6);
                let mut across = periodic([5, 1, 1], [0.0, u, 0.0], col);
                let lc = linearise(&mut across, &[0], 1e-6);
                let mut line = format!("nu {nu:<6} {name:<28} U {u:<5}");
                for wl in [32.0, 8.0] {
                    let k = 2.0 * PI / wl;
                    let zeta = col.zeta();
                    let theory = (2.0 / 3.0 * nu + 0.5 * zeta) * k * k;
                    let (c, d) = sound(&la, &[k], u);
                    let (cx, dx) = sound(&lc, &[k], 0.0);
                    let (_, s) = shear(&la, &[k], k * u);
                    let (_, sx) = shear(&lc, &[k], 0.0);
                    line += &format!(
                        " | wavelength {wl:>2}: sound along U c/cs-1 {c:+.2e} damping/theory {:.4}; across U {cx:+.2e} {:.4}; shear nu_eff/nu along {:.4} across {:.4}",
                        d / theory,
                        dx / theory,
                        s / (nu * k * k),
                        sx / (nu * k * k)
                    );
                }
                println!("{line}");
            }
        }
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn sound_along_a_wall() {
    let ny = 16;
    for nu in [1e-2, 1e-3] {
        let base = Col::spec(nu);
        type Setup = Box<dyn Fn(&mut StabSim)>;
        let variants: Vec<(&str, Col, Setup)> = vec![
            ("spec", base, Box::new(|_| {})),
            (
                "frame wall",
                base,
                Box::new(|s| {
                    s.set_wall_term(WallTerm::Frame {
                        first: true,
                        second: false,
                    })
                }),
            ),
            (
                "sigma 0.9 in the wall row",
                base,
                Box::new(move |s| {
                    s.set_col_where(|_, d| if d == 0 { base.with_sigma(0.9) } else { base })
                }),
            ),
            (
                "sigma 0.5 in the wall row",
                base,
                Box::new(move |s| {
                    s.set_col_where(|_, d| if d == 0 { base.with_sigma(0.5) } else { base })
                }),
            ),
            (
                "sigma 0.9 everywhere",
                base.with_sigma(0.9),
                Box::new(|_| {}),
            ),
            (
                "sigma 0.95 everywhere",
                base.with_sigma(0.95),
                Box::new(|_| {}),
            ),
            (
                "omega2 = 1 in the wall row",
                base,
                Box::new(move |s| {
                    s.set_col_where(|_, d| {
                        if d == 0 {
                            Col {
                                omega2: Some(1.0),
                                ..base
                            }
                        } else {
                            base
                        }
                    })
                }),
            ),
            (
                "omega3: Lambda 3/16",
                base.with_omega3(Col::omega3_for(nu, 0.1875)),
                Box::new(|_| {}),
            ),
            (
                "omega3: Lambda 1/8, cell-mean stencil",
                base.with_omega3(Col::omega3_for(nu, 0.125)),
                Box::new(|s| s.set_wall_grad(WallGrad::CellMean)),
            ),
        ];
        for (name, col, setup) in &variants {
            let mut line = format!("nu {nu:<6} {name:<38}");
            for u in [0.0, 0.05] {
                for wl in [32.0, 16.0] {
                    let (c, d, res) = channel_wave(ny, u, *col, setup, wl);
                    let bulk = (2.0 / 3.0 * nu + 0.5 * col.zeta()) * (2.0 * PI / wl).powi(2);
                    line += &format!(
                        " | U {u} wl {wl}: c/cs-1 {c:+.3e} damping {d:.4e} (bulk {bulk:.2e}) res {res:.0e}"
                    );
                }
            }
            println!("{line}");
        }
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn sound_along_a_wall_against_the_width() {
    println!("sound along walls at rest, wavelength 32: speed and damping against the width");
    for nu in [1e-2, 1e-3] {
        for ny in [8usize, 16, 32] {
            let base = Col::spec(nu);
            let (c, d, _) = channel_wave(ny, 0.0, base, |_| {}, 32.0);
            let (c8, d8, _) = channel_wave(
                ny,
                0.0,
                base,
                |s| s.set_col_where(|_, w| if w == 0 { base.with_sigma(0.8) } else { base }),
                32.0,
            );
            let lam = base.with_omega3(Col::omega3_for(nu, 0.1875));
            let (c3, d3, _) = channel_wave(ny, 0.0, lam, |_| {}, 32.0);
            let omega = 2.0 * PI / 32.0 * CS;
            let kirchhoff_c = -(nu / (2.0 * omega)).sqrt() / ny as f64;
            let kirchhoff_d = (nu * omega / 2.0).sqrt() / ny as f64;
            let bulk = (2.0 / 3.0 * nu + 0.5 * base.zeta()) * (2.0 * PI / 32.0f64).powi(2);
            println!(
                "  nu {nu:<5} width {ny:>2}: spec c/cs-1 {c:+.3e} damping {d:.3e} | sigma 0.8 in the wall row {c8:+.3e} {d8:.3e} | Lambda 3/16 {c3:+.3e} {d3:.3e} | thin-layer theory {:+.3e} {:.3e}",
                kirchhoff_c - 1.06e-3,
                kirchhoff_d + bulk
            );
        }
    }
}
