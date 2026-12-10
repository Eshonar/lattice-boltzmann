//! Where the flow-rate error of Poiseuille flow comes from and what removes it: the
//! measurements behind `docs/reports/stability.md` section 6. All long.
mod common;

use common::{channel, channel_by_pressure, measure};

use lbm_stab::{AxisBc, Col, StabSim, WallGrad};
use rayon::prelude::*;

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn force_driven_channel_against_resolution_viscosity_blend() {
    let peak = 0.01;
    let mut cases = Vec::new();
    for nu in [0.05, 0.01] {
        for sigma in [1.0, 0.98, 0.9] {
            for n in [4usize, 8, 16, 32] {
                cases.push((nu, sigma, n));
            }
        }
    }
    let rows: Vec<String> = common::pool().install(|| {
        cases
            .par_iter()
            .map(|&(nu, sigma, n)| {
                let g = peak * 8.0 * nu / (n * n) as f64;
                let u = channel(n, g, Col::spec(nu).with_sigma(sigma), |_| {});
                let (q, slip, spread) = measure(n, g, nu, &u);
                format!(
                    "nu {nu:<5} sigma {sigma:<4} n {n:>2}: flow-rate error {:+.4e} ({:+.3} / n^2), slip {:+.5} (spread {:.1e}) in g/(2 nu)",
                    q, q * (n * n) as f64, slip, spread
                )
            })
            .collect()
    });
    for r in rows {
        println!("{r}");
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn force_driven_channel_against_the_third_order_rate() {
    let peak = 0.01;
    let n = 8usize;
    for nu in [0.05, 0.01] {
        for sigma in [1.0, 0.98] {
            let lambdas = [0.05, 0.1, 0.125, 0.15, 0.1875, 0.25, 0.3];
            let rows: Vec<String> = common::pool().install(|| {
                lambdas
                    .par_iter()
                    .map(|&lam| {
                        let w3 = Col::omega3_for(nu, lam);
                        let g = peak * 8.0 * nu / (n * n) as f64;
                        let col = Col::spec(nu).with_sigma(sigma).with_omega3(w3);
                        let u = channel(n, g, col, |_| {});
                        let (q, slip, spread) = measure(n, g, nu, &u);
                        format!(
                            "nu {nu:<5} sigma {sigma:<4} n {n}: Lambda {lam:<6} omega3 {w3:.5}: flow-rate error {:+.4e} ({:+.4} / n^2), slip {:+.6} (spread {:.1e})",
                            q, q * (n * n) as f64, slip, spread
                        )
                    })
                    .collect()
            });
            for r in rows {
                println!("{r}");
            }
        }
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn pressure_and_force_driven_channels() {
    let n = 8usize;
    for nu in [0.05, 0.01] {
        for sigma in [1.0, 0.98] {
            for peak in [0.001, 0.05] {
                for lam in [0.0, 0.1, 0.125, 0.1875] {
                    let w3 = if lam == 0.0 {
                        1.0
                    } else {
                        Col::omega3_for(nu, lam)
                    };
                    let g = peak * 8.0 * nu / (n * n) as f64;
                    let col = Col::spec(nu).with_sigma(sigma).with_omega3(w3);
                    let u = channel_by_pressure(n, 3.0 * g, col, |_| {});
                    let (q, slip, spread) = measure(n, g, nu, &u);
                    let uf = channel(n, g, col, |_| {});
                    let (qf, slipf, spreadf) = measure(n, g, nu, &uf);
                    println!(
                        "nu {nu:<5} sigma {sigma:<4} peak {peak:<5} Lambda {lam:<6} omega3 {w3:.5}: pressure: flow {:+.4e} slip {:+.6} (spread {:.1e}) | force: flow {:+.4e} slip {:+.6} (spread {:.1e})",
                        q, slip, spread, qf, slipf, spreadf
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn force_on_the_third_moments() {
    let n = 8usize;
    let peak = 0.01;
    for nu in [0.05, 0.01] {
        for sigma in [1.0, 0.98] {
            for lam in [0.0, 0.125, 0.1875] {
                let w3 = if lam == 0.0 {
                    1.0
                } else {
                    Col::omega3_for(nu, lam)
                };
                let g = peak * 8.0 * nu / (n * n) as f64;
                let col = Col {
                    force_third: true,
                    ..Col::spec(nu).with_sigma(sigma).with_omega3(w3)
                };
                let uf = channel(n, g, col, |_| {});
                let (qf, slipf, spreadf) = measure(n, g, nu, &uf);
                let u = channel_by_pressure(n, 3.0 * g, col, |_| {});
                let (q, slip, spread) = measure(n, g, nu, &u);
                println!(
                    "nu {nu:<5} sigma {sigma:<4} Lambda {lam:<6} omega3 {w3:.5}: force with third-order source: flow {:+.4e} slip {:+.6} (spread {:.1e}) | pressure: flow {:+.4e} slip {:+.6} (spread {:.1e})",
                    qf, slipf, spreadf, q, slip, spread
                );
            }
        }
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn cell_mean_stencil_with_lambda_one_eighth() {
    let peak = 0.01;
    for nu in [0.05, 0.01, 0.002] {
        for sigma in [0.98, 0.9] {
            for n in [4usize, 8, 16] {
                let g = peak * 8.0 * nu / (n * n) as f64;
                let col = Col::spec(nu)
                    .with_sigma(sigma)
                    .with_omega3(Col::omega3_for(nu, 0.125));
                let a = channel_by_pressure(n, 3.0 * g, col, |_| {});
                let b =
                    channel_by_pressure(n, 3.0 * g, col, |s| s.set_wall_grad(WallGrad::CellMean));
                let (qa, sa, da) = measure(n, g, nu, &a);
                let (qb, sb, db) = measure(n, g, nu, &b);
                println!(
                    "nu {nu:<5} sigma {sigma:<4} n {n:>2} Lambda 1/8: spec stencil flow {qa:+.3e} slip {sa:+.6} (spread {da:.1e}) | cell-mean stencil flow {qb:+.3e} slip {sb:+.6} (spread {db:.1e})"
                );
            }
        }
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn third_order_rate_in_the_wall_rows_only() {
    let peak = 0.01;
    let n = 16usize;
    for nu in [0.05, 0.01] {
        for rows in [1usize, 2] {
            for lam in [0.125, 0.1875, 0.25, 0.375, 0.5] {
                let g = peak * 8.0 * nu / (n * n) as f64;
                let base = Col::spec(nu).with_sigma(1.0);
                let near = base.with_omega3(Col::omega3_for(nu, lam));
                let u = channel_by_pressure(n, 3.0 * g, base, |s| {
                    s.set_col_where(|_, d| if d < rows { near } else { base })
                });
                let (q, slip, spread) = measure(n, g, nu, &u);
                println!(
                    "nu {nu:<5} sigma 1 n {n}: Lambda {lam:<6} in the {rows} rows next to a wall, omega3 = 1 elsewhere: flow {q:+.4e} slip(mean) {slip:+.6} spread {spread:.2e}"
                );
            }
        }
    }
}

/// Flow rate of a square duct of side `n` for the force `g` and viscosity `nu`.
fn square_duct_flow(n: f64, g: f64, nu: f64) -> f64 {
    let mut s = 0.0;
    let mut k = 1.0f64;
    while k < 200.0 {
        s += (k * std::f64::consts::PI / 2.0).tanh() / k.powi(5);
        k += 2.0;
    }
    g * n.powi(4) / (12.0 * nu) * (1.0 - 192.0 / std::f64::consts::PI.powi(5) * s)
}

fn square_duct(n: usize, g: f64, col: Col, by_pressure: bool) -> f64 {
    square_duct_with(n, g, col, by_pressure, |_| {})
}

fn square_duct_with(
    n: usize,
    g: f64,
    col: Col,
    by_pressure: bool,
    setup: impl Fn(&mut StabSim),
) -> f64 {
    let rest = AxisBc::Walls {
        lo: [0.0; 3],
        hi: [0.0; 3],
    };
    let mut s = StabSim::new([1, n, n], [AxisBc::Periodic, rest, rest], col);
    s.set_parallel(false);
    setup(&mut s);
    if by_pressure {
        s.set_density_drop([3.0 * g, 0.0, 0.0]);
    } else {
        s.set_accel([g, 0.0, 0.0]);
    }
    let block = (0.25 * (n * n) as f64 / col.nu).ceil() as usize;
    let mut last = f64::NAN;
    let flow = |s: &StabSim| -> f64 { s.macroscopic().iter().map(|m| (1.0 + m[0]) * m[1]).sum() };
    for _ in 0..400 {
        s.run(block);
        let q = flow(&s);
        if ((q - last) / q).abs() < 1e-13 {
            break;
        }
        last = q;
    }
    flow(&s)
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn square_duct_against_resolution() {
    let peak = 0.01;
    let mut cases = Vec::new();
    for nu in [0.05, 0.01] {
        for sigma in [1.0, 0.98] {
            for lam in [0.0, 0.125, 0.1875] {
                for n in [8usize, 16, 32] {
                    cases.push((nu, sigma, lam, n));
                }
            }
        }
    }
    let rows: Vec<String> = common::pool().install(|| {
        cases
            .par_iter()
            .map(|&(nu, sigma, lam, n)| {
                let g = peak * 8.0 * nu / (n * n) as f64;
                let w3 = if lam == 0.0 { 1.0 } else { Col::omega3_for(nu, lam) };
                let col = Col::spec(nu).with_sigma(sigma).with_omega3(w3);
                let exact = square_duct_flow(n as f64, g, nu);
                let qp = square_duct(n, g, col, true) / exact - 1.0;
                let qf = square_duct(n, g, col, false) / exact - 1.0;
                format!(
                    "nu {nu:<5} sigma {sigma:<4} Lambda {lam:<6} n {n:>2}: pressure-driven {qp:+.4e} ({:+.3} / n^2) | force-driven (spec) {qf:+.4e} ({:+.3} / n^2)",
                    qp * (n * n) as f64, qf * (n * n) as f64
                )
            })
            .collect()
    });
    for r in rows {
        println!("{r}");
    }
}

/// Plane channel between pressure faces on `lbm_bc::BoxSim` (the case of
/// `docs/reports/boundary.md` 4.5). Prints where the flow-rate error comes from.
fn open_duct(h: usize, l: usize, nu: f64, drop: f64, sigma: f64) -> String {
    use lbm_bc::{BoxSim, Condition, Prescribed, Source};
    let pressure = |d: f64| Condition::Pressure(Source::constant(Prescribed::density(d)));
    let (hf, lf) = (h as f64, l as f64);
    let par = lbm_ref::Params {
        c_wale: 0.0,
        sigma,
        ..lbm_ref::Params::new(nu, 0.6)
    };
    let cond = [
        pressure(0.5 * drop),
        pressure(-0.5 * drop),
        Condition::wall(),
        Condition::wall(),
        Condition::Periodic,
        Condition::Periodic,
    ];
    let mut sim = BoxSim::new([l, h, 1], cond, par).expect("box");
    let flow = hf.powi(3) * drop / (36.0 * nu * lf);
    sim.set_equilibrium(|x, y, _| {
        let eta = y as f64 + 0.5;
        let rho = 1.0 + 0.5 * drop - drop * (x as f64 + 0.5) / lf;
        (
            rho,
            [
                flow / (rho * hf) * 6.0 * eta * (hf - eta) / (hf * hf),
                0.0,
                0.0,
            ],
        )
    });
    let section = |sim: &BoxSim, x: usize| -> (f64, f64) {
        let mac = sim.macroscopic();
        let mut m = 0.0;
        let mut r = 0.0;
        for y in 0..h {
            let c = mac[sim.index(x, y, 0)];
            m += (1.0 + c[0]) * c[1];
            r += c[0];
        }
        (m, r / hf)
    };
    let block = (hf * hf / nu).ceil() as usize;
    let mut last = f64::NAN;
    let mut steps = 0;
    for _ in 0..200 {
        sim.run(block);
        steps += block;
        let m = section(&sim, l / 2).0;
        if ((m - last) / m).abs() < 1e-12 {
            break;
        }
        last = m;
    }
    let m_mid = section(&sim, l / 2).0;
    let m_in = section(&sim, 0).0;
    let m_out = section(&sim, l - 1).0;
    // Slope of the section-mean density over the middle half by least squares.
    let xs: Vec<usize> = (l / 4..3 * l / 4).collect();
    let n = xs.len() as f64;
    let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
    for &x in &xs {
        let (xf, r) = (x as f64 + 0.5, section(&sim, x).1);
        sx += xf;
        sy += r;
        sxx += xf * xf;
        sxy += xf * r;
    }
    let slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    let at0 = (sy - slope * sx) / n;
    let local = hf.powi(3) * (-slope) / (36.0 * nu);
    // Density at the two faces from the first and last two sections, by linear extrapolation.
    let face_in = 1.5 * section(&sim, 0).1 - 0.5 * section(&sim, 1).1;
    let face_out = 1.5 * section(&sim, l - 1).1 - 0.5 * section(&sim, l - 2).1;
    format!(
        "h {h:>2} l {l:>3} nu {nu} drop {drop:.0e} sigma {sigma}: {steps} steps; flow error {:+.4e} (in/out sections {:+.1e}/{:+.1e} of it); against the local density slope {:+.4e} ({:+.3} / h^2); slope * l / drop - 1 = {:+.4e}; face densities minus prescribed, over the drop: in {:+.4e}, out {:+.4e}; line through the middle half at the faces: in {:+.4e}, out {:+.4e}",
        m_mid / flow - 1.0,
        m_in / m_mid - 1.0,
        m_out / m_mid - 1.0,
        m_mid / local - 1.0,
        (m_mid / local - 1.0) * hf * hf,
        -slope * lf / drop - 1.0,
        (face_in - 0.5 * drop) / drop,
        (face_out + 0.5 * drop) / drop,
        (at0 - 0.5 * drop) / drop,
        (at0 + slope * lf + 0.5 * drop) / drop,
    )
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn open_duct_error_taken_apart() {
    let nu = 0.05;
    let cases = [
        (16usize, 32usize, 2e-3, 0.98),
        (16, 32, 2e-4, 0.98),
        (16, 32, 2e-5, 0.98),
        (16, 64, 2e-3, 0.98),
        (16, 64, 2e-4, 0.98),
        (16, 128, 2e-4, 0.98),
        (32, 64, 1e-3, 0.98),
        (32, 64, 1e-4, 0.98),
        (16, 32, 2e-4, 1.0),
        (8, 32, 2e-4, 0.98),
    ];
    let rows: Vec<String> = common::pool().install(|| {
        cases
            .par_iter()
            .map(|&(h, l, drop, sigma)| open_duct(h, l, nu, drop, sigma))
            .collect()
    });
    for r in rows {
        println!("{r}");
    }
}

/// Round duct of diameter `d` cells in a periodic box: cells whose centre lies outside the
/// circle are solid. Returns the flow-rate error against `pi g R^4 / (8 nu)`.
fn round_duct(d: usize, g: f64, col: Col, by_pressure: bool) -> f64 {
    let n = d + 2;
    let mut s = StabSim::new([1, n, n], [AxisBc::Periodic; 3], col);
    s.set_parallel(false);
    let r = d as f64 / 2.0;
    let c = n as f64 / 2.0;
    s.set_solid(|p| {
        let (y, z) = (p[1] as f64 + 0.5 - c, p[2] as f64 + 0.5 - c);
        y * y + z * z > r * r
    });
    if by_pressure {
        s.set_density_drop([3.0 * g, 0.0, 0.0]);
    } else {
        s.set_accel([g, 0.0, 0.0]);
    }
    let flow = |s: &StabSim| -> f64 {
        s.macroscopic()
            .iter()
            .enumerate()
            .filter(|(i, _)| !s.is_solid(*i))
            .map(|(_, m)| (1.0 + m[0]) * m[1])
            .sum()
    };
    let block = (0.25 * (d * d) as f64 / col.nu).ceil() as usize;
    let mut last = f64::NAN;
    for _ in 0..400 {
        s.run(block);
        let q = flow(&s);
        if ((q - last) / q).abs() < 1e-12 {
            break;
        }
        last = q;
    }
    flow(&s) / (std::f64::consts::PI * g * r.powi(4) / (8.0 * col.nu)) - 1.0
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn round_duct_on_a_staircase() {
    let peak = 0.01;
    let mut cases = Vec::new();
    for nu in [0.05, 0.01] {
        for lam in [0.0, 0.125, 0.1875] {
            for d in [8usize, 12, 16, 24, 32] {
                cases.push((nu, lam, d));
            }
        }
    }
    let rows: Vec<String> = common::pool().install(|| {
        cases
            .par_iter()
            .map(|&(nu, lam, d)| {
                let g = peak * 16.0 * nu / (d * d) as f64;
                let w3 = if lam == 0.0 { 1.0 } else { Col::omega3_for(nu, lam) };
                let col = Col::spec(nu).with_omega3(w3);
                let cells = {
                    let (r, c) = (d as f64 / 2.0, (d + 2) as f64 / 2.0);
                    let mut k = 0;
                    for y in 0..d + 2 {
                        for z in 0..d + 2 {
                            let (a, b) = (y as f64 + 0.5 - c, z as f64 + 0.5 - c);
                            if a * a + b * b <= r * r {
                                k += 1;
                            }
                        }
                    }
                    k as f64
                };
                let area = cells / (std::f64::consts::PI * (d * d) as f64 / 4.0) - 1.0;
                let q = round_duct(d, g, col, true);
                format!(
                    "nu {nu:<5} sigma 0.98 Lambda {lam:<6} diameter {d:>2}: flow-rate error {q:+.4e} (area of the fluid cells against the circle {area:+.4e})"
                )
            })
            .collect()
    });
    for r in rows {
        println!("{r}");
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn wall_shift_on_the_channel() {
    let peak = 0.001;
    for nu in [0.05, 0.01, 0.002, 0.0002] {
        for sigma in [1.0, 0.98, 0.9] {
            let mut line = format!("nu {nu:<6} sigma {sigma:<4}:");
            for n in [4usize, 8, 16] {
                let g = peak * 8.0 * nu / (n * n) as f64;
                let col = Col::spec(nu).with_sigma(sigma);
                let u = channel_by_pressure(n, 3.0 * g, col, |s| {
                    s.set_wall_shift(Some(1.0 / 12.0 - nu));
                    s.set_wall_grad(WallGrad::CellMean);
                });
                let (q, slip, spread) = measure(n, g, nu, &u);
                let v =
                    channel_by_pressure(n, 3.0 * g, col, |s| s.set_wall_shift(Some(0.125 - nu)));
                let (q2, slip2, spread2) = measure(n, g, nu, &v);
                line += &format!(
                    " | n {n}: flow-exact shift + cell-mean stencil: flow {q:+.2e} slip {slip:+.5} spread {spread:.0e}; point-exact shift, spec stencil: flow {q2:+.2e} slip {slip2:+.5} spread {spread2:.0e}"
                );
            }
            println!("{line}");
        }
    }
}

#[test]
#[ignore = "long: measurement for docs/reports/stability.md"]
fn wall_shift_on_the_square_duct_and_with_the_force() {
    let peak = 0.001;
    let cases = [
        (0.05, 8usize),
        (0.05, 16),
        (0.05, 32),
        (0.01, 8),
        (0.01, 16),
    ];
    let rows: Vec<String> = common::pool().install(|| {
        cases
            .par_iter()
            .map(|&(nu, n)| {
                let g = peak * 8.0 * nu / (n * n) as f64;
                let col = Col::spec(nu);
                let exact = square_duct_flow(n as f64, g, nu);
                let spec = square_duct(n, g, col, true) / exact - 1.0;
                let shift = square_duct_with(n, g, col, true, |s| {
                    s.set_wall_shift(Some(1.0 / 12.0 - nu));
                    s.set_wall_grad(WallGrad::CellMean);
                }) / exact - 1.0;
                let both = square_duct_with(n, g, col, true, |s| {
                    s.set_wall_shift(Some(1.0 / 12.0 - nu));
                    s.set_wall_grad(WallGrad::CellMean);
                    s.set_col_where(|_, d| if d == 0 { col.with_sigma(0.8) } else { col });
                }) / exact - 1.0;
                format!(
                    "square duct nu {nu:<5} n {n:>2}: spec {spec:+.4e} ({:+.3} / n^2) | wall shift + cell-mean stencil {shift:+.4e} | the same with sigma 0.8 in the wall cells {both:+.4e}",
                    spec * (n * n) as f64
                )
            })
            .collect()
    });
    for r in rows {
        println!("{r}");
    }
    // Plane channel driven by the body force of the spec: the slip differs, and so does the
    // coefficient that cancels it.
    for nu in [0.05, 0.01] {
        let n = 8;
        let g = peak * 8.0 * nu / (n * n) as f64;
        let u = channel(n, g, Col::spec(nu), |s| {
            s.set_wall_shift(Some(1.0 / 12.0 - 1.5 * nu));
            s.set_wall_grad(WallGrad::CellMean);
        });
        let (q, slip, spread) = measure(n, g, nu, &u);
        let v = channel(
            n,
            g,
            Col {
                force_third: true,
                ..Col::spec(nu)
            },
            |s| {
                s.set_wall_shift(Some(1.0 / 12.0 - nu));
                s.set_wall_grad(WallGrad::CellMean);
            },
        );
        let (q2, slip2, _) = measure(n, g, nu, &v);
        println!(
            "force-driven channel nu {nu} n {n}: force of the spec with coefficient 1/12 - 3 nu / 2: flow {q:+.2e} slip {slip:+.5} spread {spread:.0e} | force on the third moments, coefficient 1/12 - nu: flow {q2:+.2e} slip {slip2:+.5}"
        );
    }
}
