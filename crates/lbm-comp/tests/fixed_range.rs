//! Values the fixed-point format must hold for the RAE 2822 case (spec section 11): the
//! stored deviations `f - w` by weight class, their absolute sum, the density deviation, the
//! velocity components and the non-equilibrium second moments `N`, over the adiabatic curve of
//! the operating point up to local Mach 1.45 (equilibrium, every flow direction), through a
//! normal shock at Mach 1.4 and in a strong isentropic vortex. Written to
//! `runs/comp/fixed_point_envelope.txt`.

use std::io::Write;

use lbm_comp::{CompParams, CompSim, M_DRHO, M_THETA, equilibrium};
use lbm_core::{C, Q};
use lbm_ref::Lattice;

const GAMMA: f64 = 1.4;
const THETA_INF: f64 = 0.55;
const MACH_INF: f64 = 0.75;

fn sound(theta: f64) -> f64 {
    (GAMMA * theta / 3.0).sqrt()
}

/// Largest magnitudes seen.
#[derive(Clone, Copy, Debug, Default)]
struct Env {
    /// `|f - w|` of the rest, face, edge and corner directions.
    class: [f64; 4],
    /// `sum_q |f_q - w_q|`.
    abs_sum: f64,
    drho_min: f64,
    drho_max: f64,
    /// Largest velocity component.
    u: f64,
    /// Largest non-equilibrium second moment, diagonal and off-diagonal.
    n_diag: f64,
    n_off: f64,
    theta_min: f64,
    theta_max: f64,
}

impl Env {
    fn new() -> Self {
        Env {
            drho_min: f64::INFINITY,
            drho_max: f64::NEG_INFINITY,
            theta_min: f64::INFINITY,
            theta_max: f64::NEG_INFINITY,
            ..Env::default()
        }
    }

    fn class_of(q: usize) -> usize {
        C[q].iter().filter(|c| **c != 0).count()
    }

    /// Adds one cell: deviations `df = f - w`, its density deviation, velocity and theta.
    fn add(&mut self, df: &[f64; Q], drho: f64, u: [f64; 3], theta: f64) {
        let mut sum = 0.0;
        let mut p = [[0.0; 3]; 3];
        for q in 0..Q {
            let k = Self::class_of(q);
            self.class[k] = self.class[k].max(df[q].abs());
            sum += df[q].abs();
            for a in 0..3 {
                for b in 0..3 {
                    p[a][b] += f64::from(C[q][a] * C[q][b]) * df[q];
                }
            }
        }
        self.abs_sum = self.abs_sum.max(sum);
        self.drho_min = self.drho_min.min(drho);
        self.drho_max = self.drho_max.max(drho);
        self.u = u.iter().fold(self.u, |m, v| m.max(v.abs()));
        self.theta_min = self.theta_min.min(theta);
        self.theta_max = self.theta_max.max(theta);
        let rho = 1.0 + drho;
        for a in 0..3 {
            for b in 0..3 {
                // raw moment of f = w + df minus the equilibrium rho u u + rho theta / 3
                let iso = if a == b { 1.0 / 3.0 } else { 0.0 };
                let eq = rho * u[a] * u[b] + if a == b { rho * theta / 3.0 } else { 0.0 };
                let n = (p[a][b] + iso - eq).abs();
                if a == b {
                    self.n_diag = self.n_diag.max(n);
                } else {
                    self.n_off = self.n_off.max(n);
                }
            }
        }
    }

    fn add_sim(&mut self, sim: &CompSim) {
        for (df, m) in sim.populations().iter().zip(sim.macroscopic()) {
            self.add(df, m[M_DRHO], [m[1], m[2], m[3]], m[M_THETA]);
        }
    }

    fn line(&self) -> String {
        format!(
            "|f-w| rest {:.4} face {:.4} edge {:.4} corner {:.4}; sum {:.4}; drho {:+.4} .. {:+.4}; |u_a| {:.4}; |N| diag {:.2e} off {:.2e}; theta {:.4} .. {:.4}",
            self.class[0],
            self.class[1],
            self.class[2],
            self.class[3],
            self.abs_sum,
            self.drho_min,
            self.drho_max,
            self.u,
            self.n_diag,
            self.n_off,
            self.theta_min,
            self.theta_max
        )
    }
}

/// State on the adiabatic curve of the operating point at Mach `m`: `(rho, speed, theta)`
/// with the free-stream density 1.
fn adiabatic(m: f64) -> (f64, f64, f64) {
    let theta0 = THETA_INF * (1.0 + 0.2 * MACH_INF * MACH_INF);
    let theta = theta0 / (1.0 + 0.2 * m * m);
    let rho = (theta / THETA_INF).powf(1.0 / (GAMMA - 1.0));
    (rho, m * sound(theta), theta)
}

/// Downstream state of a normal shock: `(rho, u, theta)` from the upstream state.
fn behind_shock(rho1: f64, u1: f64, theta1: f64) -> (f64, f64, f64) {
    let m1 = u1 / sound(theta1);
    let g = GAMMA;
    let r = (g + 1.0) * m1 * m1 / ((g - 1.0) * m1 * m1 + 2.0);
    let pr = 1.0 + 2.0 * g / (g + 1.0) * (m1 * m1 - 1.0);
    let rho2 = rho1 * r;
    let p2 = rho1 * theta1 / 3.0 * pr;
    (rho2, u1 / r, 3.0 * p2 / rho2)
}

fn params() -> CompParams {
    // the viscosity of the RAE case at c/2048
    CompParams::air(1.255e-4, 0.6)
}

#[test]
#[ignore]
fn fixed_point_envelope() {
    std::fs::create_dir_all("../../runs/comp").unwrap();
    let mut out = std::fs::File::create("../../runs/comp/fixed_point_envelope.txt").unwrap();
    let lat = Lattice::<f64>::new();
    writeln!(
        out,
        "RAE 2822 operating point theta_inf {THETA_INF}, M_inf {MACH_INF}, free-stream density 1; |f - w| by weight class (w of theta 1)"
    )
    .unwrap();

    // equilibrium on the adiabatic curve, every direction of one octant (the others by symmetry)
    for m_max in [0.75f64, 1.2, 1.4, 1.45] {
        let mut env = Env::new();
        let steps = (m_max / 0.01).round() as usize;
        for i in 0..=steps {
            let m = m_max * i as f64 / steps as f64;
            let (rho, speed, theta) = adiabatic(m);
            for az in 0..=12 {
                for el in 0..=12 {
                    let (a, e) = (
                        f64::from(az) * 7.5f64.to_radians(),
                        f64::from(el) * 7.5f64.to_radians(),
                    );
                    let u = [
                        speed * a.cos() * e.cos(),
                        speed * a.sin() * e.cos(),
                        speed * e.sin(),
                    ];
                    // `equilibrium` gives the deviations from w
                    let df = equilibrium(&lat, rho, &u, theta);
                    env.add(&df, rho - 1.0, u, theta);
                }
            }
        }
        writeln!(out, "equilibrium, adiabatic curve M 0 .. {m_max}: {}", env.line()).unwrap();
    }

    // normal shock at Mach 1.4 in its own frame: periodic tube [down | up | down] along x
    for (m1, n, steps) in [(1.2, 1200usize, 300usize), (1.4, 1200, 300), (1.5, 1200, 300)] {
        let (rho1, u1, th1) = adiabatic(m1);
        let (rho2, u2, th2) = behind_shock(rho1, u1, th1);
        let mut sim = CompSim::new(n, 1, 1, params());
        sim.set_state(|x, _, _| {
            if x >= n / 4 && x < 3 * n / 4 {
                (rho1, [u1, 0.0, 0.0], th1)
            } else {
                (rho2, [u2, 0.0, 0.0], th2)
            }
        });
        let mut env = Env::new();
        // cells within 20 of the shock only: the other interface is an unrelated Riemann problem
        let mut shock_env = Env::new();
        env.add_sim(&sim);
        for _ in 0..steps {
            sim.step();
            env.add_sim(&sim);
            let mac = sim.macroscopic();
            for x in 3 * n / 4 - 20..3 * n / 4 + 20 {
                let mm = &mac[x];
                shock_env.add(&sim.populations()[x], mm[M_DRHO], [mm[1], mm[2], mm[3]], mm[M_THETA]);
            }
        }
        let psi = sim.diagnostics().iter().map(|d| d.psi).fold(0.0f64, f64::max);
        writeln!(
            out,
            "normal shock M {m1} (upstream on the curve: rho {rho1:.4} u {u1:.4} theta {th1:.4}; downstream rho {rho2:.4} u {u2:.4} theta {th2:.4}), {steps} steps, finite {}, sensor max {psi:.2}\n  near the shock: {}\n  whole tube:     {}",
            sim.is_finite(),
            shock_env.line(),
            env.line()
        )
        .unwrap();
    }

    // strong isentropic vortex at the free stream (local Mach up to about 1.1)
    {
        let n = 128;
        let u = MACH_INF * sound(THETA_INF);
        let r0 = n as f64 / 10.0;
        let c = n as f64 / 2.0;
        let beta: f64 = 2.5;
        let mut sim = CompSim::new(n, n, 1, params());
        sim.set_state(|x, y, _| {
            let (dx, dy) = (x as f64 - c, y as f64 - c);
            let r2 = (dx * dx + dy * dy) / (r0 * r0);
            let scale = (THETA_INF / 3.0).sqrt() / r0;
            let f = beta / (2.0 * std::f64::consts::PI) * (0.5 * (1.0 - r2)).exp() * scale;
            let t = 1.0
                - (GAMMA - 1.0) * beta * beta / (8.0 * GAMMA * std::f64::consts::PI.powi(2))
                    * (1.0 - r2).exp();
            let theta = THETA_INF * t;
            let rho = t.powf(1.0 / (GAMMA - 1.0));
            (rho, [u - f * dy, f * dx, 0.0], theta)
        });
        let mut env = Env::new();
        env.add_sim(&sim);
        let mut local_mach = 0.0f64;
        for step in 0..(n as f64 / u) as usize {
            sim.step();
            if step % 8 == 0 {
                env.add_sim(&sim);
                for m in sim.macroscopic() {
                    let s = (m[1] * m[1] + m[2] * m[2]).sqrt() / sound(m[M_THETA]);
                    local_mach = local_mach.max(s);
                }
            }
        }
        writeln!(
            out,
            "isentropic vortex strength {beta} at M {MACH_INF}, n {n}, one period: largest local Mach {local_mach:.3}, finite {}\n  {}",
            sim.is_finite(),
            env.line()
        )
        .unwrap();
    }
}
