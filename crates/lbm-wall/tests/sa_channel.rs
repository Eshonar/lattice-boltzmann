//! Steady turbulent channel with the Spalart-Allmaras model and the wall model, walls along
//! the lattice at several cut fractions and inclined to it, against the same model solved to
//! the wall (`docs/spec/turbulence.md` 10, T5).
//!
//! The channel is periodic and driven by a body force, so the wall shear is given by the
//! force and nothing is carried along the stream: what the test sees is how the transported
//! variable is set and stepped next to a wall that cuts the cells (the nodes of the wall
//! function, the nodes above them that have no full neighbourhood) and what the
//! interpolation at the departure point does to a profile that crosses the lattice at an
//! angle. The plate under a pressure gradient is `tests/adverse.rs`.

mod common;

use common::{Channel, geometry, out_file, tee};
use lbm_ref::Params;
use lbm_wall::{
    AxisKind, Face, SaOuter, SaWallNodes, SpalartAllmaras, Spalding, WallRule, WallSim, sa,
};
use rayon::prelude::*;

const P3: [AxisKind; 3] = [AxisKind::Periodic; 3];
const FP: [[Face; 2]; 3] = [[Face::Periodic; 2]; 3];

/// Wall-resolved steady solution of the half channel: velocity and the transported variable
/// on rows from the wall (`y = 0`) to the centre line (`y = delta`).
struct SaRef {
    delta: f64,
    y: Vec<f64>,
    u: Vec<f64>,
    nt: Vec<f64>,
    /// Bulk velocity.
    ub: f64,
    /// Largest relative change of `nu~` in the last sweep.
    residual: f64,
}

/// What the rows nearer than `reach` to the wall do in [`SaRef::with_band`]: the wall-resolved
/// solution with one of the closures of a wall-function band laid over it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Band {
    /// Nothing: the model with the slope of the momentum balance down to the wall.
    None,
    /// `nu~ = kappa u_tau y` is given.
    Given { reach: f64 },
    /// The model is solved with the slope of the wall law, `u_tau^2 / (nu + nu_t(y+))`.
    LawSlope { reach: f64 },
    /// `nu~ = kappa u_tau y` below `given`, the slope of the wall law from there to `reach`.
    Both { given: f64, reach: f64 },
    /// `nu~` in proportion to `y` below `linear` (from the first row above it), the slope of
    /// the wall law from there to `reach`.
    Linear { linear: f64, reach: f64 },
    /// Below `curve` the wall law's `kappa u_tau y` plus a term in `y^2` that meets the first
    /// row above it; the slope of the wall law from there to `reach`.
    Curve { curve: f64, reach: f64 },
}

impl SaRef {
    fn new(delta: f64, u_tau: f64, nu: f64) -> Self {
        Self::with_band(delta, u_tau, nu, Band::None)
    }

    fn with_band(delta: f64, u_tau: f64, nu: f64, band: Band) -> Self {
        // rows: 0.2 wall units at the wall, 4 % growth, at most a twentieth of a cell
        let mut y = vec![0.0, 0.2 * nu / u_tau];
        loop {
            let n = y.len();
            let dy = ((y[n - 1] - y[n - 2]) * 1.04).min(0.05);
            if y[n - 1] + 1.5 * dy >= delta {
                break;
            }
            y.push(y[n - 1] + dy);
        }
        y.push(delta);
        let jn = y.len();
        let tau = |yy: f64| u_tau * u_tau * (1.0 - yy / delta);
        let mut nt: Vec<f64> = y
            .iter()
            .map(|&yy| sa::KAPPA * u_tau * yy * (1.0 - yy / delta).max(0.3))
            .collect();
        let (mut a, mut b, mut c, mut d) =
            (vec![0.0; jn], vec![1.0; jn], vec![0.0; jn], vec![0.0; jn]);
        let mut sol = vec![0.0; jn];
        let mut residual = f64::INFINITY;
        // a pseudo time step of the size of the diffusion time of a cell keeps the sweeps of
        // the outer part steady; next to the wall the sources balance among themselves and
        // the destruction is a Newton step (see the reference of tests/adverse.rs). Here the
        // slope follows nu~ at once through the momentum balance, so r goes as nu~^2 and the
        // step that holds f_w fixed overshoots by about 2.5 times: a fifth of it is taken.
        let inv_dt = 1.0e-3;
        let relax = 0.2;
        for _ in 0..200_000 {
            b[0] = 1.0;
            c[0] = 0.0;
            d[0] = 0.0;
            for j in 1..jn {
                // the centre line is a mirror: the row above is the row below
                let (ym, yp) = (
                    y[j - 1],
                    if j + 1 < jn {
                        y[j + 1]
                    } else {
                        2.0 * y[j] - y[j - 1]
                    },
                );
                let (xm, xp) = (nt[j - 1], if j + 1 < jn { nt[j + 1] } else { nt[j - 1] });
                let (dym, dyp) = (y[j] - ym, yp - y[j]);
                let h = 0.5 * (yp - ym);
                let k0 = nu + nt[j];
                let kp = nu + 0.5 * (nt[j] + xp);
                let km = nu + 0.5 * (nt[j] + xm);
                let cp = ((1.0 + sa::C_B2) * kp - sa::C_B2 * k0) / (dyp * h * sa::SIGMA);
                let cm = ((1.0 + sa::C_B2) * km - sa::C_B2 * k0) / (dym * h * sa::SIGMA);
                // the momentum balance gives the slope: (nu + nu_t) du/dy = tau
                let omega = match band {
                    Band::LawSlope { reach }
                    | Band::Both { reach, .. }
                    | Band::Linear { reach, .. }
                    | Band::Curve { reach, .. }
                        if y[j] < reach =>
                    {
                        let law = Spalding::default();
                        u_tau * u_tau / (nu * (1.0 + law.eddy_ratio(y[j] * u_tau / nu)))
                    }
                    _ => tau(y[j]) / (nu + sa::eddy_viscosity(nt[j], nu)),
                };
                let s = sa::wall_vorticity(nt[j], y[j]);
                let st = sa::s_tilde(omega, s, nt[j] / nu);
                let fw = sa::f_w(s, st);
                let k = sa::c_w1() * fw / (y[j] * y[j]);
                a[j] = -cm;
                c[j] = -cp;
                if j + 1 == jn {
                    a[j] -= cp;
                    c[j] = 0.0;
                }
                b[j] = inv_dt + cp + cm + 2.0 * k * nt[j];
                d[j] = inv_dt * nt[j] + sa::C_B1 * st * nt[j] + k * nt[j] * nt[j];
                if let Band::Given { reach } | Band::Both { given: reach, .. } = band
                    && y[j] < reach
                {
                    (a[j], b[j], c[j]) = (0.0, 1.0, 0.0);
                    d[j] = sa::KAPPA * u_tau * y[j];
                }
            }
            if let Band::Linear { linear, .. } = band {
                // the rows below take the row `first` in proportion to their distance
                let first = y.partition_point(|&p| p < linear);
                for j in 1..first {
                    (a[j], b[j], c[j]) = (0.0, 1.0, 0.0);
                    d[j] = nt[first] * y[j] / y[first];
                }
                // and that row sees the row below it so
                let j = first;
                b[j] += a[j] * y[j - 1] / y[j];
                a[j] = 0.0;
            }
            if let Band::Curve { curve, .. } = band {
                let first = y.partition_point(|&p| p < curve);
                let k = sa::KAPPA * u_tau;
                let below = |yy: f64, top: f64| {
                    k * yy + (top - k * y[first]) * (yy / y[first]) * (yy / y[first])
                };
                for j in 1..first {
                    (a[j], b[j], c[j]) = (0.0, 1.0, 0.0);
                    d[j] = below(y[j], nt[first]);
                }
                // the row `first` sees the row below it through the same curve
                let j = first;
                let q = y[j - 1] / y[j];
                d[j] -= a[j] * k * y[j - 1] * (1.0 - q);
                b[j] += a[j] * q * q;
                a[j] = 0.0;
            }
            for j in 1..jn {
                let m = a[j] / b[j - 1];
                b[j] -= m * c[j - 1];
                d[j] -= m * d[j - 1];
            }
            sol[jn - 1] = d[jn - 1] / b[jn - 1];
            for j in (0..jn - 1).rev() {
                sol[j] = ((d[j] - c[j] * sol[j + 1]) / b[j]).max(0.0);
            }
            residual = 0.0;
            let top = nt.iter().cloned().fold(0.0, f64::max);
            for j in 0..jn {
                let next = nt[j] + relax * (sol[j] - nt[j]);
                residual = residual.max((next - nt[j]).abs() / top);
                nt[j] = next;
            }
            if residual < 1e-13 {
                break;
            }
        }
        let mut u = vec![0.0; jn];
        let mut sum = 0.0;
        for j in 1..jn {
            let ym = 0.5 * (y[j] + y[j - 1]);
            let nut = 0.5 * (sa::eddy_viscosity(nt[j], nu) + sa::eddy_viscosity(nt[j - 1], nu));
            u[j] = u[j - 1] + (y[j] - y[j - 1]) * tau(ym) / (nu + nut);
            sum += 0.5 * (u[j] + u[j - 1]) * (y[j] - y[j - 1]);
        }
        SaRef {
            delta,
            y,
            u,
            nt,
            ub: sum / delta,
            residual,
        }
    }

    fn interpolate(&self, v: &[f64], s: f64) -> f64 {
        let yy = s.min(2.0 * self.delta - s).clamp(0.0, self.delta);
        let j = self
            .y
            .partition_point(|&p| p < yy)
            .clamp(1, self.y.len() - 1);
        let t = (yy - self.y[j - 1]) / (self.y[j] - self.y[j - 1]);
        v[j - 1] + t * (v[j] - v[j - 1])
    }

    /// Velocity at distance `s` from the lower wall of the full channel `2 delta`.
    fn u_at(&self, s: f64) -> f64 {
        self.interpolate(&self.u, s)
    }

    /// `nu~` at distance `s` from the lower wall of the full channel.
    fn nt_at(&self, s: f64) -> f64 {
        self.interpolate(&self.nt, s)
    }
}

/// Channel of height `h` between plane walls at slope `tan p / q` (`p = 0`: along the
/// lattice), box scale `k`, lower wall at offset `a`.
#[derive(Clone, Copy, Debug)]
struct ChanGeom {
    p: u32,
    q: u32,
    k: usize,
    a: f64,
    h: f64,
}

impl ChanGeom {
    fn channel(&self) -> (Channel, [usize; 3]) {
        if self.p == 0 {
            let period = self.k as f64;
            (
                Channel {
                    alpha: 0.0,
                    a: self.a,
                    h: self.h,
                    period,
                },
                [1, self.k, 1],
            )
        } else {
            let r = f64::from(self.p * self.p + self.q * self.q).sqrt();
            let alpha = f64::from(self.p).atan2(f64::from(self.q));
            let period = f64::from(self.p * self.q) * self.k as f64 / r;
            (
                Channel {
                    alpha,
                    a: self.a,
                    h: self.h,
                    period,
                },
                [self.q as usize * self.k, self.p as usize * self.k, 1],
            )
        }
    }

    fn label(&self) -> String {
        format!(
            "tan {}/{} a {:.2} H {:.2}",
            self.p,
            self.q.max(1),
            self.a,
            self.h
        )
    }
}

/// Walls along the lattice that cut the fraction `f` of their first cell, and walls at four
/// slopes with three offsets each.
fn geoms(h: f64) -> Vec<ChanGeom> {
    let mut v = Vec::new();
    for f in [0.0f64, 0.25, 0.5, 0.75] {
        let hh = h + (1.0 - 2.0 * f).rem_euclid(1.0);
        let hh = if hh >= h + 1.0 - 1e-12 { hh - 1.0 } else { hh };
        v.push(ChanGeom {
            p: 0,
            q: 0,
            k: (hh + 3.0).ceil() as usize,
            a: 1.0 + f,
            h: hh,
        });
    }
    for (p, q) in [(1u32, 3u32), (1, 2), (2, 3), (1, 1)] {
        let r = f64::from(p * p + q * q).sqrt();
        let k = ((h + 2.5) * r / f64::from(p * q)).ceil() as usize;
        for a in [0.13, 0.47, 0.81] {
            v.push(ChanGeom { p, q, k, a, h });
        }
    }
    v
}

#[derive(Default)]
struct Outcome {
    finite: bool,
    ub_err: f64,
    ub_err_half: f64,
    /// Largest `|u - u_ref| / u_centre`: nodes 2 or more cells from a wall, nearer nodes.
    u_outer: f64,
    u_wall: f64,
    /// Largest `|nu~ - nu~_ref| / max nu~_ref` by class: wall function, cubic, quadratic,
    /// upwind, quadratic with the wall law of cut cells.
    nt_err: [f64; 5],
    /// Mean of `(nu~ - nu~_ref) / max nu~_ref` over the nodes 2 or more cells from a wall.
    nt_bias: f64,
    /// Nodes by class.
    classes: [usize; 5],
    /// Area mean of `u_tau^2` of the wall function over the given one.
    shear: f64,
    /// Nodes nearer than 3.5 cells to the lower wall: wall distance, volume, wall area,
    /// class, `u / u_ref`, `nu~ / nu`, reference `nu~ / nu`, `kappa u_tau d / nu`, the wall
    /// function's `u_tau` over the given one, its sampling distance, the slope of the
    /// velocity over the reference's from the differences of the neighbours and from the
    /// shear stress the populations carry.
    near: Vec<[f64; 12]>,
}

fn sa_channel(
    g: ChanGeom,
    wall_nodes: SaWallNodes,
    u_tau: f64,
    nu: f64,
    steps: usize,
    r: &SaRef,
) -> Outcome {
    let (ch, n) = g.channel();
    let mesh = ch.mesh(n[0] as f64, n[1] as f64, -2.0, 3.0);
    let geo = geometry(&mesh, n, P3, 1, |_| [0.0; 3]);
    let delta = 0.5 * g.h;
    let force = u_tau * u_tau / delta;
    let mut params = Params::<f64>::new(nu, 0.6);
    params.c_wale = 0.0;
    // the blend factor of the kinetic and the finite-difference stress (collision.md 4.3;
    // the compressible collision lowers it with the Mach number, compressible.md 5.2)
    if let Some(s) = std::env::var("LBM_SA_SIGMA")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        params.sigma = s;
    }
    let rule = WallRule::WallModel {
        law: Spalding::default(),
        y_min: 0.75,
    };
    let mut sim = WallSim::new(geo, params, FP, rule);
    let t = ch.tangent();
    sim.set_force(lbm_core::force::Force::uniform(t.map(|v| force * v)));
    let across = move |x: [f64; 3]| ch.s(x).min(ch.h);
    sim.set_equilibrium(|x| (0.0, t.map(|v| r.u_at(across(x)) * v)));
    sim.set_spalart_allmaras(Some(SpalartAllmaras {
        distance: Box::new(move |x| {
            let s = across(x);
            s.min(ch.h - s).max(0.0)
        }),
        free_stream: 3.0,
        outer: SaOuter::Rans,
        wall_nodes,
    }));
    sim.set_nu_tilde(|x| r.nt_at(across(x)));
    let ub_of = |sim: &WallSim| {
        let geo = sim.geometry();
        let mac = sim.macroscopic();
        let (mut s, mut v) = (0.0, 0.0);
        for (b, node) in geo.nodes.iter().enumerate() {
            if node.ghost {
                continue;
            }
            s += node.volume * (mac[b][1] * t[0] + mac[b][2] * t[1] + mac[b][3] * t[2]);
            v += node.volume;
        }
        s / v
    };
    sim.run(steps / 2);
    let ub_half = ub_of(&sim);
    sim.run(steps - steps / 2);
    let ub = ub_of(&sim);
    let geo = sim.geometry();
    let mac = sim.macroscopic();
    let nt = sim.nu_tilde();
    let class = sim.sa_node_classes();
    let walls = sim.node_walls();
    let uc = r.u_at(delta);
    let top = r.nt.iter().cloned().fold(0.0, f64::max);
    let mut out = Outcome {
        finite: true,
        ub_err: ub / r.ub - 1.0,
        ub_err_half: ub_half / r.ub - 1.0,
        classes: sim.sa_classes(),
        ..Outcome::default()
    };
    let (mut bias, mut weight) = (0.0, 0.0);
    let (mut shear, mut area) = (0.0, 0.0);
    for (b, node) in geo.nodes.iter().enumerate() {
        if node.ghost {
            continue;
        }
        out.finite &= mac[b].iter().all(|v| v.is_finite()) && nt[b].is_finite();
        let s = across(node.centroid);
        let d = s.min(ch.h - s);
        let ut = mac[b][1] * t[0] + mac[b][2] * t[1] + mac[b][3] * t[2];
        let e = ((ut - r.u_at(s)) / uc).abs();
        if d >= 2.0 {
            out.u_outer = out.u_outer.max(e);
        } else {
            out.u_wall = out.u_wall.max(e);
        }
        let en = (nt[b] - r.nt_at(s)) / top;
        let c = usize::from(class[b]);
        if c >= 1 {
            out.nt_err[c - 1] = out.nt_err[c - 1].max(en.abs());
        }
        if d >= 2.0 {
            bias += node.volume * en;
            weight += node.volume;
        }
        if walls[b].area > 0.0 {
            shear += walls[b].area * walls[b].u_tau * walls[b].u_tau;
            area += walls[b].area;
        }
        if s < 3.5 {
            let ref_slope = (r.u_at(s + 0.01) - r.u_at(s - 0.01)) / 0.02;
            let g = sim.gradient(b).u;
            let (w01, w02, w12) = (g[0][1] - g[1][0], g[0][2] - g[2][0], g[1][2] - g[2][1]);
            let fd_slope = (w01 * w01 + w02 * w02 + w12 * w12).sqrt();
            // the shear stress on the plane along the wall, from the second moments about
            // the velocity of the populations
            let m = lbm_ref::raw_moments(&sim.populations()[b]);
            let rho = 1.0 + m.m0;
            let w = m.j.map(|j| j / rho);
            let pi = |a: usize, c: usize, raw: f64| raw - rho * w[a] * w[c];
            let (pxy, pxz, pyz) = (pi(0, 1, m.p[3]), pi(0, 2, m.p[4]), pi(1, 2, m.p[5]));
            let (pxx, pyy, pzz) = (pi(0, 0, m.p[0]), pi(1, 1, m.p[1]), pi(2, 2, m.p[2]));
            let nrm = ch.normal();
            let tr = [
                pxx * nrm[0] + pxy * nrm[1] + pxz * nrm[2],
                pxy * nrm[0] + pyy * nrm[1] + pyz * nrm[2],
                pxz * nrm[0] + pyz * nrm[1] + pzz * nrm[2],
            ];
            let shear = (tr[0] * t[0] + tr[1] * t[1] + tr[2] * t[2]).abs();
            let omega1 = 1.0 / (3.0 * (nu + sim.eddy_viscosity()[b]) + 0.5);
            let pop_slope = 3.0 * omega1 * shear / rho;
            out.near.push([
                s,
                node.volume,
                walls[b].area,
                f64::from(class[b]),
                ut / r.u_at(s),
                nt[b] / nu,
                r.nt_at(s) / nu,
                sa::KAPPA * walls[b].u_tau * s / nu,
                walls[b].u_tau / u_tau,
                walls[b].sample.1,
                fd_slope / ref_slope,
                pop_slope / ref_slope,
            ]);
        }
    }
    out.nt_bias = bias / weight;
    out.shear = shear / area / (u_tau * u_tau);
    out
}

#[test]
fn the_channel_reference_has_a_log_layer() {
    let (u_tau, nu) = (0.004, 2.0e-5);
    for delta in [6.0, 12.0] {
        let r = SaRef::new(delta, u_tau, nu);
        let wall = nu * r.u[1] / r.y[1] / (u_tau * u_tau);
        let mut line = format!(
            "half width {delta} cells (Re_tau {:.0}): {} rows, residual {:.1e}, wall shear / given {wall:.4}, U_b+ {:.3}, U_c+ {:.3};  u+ - ln(y+) / kappa at y+",
            u_tau * delta / nu,
            r.y.len(),
            r.residual,
            r.ub / u_tau,
            r.u_at(delta) / u_tau
        );
        let mut log = Vec::new();
        for yp in [30.0, 60.0, 100.0, 200.0, 400.0] {
            let y = yp * nu / u_tau;
            let b = r.u_at(y) / u_tau - yp.ln() / sa::KAPPA;
            line += &format!(" {yp}: {b:.2}");
            if (100.0..=200.0).contains(&yp) {
                log.push(b);
            }
        }
        println!("{line}");
        for b in log {
            assert!((4.8..=5.6).contains(&b), "log-law intercept {b}");
        }
        assert!(
            r.residual < 1e-10,
            "the reference has not converged: {}",
            r.residual
        );
        assert!(
            (wall - 1.0).abs() < 2e-3,
            "wall shear of the reference {wall}"
        );
        // in the log layer nu~ is near kappa u_tau y; the stress of the channel has already
        // fallen by y / delta there, and nu~ with it
        let y = 100.0 * nu / u_tau;
        let ratio = r.nt_at(y) / (sa::KAPPA * u_tau * y);
        assert!(
            (0.8..=1.02).contains(&ratio),
            "nu~ / (kappa u_tau y) at y+ 100: {ratio}"
        );
    }
}

#[test]
fn the_channel_with_the_model_stays_at_the_reference_for_a_while() {
    let (u_tau, nu) = (0.004, 2.0e-5);
    let g = geoms(12.0)[5];
    let r = SaRef::new(0.5 * g.h, u_tau, nu);
    for rule in [
        SaWallNodes::Given,
        SaWallNodes::Solved { model_eddy: false },
        SaWallNodes::Solved { model_eddy: true },
    ] {
        let o = sa_channel(g, rule, u_tau, nu, 600, &r);
        println!(
            "{} {rule:?}: U_b err {:+.4}, classes {:?}, nu~ err by class {:.3?}, shear {:.4}",
            g.label(),
            o.ub_err,
            o.classes,
            o.nt_err,
            o.shear
        );
        assert!(o.finite);
        assert!(
            o.ub_err.abs() < 0.02,
            "bulk velocity after 600 steps: {}",
            o.ub_err
        );
    }
}

#[test]
#[ignore = "several minutes; writes runs/wall/sa_channel.txt"]
fn sa_channel_sweep() {
    let mut f = out_file("sa_channel.txt");
    let (u_tau, nu) = (0.004, 2.0e-5);
    let steps: usize = std::env::var("LBM_SA_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60_000);
    tee(
        &mut f,
        &format!(
            "steady turbulent channel, Spalart-Allmaras without shielding, wall model (Spalding, y_min 0.75), u_tau = {u_tau} (body force), nu = {nu} (cell size {:.0} wall units); {steps} steps from the wall-resolved solution of the same model",
            u_tau / nu
        ),
    );
    tee(
        &mut f,
        "errors: U_b / U_b(reference) - 1 at the end (and at half the steps); max |u - u_ref| / u_centre 2 or more cells from a wall (outer) and nearer (wall); nu~: mean of (nu~ - ref) / max ref 2 or more cells from a wall, and max |nu~ - ref| / max ref by class (wall function, cubic, quadratic, upwind, quadratic with the wall law of cut cells); nodes by class; area mean of u_tau^2 over the given one",
    );
    for h in [24.0, 12.0] {
        let list = geoms(h);
        let refs: Vec<SaRef> = list
            .par_iter()
            .map(|g| SaRef::new(0.5 * g.h, u_tau, nu))
            .collect();
        let rules = [
            SaWallNodes::Given,
            SaWallNodes::Solved { model_eddy: false },
            SaWallNodes::Solved { model_eddy: true },
        ];
        let runs: Vec<(usize, SaWallNodes)> = (0..list.len())
            .flat_map(|i| rules.map(|rule| (i, rule)))
            .collect();
        let started = std::time::Instant::now();
        let results: Vec<Outcome> = runs
            .par_iter()
            .map(|&(i, rule)| sa_channel(list[i], rule, u_tau, nu, steps, &refs[i]))
            .collect();
        tee(
            &mut f,
            &format!(
                "H ~ {h} cells (Re_tau {:.0}), reference U_b+ {:.3}: {} runs in {:.0} s",
                u_tau * 0.5 * h / nu,
                refs[0].ub / u_tau,
                runs.len(),
                started.elapsed().as_secs_f64()
            ),
        );
        for (&(i, rule), o) in runs.iter().zip(&results) {
            tee(
                &mut f,
                &format!(
                    "  {:<24} {:<8} U_b {:+.4} (half {:+.4})  u outer {:.4} wall {:.4}  nu~ mean {:+.4} max {:.3} {:.3} {:.3} {:.3} {:.3}  nodes {:>4} {:>5} {:>4} {:>4} {:>4}  shear {:.4}  finite {}",
                    list[i].label(),
                    match rule {
                        SaWallNodes::Given => "given",
                        SaWallNodes::Solved { model_eddy: false } => "solved",
                        SaWallNodes::Solved { model_eddy: true } => "solved+m",
                    },
                    o.ub_err,
                    o.ub_err_half,
                    o.u_outer,
                    o.u_wall,
                    o.nt_bias,
                    o.nt_err[0],
                    o.nt_err[1],
                    o.nt_err[2],
                    o.nt_err[3],
                    o.nt_err[4],
                    o.classes[0],
                    o.classes[1],
                    o.classes[2],
                    o.classes[3],
                    o.classes[4],
                    o.shear,
                    o.finite
                ),
            );
        }
    }
}

#[test]
#[ignore = "prints the nodes next to the lower wall of one channel"]
fn sa_channel_wall_nodes() {
    let (u_tau, nu) = (0.004, 2.0e-5);
    let env = |name: &str, default: f64| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let h = env("LBM_SA_H", 12.0);
    let g = geoms(h)[env("LBM_SA_GEOM", 8.0) as usize];
    let steps = env("LBM_SA_STEPS", 20_000.0) as usize;
    let r = SaRef::new(0.5 * g.h, u_tau, nu);
    let rule = match std::env::var("LBM_SA_WALL_NODES").as_deref() {
        Ok("given") => SaWallNodes::Given,
        Ok("solved-m") => SaWallNodes::Solved { model_eddy: true },
        _ => SaWallNodes::Solved { model_eddy: false },
    };
    let mut o = sa_channel(g, rule, u_tau, nu, steps, &r);
    println!(
        "{} {rule:?} after {steps} steps: U_b {:+.4}, nu~ mean {:+.4}, shear {:.4}",
        g.label(),
        o.ub_err,
        o.nt_bias,
        o.shear
    );
    println!(
        "  d      volume  area    class  u/u_ref  nu~/nu  ref     k u_tau d  u_tau/given  sample d  slope/ref: differences, populations"
    );
    o.near.sort_by(|a, b| a[0].total_cmp(&b[0]));
    // one period of the wall repeats the same nodes: print the distinct ones
    let mut last = [f64::NAN; 12];
    for n in &o.near {
        if (0..12).all(|k| (n[k] - last[k]).abs() < 1e-3 * (1.0 + last[k].abs())) {
            continue;
        }
        last = *n;
        println!(
            "  {:5.3}  {:6.4}  {:6.4}  {:5.0}  {:7.4}  {:6.1}  {:6.1}  {:9.1}  {:11.4}  {:8.3}  {:6.3}  {:6.3}",
            n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7], n[8], n[9], n[10], n[11]
        );
    }
}

#[test]
#[ignore = "prints what a wall-function band does to the wall-resolved solution"]
fn sa_reference_with_a_band() {
    let (u_tau, nu) = (0.004, 2.0e-5);
    let heights = [0.5, 1.1, 1.54, 2.0, 2.45, 3.0, 4.0];
    for delta in [3.0, 4.0, 6.0, 8.0, 12.0] {
        println!("half width {delta} cells: nu~ / nu at d = {heights:?}, its largest value, U_b+");
        let bands = [
            Band::None,
            Band::Given { reach: 1.0 },
            Band::Given { reach: 1.6 },
            Band::Given { reach: 2.1 },
            Band::LawSlope { reach: 1.6 },
            Band::LawSlope { reach: 2.1 },
            Band::Both {
                given: 0.5,
                reach: 2.1,
            },
            Band::Both {
                given: 0.9,
                reach: 2.1,
            },
            Band::Linear {
                linear: 0.5,
                reach: 2.1,
            },
            Band::Linear {
                linear: 0.9,
                reach: 2.1,
            },
            Band::Linear {
                linear: 1.5,
                reach: 2.1,
            },
            Band::Linear {
                linear: 1.5,
                reach: 2.6,
            },
            Band::Curve {
                curve: 0.5,
                reach: 2.1,
            },
            Band::Curve {
                curve: 0.9,
                reach: 2.1,
            },
            Band::Curve {
                curve: 1.5,
                reach: 2.1,
            },
            Band::Curve {
                curve: 1.5,
                reach: 2.6,
            },
        ];
        let base = SaRef::with_band(delta, u_tau, nu, Band::None);
        for band in bands {
            let r = SaRef::with_band(delta, u_tau, nu, band);
            let mut line = format!("  {:<34}", format!("{band:?}"));
            for d in heights {
                if d < delta {
                    line += &format!(" {:6.1}", r.nt_at(d) / nu);
                }
            }
            let top = r.nt.iter().cloned().fold(0.0, f64::max);
            let top0 = base.nt.iter().cloned().fold(0.0, f64::max);
            println!(
                "{line}   max {:6.1} ({:+.1} %)  U_b+ {:.3} ({:+.2} %)  residual {:.0e}",
                top / nu,
                100.0 * (top / top0 - 1.0),
                r.ub / u_tau,
                100.0 * (r.ub / base.ub - 1.0),
                r.residual
            );
        }
    }
}
