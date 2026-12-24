//! Steady turbulent channel with the k-omega SST model and the wall model, walls along the
//! lattice at several cut fractions and inclined to it, against the same model solved to the
//! wall (`docs/spec/turbulence.md` 14.9, S-T3; the counterpart of `tests/sa_channel.rs`).
//!
//! The channel is periodic and driven by a body force, so the wall shear is given by the force
//! and nothing is carried along the stream: what the test sees is how `k` and `omega` are given
//! and stepped next to a wall that cuts the cells and what the interpolation at the departure
//! point does to profiles that cross the lattice at an angle. The model's equations themselves
//! are checked against the public flat plate in `tests/adverse.rs`.

mod common;

use common::{Channel, geometry, out_file, tee};
use lbm_ref::Params;
use lbm_wall::{AxisKind, Face, MenterSst, Spalding, WallRule, WallSim, sst};
use rayon::prelude::*;

const P3: [AxisKind; 3] = [AxisKind::Periodic; 3];
const FP: [[Face; 2]; 3] = [[Face::Periodic; 2]; 3];

/// Wall-resolved steady solution of the half channel: velocity, `k`, `omega` and the eddy
/// viscosity on rows from the wall (`y = 0`) to the centre line (`y = delta`).
struct SstRef {
    delta: f64,
    y: Vec<f64>,
    u: Vec<f64>,
    k: Vec<f64>,
    w: Vec<f64>,
    nut: Vec<f64>,
    /// Bulk velocity.
    ub: f64,
    /// Largest relative change of `k` and `omega` in the last sweep.
    residual: f64,
}

impl SstRef {
    fn new(delta: f64, u_tau: f64, nu: f64) -> Self {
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
        let w_wall = sst::wall_omega(nu, y[1]);
        // start: the log layer's values, the viscous omega at the wall
        let mut k: Vec<f64> = y.iter().map(|&yy| u_tau * u_tau / sst::ROOT_BETA_STAR * (1.0 - yy / delta).max(0.2)).collect();
        let mut w: Vec<f64> = y
            .iter()
            .map(|&yy| {
                if yy == 0.0 {
                    return w_wall;
                }
                let (v, l) = (6.0 * nu / (sst::BETA_1 * yy * yy), u_tau / (sst::ROOT_BETA_STAR * sst::KAPPA * yy));
                (v * v + l * l).sqrt().min(w_wall)
            })
            .collect();
        k[0] = 0.0;
        let cd_min = 1.0e-30;
        // the shear, the eddy viscosity, F1 and the cross diffusion of every row: the momentum
        // balance (nu + nu_t) S = tau with nu_t = a1 k / max(a1 omega, S F2)
        let rows = |k: &[f64], w: &[f64]| {
            let (mut s, mut t, mut f1, mut cross) = (vec![0.0; jn], vec![0.0; jn], vec![1.0; jn], vec![0.0; jn]);
            s[0] = u_tau * u_tau / nu;
            for j in 1..jn {
                let (jm, jp) = (j - 1, if j + 1 < jn { j + 1 } else { j - 1 });
                // the centre line is a mirror: no slope there
                let gkgw = if j + 1 < jn { (k[jp] - k[jm]) * (w[jp] - w[jm]) / ((y[jp] - y[jm]) * (y[jp] - y[jm])) } else { 0.0 };
                let b = sst::blend(nu, k[j], w[j], y[j], gkgw, cd_min);
                let plain = tau(y[j]) / (nu + k[j] / w[j]);
                s[j] = if sst::A1 * w[j] >= plain * b.f2 { plain } else { (tau(y[j]) - sst::A1 * k[j] / b.f2) / nu };
                t[j] = sst::eddy_viscosity(k[j], w[j], s[j] * b.f2);
                f1[j] = b.f1;
                cross[j] = (1.0 - b.f1) * b.cross;
            }
            (s, t, f1, cross)
        };
        let (mut a, mut b, mut c, mut d) = (vec![0.0; jn], vec![1.0; jn], vec![0.0; jn], vec![0.0; jn]);
        let (mut sk, mut sw) = (vec![0.0; jn], vec![0.0; jn]);
        let mut residual = f64::INFINITY;
        // a pseudo time step and damped sweeps, as the Spalart-Allmaras reference of
        // tests/sa_channel.rs: the slope follows the eddy viscosity at once through the
        // momentum balance
        let inv_dt = 1.0e-3;
        let relax = 0.2;
        for _ in 0..400_000 {
            let (s, t, f1, cross) = rows(&k, &w);
            for (omega_eq, sol) in [(false, &mut sk), (true, &mut sw)] {
                let old = if omega_eq { &w } else { &k };
                b[0] = 1.0;
                c[0] = 0.0;
                d[0] = old[0];
                for j in 1..jn {
                    let last = j + 1 == jn;
                    let (jm, jp) = (j - 1, if last { j - 1 } else { j + 1 });
                    let (dym, dyp) = (y[j] - y[jm], if last { y[j] - y[jm] } else { y[jp] - y[j] });
                    let h = 0.5 * (dym + dyp);
                    let sigma = |r: usize| {
                        if omega_eq {
                            sst::SIGMA_W2 + f1[r] * (sst::SIGMA_W1 - sst::SIGMA_W2)
                        } else {
                            sst::SIGMA_K2 + f1[r] * (sst::SIGMA_K1 - sst::SIGMA_K2)
                        }
                    };
                    let cp = (nu + 0.5 * (sigma(j) * t[j] + sigma(jp) * t[jp])) / (dyp * h);
                    let cm = (nu + 0.5 * (sigma(j) * t[j] + sigma(jm) * t[jm])) / (dym * h);
                    let s2 = s[j] * s[j];
                    let limit = sst::P_LIMIT * sst::BETA_STAR * w[j];
                    a[j] = -cm;
                    c[j] = -cp;
                    if last {
                        a[j] -= cp;
                        c[j] = 0.0;
                    }
                    b[j] = inv_dt + cp + cm;
                    d[j] = inv_dt * old[j];
                    if omega_eq {
                        let beta = sst::BETA_2 + f1[j] * (sst::BETA_1 - sst::BETA_2);
                        let gamma = sst::GAMMA_2 + f1[j] * (sst::GAMMA_1 - sst::GAMMA_2);
                        let r = if t[j] > 0.0 { k[j] / t[j] } else { w[j] };
                        b[j] += 2.0 * beta * w[j];
                        d[j] += gamma * s2.min(limit * r) + beta * w[j] * w[j];
                        if cross[j] > 0.0 {
                            d[j] += cross[j];
                        } else {
                            b[j] -= cross[j] / w[j];
                        }
                    } else {
                        b[j] += sst::BETA_STAR * w[j];
                        d[j] += (t[j] * s2).min(limit * k[j]);
                    }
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
            }
            residual = 0.0;
            let top = k.iter().cloned().fold(0.0, f64::max);
            for j in 1..jn {
                let (nk, nw) = (k[j] + relax * (sk[j] - k[j]), w[j] + relax * (sw[j] - w[j]));
                residual = residual.max((nk - k[j]).abs() / top).max((nw - w[j]).abs() / w[j]);
                (k[j], w[j]) = (nk, nw);
            }
            if residual < 1e-13 {
                break;
            }
        }
        let (s, nut, ..) = rows(&k, &w);
        let mut u = vec![0.0; jn];
        let mut sum = 0.0;
        for j in 1..jn {
            u[j] = u[j - 1] + 0.5 * (s[j] + s[j - 1]) * (y[j] - y[j - 1]);
            sum += 0.5 * (u[j] + u[j - 1]) * (y[j] - y[j - 1]);
        }
        SstRef { delta, y, u, k, w, nut, ub: sum / delta, residual }
    }

    fn interpolate(&self, v: &[f64], s: f64) -> f64 {
        let yy = s.min(2.0 * self.delta - s).clamp(0.0, self.delta);
        let j = self.y.partition_point(|&p| p < yy).clamp(1, self.y.len() - 1);
        let t = (yy - self.y[j - 1]) / (self.y[j] - self.y[j - 1]);
        v[j - 1] + t * (v[j] - v[j - 1])
    }

    /// Velocity at distance `s` from the lower wall of the full channel `2 delta`.
    fn u_at(&self, s: f64) -> f64 {
        self.interpolate(&self.u, s)
    }

    /// `[k, omega]` of a cell whose centre is at distance `s` from the lower wall: the mean of
    /// `k` over the cell's height and the inverse of the mean of `1 / omega`, as the wall
    /// columns give them (spec 14.5). `omega` goes as the inverse square of the distance at the
    /// wall, and its value at the centre of the first cells is not what a cell holds.
    fn cell_values(&self, s: f64) -> [f64; 2] {
        let d = s.min(2.0 * self.delta - s).clamp(0.0, self.delta);
        let (lo, hi) = ((d - 0.5).max(0.0), (d + 0.5).min(self.delta));
        let n = 64;
        let (mut k, mut iw) = (0.0, 0.0);
        for i in 0..n {
            let yy = lo + (hi - lo) * (i as f64 + 0.5) / n as f64;
            k += self.interpolate(&self.k, yy);
            iw += 1.0 / self.interpolate(&self.w, yy);
        }
        [k / n as f64, n as f64 / iw]
    }

    /// Eddy viscosity at distance `s` from the lower wall.
    fn nut_at(&self, s: f64) -> f64 {
        self.interpolate(&self.nut, s)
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
            (Channel { alpha: 0.0, a: self.a, h: self.h, period }, [1, self.k, 1])
        } else {
            let r = f64::from(self.p * self.p + self.q * self.q).sqrt();
            let alpha = f64::from(self.p).atan2(f64::from(self.q));
            let period = f64::from(self.p * self.q) * self.k as f64 / r;
            (Channel { alpha, a: self.a, h: self.h, period }, [self.q as usize * self.k, self.p as usize * self.k, 1])
        }
    }

    fn label(&self) -> String {
        format!("tan {}/{} a {:.2} H {:.2}", self.p, self.q.max(1), self.a, self.h)
    }
}

/// Walls along the lattice that cut the fraction `f` of their first cell, and walls at four
/// slopes with three offsets each (those of `tests/sa_channel.rs`).
fn geoms(h: f64) -> Vec<ChanGeom> {
    let mut v = Vec::new();
    for f in [0.0f64, 0.25, 0.5, 0.75] {
        let hh = h + (1.0 - 2.0 * f).rem_euclid(1.0);
        let hh = if hh >= h + 1.0 - 1e-12 { hh - 1.0 } else { hh };
        v.push(ChanGeom { p: 0, q: 0, k: (hh + 3.0).ceil() as usize, a: 1.0 + f, h: hh });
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
    /// Every value finite, `k >= 0` and `omega > 0` in every node.
    sound: bool,
    ub_err: f64,
    ub_err_half: f64,
    /// Largest `|u - u_ref| / u_centre`: nodes 2 or more cells from a wall, nearer nodes.
    u_outer: f64,
    u_wall: f64,
    /// Nodes 2 or more cells from a wall: mean and largest size of
    /// `(nu_t - nu_t ref) / max nu_t ref`, and the mean of `k / k_ref - 1`.
    nut_bias: f64,
    nut_err: f64,
    k_bias: f64,
    /// Nodes by class: wall function, cubic, quadratic, upwind.
    classes: [usize; 4],
    /// Area mean of `u_tau^2` of the wall function over the given one.
    shear: f64,
    /// Nodes nearer than 6.5 cells to the lower wall: wall distance, class, `u / u_ref`,
    /// `k / k_ref`, `omega / omega_ref`, `nu_t / nu_t ref`, the strain rate of the node's
    /// gradient over the slope of the reference, `S F2` over that slope.
    near: Vec<[f64; 8]>,
}

fn sst_channel(g: ChanGeom, u_tau: f64, nu: f64, steps: usize, r: &SstRef) -> Outcome {
    let (ch, n) = g.channel();
    let mesh = ch.mesh(n[0] as f64, n[1] as f64, -2.0, 3.0);
    let geo = geometry(&mesh, n, P3, 1, |_| [0.0; 3]);
    let delta = 0.5 * g.h;
    let force = u_tau * u_tau / delta;
    let mut params = Params::<f64>::new(nu, 0.6);
    params.c_wale = 0.0;
    if let Some(s) = std::env::var("LBM_SST_SIGMA").ok().and_then(|v| v.parse().ok()) {
        params.sigma = s;
    }
    let rule = WallRule::WallModel { law: Spalding::default(), y_min: 0.75 };
    let mut sim = WallSim::new(geo, params, FP, rule);
    let t = ch.tangent();
    sim.set_force(lbm_core::force::Force::uniform(t.map(|v| force * v)));
    let across = move |x: [f64; 3]| ch.s(x).min(ch.h);
    sim.set_equilibrium(|x| (0.0, t.map(|v| r.u_at(across(x)) * v)));
    // a channel has no free stream: sustaining terms that are nothing beside its values
    sim.set_sst(Some(MenterSst {
        distance: Box::new(move |x| {
            let s = across(x);
            s.min(ch.h - s).max(0.0)
        }),
        ambient: sst::Ambient { k: 1.0e-12, omega: 1.0e-6, cd_min: 1.0e-30 },
        shield: None,
    }));
    sim.set_sst_values(|x| r.cell_values(across(x)));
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
    let (k, w, nut) = (sim.turbulent_energy(), sim.specific_dissipation(), sim.sst_eddy_viscosity());
    let class = sim.sa_node_classes();
    let walls = sim.node_walls();
    let uc = r.u_at(delta);
    let top = r.nut.iter().cloned().fold(0.0, f64::max);
    let mut out = Outcome { sound: true, ub_err: ub / r.ub - 1.0, ub_err_half: ub_half / r.ub - 1.0, ..Outcome::default() };
    let (mut bias, mut kb, mut weight) = (0.0, 0.0, 0.0);
    let (mut shear, mut area) = (0.0, 0.0);
    for (b, node) in geo.nodes.iter().enumerate() {
        if node.ghost {
            continue;
        }
        out.sound &= mac[b].iter().all(|v| v.is_finite()) && k[b].is_finite() && w[b].is_finite() && k[b] >= 0.0 && w[b] > 0.0;
        let c = usize::from(class[b]);
        if (1..=4).contains(&c) {
            out.classes[c - 1] += 1;
        }
        let s = across(node.centroid);
        let d = s.min(ch.h - s);
        let ut = mac[b][1] * t[0] + mac[b][2] * t[1] + mac[b][3] * t[2];
        let e = ((ut - r.u_at(s)) / uc).abs();
        if d >= 2.0 {
            out.u_outer = out.u_outer.max(e);
            let en = (nut[b] - r.nut_at(s)) / top;
            out.nut_err = out.nut_err.max(en.abs());
            bias += node.volume * en;
            kb += node.volume * (k[b] / r.cell_values(s)[0] - 1.0);
            weight += node.volume;
        } else {
            out.u_wall = out.u_wall.max(e);
        }
        if walls[b].area > 0.0 {
            shear += walls[b].area * walls[b].u_tau * walls[b].u_tau;
            area += walls[b].area;
        }
        if s < 6.5 {
            let ref_slope = (r.u_at(s + 0.01) - r.u_at(s - 0.01)) / 0.02;
            let g = sim.gradient(b).u;
            let (s01, s02, s12) = (g[0][1] + g[1][0], g[0][2] + g[2][0], g[1][2] + g[2][1]);
            let s2 = 2.0 * (g[0][0] * g[0][0] + g[1][1] * g[1][1] + g[2][2] * g[2][2]) + (s01 * s01 + s02 * s02 + s12 * s12);
            let [kr, wr] = r.cell_values(s);
            out.near.push([
                s,
                f64::from(class[b]),
                ut / r.u_at(s),
                k[b] / kr,
                w[b] / wr,
                nut[b] / r.nut_at(s),
                s2.sqrt() / ref_slope,
                sim.sst_limit()[b] / ref_slope,
            ]);
        }
    }
    out.nut_bias = bias / weight;
    out.k_bias = kb / weight;
    out.shear = shear / area / (u_tau * u_tau);
    out
}

#[test]
fn the_channel_reference_has_a_log_layer() {
    let (u_tau, nu) = (0.004, 2.0e-5);
    for delta in [6.0, 12.0] {
        let r = SstRef::new(delta, u_tau, nu);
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
            let b = r.u_at(y) / u_tau - yp.ln() / sst::KAPPA;
            line += &format!(" {yp}: {b:.2}");
            if (100.0..=200.0).contains(&yp) {
                log.push(b);
            }
        }
        println!("{line}");
        for b in log {
            assert!((4.6..=5.8).contains(&b), "log-law intercept {b}");
        }
        assert!(r.residual < 1e-10, "the reference has not converged: {}", r.residual);
        assert!((wall - 1.0).abs() < 2e-3, "wall shear of the reference {wall}");
        // in the log layer k is near u_tau^2 / sqrt(beta*) and nu_t near kappa u_tau y; the
        // stress of the channel has already fallen by y / delta there
        let y = 100.0 * nu / u_tau;
        let ratio = r.nut_at(y) / (sst::KAPPA * u_tau * y);
        let kr = r.interpolate(&r.k, y) * sst::ROOT_BETA_STAR / (u_tau * u_tau);
        println!("  at y+ 100: nu_t / (kappa u_tau y) {ratio:.3}, k sqrt(beta*) / u_tau^2 {kr:.3}");
        // (the slope of the velocity is 15 % above the log law's there: the intercept above
        // still rises with y+)
        assert!((0.7..=1.05).contains(&ratio), "nu_t / (kappa u_tau y) at y+ 100: {ratio}");
        assert!((0.8..=1.05).contains(&kr), "k at y+ 100: {kr}");
    }
}

#[test]
fn the_channel_with_the_model_stays_at_the_reference_for_a_while() {
    let (u_tau, nu) = (0.004, 2.0e-5);
    for i in [0usize, 5, 13] {
        let g = geoms(12.0)[i];
        let r = SstRef::new(0.5 * g.h, u_tau, nu);
        let o = sst_channel(g, u_tau, nu, 600, &r);
        println!(
            "{}: U_b err {:+.4}, classes {:?}, nu_t mean {:+.4} max {:.3}, k mean {:+.4}, shear {:.4}",
            g.label(),
            o.ub_err,
            o.classes,
            o.nut_bias,
            o.nut_err,
            o.k_bias,
            o.shear
        );
        assert!(o.sound);
        assert!(o.ub_err.abs() < 0.02, "bulk velocity after 600 steps: {}", o.ub_err);
    }
}

#[test]
#[ignore = "several minutes; writes runs/wall/sst_channel.txt"]
fn sst_channel_sweep() {
    let mut f = out_file("sst_channel.txt");
    let (u_tau, nu) = (0.004, 2.0e-5);
    let steps: usize = std::env::var("LBM_SST_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(60_000);
    tee(
        &mut f,
        &format!(
            "steady turbulent channel, k-omega SST, wall model (Spalding, y_min 0.75), u_tau = {u_tau} (body force), nu = {nu} (cell size {:.0} wall units); {steps} steps from the wall-resolved solution of the same model",
            u_tau / nu
        ),
    );
    tee(
        &mut f,
        "errors: U_b / U_b(reference) - 1 at the end (and at half the steps); max |u - u_ref| / u_centre 2 or more cells from a wall (outer) and nearer (wall); 2 or more cells from a wall: mean and max size of (nu_t - ref) / max ref, mean of k / k_ref - 1; nodes by class (wall function, cubic, quadratic, upwind); area mean of u_tau^2 over the given one",
    );
    for h in [24.0, 12.0] {
        let list = geoms(h);
        let refs: Vec<SstRef> = list.par_iter().map(|g| SstRef::new(0.5 * g.h, u_tau, nu)).collect();
        let started = std::time::Instant::now();
        let results: Vec<Outcome> = (0..list.len()).into_par_iter().map(|i| sst_channel(list[i], u_tau, nu, steps, &refs[i])).collect();
        tee(
            &mut f,
            &format!(
                "H ~ {h} cells (Re_tau {:.0}), reference U_b+ {:.3}: {} runs in {:.0} s",
                u_tau * 0.5 * h / nu,
                refs[0].ub / u_tau,
                list.len(),
                started.elapsed().as_secs_f64()
            ),
        );
        for (g, o) in list.iter().zip(&results) {
            tee(
                &mut f,
                &format!(
                    "  {:<24} U_b {:+.4} (half {:+.4})  u outer {:.4} wall {:.4}  nu_t mean {:+.4} max {:.3}  k mean {:+.4}  nodes {:>4} {:>5} {:>4} {:>4}  shear {:.4}  sound {}",
                    g.label(),
                    o.ub_err,
                    o.ub_err_half,
                    o.u_outer,
                    o.u_wall,
                    o.nut_bias,
                    o.nut_err,
                    o.k_bias,
                    o.classes[0],
                    o.classes[1],
                    o.classes[2],
                    o.classes[3],
                    o.shear,
                    o.sound
                ),
            );
        }
    }
}

#[test]
#[ignore = "prints the nodes next to the lower wall of one channel; LBM_SST_GEOM (index of the list), LBM_SST_STEPS"]
fn sst_channel_wall_nodes() {
    let (u_tau, nu) = (0.004, 2.0e-5);
    let i: usize = std::env::var("LBM_SST_GEOM").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    let steps: usize = std::env::var("LBM_SST_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(600);
    let g = geoms(12.0)[i];
    let r = SstRef::new(0.5 * g.h, u_tau, nu);
    let mut o = sst_channel(g, u_tau, nu, steps, &r);
    println!("{} after {steps} steps: U_b err {:+.4}, shear {:.4}", g.label(), o.ub_err, o.shear);
    println!("  distance class  u/ref   k/ref   w/ref   nut/ref  S/slope  SF2/slope");
    o.near.sort_by(|a, b| a[0].total_cmp(&b[0]));
    o.near.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-9 && a[1] == b[1]);
    for n in &o.near {
        println!("  {:8.3} {:5.0}  {:6.3}  {:6.3}  {:6.3}  {:6.3}   {:6.3}   {:6.3}", n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7]);
    }
}
