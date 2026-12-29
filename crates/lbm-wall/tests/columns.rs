//! The wall columns (`docs/spec/wall_column.md`) on an infinite plate in a stream that starts at
//! once and is then braked by a uniform force: the one-dimensional counterpart of the layer on
//! the rear of a body. Nothing is carried along the stream, so the only things that decide when
//! the fluid at the wall turns back are the wall model, the exchange between the cells and the
//! cell size. Reference: the same turbulence model solved to the wall on stretched rows.
//!
//! The walls are a channel across the cells at a slope (`COLUMNS_SLOPES`, default `0/1,1/2,1/1`)
//! with `COLUMNS_N` cells per length D (default `32,64`).
mod common;
use common::{Channel, geometry, prism};
use lbm_comp::CompParams;
use lbm_ref::Params;
use lbm_wall::sim::comp::CompWallSim;
use lbm_wall::{
    AxisKind, CELL_VALUES, ColumnFluid, ColumnOptions, Face, MenterSst, SaOuter, SaWallNodes, SpalartAllmaras, Spalding, WallColumns,
    WallGeometry, WallRule, WallSim, sa, sst,
};

/// U D / nu.
const RE: f64 = 3.6e6;
/// Braking starts at T1 (D / U) and would stop the stream in TB.
const T1: f64 = 0.5;
const TB: f64 = 1.0;
/// Half height of the channel over D.
const TOP: f64 = 0.06;
const HEIGHT: f64 = 8.0;

/// The layer on its own rows: velocity over U, `nu~` over U D.
struct Rows {
    y: Vec<f64>,
    u: Vec<f64>,
    nt: Vec<f64>,
    nu: f64,
}

fn solve(a: &[f64], b: &mut [f64], c: &[f64], d: &mut [f64]) -> Vec<f64> {
    let m = b.len();
    for j in 1..m {
        let w = a[j] / b[j - 1];
        b[j] -= w * c[j - 1];
        d[j] -= w * d[j - 1];
    }
    let mut x = vec![0.0; m];
    x[m - 1] = d[m - 1] / b[m - 1];
    for j in (0..m - 1).rev() {
        x[j] = (d[j] - c[j] * x[j + 1]) / b[j];
    }
    x
}

impl Rows {
    fn new() -> Self {
        let nu = 1.0 / RE;
        let mut y = vec![0.0, 1.5e-6];
        loop {
            let n = y.len();
            let dy = ((y[n - 1] - y[n - 2]) * 1.04f64).min(TOP / 400.0);
            if y[n - 1] + 1.5 * dy >= TOP {
                break;
            }
            y.push(y[n - 1] + dy);
        }
        y.push(TOP);
        let m = y.len();
        let (mut u, mut nt) = (vec![1.0; m], vec![3.0 * nu; m]);
        u[0] = 0.0;
        nt[0] = 0.0;
        Rows { y, u, nt, nu }
    }

    fn step(&mut self, dt: f64, g: f64) {
        let m = self.y.len();
        let (y, nu) = (&self.y, self.nu);
        let (u0, n0) = (self.u.clone(), self.nt.clone());
        for _ in 0..3 {
            let nut: Vec<f64> = self.nt.iter().map(|&x| sa::eddy_viscosity(x, nu)).collect();
            let (mut a, mut b, mut c, mut d) = (vec![0.0; m], vec![1.0; m], vec![0.0; m], vec![0.0; m]);
            for j in 1..m {
                let dm = y[j] - y[j - 1];
                let dp = if j + 1 < m { y[j + 1] - y[j] } else { dm };
                let h = 0.5 * (dm + dp);
                a[j] = -dt * (nu + 0.5 * (nut[j] + nut[j - 1])) / (dm * h);
                c[j] = if j + 1 < m { -dt * (nu + 0.5 * (nut[j] + nut[j + 1])) / (dp * h) } else { 0.0 };
                b[j] = 1.0 - a[j] - c[j];
                d[j] = u0[j] + dt * g;
            }
            self.u = solve(&a, &mut b, &c, &mut d);
            let (mut a, mut b, mut c, mut d) = (vec![0.0; m], vec![1.0; m], vec![0.0; m], vec![0.0; m]);
            for j in 1..m {
                let dm = y[j] - y[j - 1];
                let up = (j + 1).min(m - 1);
                let dp = if j + 1 < m { y[j + 1] - y[j] } else { dm };
                let h = 0.5 * (dm + dp);
                let om = ((self.u[up] - self.u[j - 1]) / (y[up] - y[j - 1])).abs();
                let x = self.nt[j];
                let kc = |v: f64| (nu + 0.5 * (1.0 - sa::C_B2) * x + 0.5 * (1.0 + sa::C_B2) * v) / sa::SIGMA;
                a[j] = -dt * kc(self.nt[j - 1]) / (dm * h);
                c[j] = if j + 1 < m { -dt * kc(self.nt[j + 1]) / (dp * h) } else { 0.0 };
                let s = sa::wall_vorticity(x, y[j]);
                let st = sa::s_tilde(om, s, x / nu);
                let k = sa::c_w1() * sa::f_w(s, st) * x / (y[j] * y[j]);
                b[j] = 1.0 - a[j] - c[j] + 2.0 * dt * k;
                d[j] = n0[j] + dt * (sa::C_B1 * st * x + k * x);
            }
            let s = solve(&a, &mut b, &c, &mut d);
            for j in 1..m {
                self.nt[j] = s[j].max(0.0);
            }
        }
    }

    /// When the wall stress turns back.
    fn turn(mut self) -> f64 {
        let dt = 1e-4;
        let mut t = 0.0;
        while t < T1 + TB {
            if t > T1 && self.u[1] < 0.0 {
                return t;
            }
            self.step(dt, if t >= T1 { -1.0 / TB } else { 0.0 });
            t += dt;
        }
        f64::NAN
    }
}

// ==================== k-omega SST: begin (turbulence.md 14.9, S-T4)
/// The stream of the layer with the k-omega SST model, over U and D: a turbulence level of 1 %
/// and an eddy viscosity of three times the molecular one, held by the sustaining terms, so
/// that the layer is turbulent soon after its start, as the one of the Spalart-Allmaras model
/// with its stream of `nu~ = 3 nu`.
const SST_STREAM: sst::Ambient = sst::Ambient { k: 1.5e-4, omega: 1.5e-4 * RE / 3.0, cd_min: 1.0e-10 };

/// [`SST_STREAM`] in lattice units: the speed `u` of the stream, `n` cells per D.
fn sst_stream(u: f64, n: f64) -> sst::Ambient {
    let rate = u / n;
    sst::Ambient { k: SST_STREAM.k * u * u, omega: SST_STREAM.omega * rate, cd_min: SST_STREAM.cd_min * rate * rate }
}

/// The layer of the k-omega SST model on its own rows: velocity over U, `k` over U^2, `omega`
/// over U / D.
struct SstRows {
    y: Vec<f64>,
    u: Vec<f64>,
    k: Vec<f64>,
    w: Vec<f64>,
    nu: f64,
}

impl SstRows {
    fn new() -> Self {
        let r = Rows::new();
        let m = r.y.len();
        let (mut k, mut w) = (vec![SST_STREAM.k; m], vec![SST_STREAM.omega; m]);
        k[0] = 0.0;
        w[0] = sst::wall_omega(r.nu, r.y[1]);
        for j in 1..m {
            w[j] = w[j].max(sst::sublayer_omega(r.nu, 1.0 / (r.y[j] * r.y[j])));
        }
        SstRows { y: r.y, u: r.u, k, w, nu: r.nu }
    }

    fn step(&mut self, dt: f64, g: f64) {
        let m = self.y.len();
        let (y, nu) = (&self.y, self.nu);
        let (u0, k0, w0) = (self.u.clone(), self.k.clone(), self.w.clone());
        let slope = |v: &[f64], j: usize| {
            let up = (j + 1).min(m - 1);
            (v[up] - v[j - 1]) / (y[up] - y[j - 1])
        };
        for _ in 0..3 {
            // the model's functions and the eddy viscosity of every row
            let (mut f1, mut cross, mut f2, mut nut) = (vec![1.0; m], vec![0.0; m], vec![1.0; m], vec![0.0; m]);
            for j in 1..m {
                let b = sst::blend(nu, self.k[j], self.w[j], y[j], slope(&self.k, j) * slope(&self.w, j), SST_STREAM.cd_min);
                (f1[j], f2[j], cross[j]) = (b.f1, b.f2, (1.0 - b.f1) * b.cross);
                nut[j] = sst::eddy_viscosity(self.k[j], self.w[j], slope(&self.u, j).abs() * b.f2);
            }
            let lines = |far: &dyn Fn(usize) -> f64, j: usize| {
                let dm = y[j] - y[j - 1];
                let dp = if j + 1 < m { y[j + 1] - y[j] } else { dm };
                let h = 0.5 * (dm + dp);
                let a = -dt * 0.5 * (far(j) + far(j - 1)) / (dm * h);
                let c = if j + 1 < m { -dt * 0.5 * (far(j) + far(j + 1)) / (dp * h) } else { 0.0 };
                (a, c)
            };
            let (mut a, mut b, mut c, mut d) = (vec![0.0; m], vec![1.0; m], vec![0.0; m], vec![0.0; m]);
            for j in 1..m {
                (a[j], c[j]) = lines(&|i| nu + nut[i], j);
                b[j] = 1.0 - a[j] - c[j];
                d[j] = u0[j] + dt * g;
            }
            self.u = solve(&a, &mut b, &c, &mut d);
            let (mut a, mut b, mut c, mut d) = (vec![0.0; m], vec![1.0; m], vec![0.0; m], vec![0.0; m]);
            let (mut a2, mut b2, mut c2, mut d2) = (vec![0.0; m], vec![1.0; m], vec![0.0; m], vec![0.0; m]);
            d2[0] = self.w[0];
            for j in 1..m {
                let (k, w) = (self.k[j], self.w[j]);
                let s2 = slope(&self.u, j).powi(2);
                let r = sst::rate(w, s2.sqrt() * f2[j]);
                let limit = sst::P_LIMIT * sst::BETA_STAR * w;
                (a[j], c[j]) = lines(&|i| nu + (sst::SIGMA_K2 + f1[i] * (sst::SIGMA_K1 - sst::SIGMA_K2)) * nut[i], j);
                b[j] = 1.0 - a[j] - c[j] + dt * sst::BETA_STAR * w;
                d[j] = k0[j] + dt * (k * (s2 / r).min(limit) + sst::BETA_STAR * SST_STREAM.omega * SST_STREAM.k);
                let beta = sst::BETA_2 + f1[j] * (sst::BETA_1 - sst::BETA_2);
                let gamma = sst::GAMMA_2 + f1[j] * (sst::GAMMA_1 - sst::GAMMA_2);
                (a2[j], c2[j]) = lines(&|i| nu + (sst::SIGMA_W2 + f1[i] * (sst::SIGMA_W1 - sst::SIGMA_W2)) * nut[i], j);
                let (give, take) = if cross[j] > 0.0 { (cross[j], 0.0) } else { (0.0, cross[j] / w) };
                b2[j] = 1.0 - a2[j] - c2[j] + dt * (2.0 * beta * w - take);
                d2[j] = w0[j] + dt * (gamma * s2.min(limit * r) + beta * SST_STREAM.omega * SST_STREAM.omega + give + beta * w * w);
            }
            let (k, w) = (solve(&a, &mut b, &c, &mut d), solve(&a2, &mut b2, &c2, &mut d2));
            for j in 1..m {
                self.k[j] = k[j].max(0.0);
                self.w[j] = w[j];
            }
        }
    }

    /// When the wall stress turns back.
    fn turn(mut self) -> f64 {
        let dt = 1e-4;
        let mut t = 0.0;
        while t < T1 + TB {
            if t > T1 && self.u[1] < 0.0 {
                return t;
            }
            self.step(dt, if t >= T1 { -1.0 / TB } else { 0.0 });
            t += dt;
        }
        f64::NAN
    }
}
// ==================== k-omega SST: end

struct Case {
    n: f64,
    slope: (u32, u32),
    /// Lattice speed of the stream.
    speed: f64,
    compressible: bool,
    /// The k-omega SST model in place of the Spalart-Allmaras model.
    sst: bool,
}

fn params(nu: f64) -> Params<f64> {
    let mut p = Params::<f64>::new(nu, 0.6);
    p.c_wale = 0.0;
    p.sigma = 0.98;
    p
}

/// The channel and its reference stepper at the start, the tangent of the walls.
fn make(c: &Case) -> (WallSim, [f64; 3], f64) {
    let h = 2.0 * (TOP * c.n).max(10.0); // room above the columns at few cells
    let (p, q) = c.slope;
    let (ch, n) = if p == 0 {
        let k = (h + 3.0).ceil() as usize;
        (Channel { alpha: 0.0, a: 1.13, h, period: k as f64 }, [1, k, 1])
    } else {
        let r = f64::from(p * p + q * q).sqrt();
        let k = ((h + 2.5) * r / f64::from(p * q)).ceil() as usize;
        let alpha = f64::from(p).atan2(f64::from(q));
        (Channel { alpha, a: 0.13, h, period: f64::from(p * q) * k as f64 / r }, [q as usize * k, p as usize * k, 1])
    };
    let geo = geometry(&ch.mesh(n[0] as f64, n[1] as f64, -2.0, 3.0), n, [AxisKind::Periodic; 3], 1, |_| [0.0; 3]);
    let nu = c.speed * c.n / RE;
    let rule = WallRule::WallModel { law: Spalding::default(), y_min: 0.75 };
    let mut sim = WallSim::new(geo, params(nu), [[Face::Periodic; 2]; 3], rule);
    let t = ch.tangent();
    sim.set_equilibrium(|_| (0.0, t.map(|v| c.speed * v)));
    if c.sst {
        sim.set_sst(Some(MenterSst {
            distance: Box::new(move |x| {
                let s = ch.s(x).min(ch.h);
                s.min(ch.h - s).max(0.0)
            }),
            ambient: sst_stream(c.speed, c.n),
            shield: None,
        }));
        return (sim, t, nu);
    }
    sim.set_spalart_allmaras(Some(SpalartAllmaras {
        distance: Box::new(move |x| {
            let s = ch.s(x).min(ch.h);
            s.min(ch.h - s).max(0.0)
        }),
        free_stream: 3.0,
        outer: SaOuter::Rans,
        wall_nodes: SaWallNodes::Solved { model_eddy: false },
    }));
    sim.set_nu_tilde(move |_| 3.0 * nu);
    (sim, t, nu)
}

fn options(nu: f64, speed: f64) -> ColumnOptions {
    let env = |k: &str, d: f64| std::env::var(k).map_or(d, |v| v.parse().expect("a number"));
    // the first row at y+ = 0.2 for a friction velocity of 4 % of the stream
    let first = env("COLUMNS_FIRST", 0.2) * nu / (0.04 * speed);
    ColumnOptions { height: HEIGHT, first, grow: env("COLUMNS_GROW", 1.3), free_stream: 3.0, sst: None }
}

/// Wall stress along `t`, mean over the walls.
fn stress(c: &WallColumns, t: &[f64; 3]) -> f64 {
    let (mut s, mut a) = (0.0, 0.0);
    for (i, q) in c.sites.iter().enumerate() {
        let w = c.tau(i);
        s += q.cell * (0..3).map(|k| (w[0] * q.t[0][k] + w[1] * q.t[1][k]) * t[k]).sum::<f64>();
        a += q.cell;
    }
    s / a
}

/// When the wall stress turns back, and the stress over the dynamic pressure at T1.
fn run(c: &Case) -> (f64, f64) {
    let (mut sim, t, nu) = make(c);
    let dt = c.speed / c.n;
    let options = |nu: f64, speed: f64| ColumnOptions { sst: c.sst.then(|| sst_stream(speed, c.n)), ..options(nu, speed) };
    let force = |now: f64| lbm_core::force::Force::uniform(t.map(|v| if now >= T1 { -c.speed / TB * dt * v } else { 0.0 }));
    let mut at = f64::NAN;
    let mut k = 0usize;
    let mut look = |now: f64, c: &Case, s: f64| -> bool {
        if now < T1 + dt {
            at = 2.0 * s / (c.speed * c.speed);
        }
        now > T1 && s < 0.0
    };
    if !c.compressible {
        let opt = options(nu, c.speed);
        sim.set_columns(Some(WallColumns::new(sim.geometry(), ColumnFluid::Incompressible(nu), opt)));
        loop {
            let now = k as f64 * dt;
            sim.set_force(force(now));
            sim.run(1);
            if look(now, c, stress(sim.columns().expect("columns"), &t)) || now > T1 + TB {
                return (now, at);
            }
            k += 1;
        }
    }
    let par = CompParams { base: params(nu), ..CompParams::air(nu, 0.6) };
    let opt = options(nu, c.speed);
    let columns = WallColumns::new(sim.geometry(), ColumnFluid::Compressible(par), opt);
    let mut sim = CompWallSim::new(sim, par);
    sim.set_state(|_| (1.0, t.map(|v| c.speed * v), 1.0));
    sim.set_columns(Some(columns));
    loop {
        let now = k as f64 * dt;
        sim.set_force(force(now));
        sim.step();
        if look(now, c, stress(sim.wall_sim().columns().expect("columns"), &t)) || now > T1 + TB {
            return (now, at);
        }
        k += 1;
    }
}

/// How far the time at which the wall stress turns may lie from that of the layer on its own
/// rows. The rows over the layer hold the velocity of the cells (`docs/spec/wall_column.md` 3.9),
/// and the cells at the edge of the layer hold means over three cells: the stress turns up to
/// 1.8 % later (D/32 to D/128, the three slopes, both models). Rows that keep their own equation
/// over the layer turn within 0.4 %, but do not follow the cells across a shock.
const TURN: f64 = 0.02;

fn list(key: &str, default: &str) -> Vec<String> {
    std::env::var(key).unwrap_or(default.into()).split(',').map(str::to_owned).collect()
}

fn cases(speed: f64, compressible: bool) -> Vec<Case> {
    let mut out = Vec::new();
    for n in list("COLUMNS_N", "32,64") {
        for s in list("COLUMNS_SLOPES", "0/1,1/2,1/1") {
            let (p, q) = s.split_once('/').expect("a slope p/q");
            let slope = (p.parse().expect("p"), q.parse().expect("q"));
            out.push(Case { n: n.parse().expect("cells"), slope, speed, compressible, sst: false });
        }
    }
    out
}

/// The wall stress turns back when that of the layer on its own rows does, whatever the cell
/// size and the slope of the walls.
#[test]
fn the_wall_stress_turns_with_the_layer() {
    let want = Rows::new().turn();
    for c in cases(0.15, false) {
        let (t, cf) = run(&c);
        println!("D/{} slope {}/{}: turns at {t:.3} (layer {want:.3}), cf at {T1} {cf:.5}", c.n, c.slope.0, c.slope.1);
        assert!((t / want - 1.0).abs() < TURN, "D/{} slope {:?}: {t} for {want}", c.n, c.slope);
    }
}

/// The same with the compressible stepper at Mach 0.22 and 0.59 (where the time at which the
/// stress turns hardly depends on the Mach number).
#[test]
fn the_compressible_stepper_turns_with_the_layer() {
    let want = Rows::new().turn();
    for speed in list("COLUMNS_U", "0.15,0.4") {
        for c in cases(speed.parse().expect("a speed"), true) {
            let (t, cf) = run(&c);
            println!("compressible, u {speed}, D/{} slope {}/{}: turns at {t:.3} (layer {want:.3}), cf at {T1} {cf:.5}", c.n, c.slope.0, c.slope.1);
            assert!((t / want - 1.0).abs() < TURN, "u {speed}, D/{} slope {:?}: {t} for {want}", c.n, c.slope);
        }
    }
}

// ==================== k-omega SST: begin (turbulence.md 14.9, S-T4)
/// With the k-omega SST model in the cells and in the columns the wall stress turns back when
/// that of the model's layer on its own rows does.
#[test]
fn the_wall_stress_turns_with_the_layer_of_the_sst_model() {
    let want = SstRows::new().turn();
    for c in cases(0.15, false) {
        let c = Case { sst: true, ..c };
        let (t, cf) = run(&c);
        println!("k-omega SST, D/{} slope {}/{}: turns at {t:.3} (layer {want:.3}), cf at {T1} {cf:.5}", c.n, c.slope.0, c.slope.1);
        assert!((t / want - 1.0).abs() < TURN, "D/{} slope {:?}: {t} for {want}", c.n, c.slope);
    }
}

/// The same with the compressible stepper.
#[test]
fn the_compressible_stepper_turns_with_the_layer_of_the_sst_model() {
    let want = SstRows::new().turn();
    for speed in list("COLUMNS_U", "0.15,0.4") {
        for c in cases(speed.parse().expect("a speed"), true) {
            let c = Case { sst: true, ..c };
            let (t, cf) = run(&c);
            let (n, (p, q)) = (c.n, c.slope);
            println!("k-omega SST, compressible, u {speed}, D/{n} slope {p}/{q}: turns at {t:.3} (layer {want:.3}), cf at {T1} {cf:.5}");
            assert!((t / want - 1.0).abs() < TURN, "u {speed}, D/{} slope {:?}: {t} for {want}", c.n, c.slope);
        }
    }
}

/// From rest (turbulence.md 14.5): a wall without friction has `y+ < 2.5` on every row, and
/// the viscous sublayer's `omega` falls below the stream's with `1 / y^2`. The rows hold it
/// only where it is above the top's: while a force starts the stream, no row falls far below
/// the stream's `omega`, and the rows next to the wall keep the sublayer's.
#[test]
fn the_rows_of_the_sst_model_keep_the_omega_of_the_stream_from_rest() {
    let c = Case { n: 32.0, slope: (1, 2), speed: 0.15, compressible: false, sst: true };
    let (mut sim, t, nu) = make(&c);
    sim.set_equilibrium(|_| (0.0, [0.0; 3]));
    let stream = sst_stream(c.speed, c.n);
    let opt = ColumnOptions { sst: Some(stream), ..options(nu, c.speed) };
    sim.set_columns(Some(WallColumns::new(sim.geometry(), ColumnFluid::Incompressible(nu), opt)));
    sim.set_force(lbm_core::force::Force::uniform(t.map(|v| c.speed / 400.0 * v)));
    let (mut least, mut wall) = (f64::INFINITY, f64::INFINITY);
    for _ in 0..24 {
        sim.run(1);
        let col = sim.columns().expect("columns");
        let (n, y) = (col.rows(), &col.y);
        for b in col.state().chunks_exact(4 * n) {
            for k in 1..n - 1 {
                least = least.min(b[3 * n + k] / stream.omega);
            }
            wall = wall.min(b[3 * n + 1] / sst::sublayer_omega(nu, 1.0 / (y[1] * y[1])));
        }
    }
    println!("from rest: the least omega of a row {least:.4} of the stream's, of the first row {wall:.6} of the sublayer's");
    assert!(least > 0.5, "a row with {least} of the stream's omega");
    assert!((wall - 1.0).abs() < 1e-12, "the first row has {wall} of the sublayer's omega");
}
// ==================== k-omega SST: end

// ==================== k-omega SST: begin (turbulence.md 14.6)
/// The state of columns of the Spalart-Allmaras model continues in columns of the k-omega SST
/// model on the same mesh (turbulence.md 14.6): the velocity of the rows stays; the wall has no
/// `k` and Menter's `omega`; a row has `omega` not below the stream's, the viscous sublayer's
/// and its shear over `sqrt(beta*)`, and `k` not below the stream's; where its `k` is above the
/// stream's, `k / omega` is `nu~ f_v1` of the row. The columns take the state.
#[test]
fn a_state_of_the_spalart_allmaras_model_continues_with_the_sst_model() {
    let case = Case { n: 32.0, slope: (1, 2), speed: 0.15, compressible: false, sst: false };
    let (mut sim, _, nu) = make(&case);
    sim.set_columns(Some(WallColumns::new(sim.geometry(), ColumnFluid::Incompressible(nu), options(nu, case.speed))));
    sim.run(100);
    let from = sim.columns().expect("columns");
    let stream = sst_stream(case.speed, case.n);
    let opt = ColumnOptions { sst: Some(stream), ..options(nu, case.speed) };
    let mut to = WallColumns::new(sim.geometry(), ColumnFluid::Incompressible(nu), opt);
    assert_eq!(from.state().len(), to.state_len_nu_tilde());
    let made = to.sst_state_from_nu_tilde(from.state()).expect("a state of the same mesh");
    assert_eq!(made.len(), to.state().len());
    let (n, y) = (to.y.len(), to.y.clone());
    let (mut by_shear, mut turbulent, mut worst) = (0usize, 0usize, 0f64);
    for s in 0..to.sites.len() {
        let (a, b) = (&from.state()[3 * n * s..3 * n * (s + 1)], &made[4 * n * s..4 * n * (s + 1)]);
        assert_eq!(a[..2 * n], b[..2 * n], "site {s}: the velocity of the rows");
        assert_eq!((b[2 * n], b[3 * n]), (0.0, sst::wall_omega(nu, y[1])), "site {s}: the wall");
        for k in 1..n {
            let (nt, tk, w) = (a[2 * n + k], b[2 * n + k], b[3 * n + k]);
            let sub = sst::sublayer_omega(nu, 1.0 / (y[k] * y[k]));
            let held = tk >= stream.k && w >= stream.omega && w >= sub * (1.0 - 1e-12) && w.is_finite();
            assert!(held, "site {s} row {k}: k {tk:e}, omega {w:e}");
            by_shear += usize::from(w > stream.omega && w > sub * (1.0 + 1e-12));
            if tk > stream.k {
                turbulent += 1;
                let nut = sa::eddy_viscosity(nt, nu);
                worst = worst.max((tk / w / nut - 1.0).abs());
            }
        }
    }
    println!(
        "{} columns of {n} rows after 100 steps: omega from the shear in {by_shear} rows, k above the stream's in {turbulent}; \
         k / omega within {worst:.1e} of nu~ f_v1",
        to.sites.len()
    );
    assert!(by_shear > 0 && turbulent > 0 && worst < 1e-12);
    to.set_state(&made, true).expect("the state of the mesh");
    assert!(to.sst_state_from_nu_tilde(&made).is_err(), "a state of another length");
    assert!(from.sst_state_from_nu_tilde(from.state()).is_err(), "columns of the Spalart-Allmaras model");
}
// ==================== k-omega SST: end

/// The columns give every cell under them a share of the sites that adds up to one, read the
/// cells the geometry has, and stand on every wall element.
#[test]
fn the_columns_cover_the_walls() {
    let (sim, _, nu) = make(&Case { n: 32.0, slope: (1, 2), speed: 0.15, compressible: false, sst: false });
    let geo: &WallGeometry = sim.geometry();
    let c = WallColumns::new(geo, ColumnFluid::Incompressible(nu), options(nu, 0.15));
    assert_eq!(c.skipped, 0);
    assert_eq!(c.sites.len(), geo.surfels.len());
    let area: f64 = c.sites.iter().map(|s| s.cell).sum();
    let walls: f64 = geo.surfels.iter().map(|s| s.area).sum();
    assert!((area / walls - 1.0).abs() < 1e-6, "Voronoi cells {area}, walls {walls}");
    let near = geo.nodes.iter().filter(|n| !n.ghost && n.wall_area > 0.0).count();
    assert!(c.stress().len() >= near);
    assert!(c.cells()[..c.n_under()].iter().all(|q| q.node != u32::MAX));
}

/// The wall ends at the sharp edge of a wedge. No column stands nearer to the edge than its height,
/// wherever the edge lies in its cell: the last elements of the two faces stay apart at some places
/// and share an element at others. The columns before that stand on one of the two faces.
#[test]
fn no_column_stands_at_a_sharp_end() {
    let (len, angle) = (50.0, 10.0f64.to_radians());
    let half = len * angle.tan();
    let axes = [AxisKind::Open, AxisKind::Open, AxisKind::Periodic];
    let nu = 0.1 * 1000.0 / RE;
    let (mut merged, mut apart) = (0, 0);
    for (x, y) in (0..16).map(|i| (0.03 + 0.25 * (i % 4) as f64, 0.03 + 0.25 * (i / 4) as f64)) {
        let tip = [60.0 + x, 24.0 + y];
        let poly = [(tip[0] - len, tip[1] - half), (tip[0], tip[1]), (tip[0] - len, tip[1] + half)];
        let geo = geometry(&prism(&poly, -2.0, 6.0), [96, 48, 4], axes, 4, |_| [0.0; 3]);
        let c = WallColumns::new(&geo, ColumnFluid::Incompressible(nu), options(nu, 0.1));
        let shared = |i: u32| {
            let v = &geo.nodes[geo.surfels[i as usize].node as usize];
            v.wall_vector.iter().map(|x| x * x).sum::<f64>().sqrt() <= 0.5 * v.wall_area
        };
        match (0..geo.surfels.len() as u32).any(shared) {
            true => merged += 1,
            false => apart += 1,
        }
        let mut last = [0.0f64; 2];
        for s in c.sites.iter().filter(|s| s.x[0] > tip[0] - 30.0) {
            assert!(!shared(s.surfel));
            let d = (tip[0] - s.x[0]).hypot(tip[1] - s.x[1]);
            assert!(d >= HEIGHT - 0.1, "tip {tip:?}: a column {d:.2} cells from the edge");
            let side = usize::from(s.n[1] > 0.0);
            let face = [angle.sin(), if side == 1 { angle.cos() } else { -angle.cos() }];
            assert!(s.n[0] * face[0] + s.n[1] * face[1] > 0.999, "tip {tip:?}: normal {:?}", s.n);
            last[side] = last[side].max(s.x[0]);
        }
        assert!(last.iter().all(|x| tip[0] - x < HEIGHT + 5.0), "tip {tip:?}: the columns end at {last:?}");
    }
    println!("{merged} edges with a shared element, {apart} without");
    assert!(merged > 0 && apart > 0);
}

/// The rows of a column are those of a thin layer on a wall that bends little over its reach
/// (`docs/spec/wall_column.md` 3.8): no column stands where the wall turns by more than a third
/// of a radian within nine cells. A cylinder of 12 cells radius turns 44 degrees there and has
/// none, one of 40 cells turns 13 degrees and has them all. On a slab with a round nose of 6
/// cells the columns begin where the nose is out of their reach, on both faces.
#[test]
fn no_column_stands_where_the_wall_turns_within_its_reach() {
    let axes = [AxisKind::Open, AxisKind::Open, AxisKind::Periodic];
    let nu = 0.1 * 1000.0 / RE;
    let arc = |c: [f64; 2], r: f64, from: f64, to: f64, n: usize| -> Vec<(f64, f64)> {
        (0..n).map(|i| from + (to - from) * i as f64 / n as f64).map(|a| (c[0] + r * a.cos(), c[1] + r * a.sin())).collect()
    };
    let walls = |geo: &WallGeometry| geo.surfels.iter().filter(|s| s.area > 0.0).count();
    let tau = std::f64::consts::TAU;
    let geo = geometry(&prism(&arc([32.137, 31.927], 12.0, 0.0, tau, 360), -2.0, 6.0), [64, 64, 4], axes, 1, |_| [0.0; 3]);
    let c = WallColumns::new(&geo, ColumnFluid::Incompressible(nu), options(nu, 0.1));
    assert_eq!((c.sites.len(), c.skipped), (0, walls(&geo)));
    let geo = geometry(&prism(&arc([64.137, 63.927], 40.0, 0.0, tau, 720), -2.0, 6.0), [128, 128, 4], axes, 1, |_| [0.0; 3]);
    let c = WallColumns::new(&geo, ColumnFluid::Incompressible(nu), options(nu, 0.1));
    assert_eq!((c.sites.len(), c.skipped), (walls(&geo), 0));
    // the slab goes on beyond the open face of the box
    let (x0, mid, r) = (40.137, 23.927, 6.0);
    let mut poly = arc([x0, mid], r, 0.25 * tau, 0.75 * tau, 180);
    poly.extend([(x0, mid - r), (150.0, mid - r), (150.0, mid + r)]);
    let geo = geometry(&prism(&poly, -2.0, 6.0), [128, 48, 4], axes, 1, |_| [0.0; 3]);
    let c = WallColumns::new(&geo, ColumnFluid::Incompressible(nu), options(nu, 0.1));
    // the last element of the nose that is turned by a third of a radian from a face, and the
    // nine cells from it
    let reach = x0 - r * (1.0f64 / 3.0).sin() + ((HEIGHT + 1.0).powi(2) - (r * (1.0 - (1.0f64 / 3.0).cos())).powi(2)).sqrt();
    for upper in [false, true] {
        let first = c.sites.iter().filter(|s| (s.n[1] > 0.0) == upper).map(|s| s.x[0]).fold(f64::INFINITY, f64::min);
        assert!((first - reach).abs() < 1.0, "the columns begin at {first:.2}, the nose is out of reach from {reach:.2}");
        let (with, all) = (
            c.sites.iter().filter(|s| (s.n[1] > 0.0) == upper && s.x[0] > reach + 1.0).count(),
            geo.surfels.iter().filter(|s| s.area > 0.0 && (s.normal[1] > 0.0) == upper && s.centroid[0] > reach + 1.0).count(),
        );
        assert_eq!(with, all, "behind the nose every element has its column");
    }
}

/// The columns end before a sharp edge (`docs/spec/wall_column.md` 3.7) and where the wall turns
/// (3.8). A cell past the last column has sites on one side only: its shares do not reproduce
/// linear functions, and half of the gradient of the last site would carry the values of that
/// site beyond the sites. Such a cell takes the mean of the columns alone (4.2).
///
/// The exchange by itself, on a fluid that does nothing else: the cells under the columns hold a
/// velocity along the span of 1e-9, different from cell to cell and the same at every z. Each
/// round the columns take a step from the cells and the cells add what the columns give back.
/// With the half gradient at every cell that velocity grew where the columns end, with rows of
/// the layer and with rows over it: by 0.3 to 2.3 % a round before the sharp edge of the wedge
/// and by 0.6 to 1.3 % behind the round nose of the slab. Both bodies go on beyond the open face
/// of the box.
#[test]
fn the_exchange_alone_does_not_grow_where_the_columns_end() {
    const ROUNDS: usize = 400;
    // growth of the largest velocity along the span per round, over the second half of the rounds
    const MOST: f64 = 1.001;
    let axes = [AxisKind::Open, AxisKind::Open, AxisKind::Periodic];
    let nu = 0.1 * 1000.0 / RE;
    let angle = 10.0f64.to_radians();
    let wedge = |x: f64, y: f64| -> Vec<(f64, f64)> {
        let (tip, len) = ([60.0 + x, 24.0 + y], 100.0);
        vec![(tip[0] - len, tip[1] - len * angle.tan()), (tip[0], tip[1]), (tip[0] - len, tip[1] + len * angle.tan())]
    };
    let (x0, mid, r) = (40.137, 23.927, 6.0);
    let tau = std::f64::consts::TAU;
    let mut slab: Vec<(f64, f64)> =
        (0..180).map(|i| (0.25 + i as f64 / 360.0) * tau).map(|a| (x0 + r * a.cos(), mid + r * a.sin())).collect();
    slab.extend([(x0, mid - r), (150.0, mid - r), (150.0, mid + r)]);
    // the body, the cells of the box, sub-cells per cell
    let mut bodies: Vec<_> = [(0.03, 0.03), (0.28, 0.53), (0.53, 0.28), (0.78, 0.78)]
        .iter()
        .map(|&(x, y)| (format!("wedge, edge at ({:.2}, {:.2})", 60.0 + x, 24.0 + y), wedge(x, y), [96usize, 48, 4], 4u32))
        .collect();
    bodies.push(("slab with a round nose".to_string(), slab, [128, 48, 4], 1));
    // a number in -1..1 of a place in the plane
    let noise = |x: i32, y: i32| -> f64 {
        let mut h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        h ^= h >> 29;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 32;
        (h % 2_000_001) as f64 / 1.0e6 - 1.0
    };
    let mut worst = 0.0f64;
    for (name, poly, dims, sub) in &bodies {
        let geo = geometry(&prism(poly, -2.0, 6.0), *dims, axes, *sub, |_| [0.0; 3]);
        // distance from the faces of the body
        let off = |p: [f64; 3]| -> f64 {
            (0..poly.len())
                .map(|i| {
                    let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
                    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
                    let t = (((p[0] - a.0) * dx + (p[1] - a.1) * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
                    (p[0] - a.0 - t * dx).hypot(p[1] - a.1 - t * dy)
                })
                .fold(f64::INFINITY, f64::min)
        };
        // a fluid at rest whose pressure falls towards the wall: every row is of the layer (4.2).
        // A stream along x at uniform pressure: the rows over the first cell are over the layer
        for stream in [0.0, 0.05] {
            let mut c = WallColumns::new(&geo, ColumnFluid::Incompressible(nu), options(nu, 0.1));
            let cells = c.cells().to_vec();
            let n = c.n_under();
            let mut values = vec![[0.0f64; CELL_VALUES]; cells.len()];
            for (v, q) in values.iter_mut().zip(&cells) {
                let p = if q.node != u32::MAX { geo.nodes[q.node as usize].centroid } else { q.cell.map(|v| v as f64 + 0.5) };
                let drho = if stream == 0.0 { -1.0e-3 * (HEIGHT + 1.0 - off(p)).max(0.0) } else { 0.0 };
                // rho', the velocity, theta (not read without a gas), nu~
                *v = [drho, stream, 0.0, 1.0e-9 * noise(q.cell[0], q.cell[1]), 0.0, 3.0 * nu, 0.0];
            }
            let most = |v: &[[f64; CELL_VALUES]]| v[..n].iter().map(|v| v[3].abs()).fold(0.0, f64::max);
            let mut half = 0.0;
            for round in 1..=ROUNDS {
                if c.step(&values) {
                    for (v, b) in values[..n].iter_mut().zip(c.back()) {
                        for a in 0..3 {
                            v[1 + a] += b[a];
                        }
                    }
                }
                if round == ROUNDS / 2 {
                    half = most(&values);
                }
            }
            let end = most(&values);
            let rate = (end / half).powf(2.0 / ROUNDS as f64);
            println!(
                "{name}, stream {stream}: {} columns ({} elements without), largest |w| {half:.3e} after {} rounds, {end:.3e} after \
                 {ROUNDS}: x{rate:.5} a round (below {MOST})",
                c.sites.len(),
                c.skipped,
                ROUNDS / 2
            );
            assert!(end.is_finite() && half > 0.0, "{name}, stream {stream}: {half} and {end}");
            worst = worst.max(rate);
        }
    }
    assert!(worst < MOST, "the exchange alone grows by x{worst:.5} a round (below {MOST})");
}

/// Time of a step of the columns per wall element, on a plate of 128 x 128 cells.
#[test]
#[ignore]
fn time_per_column() {
    let (n, speed) = ([128, 40, 128], 0.4);
    let ch = Channel { alpha: 0.0, a: 1.13, h: 37.0, period: 40.0 };
    let geo = geometry(&ch.mesh(128.0, 40.0, -2.0, 130.0), n, [AxisKind::Periodic; 3], 1, |_| [0.0; 3]);
    let nu = 1e-5;
    let par = CompParams { base: params(nu), ..CompParams::air(nu, 0.6) };
    let t0 = std::time::Instant::now();
    let mut c = WallColumns::new(&geo, ColumnFluid::Compressible(par), options(nu, speed));
    println!("{} columns, {} rows, {} cells ({} under), {:.1} MB, made in {:.2} s", c.sites.len(), c.rows(), c.cells().len(), c.n_under(), c.bytes() as f64 * 1e-6, t0.elapsed().as_secs_f64());
    let cells = vec![[0.0, speed, 0.0, 0.0, 1.0, 3.0 * nu, 0.0]; c.cells().len()];
    c.step(&cells);
    let m = 20;
    let t0 = std::time::Instant::now();
    for _ in 0..m {
        c.step(&cells);
    }
    let s = t0.elapsed().as_secs_f64() / m as f64;
    println!("{:.2} us per column and step with {} threads: {:.2} us of one", s * 1e6 / c.sites.len() as f64, rayon::current_num_threads(), s * 1e6 / c.sites.len() as f64 * rayon::current_num_threads() as f64);
}
