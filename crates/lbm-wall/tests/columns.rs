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
    AxisKind, ColumnFluid, ColumnOptions, Face, SaOuter, SaWallNodes, SpalartAllmaras, Spalding, WallColumns, WallGeometry, WallRule,
    WallSim, sa,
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

struct Case {
    n: f64,
    slope: (u32, u32),
    /// Lattice speed of the stream.
    speed: f64,
    compressible: bool,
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
    ColumnOptions { height: HEIGHT, first: env("COLUMNS_FIRST", 0.2) * nu / (0.04 * speed), grow: env("COLUMNS_GROW", 1.3), free_stream: 3.0 }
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

fn list(key: &str, default: &str) -> Vec<String> {
    std::env::var(key).unwrap_or(default.into()).split(',').map(str::to_owned).collect()
}

fn cases(speed: f64, compressible: bool) -> Vec<Case> {
    let mut out = Vec::new();
    for n in list("COLUMNS_N", "32,64") {
        for s in list("COLUMNS_SLOPES", "0/1,1/2,1/1") {
            let (p, q) = s.split_once('/').expect("a slope p/q");
            let slope = (p.parse().expect("p"), q.parse().expect("q"));
            out.push(Case { n: n.parse().expect("cells"), slope, speed, compressible });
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
        assert!((t / want - 1.0).abs() < 0.01, "D/{} slope {:?}: {t} for {want}", c.n, c.slope);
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
            assert!((t / want - 1.0).abs() < 0.01, "u {speed}, D/{} slope {:?}: {t} for {want}", c.n, c.slope);
        }
    }
}

/// The columns give every cell under them a share of the sites that adds up to one, read the
/// cells the geometry has, and stand on every wall element.
#[test]
fn the_columns_cover_the_walls() {
    let (sim, _, nu) = make(&Case { n: 32.0, slope: (1, 2), speed: 0.15, compressible: false });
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
    let cells = vec![[0.0, speed, 0.0, 0.0, 1.0, 3.0 * nu]; c.cells().len()];
    c.step(&cells);
    let m = 20;
    let t0 = std::time::Instant::now();
    for _ in 0..m {
        c.step(&cells);
    }
    let s = t0.elapsed().as_secs_f64() / m as f64;
    println!("{:.2} us per column and step with {} threads: {:.2} us of one", s * 1e6 / c.sites.len() as f64, rayon::current_num_threads(), s * 1e6 / c.sites.len() as f64 * rayon::current_num_threads() as f64);
}
