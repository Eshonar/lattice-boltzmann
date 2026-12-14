//! Experiments for the open choices of the wall model (`docs/handoff_2026-12-07.md` 2, B):
//! the quality threshold of the wall-model groups, the sampling height `y_min`, the eddy
//! viscosity of wall-model nodes when WALE is on, and the wall blend `sigma_w` on wall-model
//! nodes. Every experiment is `#[ignore]` and writes to `runs/wall_choices/`.
//!
//! Run one at a time, for example
//! `cargo test -p lbm-wall --release --test wall_choices -- --ignored --exact rans_channel_sweep --nocapture`.

mod common;

use common::{Channel, ColumnStress, geometry, plate_sim, prism, tee};
use lbm_geom::{FluidSide, GridFrame, Surface, SurfaceOptions, vec3};
use lbm_ref::{Params, equilibrium};
use lbm_stab::WallBlendRule;
use lbm_wall::{
    AxisKind, Face, MixingLength, Spalding, WallModelVariant, WallNodeEddy, WallRule, WallSim,
};
use rayon::prelude::*;
use std::sync::Mutex;

const KAPPA: f64 = 0.41;
const P3: [AxisKind; 3] = [AxisKind::Periodic; 3];
const FP: [[Face; 2]; 3] = [[Face::Periodic; 2]; 3];

/// Opens `runs/wall_choices/<name>`.
fn out(name: &str) -> std::fs::File {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/wall_choices");
    std::fs::create_dir_all(dir).expect("create runs/wall_choices");
    std::fs::File::create(format!("{dir}/{name}")).expect("create output file")
}

/// `LBM_VAR`: `g` group-exact, `n` normal-fixed, `l` no lambda, `m` the system with `M`,
/// `G` one lambda for all walls, `e` even equilibrium in `P~`, `F` mass as pair fluxes,
/// `T` tangential `g` on nodes without a wall of their own, `U` `g = 0` on nodes without a
/// wall of their own or a neighbour's to borrow, `S` wall elements (for example `lmeF`).
fn variant_from_env() -> WallModelVariant {
    let v = std::env::var("LBM_VAR").unwrap_or_default();
    WallModelVariant {
        group_exact: v.contains('g'),
        normal_fixed: v.contains('n'),
        no_lambda: v.contains('l'),
        normal_min: std::env::var("LBM_NMIN")
            .ok()
            .and_then(|x| x.parse().ok())
            .unwrap_or(0.0),
        full_m: v.contains('m'),
        lambda_global: v.contains('G'),
        even_eq: v.contains('e'),
        flux_mass: v.contains('F'),
        g_tangent_wallless: v.contains('T'),
        g_zero_unanchored: v.contains('U'),
        phi_capacity: v.contains('C'),
        x_seen: v.contains('X'),
        surfel: v.contains('S'),
    }
}

/// The wall-model reflection of the spec before 2026-12-07 (a mass-neutral term per node,
/// groups at `MIN_QUALITY`), with which the earlier experiments of this file were run; the
/// default of a wall-model `WallSim` is now `WallModelVariant::SURFEL` (before 2026-12-08
/// `WallModelVariant::SPEC`) without groups.
fn previous_reflection(sim: &mut WallSim) {
    sim.set_wall_model_variant(WallModelVariant::default());
    sim.set_min_quality(lbm_wall::MIN_QUALITY);
    sim.set_wall_node_eddy(WallNodeEddy::Subgrid);
}

fn wm(y_min: f64) -> WallRule {
    WallRule::WallModel {
        law: Spalding::default(),
        y_min,
    }
}

/// Threshold curve of `docs/reports/stability.md` 11.3 with margin 0.03 and `u_ref = 0.35`.
fn blend_rule() -> WallBlendRule {
    WallBlendRule::new(
        &[(0.0, 0.90), (0.02, 0.88), (0.05, 0.85), (0.10, 0.77), (0.15, 0.72)],
        0.03,
        0.35,
    )
}

// ---------------------------------------------------------------------------------------
// Steady turbulent channel with a mixing-length model (RANS stand-in), walls inclined to the
// lattice, against the same model solved to the wall.
// ---------------------------------------------------------------------------------------

/// Mixing length at wall distance `y` in a channel of half width `delta`: Nikuradse's
/// formula scaled to slope `KAPPA` at the wall, with van Driest damping `A+`.
fn mixing_length(y: f64, delta: f64, u_tau: f64, nu: f64, a_plus: f64) -> f64 {
    let eta = (y / delta).clamp(0.0, 1.0);
    let e = 1.0 - eta;
    let ln = delta * (0.14 - 0.08 * e * e - 0.06 * e * e * e * e) * (KAPPA / 0.4);
    let d = 1.0 - (-(y.max(0.0) * u_tau / nu) / a_plus).exp();
    ln * d
}

/// Slope `du/dy` where the total stress is `tau` and the mixing length `l`.
fn slope(tau: f64, l: f64, nu: f64) -> f64 {
    2.0 * tau / (nu + (nu * nu + 4.0 * l * l * tau.abs()).sqrt())
}

/// Log-law intercept of the van Driest inner layer with constant `A+` (wall units).
fn intercept(a_plus: f64) -> f64 {
    let (dy, yend) = (0.002, 3000.0);
    let n = (yend / dy) as usize;
    let mut u = 0.0;
    for i in 0..n {
        let y = (i as f64 + 0.5) * dy;
        let l = KAPPA * y * (1.0 - (-y / a_plus).exp());
        u += dy * slope(1.0, l, 1.0);
    }
    u - yend.ln() / KAPPA
}

/// `A+` whose inner layer has the intercept of the wall function (5.2).
fn a_plus_for_intercept(b: f64) -> f64 {
    let (mut lo, mut hi) = (15.0, 40.0);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        // a larger A+ damps more: larger intercept
        if intercept(mid) > b {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Wall-resolved solution of the channel: `u(y)` on a fine grid of the half channel.
struct RansRef {
    delta: f64,
    dy: f64,
    u: Vec<f64>,
    ub: f64,
}

impl RansRef {
    fn new(delta: f64, u_tau: f64, nu: f64, a_plus: f64) -> Self {
        let n = 200_000;
        let dy = delta / n as f64;
        let mut u = vec![0.0; n + 1];
        for i in 0..n {
            let y = (i as f64 + 0.5) * dy;
            let tau = u_tau * u_tau * (1.0 - y / delta);
            u[i + 1] = u[i] + dy * slope(tau, mixing_length(y, delta, u_tau, nu, a_plus), nu);
        }
        let mut s = 0.5 * (u[0] + u[n]);
        for v in &u[1..n] {
            s += v;
        }
        let ub = s / n as f64;
        RansRef { delta, dy, u, ub }
    }
    /// Velocity at distance `s` from the lower wall of the full channel `2 delta`.
    fn at(&self, s: f64) -> f64 {
        let y = s.min(2.0 * self.delta - s).clamp(0.0, self.delta);
        let x = y / self.dy;
        let i = (x.floor() as usize).min(self.u.len() - 2);
        let t = x - i as f64;
        self.u[i] + t * (self.u[i + 1] - self.u[i])
    }
}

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
        format!("tan {}/{} a {:.2} H {:.2}", self.p, self.q.max(1), self.a, self.h)
    }
}

struct RansResult {
    ub_err: f64,
    ub_err_half: f64,
    outer_err: f64,
    wall_err: f64,
    grouped: usize,
    collecting: usize,
    finite: bool,
    min_ys: f64,
    max_ys: f64,
    /// Relative change of the total mass over the run.
    mass_drift: f64,
    /// Largest `|rho - 1|` at the end: wall-collecting nodes, other nodes.
    drho_wall: f64,
    drho_rest: f64,
}

#[derive(Clone, Copy)]
struct RansSetup {
    u_tau: f64,
    nu: f64,
    a_plus: f64,
    steps: usize,
}

/// One steady channel run; the run starts from the reference profile.
fn rans_channel(
    g: ChanGeom,
    set: RansSetup,
    y_min: f64,
    min_quality: f64,
    rref: &RansRef,
) -> RansResult {
    rans_channel_var(g, set, y_min, min_quality, rref, WallModelVariant::default())
}

/// [`rans_channel`] with a variant of the wall-model reflection.
fn rans_channel_var(
    g: ChanGeom,
    set: RansSetup,
    y_min: f64,
    min_quality: f64,
    rref: &RansRef,
    var: WallModelVariant,
) -> RansResult {
    let (ch, n) = g.channel();
    let mesh = ch.mesh(n[0] as f64, n[1] as f64, -2.0, 3.0);
    let geo = geometry(&mesh, n, P3, 1, |_| [0.0; 3]);
    let delta = 0.5 * g.h;
    let (u_tau, nu, a_plus) = (set.u_tau, set.nu, set.a_plus);
    let force = u_tau * u_tau / delta;
    let mut params = Params::<f64>::new(nu, 0.6);
    params.c_wale = 0.0;
    let mut sim = WallSim::new(geo, params, FP, wm(y_min));
    sim.set_min_quality(min_quality);
    sim.set_wall_model_variant(var);
    let t = ch.tangent();
    sim.set_force(lbm_core::force::Force::uniform(t.map(|v| force * v)));
    sim.set_mixing_length(Some(MixingLength {
        kappa: KAPPA,
        distance: Box::new(|_| 1e9),
        l_max: Box::new(move |x| {
            let s = ch.s(x);
            let d = s.min(ch.h - s).max(0.0);
            mixing_length(d, delta, u_tau, nu, a_plus)
        }),
    }));
    sim.set_equilibrium(|x| {
        let u = rref.at(ch.s(x).min(ch.h));
        (0.0, t.map(|v| u * v))
    });
    let ub_of = |sim: &WallSim| {
        let geo = sim.geometry();
        let mac = sim.macroscopic();
        let (mut s, mut v) = (0.0, 0.0);
        for (b, node) in geo.nodes.iter().enumerate() {
            if node.ghost {
                continue;
            }
            let ut = mac[b][1] * t[0] + mac[b][2] * t[1] + mac[b][3] * t[2];
            s += node.volume * ut;
            v += node.volume;
        }
        s / v
    };
    let mass0 = sim.totals().0;
    sim.run(set.steps / 2);
    let ub_half = ub_of(&sim);
    sim.run(set.steps - set.steps / 2);
    let ub = ub_of(&sim);
    let vol: f64 = sim
        .geometry()
        .nodes
        .iter()
        .filter(|x| !x.ghost)
        .map(|x| x.volume)
        .sum();
    let mass_drift = (sim.totals().0 - mass0).to_f64() / vol;
    let geo = sim.geometry();
    let mac = sim.macroscopic();
    let uc = rref.at(delta);
    let (mut outer, mut wall) = (0.0f64, 0.0f64);
    let mut finite = true;
    for (b, node) in geo.nodes.iter().enumerate() {
        if node.ghost {
            continue;
        }
        finite &= mac[b].iter().all(|v| v.is_finite());
        let s = ch.s(node.centroid).min(ch.h);
        let d = s.min(ch.h - s);
        let ut = mac[b][1] * t[0] + mac[b][2] * t[1] + mac[b][3] * t[2];
        let e = (ut - rref.at(s)) / uc;
        if d >= 2.0 {
            outer = outer.max(e.abs());
        } else {
            wall = wall.max(e.abs());
        }
    }
    let walls = sim.node_walls();
    let (mut min_ys, mut max_ys) = (f64::INFINITY, 0.0f64);
    let mut collecting = 0;
    let (mut drho_wall, mut drho_rest) = (0.0f64, 0.0f64);
    for (b, w) in walls.iter().enumerate() {
        if geo.nodes[b].ghost {
            continue;
        }
        if w.area > 0.0 {
            collecting += 1;
            min_ys = min_ys.min(w.sample.1);
            max_ys = max_ys.max(w.sample.1);
            drho_wall = drho_wall.max(mac[b][0].abs());
        } else {
            drho_rest = drho_rest.max(mac[b][0].abs());
        }
    }
    RansResult {
        ub_err: ub / rref.ub - 1.0,
        ub_err_half: ub_half / rref.ub - 1.0,
        outer_err: outer,
        wall_err: wall,
        grouped: sim.grouped_nodes(),
        collecting,
        finite,
        min_ys,
        max_ys,
        mass_drift,
        drho_wall,
        drho_rest,
    }
}

fn rans_geoms(h: f64) -> Vec<ChanGeom> {
    let mut v = Vec::new();
    // walls along the lattice: both walls cut the same fraction f of their first cell
    for i in 0..10 {
        let f = 0.1 * i as f64;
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
    // inclined walls
    for (p, q) in [(1u32, 3u32), (1, 2), (2, 3), (1, 1)] {
        let r = f64::from(p * p + q * q).sqrt();
        let k = ((h + 2.5) * r / f64::from(p * q)).ceil() as usize;
        for a in [0.13, 0.47, 0.81] {
            v.push(ChanGeom { p, q, k, a, h });
        }
    }
    v
}

#[test]
#[ignore = "about ten minutes on 16 threads; writes runs/wall_choices/rans_channel.txt"]
fn rans_channel_sweep() {
    // LBM_RANS_H: the control of tests/sa_channel.rs, in a file of its own
    let mut f = out(if std::env::var("LBM_RANS_H").is_ok() {
        "rans_channel_control.txt"
    } else {
        "rans_channel.txt"
    });
    let a_plus = a_plus_for_intercept(5.2);
    // channel height in cells (LBM_RANS_H: a thinner layer, as tests/sa_channel.rs runs)
    let h: f64 = std::env::var("LBM_RANS_H")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(24.0);
    let (u_tau, nu) = (0.004, 2.0e-5);
    let steps: usize = std::env::var("LBM_RANS_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40_000);
    let set = RansSetup {
        u_tau,
        nu,
        a_plus,
        steps,
    };
    tee(
        &mut f,
        &format!(
            "steady turbulent channel, mixing length (Nikuradse x {KAPPA}/0.4, van Driest A+ = {a_plus:.3} so that the inner layer has B = 5.2), wall nodes nu_t = kappa u_tau y"
        ),
    );
    tee(
        &mut f,
        &format!(
            "H ~ {h} cells, u_tau = {u_tau} (body force), nu = {nu}: Re_tau = {:.0}, cell size {:.0} wall units; {steps} steps from the reference profile",
            u_tau * 0.5 * h / nu,
            u_tau / nu
        ),
    );
    tee(
        &mut f,
        "errors: U_b / U_b(reference) - 1 (at the end, and at half the steps); max |u - u_ref| / u_centre for nodes 2 or more cells from the wall (outer) and nearer (wall)",
    );
    let geoms = rans_geoms(h);
    let mut runs: Vec<(ChanGeom, f64, f64)> = Vec::new();
    for g in &geoms {
        for y_min in [0.5, 0.75, 1.0] {
            runs.push((*g, y_min, 0.1));
        }
        for q in [0.05, 0.2] {
            runs.push((*g, 0.75, q));
        }
    }
    let control = std::env::var("LBM_RANS_H").is_ok();
    if control {
        // the control of tests/sa_channel.rs: the wall treatment as it is now (wall
        // elements, no groups)
        runs = geoms.iter().map(|g| (*g, 0.75, lbm_wall::NO_GROUPS)).collect();
    }
    let refs: Vec<RansRef> = geoms
        .par_iter()
        .map(|g| RansRef::new(0.5 * g.h, u_tau, nu, a_plus))
        .collect();
    let started = std::time::Instant::now();
    let results: Vec<RansResult> = runs
        .par_iter()
        .map(|(g, y_min, q)| {
            let i = geoms
                .iter()
                .position(|x| x.label() == g.label())
                .expect("geometry");
            if control {
                rans_channel_var(*g, set, *y_min, *q, &refs[i], WallModelVariant::SURFEL)
            } else {
                rans_channel(*g, set, *y_min, *q, &refs[i])
            }
        })
        .collect();
    tee(
        &mut f,
        &format!(
            "{} runs in {:.0} s",
            runs.len(),
            started.elapsed().as_secs_f64()
        ),
    );
    for ((g, y_min, q), r) in runs.iter().zip(&results) {
        tee(
            &mut f,
            &format!(
                "  {:<26} y_min {y_min:.2} q {q:.2}  U_b err {:+.4} (half {:+.4})  outer {:.4}  wall {:.4}  samples y {:.2}..{:.2}  grouped {}/{}  finite {}",
                g.label(),
                r.ub_err,
                r.ub_err_half,
                r.outer_err,
                r.wall_err,
                r.min_ys,
                r.max_ys,
                r.grouped,
                r.collecting,
                r.finite
            ),
        );
    }
    // summary per setting
    tee(&mut f, "summary: mean |U_b err|, max |U_b err| (aligned walls / inclined walls)");
    for (y_min, q) in [(0.5, 0.1), (0.75, 0.1), (1.0, 0.1), (0.75, 0.05), (0.75, 0.2)] {
        let pick = |aligned: bool| -> Vec<f64> {
            runs.iter()
                .zip(&results)
                .filter(|((g, y, qq), _)| *y == y_min && *qq == q && (g.p == 0) == aligned)
                .map(|(_, r)| r.ub_err.abs())
                .collect()
        };
        let stat = |v: &[f64]| {
            (
                v.iter().sum::<f64>() / v.len() as f64,
                v.iter().cloned().fold(0.0, f64::max),
            )
        };
        let (a, b) = (stat(&pick(true)), stat(&pick(false)));
        tee(
            &mut f,
            &format!(
                "  y_min {y_min:.2} q {q:.2}:  aligned {:.4} / {:.4}   inclined {:.4} / {:.4}",
                a.0, a.1, b.0, b.1
            ),
        );
    }
}

// ---------------------------------------------------------------------------------------
// Stability of the reflection: parallel flow between walls moving with the fluid, a 1e-12
// density perturbation, growth of the difference to the unperturbed run.
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Blend {
    Fixed(f64),
    Rule(f64),
}

impl Blend {
    fn label(&self) -> String {
        match self {
            Blend::Fixed(s) => format!("sigma {s:.2}"),
            Blend::Rule(s) => format!("sigma {s:.2} + sigma_w rule"),
        }
    }
}

fn hash01(x: [f64; 3]) -> f64 {
    let k = |v: f64| (v * 1000.0).round() as i64 as u64;
    let mut h = k(x[0])
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(k(x[1]).wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
        .wrapping_add(k(x[2]).wrapping_mul(0x1656_67B1_9E37_79F9));
    h ^= h >> 31;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 29;
    (h >> 11) as f64 / (1u64 << 53) as f64
}

struct Growth {
    rate: f64,
    amp: f64,
    base_finite: bool,
    base_drift: f64,
}

/// `geom`: 0 face walls, 1 walls at 0.35 of a cell, 2 at 0.7, 3 inclined tan 1/2.
fn parallel_growth(geom: usize, u: f64, nu: f64, blend: Blend, rule: WallRule, steps: usize) -> Growth {
    let (ch, n) = match geom {
        0..=2 => {
            let f = [0.0, 0.35, 0.7][geom];
            let g = ChanGeom {
                p: 0,
                q: 0,
                k: 11,
                a: 1.0 + f,
                h: 8.0,
            };
            let (c, _) = g.channel();
            (c, [8usize, 11, 1])
        }
        _ => {
            let g = ChanGeom {
                p: 1,
                q: 2,
                k: 12,
                a: 0.37,
                h: 8.0,
            };
            g.channel()
        }
    };
    let t = ch.tangent();
    let uw = t.map(|v| u * v);
    let make = |perturb: bool| {
        let mesh = ch.mesh(n[0] as f64, n[1] as f64, -2.0, 3.0);
        let geo = geometry(&mesh, n, P3, 1, |_| uw);
        let mut params = Params::<f64>::new(nu, 0.6);
        let (sigma, with_rule) = match blend {
            Blend::Fixed(s) => (s, false),
            Blend::Rule(s) => (s, true),
        };
        params.sigma = sigma;
        let mut sim = WallSim::new(geo, params, FP, rule);
        previous_reflection(&mut sim);
        if with_rule {
            sim.set_wall_blend(Some(blend_rule()));
        }
        let lat = lbm_ref::Lattice::<f64>::new();
        let nodes: Vec<[f64; 3]> = sim.geometry().nodes.iter().map(|n| n.centroid).collect();
        for (b, x) in nodes.iter().enumerate() {
            let d = if perturb { 1e-12 * (2.0 * hash01(*x) - 1.0) } else { 0.0 };
            sim.populations_mut()[b] = equilibrium(&lat, 1.0 + d, &uw);
        }
        sim
    };
    let mut base = make(false);
    let mut pert = make(true);
    let f0: Vec<[f64; 27]> = base.populations().to_vec();
    let diff = |a: &WallSim, b: &WallSim| {
        let mut m = 0.0f64;
        for (x, y) in a.populations().iter().zip(b.populations()) {
            for q in 0..27 {
                m = m.max((x[q] - y[q]).abs());
            }
        }
        m
    };
    let warm = 1000.min(steps / 4);
    base.run(warm);
    pert.run(warm);
    let d1 = diff(&base, &pert).max(1e-300);
    base.run(steps - warm);
    pert.run(steps - warm);
    let d2 = diff(&base, &pert);
    let base_finite = base
        .populations()
        .iter()
        .all(|f| f.iter().all(|v| v.is_finite()));
    let mut drift = 0.0f64;
    for (x, y) in base.populations().iter().zip(&f0) {
        for q in 0..27 {
            drift = drift.max((x[q] - y[q]).abs());
        }
    }
    let rate = if d2.is_finite() {
        (d2 / d1).ln() / (steps - warm) as f64
    } else {
        f64::INFINITY
    };
    Growth {
        rate,
        amp: d2,
        base_finite,
        base_drift: drift,
    }
}

#[test]
#[ignore = "a few minutes on 16 threads; writes runs/wall_choices/reflection_stability.txt"]
fn reflection_stability_scan() {
    let mut f = out("reflection_stability.txt");
    let steps: usize = std::env::var("LBM_STAB_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40_000);
    tee(
        &mut f,
        &format!(
            "parallel flow between walls moving with the fluid (8 x 11 box, H = 8; inclined tan 1/2: 24 x 12), 1e-12 density perturbation, {steps} steps"
        ),
    );
    tee(
        &mut f,
        "growth rate = ln(|f_pert - f_base| at the end / at step 1000) / steps (per step; > 1e-5 grows); drift = max |f_base(t) - f_base(0)|",
    );
    let geoms = ["face walls", "walls at 0.35", "walls at 0.70", "tan 1/2"];
    let blends = [
        Blend::Fixed(0.98),
        Blend::Rule(0.98),
        Blend::Fixed(0.9),
        Blend::Rule(0.9),
        Blend::Fixed(0.5),
    ];
    let rules = [("wall model", wm(0.75)), ("bounce-back", WallRule::BounceBack)];
    let mut runs = Vec::new();
    for (ri, _) in rules.iter().enumerate() {
        for nu in [1e-5, 1e-3] {
            for gi in 0..geoms.len() {
                for b in blends {
                    for u in [0.02, 0.05, 0.1, 0.2, 0.3] {
                        runs.push((ri, nu, gi, b, u));
                    }
                }
            }
        }
    }
    let started = std::time::Instant::now();
    let res: Vec<Growth> = runs
        .par_iter()
        .map(|&(ri, nu, gi, b, u)| parallel_growth(gi, u, nu, b, rules[ri].1, steps))
        .collect();
    tee(
        &mut f,
        &format!("{} runs in {:.0} s", runs.len(), started.elapsed().as_secs_f64()),
    );
    let mut last = (usize::MAX, -1.0, usize::MAX);
    for (&(ri, nu, gi, b, u), g) in runs.iter().zip(&res) {
        if (ri, nu, gi) != last {
            tee(
                &mut f,
                &format!("{}, nu {nu:.0e}, {}:", rules[ri].0, geoms[gi]),
            );
            last = (ri, nu, gi);
        }
        tee(
            &mut f,
            &format!(
                "    {:<24} u {u:.2}  growth {:+.2e}  final diff {:.1e}  base finite {}  drift {:.1e}",
                b.label(),
                g.rate,
                g.amp,
                g.base_finite,
                g.base_drift
            ),
        );
    }
}

// keep the shared helpers referenced so that unused-import lints stay quiet while the
// remaining experiments are added
#[allow(dead_code)]
fn _unused() {
    let _ = (ColumnStress::new as fn(usize) -> ColumnStress, plate_sim);
    let _ = Mutex::new(0);
    let _: Option<WallNodeEddy> = None;
}

/// One channel run with a profile dump: `LBM_DBG=p,q,a,steps,y_min,q_min`.
#[test]
#[ignore = "debugging aid"]
fn rans_channel_debug() {
    let v: Vec<f64> = std::env::var("LBM_DBG")
        .unwrap_or("1,2,0.13,1000,0.75,0.1".into())
        .split(',')
        .map(|t| t.parse().unwrap())
        .collect();
    let (p, q, a, steps, y_min, qm) = (v[0] as u32, v[1] as u32, v[2], v[3] as usize, v[4], v[5]);
    let h = 24.0;
    let scale = v.get(6).copied().unwrap_or(1.0);
    let (u_tau, nu) = (0.004 * scale, 2.0e-5 * scale);
    let a_plus = a_plus_for_intercept(5.2);
    let g = if p == 0 {
        ChanGeom { p, q, k: 27, a, h }
    } else {
        let r = f64::from(p * p + q * q).sqrt();
        ChanGeom { p, q, k: ((h + 2.5) * r / f64::from(p * q)).ceil() as usize, a, h }
    };
    let rref = RansRef::new(0.5 * h, u_tau, nu, a_plus);
    let (ch, n) = g.channel();
    let mesh = ch.mesh(n[0] as f64, n[1] as f64, -2.0, 3.0);
    let geo = geometry(&mesh, n, P3, 1, |_| [0.0; 3]);
    let delta = 0.5 * h;
    let mut params = Params::<f64>::new(nu, 0.6);
    params.c_wale = 0.0;
    let mut sim = WallSim::new(geo, params, FP, wm(y_min));
    sim.set_min_quality(qm);
    sim.set_wall_model_variant(variant_from_env());
    let t = ch.tangent();
    let force = u_tau * u_tau / delta;
    sim.set_force(lbm_core::force::Force::uniform(t.map(|v| force * v)));
    sim.set_mixing_length(Some(MixingLength {
        kappa: KAPPA,
        distance: Box::new(|_| 1e9),
        l_max: Box::new(move |x| {
            let s = ch.s(x);
            let d = s.min(ch.h - s).max(0.0);
            mixing_length(d, delta, u_tau, nu, a_plus)
        }),
    }));
    sim.set_equilibrium(|x| {
        let u = rref.at(ch.s(x).min(ch.h));
        (0.0, t.map(|v| u * v))
    });
    println!("box {:?} period {:.3} nodes {}", n, ch.period, sim.geometry().nodes.len());
    for k in 0..10 {
        sim.run(steps / 10);
        let mac = sim.macroscopic();
        let geo = sim.geometry();
        let (mut s, mut vv, mut worst, mut wb) = (0.0, 0.0, 0.0f64, 0usize);
        for (b, node) in geo.nodes.iter().enumerate() {
            let ut = mac[b][1] * t[0] + mac[b][2] * t[1];
            s += node.volume * ut;
            vv += node.volume;
            let e = (ut - rref.at(ch.s(node.centroid).min(ch.h))).abs();
            if e > worst {
                worst = e;
                wb = b;
            }
        }
        // momentum balance of the last step along the channel
        let walls = sim.node_walls();
        let own = sim.group_owner();
        let (mut ex_solo, mut ex_owner, mut ex_member, mut fr) = (0.0, 0.0, 0.0, 0.0);
        for (b, w) in walls.iter().enumerate() {
            let e = w.exchange[0] * t[0] + w.exchange[1] * t[1];
            fr += w.friction[0] * t[0] + w.friction[1] * t[1];
            let has_members = own.iter().enumerate().any(|(m, o)| *o as usize == b && m != b);
            if own[b] as usize != b {
                ex_member += e;
            } else if has_members {
                ex_owner += e;
            } else {
                ex_solo += e;
            }
        }
        let body = force * vv * (1.0 + sim.totals().0.to_f64() / vv);
        println!(
            "   exchange / body force: solo {:.3} owners {:.3} members {:.3} total {:.3}; friction (Phi) {:.3}",
            ex_solo / body,
            ex_owner / body,
            ex_member / body,
            (ex_solo + ex_owner + ex_member) / body,
            fr / body
        );
        let (mut dmin, mut dmax, mut wmin, mut wmax) = (1.0f64, -1.0f64, 1.0f64, -1.0f64);
        let mut static_net = 0.0;
        for (b, node) in geo.nodes.iter().enumerate() {
            dmin = dmin.min(mac[b][0]);
            dmax = dmax.max(mac[b][0]);
            if walls[b].area > 0.0 {
                wmin = wmin.min(mac[b][0]);
                wmax = wmax.max(mac[b][0]);
            }
            let _ = node;
        }
        for (b, w) in walls.iter().enumerate() {
            let cv = &geo.collected[b];
            let mut sv = [0.0; 3];
            for p in 0..27 {
                for a in 0..3 {
                    sv[a] += cv[p] * lbm_ref::Lattice::<f64>::new().w[p] * f64::from(lbm_core::C[p][a]);
                }
            }
            let _ = w;
            static_net += 2.0 * (1.0 + mac[b][0]) * (sv[0] * t[0] + sv[1] * t[1]);
        }
        println!(
            "   drho all {dmin:+.2e}..{dmax:+.2e}  wall nodes {wmin:+.2e}..{wmax:+.2e}  sum 2 rho t.s / body {:.3}",
            static_net / body
        );
        // remainders: exchange - 2 rho t.s - friction, per category
        let lat = lbm_ref::Lattice::<f64>::new();
        let mut rem = [0.0f64; 3];
        let mut stat = [0.0f64; 3];
        for (b, w) in walls.iter().enumerate() {
            let cv = &geo.collected[b];
            let mut sv = [0.0; 3];
            for p in 0..27 {
                for a in 0..3 {
                    sv[a] += cv[p] * lat.w[p] * f64::from(lbm_core::C[p][a]);
                }
            }
            let st = 2.0 * (1.0 + mac[b][0]) * (sv[0] * t[0] + sv[1] * t[1]);
            let e = w.exchange[0] * t[0] + w.exchange[1] * t[1];
            let fr = w.friction[0] * t[0] + w.friction[1] * t[1];
            let has_members = own.iter().enumerate().any(|(m, o)| *o as usize == b && m != b);
            let k = if own[b] as usize != b { 2 } else if has_members { 1 } else { 0 };
            stat[k] += st;
            rem[k] += e - st - fr;
        }
        println!(
            "   static by category / body: solo {:.3} owners {:.3} members {:.3};  remainder (exchange - static - Phi): solo {:.3} owners {:.3} members {:.3}",
            stat[0] / body, stat[1] / body, stat[2] / body, rem[0] / body, rem[1] / body, rem[2] / body
        );
        let node = &geo.nodes[wb];
        let w = &sim.node_walls()[wb];
        println!(
            "step {}: U_b err {:+.4}  worst node {} cell {:?} s {:.3} V {:.3} cut {} err {:.3e} u_tau {:.3e} area {:.3} dist {:.3} sample {:?} nu_t {:.2e} owner {}",
            (k + 1) * steps / 10,
            s / vv / rref.ub - 1.0,
            wb,
            node.cell,
            ch.s(node.centroid),
            node.volume,
            node.cut,
            worst,
            w.u_tau,
            w.area,
            w.distance,
            w.sample,
            sim.eddy_viscosity()[wb],
            sim.group_owner()[wb]
        );
    }
    let mac = sim.macroscopic();
    let geo = sim.geometry();
    let mut rows: Vec<(f64, f64, f64, f64, f64)> = geo
        .nodes
        .iter()
        .enumerate()
        .map(|(b, node)| {
            let s = ch.s(node.centroid).min(ch.h);
            let ut = mac[b][1] * t[0] + mac[b][2] * t[1];
            (s, ut / rref.at(delta), rref.at(s) / rref.at(delta), sim.eddy_viscosity()[b], sim.node_walls()[b].u_tau)
        })
        .filter(|r| r.0 < 4.0)
        .collect();
    rows.sort_by(|x, y| x.0.total_cmp(&y.0));
    for r in rows.iter().step_by((rows.len() / 40).max(1)) {
        println!("  s {:.3}  u {:.4}  ref {:.4}  nu_t {:.2e}  u_tau {:.2e}", r.0, r.1, r.2, r.3, r.4);
    }
}

/// Laminar Poiseuille in a channel inclined to the lattice (as `tests/inclined.rs`), at
/// smaller viscosities: the spurious drag of the wall-model reflection on inclined walls is
/// proportional to the slip velocity and independent of `nu`, so it shows as `nu` drops.
#[test]
#[ignore = "a few minutes; writes runs/wall_choices/laminar_low_nu.txt"]
fn laminar_inclined_low_viscosity() {
    let mut f = out("laminar_low_nu.txt");
    tee(
        &mut f,
        "Poiseuille, channel width 3/4 of the period, u_max 0.02, 45 H^2/(nu pi^2) steps, default collision (sigma 0.98, WALE); error = max and L2 of |u - exact| / u_max",
    );
    let mut runs = Vec::new();
    for (p, q, k, a) in [(0u32, 0u32, 16usize, 1.37), (1, 2, 10, 0.37), (1, 3, 8, 0.6)] {
        for nu in [0.1, 0.03, 0.01] {
            for (label, rule, var) in [
                ("bounce-back", WallRule::BounceBack, WallModelVariant::default()),
                ("wall model", wm(0.75), WallModelVariant::default()),
                (
                    "wall model, group exact",
                    wm(0.75),
                    WallModelVariant {
                        group_exact: true,
                        ..WallModelVariant::default()
                    },
                ),
            ] {
                runs.push((p, q, k, a, nu, label, rule, var));
            }
        }
    }
    let res: Vec<(f64, f64, f64, f64)> = runs
        .par_iter()
        .map(|&(p, q, k, a, nu, _, rule, var)| {
            let g = if p == 0 {
                ChanGeom {
                    p,
                    q,
                    k,
                    a,
                    h: 0.75 * k as f64,
                }
            } else {
                let r = f64::from(p * p + q * q).sqrt();
                let period = f64::from(p * q) * k as f64 / r;
                ChanGeom {
                    p,
                    q,
                    k,
                    a,
                    h: 0.75 * period,
                }
            };
            let (ch, n) = g.channel();
            let mesh = ch.mesh(n[0] as f64, n[1] as f64, -2.0, 3.0);
            let geo = geometry(&mesh, n, P3, 1, |_| [0.0; 3]);
            let u_max = 0.02;
            let h = ch.h;
            let force = 8.0 * nu * u_max / (h * h);
            let t = ch.tangent();
            let mut sim = WallSim::new(geo, Params::new(nu, 0.6), FP, rule);
            sim.set_wall_node_eddy(WallNodeEddy::Subgrid); // measured before spec 5.3
            sim.set_wall_model_variant(var);
            sim.set_min_quality(lbm_wall::MIN_QUALITY);
            sim.set_force(lbm_core::force::Force::uniform(t.map(|v| force * v)));
            sim.set_equilibrium(|x| {
                let s = ch.s(x).min(h);
                let u = force * s * (h - s) / (2.0 * nu);
                (0.0, t.map(|v| u * v))
            });
            let steps = (45.0 * h * h / (nu * std::f64::consts::PI.powi(2))) as usize;
            sim.run(steps);
            let geo = sim.geometry();
            let mac = sim.macroscopic();
            let (mut mx, mut l2, mut vs, mut q_ex, mut q_lb) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
            for (b, node) in geo.nodes.iter().enumerate() {
                let s = ch.s(node.centroid).min(h);
                let exact = force * s * (h - s) / (2.0 * nu);
                let ut = mac[b][1] * t[0] + mac[b][2] * t[1];
                let e = (ut - exact).abs() / u_max;
                mx = mx.max(e);
                l2 += node.volume * e * e;
                vs += node.volume;
                q_lb += node.volume * ut;
                q_ex += node.volume * exact;
            }
            (h, mx, (l2 / vs).sqrt(), q_lb / q_ex - 1.0)
        })
        .collect();
    for (r, (h, mx, l2, qe)) in runs.iter().zip(&res) {
        tee(
            &mut f,
            &format!(
                "  tan {}/{} H {h:6.2} nu {:.2}  {:<24} max {mx:.4}  L2 {l2:.4}  flow rate err {qe:+.4}",
                r.0,
                r.1.max(1),
                r.4,
                r.5
            ),
        );
    }
}

// ---------------------------------------------------------------------------------------
// Wall-modelled LES of a turbulent channel with WALE: the eddy viscosity of the wall-model
// nodes and the wall blend sigma_w.
// ---------------------------------------------------------------------------------------

/// Turbulent channel skin friction of Dean (1978): `Cf = 0.073 Re_b^(-1/4)`, `Re_b = U_b 2 delta / nu`.
fn dean_cf(re_b: f64) -> f64 {
    0.073 * re_b.powf(-0.25)
}

/// Bulk velocity of the channel whose wall stress is `u_tau^2` according to Dean.
fn dean_ub(u_tau: f64, delta: f64, nu: f64) -> f64 {
    let mut ub = 20.0 * u_tau;
    for _ in 0..100 {
        ub = u_tau * (2.0 / dean_cf(ub * 2.0 * delta / nu)).sqrt();
    }
    ub
}

struct LesStats {
    ub: f64,
    ub_first: f64,
    rows: Vec<(f64, f64, f64)>,
    wall_nu_t: f64,
    wale_first: f64,
    exch: f64,
    finite: bool,
    secs: f64,
    sigma_wall: f64,
}

#[allow(clippy::too_many_arguments)]
fn wmles_channel(
    policy: WallNodeEddy,
    blend: bool,
    frac: f64,
    dims: [usize; 3],
    u_tau: f64,
    nu: f64,
    transient: usize,
    average: usize,
) -> LesStats {
    let (nx, nh, nz) = (dims[0], dims[1], dims[2]);
    let delta = 0.5 * nh as f64;
    // both walls cut the same fraction of their first cell
    let h = 2.0 * delta + (1.0 - 2.0 * frac).rem_euclid(1.0);
    let h = if h >= 2.0 * delta + 1.0 - 1e-12 { h - 1.0 } else { h };
    let delta = 0.5 * h;
    let k = (h + 3.0).ceil() as usize;
    let g = ChanGeom {
        p: 0,
        q: 0,
        k,
        a: 1.0 + frac,
        h,
    };
    let (ch, _) = g.channel();
    let n = [nx, k, nz];
    let mesh = ch.mesh(nx as f64, k as f64, -2.0, nz as f64 + 3.0);
    let geo = geometry(&mesh, n, P3, 1, |_| [0.0; 3]);
    let params = Params::<f64>::new(nu, 0.6);
    let mut sim = WallSim::new(geo, params, FP, wm(0.75));
    previous_reflection(&mut sim);
    sim.set_wall_node_eddy(policy);
    if blend {
        sim.set_wall_blend(Some(blend_rule()));
    }
    let force = u_tau * u_tau / delta;
    sim.set_force(lbm_core::force::Force::uniform([force, 0.0, 0.0]));
    // log-law mean profile plus large-scale perturbations of 10 % of the centre speed
    let ub0 = dean_ub(u_tau, delta, nu);
    let lx = nx as f64;
    let lz = nz as f64;
    let pi2 = 2.0 * std::f64::consts::PI;
    sim.set_equilibrium(|x| {
        let s = ch.s(x).min(h);
        let d = s.min(h - s).max(0.05);
        let law = Spalding::default();
        // mean: log law capped at the centre
        let yp = d * u_tau / nu;
        let up = (yp.ln() / law.kappa + law.b).max(0.0).min(yp);
        let u = u_tau * up;
        let env = (std::f64::consts::PI * s / h).sin();
        let a = 0.1 * ub0 * env;
        let r = hash01(x) - 0.5;
        let ux = u
            + a * ((pi2 * 3.0 * x[2] / lz).sin() * (pi2 * x[0] / lx).cos() + 0.3 * r);
        let uy = a * (pi2 * 2.0 * x[0] / lx).sin() * (pi2 * 2.0 * x[2] / lz).sin();
        let uz = a * ((pi2 * 2.0 * x[0] / lx).cos() * (pi2 * 1.0 * s / h).sin() + 0.3 * r);
        (0.0, [ux, uy, uz])
    });
    let started = std::time::Instant::now();
    let ub_of = |sim: &WallSim| {
        let geo = sim.geometry();
        let mac = sim.macroscopic();
        let (mut s, mut v) = (0.0, 0.0);
        for (b, node) in geo.nodes.iter().enumerate() {
            s += node.volume * mac[b][1];
            v += node.volume;
        }
        s / v
    };
    sim.run(transient);
    let ub_first = ub_of(&sim);
    let mut finite = ub_first.is_finite();
    // averages per cell row
    let rows_n = k;
    let mut acc_u = vec![0.0; rows_n];
    let mut acc_v = vec![0.0; rows_n];
    let mut acc_uu = vec![0.0; rows_n];
    let (mut acc_ub, mut acc_ex, mut acc_nut, mut acc_wale, mut acc_sig) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut samples = 0usize;
    let every = 20;
    let mut done = 0;
    while done < average && finite {
        sim.run(every);
        done += every;
        let geo = sim.geometry();
        let mac = sim.macroscopic();
        let walls = sim.node_walls();
        let nut = sim.eddy_viscosity();
        let sig = sim.sigma_used();
        let (mut s, mut v) = (0.0, 0.0);
        let (mut wn, mut wc, mut ws) = (0.0, 0usize, 0.0);
        for (b, node) in geo.nodes.iter().enumerate() {
            let ux = mac[b][1];
            if !ux.is_finite() {
                finite = false;
                break;
            }
            let row = node.cell[1] as usize;
            acc_u[row] += node.volume * ux;
            acc_uu[row] += node.volume * ux * ux;
            acc_v[row] += node.volume;
            s += node.volume * ux;
            v += node.volume;
            if walls[b].area > 0.0 {
                wn += nut[b];
                ws += sig[b];
                wc += 1;
            }
        }
        acc_ub += s / v;
        acc_ex += sim.wall_exchange()[0] / (force * v);
        acc_nut += wn / wc.max(1) as f64;
        acc_sig += ws / wc.max(1) as f64;
        // WALE value of the wall nodes for reference
        let mut wl = 0.0;
        for (b, w) in walls.iter().enumerate() {
            if w.area > 0.0 {
                wl += lbm_ref::wale(&sim.gradient(b).u, 0.325);
            }
        }
        acc_wale += wl / wc.max(1) as f64;
        samples += 1;
    }
    let ns = samples.max(1) as f64;
    let rows = (0..rows_n)
        .filter(|&r| acc_v[r] > 0.0)
        .map(|r| {
            let m = acc_u[r] / acc_v[r];
            let rms = (acc_uu[r] / acc_v[r] - m * m).max(0.0).sqrt();
            // distance of the row's centroid from the nearer wall
            let yc = r as f64 + 0.5;
            let s = (yc - ch.a).rem_euclid(ch.period);
            let s = if s > h { (s + (1.0 - frac) * 0.0).min(h) } else { s };
            (s.min(h - s), m, rms)
        })
        .collect();
    LesStats {
        ub: acc_ub / ns,
        ub_first,
        rows,
        wall_nu_t: acc_nut / ns,
        wale_first: acc_wale / ns,
        exch: acc_ex / ns,
        finite,
        secs: started.elapsed().as_secs_f64(),
        sigma_wall: acc_sig / ns,
    }
}

fn les_env(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

#[test]
#[ignore = "about an hour on 16 threads; writes runs/wall_choices/wmles_channel.txt"]
fn wmles_channel_eddy_and_blend() {
    let mut f = out("wmles_channel.txt");
    let dims = [les_env("LBM_LES_NX", 72), les_env("LBM_LES_NH", 24), les_env("LBM_LES_NZ", 36)];
    let transient = les_env("LBM_LES_T", 30_000);
    let average = les_env("LBM_LES_A", 30_000);
    let frac = std::env::var("LBM_LES_FRAC")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);
    let u_tau = 0.004;
    let delta = 0.5 * dims[1] as f64;
    let nu = u_tau * delta / (100.0 * dims[1] as f64);
    let nu = std::env::var("LBM_LES_NU")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(nu * 0.0 + u_tau / 200.0);
    let ub_dean = dean_ub(u_tau, delta, nu);
    tee(
        &mut f,
        &format!(
            "WMLES channel, box {} x {} x {} (x, wall-normal, z), walls cut fraction {frac} of their first cell, u_tau = {u_tau} (body force), nu = {nu:.3e}: Re_tau = {:.0}, cell {:.0} wall units",
            dims[0],
            dims[1],
            dims[2],
            u_tau * delta / nu,
            u_tau / nu
        ),
    );
    tee(
        &mut f,
        &format!(
            "collision: sigma 0.98, WALE C_w 0.325; wall model Spalding, y_min 0.75; {transient} steps transient ({:.1} delta/u_tau), {average} steps averaged; Dean U_b = {ub_dean:.5} (U_b+ {:.2})",
            transient as f64 * u_tau / delta,
            ub_dean / u_tau
        ),
    );
    let cases: Vec<(&str, WallNodeEddy, bool)> = vec![
        ("WALE (as is)", WallNodeEddy::Subgrid, false),
        ("kappa u_tau y", WallNodeEddy::LogLaw { damping: None }, false),
        ("max(WALE, kappa u_tau y)", WallNodeEddy::Larger { damping: None }, false),
        ("WALE (as is) + sigma_w", WallNodeEddy::Subgrid, true),
        ("kappa u_tau y + sigma_w", WallNodeEddy::LogLaw { damping: None }, true),
        ("max + sigma_w", WallNodeEddy::Larger { damping: None }, true),
    ];
    let pick = std::env::var("LBM_LES_CASES").ok();
    let cases: Vec<_> = cases
        .into_iter()
        .enumerate()
        .filter(|(i, _)| pick.as_ref().is_none_or(|p| p.split(',').any(|t| t == i.to_string())))
        .map(|(_, c)| c)
        .collect();
    let results: Vec<LesStats> = cases
        .par_iter()
        .map(|(_, pol, bl)| wmles_channel(*pol, *bl, frac, dims, u_tau, nu, transient, average))
        .collect();
    for ((label, _, _), r) in cases.iter().zip(&results) {
        tee(
            &mut f,
            &format!(
                "  {label:<28} U_b {:.5} ({:+.4} vs Dean; after transient {:.5})  U_b+ {:.2}  wall exchange / body force {:.4}  wall-node nu_t {:.2e} (WALE there {:.2e}, nu {nu:.1e})  sigma at wall nodes {:.3}  finite {}  {:.0} s",
                r.ub,
                r.ub / ub_dean - 1.0,
                r.ub_first,
                r.ub / u_tau,
                r.exch,
                r.wall_nu_t,
                r.wale_first,
                r.sigma_wall,
                r.finite,
                r.secs
            ),
        );
        let law = Spalding::default();
        let prof: Vec<String> = r
            .rows
            .iter()
            .filter(|(d, _, _)| *d <= 0.5 * delta + 1.0 && *d > 0.0)
            .map(|(d, m, rms)| {
                let yp = d * u_tau / nu;
                format!(
                    "y {d:.2} u+ {:.2} (log {:.2}) rms+ {:.2}",
                    m / u_tau,
                    yp.ln() / law.kappa + law.b,
                    rms / u_tau
                )
            })
            .collect();
        tee(&mut f, &format!("      {}", prof.join(" | ")));
    }
}

// ---------------------------------------------------------------------------------------
// Quality census: how many collecting nodes each threshold puts into groups, on aligned,
// inclined and curved walls and at the leading edge of the plate.
// ---------------------------------------------------------------------------------------

fn census(label: &str, sim: &mut WallSim) -> String {
    let qual = sim.node_quality();
    let geo = sim.geometry();
    let collecting: Vec<usize> = (0..geo.nodes.len())
        .filter(|&b| !geo.nodes[b].ghost && geo.collected[b].iter().any(|&c| c > 0.0))
        .collect();
    let edges = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 1.0];
    let mut hist = vec![0usize; edges.len() - 1];
    for &b in &collecting {
        let g = qual[b];
        if let Some(k) = (0..hist.len()).find(|&k| g >= edges[k] && g < edges[k + 1]) {
            hist[k] += 1;
        }
    }
    let gmin = collecting.iter().map(|&b| qual[b]).fold(f64::INFINITY, f64::min);
    let mut grouped = Vec::new();
    for q in [0.02, 0.05, 0.1, 0.2] {
        sim.set_min_quality(q);
        grouped.push(format!("{q}: {}", sim.grouped_nodes()));
    }
    sim.set_min_quality(lbm_wall::NO_GROUPS);
    let h: Vec<String> = hist
        .iter()
        .enumerate()
        .map(|(k, n)| format!("[{:.2},{:.2}) {n}", edges[k], edges[k + 1]))
        .collect();
    format!(
        "  {label:<34} collecting {:4}  g min {gmin:.3}  histogram {}  members at q = {}",
        collecting.len(),
        h.join(" "),
        grouped.join(", ")
    )
}

#[test]
#[ignore = "seconds; writes runs/wall_choices/quality_census.txt"]
fn quality_census() {
    let mut f = out("quality_census.txt");
    tee(
        &mut f,
        "quality g of the collecting nodes (smallest tangential eigenvalue of M' over W; 1/3 for a full node at a face wall) and number of group members per threshold q",
    );
    let params = || {
        let mut p = Params::<f64>::new(1e-3, 0.6);
        p.c_wale = 0.0;
        p
    };
    // channels: aligned walls at several cut fractions, inclined walls at several offsets
    let mut geoms = Vec::new();
    for k in 0..10 {
        let frac = k as f64 / 10.0;
        geoms.push(ChanGeom {
            p: 0,
            q: 0,
            k: 12,
            a: 1.0 + frac,
            h: 9.0,
        });
    }
    for (p, q) in [(1, 3), (1, 2), (2, 3), (1, 1)] {
        for a in [0.13, 0.47, 0.81] {
            // the fluid layer must be thinner than the period (8.5 at 45 degrees)
            let h = if p == q { 6.0 } else { 9.0 };
            geoms.push(ChanGeom { p, q, k: 12, a, h });
        }
    }
    for g in geoms {
        let (ch, n) = g.channel();
        let mesh = ch.mesh(n[0] as f64, n[1] as f64, -2.0, 3.0);
        let geo = geometry(&mesh, n, P3, 1, |_| [0.0; 3]);
        let mut sim = WallSim::new(geo, params(), FP, wm(0.75));
        let line = census(&g.label(), &mut sim);
        tee(&mut f, &line);
    }
    // cylinder of radius 20 (curved wall), several centre offsets
    for (cx, cy) in [(32.0, 32.0), (32.3, 32.1), (32.5, 32.5)] {
        let poly: Vec<(f64, f64)> = (0..720)
            .map(|i| {
                let t = i as f64 / 720.0 * 2.0 * std::f64::consts::PI;
                (cx + 20.0 * t.cos(), cy + 20.0 * t.sin())
            })
            .collect();
        let mesh = common::prism(&poly, -2.0, 3.0);
        let geo = geometry(&mesh, [64, 64, 1], P3, 1, |_| [0.0; 3]);
        let mut sim = WallSim::new(geo, params(), FP, wm(0.75));
        let line = census(&format!("cylinder r 20 at ({cx}, {cy})"), &mut sim);
        tee(&mut f, &line);
    }
    // plate with a blunt leading edge (the plate of turbulent.rs)
    for y_wall in [0.0, 0.35, 0.5, 0.7, 0.85, 0.9, 0.95, 0.99] {
        let mut sim = plate_sim(120, 24, 40.0, y_wall, 0.1, params(), wm(0.75));
        let line = census(&format!("plate, wall at y = {y_wall}"), &mut sim);
        tee(&mut f, &line);
        // the low-quality nodes of the plate, by cell
        let qual = sim.node_quality();
        let geo = sim.geometry();
        let low: Vec<String> = (0..geo.nodes.len())
            .filter(|&b| {
                !geo.nodes[b].ghost
                    && geo.collected[b].iter().any(|&c| c > 0.0)
                    && qual[b] < 0.3
            })
            .map(|b| {
                let c = geo.nodes[b].cell;
                format!("({}, {}) g {:.4} V {:.3}", c[0], c[1], qual[b], geo.nodes[b].volume)
            })
            .collect();
        tee(&mut f, &format!("      nodes with g < 0.3: {}", low.join(", ")));
    }
}

// ---------------------------------------------------------------------------------------
// Turbulent flat plate with the mixing-length model (as in turbulent.rs): sampling height
// y_min and threshold q. The reference is the wall-resolved boundary layer of turbulent.rs.
// ---------------------------------------------------------------------------------------

/// Boundary-layer thickness estimate of turbulent.rs (one-seventh power law).
fn delta99(x: f64, u: f64, nu: f64) -> f64 {
    let x = x.max(1.0);
    (0.37 * x * (u * x / nu).powf(-0.2)).max(1.0)
}

fn white(re: f64) -> f64 {
    0.455 / (0.06 * re).ln().powi(2)
}

/// The wall-resolved boundary layer of turbulent.rs (same model and marching); returns Cf
/// and the profile `(y, u)` at the stations.
#[allow(clippy::type_complexity)]
fn bl_reference(u: f64, nu: f64, stations: &[f64]) -> (Vec<f64>, Vec<(Vec<f64>, Vec<f64>)>) {
    let y1 = 0.3 * nu / (0.05 * u);
    let mut y = vec![0.0, y1];
    while *y.last().unwrap() < 60.0 {
        let n = y.len();
        let dy = (y[n - 1] - y[n - 2]) * 1.04;
        y.push(y[n - 1] + dy);
    }
    let jn = y.len();
    let mut uu: Vec<f64> = y.iter().map(|&yy| u * (yy / 0.05).min(1.0)).collect();
    uu[0] = 0.0;
    let mut vv = vec![0.0; jn];
    let dx = 0.05;
    let mut x = 0.05;
    let mut out = Vec::new();
    let mut profiles = Vec::new();
    let mut next = 0;
    while next < stations.len() {
        let tau_w = nu * uu[1] / y[1];
        let ut = tau_w.max(0.0).sqrt();
        let lmax = 0.09 * delta99(x, u, nu);
        let mut nut = vec![0.0; jn];
        for j in 1..jn - 1 {
            let dudy = (uu[j + 1] - uu[j - 1]) / (y[j + 1] - y[j - 1]);
            let yp = y[j] * ut / nu;
            let l = (KAPPA * y[j] * (1.0 - (-yp / 26.0).exp())).min(lmax);
            nut[j] = l * l * dudy.abs();
        }
        let mut a = vec![0.0; jn];
        let mut b = vec![1.0; jn];
        let mut c = vec![0.0; jn];
        let mut d = vec![0.0; jn];
        d[jn - 1] = u;
        for j in 1..jn - 1 {
            let nup = nu + 0.5 * (nut[j] + nut[j + 1]);
            let num = nu + 0.5 * (nut[j] + nut[j - 1]);
            let h = 0.5 * (y[j + 1] - y[j - 1]);
            let cp = nup / ((y[j + 1] - y[j]) * h);
            let cm = num / ((y[j] - y[j - 1]) * h);
            let conv = vv[j] / (y[j + 1] - y[j - 1]);
            let ui = uu[j].max(1e-6 * u);
            a[j] = -cm - conv;
            c[j] = -cp + conv;
            b[j] = ui / dx + cp + cm;
            d[j] = ui * uu[j] / dx;
        }
        for j in 1..jn {
            let m = a[j] / b[j - 1];
            b[j] -= m * c[j - 1];
            d[j] -= m * d[j - 1];
        }
        let mut un = vec![0.0; jn];
        un[jn - 1] = d[jn - 1] / b[jn - 1];
        for j in (0..jn - 1).rev() {
            un[j] = (d[j] - c[j] * un[j + 1]) / b[j];
        }
        un[0] = 0.0;
        for j in 1..jn {
            let dudx = 0.5 * ((un[j] - uu[j]) + (un[j - 1] - uu[j - 1])) / dx;
            vv[j] = vv[j - 1] - (y[j] - y[j - 1]) * dudx;
        }
        uu = un;
        x += dx;
        if x >= stations[next] {
            out.push(2.0 * nu * uu[1] / y[1] / (u * u));
            profiles.push((y.clone(), uu.clone()));
            next += 1;
        }
    }
    (out, profiles)
}

fn interp(prof: &(Vec<f64>, Vec<f64>), yy: f64) -> f64 {
    let (y, u) = prof;
    let j = y.iter().position(|&v| v >= yy).unwrap_or(y.len() - 1).max(1);
    let t = (yy - y[j - 1]) / (y[j] - y[j - 1]);
    u[j - 1] + t * (u[j] - u[j - 1])
}

/// One long turbulent plate (the `LBM_WALL_LONG` plate of turbulent.rs); returns the report
/// lines.
fn turbulent_plate_case(y_wall: f64, y_min: f64, q: f64, blend: bool) -> Vec<String> {
    let (u, nu) = (0.1, 2.0e-5);
    let (nx, ny, x_le) = (940usize, 48usize, 40.0);
    let stations = [100.0, 200.0, 350.0, 500.0, 650.0, 800.0];
    let (reference, ref_prof) = bl_reference(u, nu, &stations);
    let mut params = Params::<f64>::new(nu, 0.6);
    params.c_wale = 0.0;
    let mut sim = plate_sim(nx, ny, x_le, y_wall, u, params, wm(y_min));
    sim.set_min_quality(q);
    sim.set_wall_model_variant(variant_from_env());
    if blend {
        sim.set_wall_blend(Some(blend_rule()));
    }
    sim.set_mixing_length(Some(MixingLength {
        kappa: KAPPA,
        distance: Box::new(move |p| {
            if p[0] >= x_le {
                (p[1] - y_wall).max(0.0)
            } else {
                1e9
            }
        }),
        l_max: Box::new(move |p| 0.09 * delta99(p[0] - x_le, u, nu)),
    }));
    let flow_through = (nx as f64 / u) as usize;
    let t = std::time::Instant::now();
    let mut finite = true;
    for _ in 0..3 {
        sim.run(flow_through / 2);
        finite &= sim.macroscopic().iter().all(|m| m.iter().all(|v| v.is_finite()));
        if !finite {
            break;
        }
    }
    let mut lines = vec![format!(
        "wall at y = {y_wall}, y_min {y_min}, q {q}{}: {} steps in {:.0} s, finite {finite}, group members {}",
        if blend { ", sigma_w rule" } else { "" },
        sim.steps(),
        t.elapsed().as_secs_f64(),
        sim.grouped_nodes()
    )];
    if !finite {
        return lines;
    }
    let mut acc = ColumnStress::new(nx);
    for _ in 0..500 {
        sim.step();
        acc.add(&sim);
    }
    let walls = sim.node_walls();
    let geo = sim.geometry();
    let (mut worst_white, mut worst_ref) = (0.0f64, 0.0f64);
    for (k, &xs) in stations.iter().enumerate() {
        let x = (x_le + xs) as usize;
        let xd = x as f64 + 0.5 - x_le;
        let re = u * xd / nu;
        let cf = acc.tau(x) / (0.5 * u * u);
        let mut ypl = Vec::new();
        for (b, node) in geo.nodes.iter().enumerate() {
            if node.cell[0] == x as i64 && walls[b].u_tau > 0.0 && !node.ghost {
                ypl.push(format!(
                    "{:.0}(row {}, y {:.2})",
                    walls[b].sample.1 * walls[b].u_tau / nu,
                    node.cell[1],
                    walls[b].sample.1
                ));
            }
        }
        let d99 = delta99(xd, u, nu);
        let (w, r) = (white(re), reference[k]);
        if d99 >= 10.0 {
            worst_white = worst_white.max((cf / w - 1.0).abs());
            worst_ref = worst_ref.max((cf / r - 1.0).abs());
        }
        lines.push(format!(
            "  x - x_le = {xd:6.1}  delta99 ~ {d99:4.1} cells  Cf = {cf:.4e}  vs White {:+.3}  vs reference {:+.3}  samples y+ {}",
            cf / w - 1.0,
            cf / r - 1.0,
            ypl.join(",")
        ));
    }
    lines.push(format!(
        "  where delta99 >= 10 cells: largest |Cf / White - 1| = {worst_white:.3}, largest |Cf / reference - 1| = {worst_ref:.3}"
    ));
    // profile at x - x_le = 650 against the reference, by node centroid
    let mac = sim.macroscopic();
    let x650 = (x_le + 650.0) as i64;
    let mut prof = Vec::new();
    for (b, node) in geo.nodes.iter().enumerate() {
        if node.cell[0] == x650 && !node.ghost && node.cell[1] < 10 {
            let d = node.centroid[1] - y_wall;
            let r = interp(&ref_prof[4], d) / u;
            prof.push(format!("y {d:.2} u/U {:.3} (ref {r:.3})", mac[b][1] / u));
        }
    }
    lines.push(format!("  profile at x - x_le = 650: {}", prof.join(" | ")));
    lines
}

#[test]
#[ignore = "five to ten minutes; writes runs/wall_choices/plate_y_min.txt"]
fn plate_y_min_and_quality() {
    // LBM_PLATE_CASES = "y_wall:y_min:q[:blend];..." (blend 1: sigma_w rule); the default
    // holds the cases whose sampling
    // differs from y_min = 0.75 (the runs of turbulent.rs, runs/wall/turbulent_plate_long*)
    let cases: Vec<(f64, f64, f64, bool)> = std::env::var("LBM_PLATE_CASES")
        .ok()
        .map(|s| {
            s.split(';')
                .filter_map(|c| {
                    let v: Vec<f64> = c.split(':').filter_map(|t| t.parse().ok()).collect();
                    (v.len() >= 3).then(|| (v[0], v[1], v[2], v.get(3).is_some_and(|&b| b != 0.0)))
                })
                .collect()
        })
        .unwrap_or_else(|| {
            vec![
                (0.0, 0.5, 0.1, false),
                (0.7, 1.0, 0.1, false),
                (0.85, 0.5, 0.1, false),
                (0.85, 0.75, 0.1, false),
            ]
        });
    let name = std::env::var("LBM_PLATE_OUT").unwrap_or_else(|_| "plate_y_min.txt".into());
    let mut f = out(&name);
    tee(
        &mut f,
        "long turbulent flat plate of turbulent.rs (U 0.1, nu 2e-5, 940 x 48, mixing length), wall model Spalding; Cf from the momentum the wall takes, averaged over 500 steps",
    );
    let results: Vec<Vec<String>> = cases
        .par_iter()
        .map(|&(y, ym, q, bl)| turbulent_plate_case(y, ym, q, bl))
        .collect();
    for r in results {
        for l in r {
            tee(&mut f, &l);
        }
    }
}

// ---------------------------------------------------------------------------------------
// Laminar flat plate with WALE on: what each wall-node eddy-viscosity policy does where the
// flow is laminar.
// ---------------------------------------------------------------------------------------

fn laminar_plate_case(y_wall: f64, policy: WallNodeEddy, nu: f64) -> (Vec<f64>, f64, bool) {
    let u = 0.08;
    let (nx, ny, x_le) = (230usize, 40usize, 20.0);
    let stations = [50usize, 75, 100, 125, 150];
    let params = Params::<f64>::new(nu, 0.6);
    let mut sim = plate_sim(nx, ny, x_le, y_wall, u, params, wm(0.75));
    previous_reflection(&mut sim);
    sim.set_wall_node_eddy(policy);
    let flow_through = (nx as f64 / u) as usize;
    sim.run(3 * flow_through);
    let finite = sim.macroscopic().iter().all(|m| m.iter().all(|v| v.is_finite()));
    let mut acc = ColumnStress::new(nx);
    for _ in 0..400 {
        sim.step();
        acc.add(&sim);
    }
    let wall_nut = {
        let walls = sim.node_walls();
        let nut = sim.eddy_viscosity();
        let geo = sim.geometry();
        let (mut s, mut c) = (0.0, 0);
        for (b, node) in geo.nodes.iter().enumerate() {
            let xs = node.cell[0] as f64 - x_le;
            if walls[b].area > 0.0 && !node.ghost && (75.0..=150.0).contains(&xs) {
                s += nut[b];
                c += 1;
            }
        }
        s / c.max(1) as f64
    };
    let cf = stations
        .iter()
        .map(|&xs| acc.tau(x_le as usize + xs) / (0.5 * u * u))
        .collect();
    (cf, wall_nut, finite)
}

#[test]
#[ignore = "a few minutes; writes runs/wall_choices/laminar_plate_eddy.txt"]
fn laminar_plate_eddy_policy() {
    let nu: f64 = std::env::var("LBM_LAM_NU")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8e-4);
    let u = 0.08;
    let stations = [50usize, 75, 100, 125, 150];
    let mut f = out("laminar_plate_eddy.txt");
    tee(
        &mut f,
        &format!(
            "laminar flat plate, U {u}, nu {nu} (Re per cell {:.0}), 230 x 40, WALE C_w 0.325 on, wall model Spalding y_min 0.75; Cf / Blasius - 1 at x - x_le = {stations:?}; wall-node nu_t averaged over 75..150",
            u / nu
        ),
    );
    let policies = [
        ("WALE (as is)", WallNodeEddy::Subgrid),
        ("kappa u_tau y", WallNodeEddy::LogLaw { damping: None }),
        ("kappa u_tau y, damped A+ 26", WallNodeEddy::LogLaw { damping: Some(26.0) }),
        ("max(WALE, kappa u_tau y)", WallNodeEddy::Larger { damping: None }),
        ("max, damped A+ 26", WallNodeEddy::Larger { damping: Some(26.0) }),
        ("wall law nu (dy+/du+ - 1)", WallNodeEddy::WallLaw),
    ];
    let mut cases = Vec::new();
    for y_wall in [0.0, 0.35, 0.7] {
        for (label, p) in policies {
            cases.push((y_wall, label, p));
        }
    }
    let results: Vec<_> = cases
        .par_iter()
        .map(|&(y, _, p)| laminar_plate_case(y, p, nu))
        .collect();
    for ((y, label, _), (cf, nut, finite)) in cases.iter().zip(&results) {
        let errs: Vec<String> = stations
            .iter()
            .zip(cf)
            .map(|(&xs, c)| {
                let re = u * (xs as f64 + 0.5) / nu;
                format!("{:+.3}", c / (0.664 / re.sqrt()) - 1.0)
            })
            .collect();
        tee(
            &mut f,
            &format!(
                "  wall at y = {y:<4} {label:<30} Cf / Blasius - 1: {}  wall-node nu_t / nu {:.3}  finite {finite}",
                errs.join(" "),
                nut / nu
            ),
        );
    }
}

// ---------------------------------------------------------------------------------------
// Threshold q on inclined walls, down to q = 0 (no groups): the steady channel of
// rans_channel_sweep.
// ---------------------------------------------------------------------------------------

#[test]
#[ignore = "about ten minutes on 8 threads; writes runs/wall_choices/rans_quality.txt"]
fn rans_quality_scan() {
    let mut f = out("rans_quality.txt");
    let a_plus = a_plus_for_intercept(5.2);
    let h = 24.0;
    let (u_tau, nu) = (0.004, 2.0e-5);
    let steps = les_env("LBM_RANS_STEPS", 20_000);
    let qs: Vec<f64> = std::env::var("LBM_RANS_Q")
        .ok()
        .map(|s| s.split(',').filter_map(|t| t.parse().ok()).collect())
        .unwrap_or_else(|| vec![0.0, 0.005, 0.02, 0.05, 0.1, 0.2]);
    let set = RansSetup {
        u_tau,
        nu,
        a_plus,
        steps,
    };
    tee(
        &mut f,
        &format!(
            "steady turbulent channel of rans_channel_sweep (H ~ {h}, Re_tau 2400), inclined walls, y_min 0.75, {steps} steps; threshold q of the groups"
        ),
    );
    let geoms: Vec<ChanGeom> = rans_geoms(h).into_iter().filter(|g| g.p != 0).collect();
    let refs: Vec<RansRef> = geoms
        .par_iter()
        .map(|g| RansRef::new(0.5 * g.h, u_tau, nu, a_plus))
        .collect();
    let mut runs = Vec::new();
    for (i, g) in geoms.iter().enumerate() {
        for &q in &qs {
            runs.push((i, *g, q));
        }
    }
    let results: Vec<RansResult> = runs
        .par_iter()
        .map(|&(i, g, q)| rans_channel(g, set, 0.75, q, &refs[i]))
        .collect();
    for ((_, g, q), r) in runs.iter().zip(&results) {
        tee(
            &mut f,
            &format!(
                "  {:<26} q {q:<5}  U_b err {:+.4} (half {:+.4})  outer {:.4}  wall {:.4}  grouped {}/{}  finite {}",
                g.label(),
                r.ub_err,
                r.ub_err_half,
                r.outer_err,
                r.wall_err,
                r.grouped,
                r.collecting,
                r.finite
            ),
        );
    }
}

/// Where a plate run first goes wrong: `LBM_PB=y_wall,q,y_min,nx,blend` (defaults 0.95, 0.1,
/// 0.75, 440, 0; blend 1 turns the sigma_w rule on); prints the node with the largest |u - U| every 100 steps until the run stops being
/// finite.
#[test]
#[ignore = "debugging aid"]
fn plate_blowup_debug() {
    let v: Vec<f64> = std::env::var("LBM_PB")
        .unwrap_or_default()
        .split(',')
        .filter_map(|t| t.parse().ok())
        .collect();
    let get = |i: usize, d: f64| v.get(i).copied().unwrap_or(d);
    let (y_wall, q, y_min, nx) = (get(0, 0.95), get(1, 0.1), get(2, 0.75), get(3, 440.0) as usize);
    let (u, nu, ny, x_le) = (0.1, 2.0e-5, 48usize, 40.0);
    let mut params = Params::<f64>::new(nu, 0.6);
    params.c_wale = 0.0;
    let mut sim = plate_sim(nx, ny, x_le, y_wall, u, params, wm(y_min));
    sim.set_wall_model_variant(WallModelVariant::default());
    sim.set_min_quality(q);
    if get(4, 0.0) != 0.0 {
        sim.set_wall_blend(Some(blend_rule()));
    }
    sim.set_mixing_length(Some(MixingLength {
        kappa: KAPPA,
        distance: Box::new(move |p| {
            if p[0] >= x_le {
                (p[1] - y_wall).max(0.0)
            } else {
                1e9
            }
        }),
        l_max: Box::new(move |p| 0.09 * delta99(p[0] - x_le, u, nu)),
    }));
    let qual = sim.node_quality();
    let owner = sim.group_owner().to_vec();
    for k in 0..60 {
        sim.run(100);
        let geo = sim.geometry();
        let mac = sim.macroscopic();
        let mut worst = (0.0f64, 0usize);
        let mut bad = None;
        for (b, m) in mac.iter().enumerate() {
            if !m.iter().all(|x| x.is_finite()) {
                bad.get_or_insert(b);
                continue;
            }
            let d = ((m[1] - u).powi(2) + m[2].powi(2)).sqrt() + m[0].abs();
            if d > worst.0 {
                worst = (d, b);
            }
        }
        let b = bad.unwrap_or(worst.1);
        let n = &geo.nodes[b];
        println!(
            "step {:5}: {} node cell {:?} V {:.3} g {:.4} owner {} drho {:+.3e} u {:+.4} v {:+.4} (|u-U|+|drho| {:.3e})",
            (k + 1) * 100,
            if bad.is_some() { "first non-finite" } else { "worst" },
            n.cell,
            n.volume,
            qual[b],
            if owner[b] as usize == b { "self".to_string() } else { format!("{:?}", geo.nodes[owner[b] as usize].cell) },
            mac[b][0],
            mac[b][1],
            mac[b][2],
            worst.0
        );
        if bad.is_some() {
            break;
        }
    }
}

// ---------------------------------------------------------------------------------------
// The mass-neutral term lambda of the reflection on inclined walls: one per node (the spec),
// none, or one for all walls; the tangential system with M' (the spec) or with M.
// ---------------------------------------------------------------------------------------

/// The variants compared: label and variant.
fn lambda_variants() -> Vec<(&'static str, WallModelVariant)> {
    let d = WallModelVariant::default();
    vec![
        ("lambda per node, M' (previous spec)", d),
        (
            "lambda 0, M' (no_lambda)",
            WallModelVariant {
                no_lambda: true,
                ..d
            },
        ),
        (
            "lambda 0, M",
            WallModelVariant {
                no_lambda: true,
                full_m: true,
                ..d
            },
        ),
        (
            "lambda global, M",
            WallModelVariant {
                lambda_global: true,
                full_m: true,
                ..d
            },
        ),
        (
            "lambda global, M, even eq",
            WallModelVariant {
                lambda_global: true,
                full_m: true,
                even_eq: true,
                ..d
            },
        ),
        (
            "lambda 0, M, even eq",
            WallModelVariant {
                no_lambda: true,
                full_m: true,
                even_eq: true,
                ..d
            },
        ),
        (
            "lambda 0, M, even eq, flux",
            WallModelVariant {
                no_lambda: true,
                full_m: true,
                even_eq: true,
                flux_mass: true,
                ..d
            },
        ),
        (
            "lambda 0, M, even eq, flux, g_t off-wall",
            WallModelVariant {
                no_lambda: true,
                full_m: true,
                even_eq: true,
                flux_mass: true,
                g_tangent_wallless: true,
                ..d
            },
        ),
        (
            "lambda 0, M, even eq, flux, g 0 unanchored",
            WallModelVariant {
                no_lambda: true,
                full_m: true,
                even_eq: true,
                flux_mass: true,
                g_zero_unanchored: true,
                ..d
            },
        ),
        (
            "spec, stress by capacity",
            WallModelVariant {
                phi_capacity: true,
                ..WallModelVariant::SPEC
            },
        ),
        (
            "spec, stress by capacity, seen X",
            WallModelVariant {
                phi_capacity: true,
                x_seen: true,
                ..WallModelVariant::SPEC
            },
        ),
        ("wall elements (surfels)", WallModelVariant::SURFEL),
    ]
}

/// `LBM_LAMBDA_PICK`: indices into [`lambda_variants`] (default all).
fn lambda_pick() -> Vec<usize> {
    let n = lambda_variants().len();
    std::env::var("LBM_LAMBDA_PICK")
        .ok()
        .map(|s| s.split(',').filter_map(|t| t.parse().ok()).filter(|&i| i < n).collect())
        .unwrap_or_else(|| (0..n).collect())
}

/// Channel of height `h` between plane walls at slope `tan p/q`, period at least `h + 2.5`
/// (`p = 0`: walls along the lattice, cut at `a`).
fn inclined(p: u32, q: u32, a: f64, h: f64) -> ChanGeom {
    if p == 0 {
        ChanGeom {
            p,
            q,
            k: (h + 3.0).ceil() as usize,
            a,
            h,
        }
    } else {
        let r = f64::from(p * p + q * q).sqrt();
        ChanGeom {
            p,
            q,
            k: ((h + 2.5) * r / f64::from(p * q)).ceil() as usize,
            a,
            h,
        }
    }
}

struct Moving {
    finite: bool,
    drift: f64,
    drho: f64,
    mass: f64,
    rate: f64,
}

/// Parallel flow `u` between walls moving with it (an exact solution): drift from the
/// initial state, largest `|rho - 1|`, relative mass change, and the growth rate of a 1e-12
/// density perturbation.
fn moving_walls(
    g: ChanGeom,
    u: f64,
    nu: f64,
    rule: WallRule,
    var: WallModelVariant,
    steps: usize,
) -> Moving {
    let (ch, n) = g.channel();
    let t = ch.tangent();
    let uw = t.map(|v| u * v);
    let make = |perturb: bool| {
        let mesh = ch.mesh(n[0] as f64, n[1] as f64, -2.0, 3.0);
        let geo = geometry(&mesh, n, P3, 1, |_| uw);
        let mut params = Params::<f64>::new(nu, 0.6);
        params.sigma = 0.98;
        let mut sim = WallSim::new(geo, params, FP, rule);
        sim.set_wall_node_eddy(WallNodeEddy::Subgrid); // measured before spec 5.3
        sim.set_min_quality(0.2);
        sim.set_wall_model_variant(var);
        let lat = lbm_ref::Lattice::<f64>::new();
        let nodes: Vec<[f64; 3]> = sim.geometry().nodes.iter().map(|n| n.centroid).collect();
        for (b, x) in nodes.iter().enumerate() {
            let d = if perturb { 1e-12 * (2.0 * hash01(*x) - 1.0) } else { 0.0 };
            sim.populations_mut()[b] = equilibrium(&lat, 1.0 + d, &uw);
        }
        sim
    };
    let mut base = make(false);
    let mut pert = make(true);
    let f0: Vec<[f64; 27]> = base.populations().to_vec();
    let m0 = base.totals().0;
    let diff = |a: &WallSim, b: &WallSim| {
        let mut m = 0.0f64;
        for (x, y) in a.populations().iter().zip(b.populations()) {
            for q in 0..27 {
                m = m.max((x[q] - y[q]).abs());
            }
        }
        m
    };
    let warm = 1000.min(steps / 4);
    base.run(warm);
    pert.run(warm);
    let d1 = diff(&base, &pert).max(1e-300);
    base.run(steps - warm);
    pert.run(steps - warm);
    let d2 = diff(&base, &pert);
    let finite = base
        .populations()
        .iter()
        .all(|f| f.iter().all(|v| v.is_finite()));
    let mut drift = 0.0f64;
    for (x, y) in base.populations().iter().zip(&f0) {
        for q in 0..27 {
            drift = drift.max((x[q] - y[q]).abs());
        }
    }
    let geo = base.geometry();
    let mac = base.macroscopic();
    let drho = (0..geo.nodes.len())
        .filter(|&b| !geo.nodes[b].ghost)
        .map(|b| mac[b][0].abs())
        .fold(0.0, f64::max);
    let vol: f64 = geo.nodes.iter().filter(|x| !x.ghost).map(|x| x.volume).sum();
    let mass = (base.totals().0 - m0).to_f64() / vol;
    let rate = if d2.is_finite() {
        (d2 / d1).ln() / (steps - warm) as f64
    } else {
        f64::INFINITY
    };
    Moving {
        finite,
        drift,
        drho,
        mass,
        rate,
    }
}

#[test]
#[ignore = "a few minutes on 12 threads; writes runs/wall_choices/lambda_moving.txt"]
fn lambda_moving_walls() {
    let mut f = out(&std::env::var("LBM_MOVING_OUT").unwrap_or_else(|_| "lambda_moving.txt".into()));
    let steps = les_env("LBM_STAB_STEPS", 20_000);
    let nu = 1e-5;
    tee(
        &mut f,
        &format!(
            "parallel flow between walls moving with the fluid (exact solution), H = 8, nu {nu:.0e}, sigma 0.98, WALE on, q 0.2, {steps} steps"
        ),
    );
    tee(
        &mut f,
        "drift = max |f(t) - f(0)|; drho = max |rho - 1|; mass = change of the total / volume; growth = ln(|f_pert - f_base| end / step 1000) / steps",
    );
    let geoms = [
        inclined(0, 0, 1.35, 8.0),
        inclined(1, 3, 0.37, 8.0),
        inclined(1, 2, 0.37, 8.0),
        inclined(2, 3, 0.37, 8.0),
        inclined(1, 1, 0.37, 8.0),
    ];
    let pick = lambda_pick();
    let mut cases: Vec<(String, WallRule, WallModelVariant)> = lambda_variants()
        .into_iter()
        .enumerate()
        .filter(|(i, _)| pick.contains(i))
        .map(|(_, (l, v))| (format!("wall model, {l}"), wm(0.75), v))
        .collect();
    if std::env::var("LBM_MOVING_BB").map(|v| v != "0").unwrap_or(true) {
        cases.push((
            "bounce-back, lambda per node (spec)".into(),
            WallRule::BounceBack,
            WallModelVariant::default(),
        ));
        cases.push((
            "bounce-back, lambda 0".into(),
            WallRule::BounceBack,
            WallModelVariant {
                no_lambda: true,
                ..WallModelVariant::default()
            },
        ));
    }
    let us = [0.02, 0.05, 0.1, 0.2];
    let mut runs = Vec::new();
    for (gi, _) in geoms.iter().enumerate() {
        for (ci, _) in cases.iter().enumerate() {
            for &u in &us {
                runs.push((gi, ci, u));
            }
        }
    }
    let started = std::time::Instant::now();
    let res: Vec<Moving> = runs
        .par_iter()
        .map(|&(gi, ci, u)| moving_walls(geoms[gi], u, nu, cases[ci].1, cases[ci].2, steps))
        .collect();
    tee(
        &mut f,
        &format!("{} runs in {:.0} s", runs.len(), started.elapsed().as_secs_f64()),
    );
    let mut last = (usize::MAX, usize::MAX);
    for (&(gi, ci, u), r) in runs.iter().zip(&res) {
        if (gi, ci) != last {
            tee(&mut f, &format!("{}, {}:", geoms[gi].label(), cases[ci].0));
            last = (gi, ci);
        }
        tee(
            &mut f,
            &format!(
                "    u {u:.2}  finite {:<5}  drift {:.1e}  drho {:.1e}  mass {:+.1e}  growth {:+.2e}",
                r.finite, r.drift, r.drho, r.mass, r.rate
            ),
        );
    }
}

#[test]
#[ignore = "about ten minutes on 12 threads; writes runs/wall_choices/lambda_rans.txt"]
fn lambda_rans_channel() {
    let mut f = out(&std::env::var("LBM_LAMBDA_OUT").unwrap_or_else(|_| "lambda_rans.txt".into()));
    let a_plus = a_plus_for_intercept(5.2);
    let h = 24.0;
    let (u_tau, nu) = (0.004, 2.0e-5);
    let steps = les_env("LBM_RANS_STEPS", 20_000);
    let set = RansSetup {
        u_tau,
        nu,
        a_plus,
        steps,
    };
    tee(
        &mut f,
        &format!(
            "steady turbulent channel of rans_channel_sweep (H ~ {h}, Re_tau 2400), y_min 0.75, {steps} steps; the mass-neutral term lambda"
        ),
    );
    tee(
        &mut f,
        "U_b err = U_b / reference - 1 (end, half); outer / wall = max |u - u_ref| / u_centre; mass = change of the total / volume; drho = max |rho - 1| at wall nodes / elsewhere",
    );
    let geoms: Vec<ChanGeom> = rans_geoms(h)
        .into_iter()
        .filter(|g| g.p != 0 || (g.a - 1.3).abs() < 1e-9)
        .collect();
    let refs: Vec<RansRef> = geoms
        .par_iter()
        .map(|g| RansRef::new(0.5 * g.h, u_tau, nu, a_plus))
        .collect();
    let vars = lambda_variants();
    let pick = lambda_pick();
    let mut runs = Vec::new();
    for (i, _) in geoms.iter().enumerate() {
        for &vi in &pick {
            runs.push((i, vi, 0.2));
            if vi >= 2 {
                runs.push((i, vi, 0.0));
            }
        }
    }
    let started = std::time::Instant::now();
    let results: Vec<RansResult> = runs
        .par_iter()
        .map(|&(i, vi, q)| rans_channel_var(geoms[i], set, 0.75, q, &refs[i], vars[vi].1))
        .collect();
    tee(
        &mut f,
        &format!("{} runs in {:.0} s", runs.len(), started.elapsed().as_secs_f64()),
    );
    let mut last = usize::MAX;
    for (&(i, vi, q), r) in runs.iter().zip(&results) {
        if i != last {
            tee(&mut f, &format!("{}:", geoms[i].label()));
            last = i;
        }
        tee(
            &mut f,
            &format!(
                "    {:<28} q {q:.1}  U_b err {:+.4} (half {:+.4})  outer {:.4}  wall {:.4}  mass {:+.1e}  drho {:.1e} / {:.1e}  grouped {}/{}  finite {}",
                vars[vi].0,
                r.ub_err,
                r.ub_err_half,
                r.outer_err,
                r.wall_err,
                r.mass_drift,
                r.drho_wall,
                r.drho_rest,
                r.grouped,
                r.collecting,
                r.finite
            ),
        );
    }
}

/// Per slope: the tangential part of the collected first moment `t.s` against the collected
/// weight `W` and the node volume, over the collecting nodes of the RANS channels.
#[test]
#[ignore = "seconds; writes runs/wall_choices/lambda_geometry.txt"]
fn lambda_geometry_stats() {
    let mut f = out("lambda_geometry.txt");
    tee(
        &mut f,
        "collecting nodes of the RANS channels (H ~ 24): per-node lambda source 6 rho s.U is 6 rho (t.s) U; columns: max |t.s|, max |t.s| / W, max |t.s| / V, min V, min W, sum |t.s| / wall length",
    );
    let lat = lbm_ref::Lattice::<f64>::new();
    for g in rans_geoms(24.0).into_iter().filter(|g| g.p != 0 || (g.a - 1.3).abs() < 1e-9) {
        let (ch, n) = g.channel();
        let mesh = ch.mesh(n[0] as f64, n[1] as f64, -2.0, 3.0);
        let geo = geometry(&mesh, n, P3, 1, |_| [0.0; 3]);
        let t = ch.tangent();
        let (mut ts_max, mut ts_w, mut ts_v, mut vmin, mut wmin, mut ts_sum) =
            (0.0f64, 0.0f64, 0.0f64, f64::INFINITY, f64::INFINITY, 0.0);
        let mut count = 0;
        for (b, node) in geo.nodes.iter().enumerate() {
            if node.ghost {
                continue;
            }
            let cv = &geo.collected[b];
            let (mut w, mut s) = (0.0, [0.0; 3]);
            for p in 0..27 {
                w += cv[p] * lat.w[p];
                for a in 0..3 {
                    s[a] += cv[p] * lat.w[p] * f64::from(lbm_core::C[p][a]);
                }
            }
            if w <= 0.0 {
                continue;
            }
            count += 1;
            let ts = (s[0] * t[0] + s[1] * t[1] + s[2] * t[2]).abs();
            ts_max = ts_max.max(ts);
            ts_w = ts_w.max(ts / w);
            ts_v = ts_v.max(ts / node.volume);
            vmin = vmin.min(node.volume);
            wmin = wmin.min(w);
            ts_sum += ts;
        }
        // two walls, each of length n[0] n[1] / ... : use the period count along x
        let length = 2.0 * (n[0] as f64).hypot(n[1] as f64);
        tee(
            &mut f,
            &format!(
                "  {:<26} nodes {count:4}  max |t.s| {ts_max:.4}  max |t.s|/W {ts_w:.3}  max |t.s|/V {ts_v:.4}  min V {vmin:.4}  min W {wmin:.5}  sum |t.s| / length {:.4}",
                g.label(),
                ts_sum / length
            ),
        );
    }
}

/// Where flow along walls moving with it stops being a fixed point:
/// `LBM_FP=p,q,a,u,rule,var` (rule 0 bounce-back, 1 wall model; var as `LBM_VAR`, given
/// separately in `LBM_VAR`).
#[test]
#[ignore = "debugging aid"]
fn lambda_fixed_point_debug() {
    let v: Vec<f64> = std::env::var("LBM_FP")
        .unwrap_or("1,2,0.37,0.02,0".into())
        .split(',')
        .map(|t| t.parse().unwrap())
        .collect();
    let (p, q, a, u, rule) = (v[0] as u32, v[1] as u32, v[2], v[3], v[4] as usize);
    let g = inclined(p, q, a, 8.0);
    let (ch, n) = g.channel();
    let t = ch.tangent();
    let uw = t.map(|x| u * x);
    let mesh = ch.mesh(n[0] as f64, n[1] as f64, -2.0, 3.0);
    let geo = geometry(&mesh, n, P3, 1, |_| uw);
    let lat = lbm_ref::Lattice::<f64>::new();
    // 1. inflow identity I_q(b) + C_opp(q)(b) = V_b
    let mut worst = (0.0f64, 0usize, 0usize);
    for (b, node) in geo.nodes.iter().enumerate() {
        if node.ghost {
            continue;
        }
        for qq in 0..27 {
            let inflow: f64 = geo.in_links(b, qq).iter().map(|l| l.volume).sum();
            let e = (inflow + geo.collected[b][26 - qq] - node.volume).abs();
            if e > worst.0 {
                worst = (e, b, qq);
            }
        }
    }
    println!(
        "box {:?}, {} nodes; max |I_q + C_opp(q) - V| = {:.3e} at node {} cell {:?} q {} V {:.4}",
        n,
        geo.nodes.len(),
        worst.0,
        worst.1,
        geo.nodes[worst.1].cell,
        worst.2,
        geo.nodes[worst.1].volume
    );
    // 2. sum of s per wall (split by the side of the channel)
    let mut sums = [[0.0f64; 3]; 2];
    let mut cs = [[0.0f64; 27]; 2];
    for (b, node) in geo.nodes.iter().enumerate() {
        if node.ghost {
            continue;
        }
        let side = usize::from(ch.s(node.centroid) > 0.5 * ch.h);
        for pp in 0..27 {
            let c = geo.collected[b][pp];
            cs[side][pp] += c;
            for k in 0..3 {
                sums[side][k] += c * lat.w[pp] * f64::from(lbm_core::C[pp][k]);
            }
        }
    }
    for side in 0..2 {
        let s = sums[side];
        println!(
            "wall {side}: sum s = ({:+.6e}, {:+.6e}, {:+.6e}), t.sum s = {:+.3e}",
            s[0],
            s[1],
            s[2],
            s[0] * t[0] + s[1] * t[1] + s[2] * t[2]
        );
    }
    // collected volume per direction against area |c.n| (wall area of one wall = box length
    // along the wall)
    let len = (n[0] as f64).hypot(n[1] as f64) * (n[0] as f64 * n[1] as f64)
        / ((n[0] as f64).hypot(n[1] as f64)).powi(2)
        * 0.0;
    let _ = len;
    let area: f64 = geo
        .nodes
        .iter()
        .filter(|nd| !nd.ghost && ch.s(nd.centroid) < 0.5 * ch.h)
        .map(|nd| nd.wall_area)
        .sum();
    let nrm = [-t[1], t[0], 0.0];
    let mut worst_c = (0.0f64, 0usize);
    for pp in 0..27 {
        let c = lbm_core::C[pp];
        let cn = (f64::from(c[0]) * nrm[0] + f64::from(c[1]) * nrm[1]).abs();
        let e0 = (cs[0][pp] - area * cn).abs();
        let e1 = (cs[1][pp] - area * cn).abs();
        let e = e0.min(e1).max(0.0);
        let _ = e;
        let em = e0.min((cs[0][26 - pp] - area * cn).abs());
        if em > worst_c.0 {
            worst_c = (em, pp);
        }
    }
    println!(
        "wall 0 area {area:.4}; per direction sum C_p vs area |c_p.n| (either orientation): worst {:.3e} at p {}",
        worst_c.0, worst_c.1
    );
    // 3. one step from the exact state, then longer
    let mut params = Params::<f64>::new(1e-5, 0.6);
    params.sigma = 0.98;
    if std::env::var("LBM_FP_WALE0").is_ok() {
        params.c_wale = 0.0;
    }
    let r = if rule == 0 { WallRule::BounceBack } else { wm(0.75) };
    let mut sim = WallSim::new(geo, params, FP, r);
    sim.set_min_quality(0.2);
    sim.set_wall_model_variant(variant_from_env());
    let nn = sim.geometry().nodes.len();
    for b in 0..nn {
        sim.populations_mut()[b] = equilibrium(&lat, 1.0, &uw);
    }
    let f0: Vec<[f64; 27]> = sim.populations().to_vec();
    let vol: f64 = sim.geometry().nodes.iter().filter(|x| !x.ghost).map(|x| x.volume).sum();
    let m0 = sim.totals().0;
    let mut done = 0;
    for target in [1usize, 2, 10, 100, 1000, 10000] {
        sim.run(target - done);
        done = target;
        let geo = sim.geometry();
        let mac = sim.macroscopic();
        let (mut df, mut wb, mut wq) = (0.0f64, 0, 0);
        for b in 0..nn {
            for qq in 0..27 {
                let e = (sim.populations()[b][qq] - f0[b][qq]).abs();
                if e > df {
                    df = e;
                    wb = b;
                    wq = qq;
                }
            }
        }
        let (mut dr, mut rb) = (0.0f64, 0);
        for b in 0..nn {
            if mac[b][0].abs() > dr {
                dr = mac[b][0].abs();
                rb = b;
            }
        }
        let node = &geo.nodes[wb];
        println!(
            "step {target:5}: mass change / volume {:+.3e}  max |f - f0| {df:.3e} at node {wb} cell {:?} V {:.4} q {wq} C_q {:.4} C_opp {:.4}  max |drho| {dr:.3e} at cell {:?} V {:.4}",
            ((sim.totals().0 - m0).to_f64()) / vol,
            node.cell,
            node.volume,
            geo.collected[wb][wq],
            geo.collected[wb][26 - wq],
            geo.nodes[rb].cell,
            geo.nodes[rb].volume
        );
    }
}

// ---------------------------------------------------------------------------------------
// Closed box: total mass of a cavity with walls inclined to the lattice while a sound pulse
// or a vortex decays.
// ---------------------------------------------------------------------------------------

/// Fluid inside a square of side `side` turned by `atan(p/q)` (`p = 0`: along the lattice),
/// centred slightly off the middle of the periodic box `n x n x 1`; the walls close it.
fn closed_box(n: usize, side: f64, p: u32, q: u32) -> lbm_wall::WallGeometry {
    let alpha = f64::from(p).atan2(f64::from(q));
    let (c, s) = (alpha.cos(), alpha.sin());
    let ctr = [0.5 * n as f64 + 0.137, 0.5 * n as f64 - 0.211];
    let h = 0.5 * side;
    let poly: Vec<(f64, f64)> = [(-h, -h), (h, -h), (h, h), (-h, h)]
        .iter()
        .map(|&(x, y)| (ctr[0] + c * x - s * y, ctr[1] + s * x + c * y))
        .collect();
    let mesh = prism(&poly, -2.0, 3.0);
    let surface = Surface::new(
        &mesh,
        SurfaceOptions {
            sign: None,
            fluid: FluidSide::Inside,
        },
    );
    let frame = GridFrame::new(vec3(0.0, 0.0, 0.0), 1.0);
    lbm_wall::WallGeometry::from_surface(&surface, &frame, 1, [n, n, 1], P3, |_| [0.0; 3])
}

struct BoxRun {
    /// Change of the total mass / fluid volume at each checkpoint.
    mass: Vec<f64>,
    /// Largest |u| at each checkpoint.
    umax: Vec<f64>,
    finite: bool,
    stats: Option<lbm_wall::MassGraphStats>,
    wall_nodes: usize,
}

/// A closed box (`closed_box(40, 26, p, q)`, nu 0.01, WALE on) started from a density pulse
/// (`swirl` false) or a Gaussian vortex.
fn closed_box_run(
    p: u32,
    q: u32,
    swirl: bool,
    rule: WallRule,
    var: WallModelVariant,
    quality: f64,
    checkpoints: &[usize],
) -> BoxRun {
    let n = 40;
    let geo = closed_box(n, 26.0, p, q);
    let params = Params::<f64>::new(0.01, 0.6);
    let mut sim = WallSim::new(geo, params, FP, rule);
    sim.set_min_quality(quality);
    sim.set_wall_model_variant(var);
    // measured with WALE at the wall-model nodes (before spec 5.3)
    sim.set_wall_node_eddy(WallNodeEddy::Subgrid);
    let lat = lbm_ref::Lattice::<f64>::new();
    let c0 = [0.5 * n as f64 + 2.3, 0.5 * n as f64 - 1.7];
    let xs: Vec<[f64; 3]> = sim.geometry().nodes.iter().map(|x| x.centroid).collect();
    for (b, x) in xs.iter().enumerate() {
        let (dx, dy) = (x[0] - c0[0], x[1] - c0[1]);
        let r2 = dx * dx + dy * dy;
        let (rho, u) = if swirl {
            let g = (-r2 / 72.0).exp();
            (1.0, [-0.05 * dy / 6.0 * g, 0.05 * dx / 6.0 * g, 0.0])
        } else {
            (1.0 + 1e-3 * (-r2 / 18.0).exp(), [0.0; 3])
        };
        sim.populations_mut()[b] = equilibrium(&lat, rho, &u);
    }
    let geo = sim.geometry();
    let vol: f64 = geo.nodes.iter().filter(|x| !x.ghost).map(|x| x.volume).sum();
    let wall_nodes = geo
        .collected
        .iter()
        .zip(&geo.nodes)
        .filter(|(c, x)| !x.ghost && c.iter().any(|&v| v > 0.0))
        .count();
    let m0 = sim.totals().0;
    let mut done = 0;
    let mut mass = Vec::new();
    let mut umax = Vec::new();
    let mut finite = true;
    for &c in checkpoints {
        sim.run(c - done);
        done = c;
        finite &= sim
            .populations()
            .iter()
            .all(|f| f.iter().all(|v| v.is_finite()));
        mass.push((sim.totals().0 - m0).to_f64() / vol);
        let mac = sim.macroscopic();
        umax.push(
            mac.iter()
                .map(|m| (m[1] * m[1] + m[2] * m[2]).sqrt())
                .fold(0.0, f64::max),
        );
        if !finite {
            break;
        }
    }
    BoxRun {
        mass,
        umax,
        finite,
        stats: sim.mass_graph_stats(),
        wall_nodes,
    }
}

#[test]
#[ignore = "about a minute; writes runs/wall_choices/closed_box_mass.txt"]
fn closed_box_mass() {
    let mut f = out(&std::env::var("LBM_BOX_OUT").unwrap_or_else(|_| "closed_box_mass.txt".into()));
    let checkpoints = [1000usize, 3000, 10_000, 30_000];
    tee(
        &mut f,
        "closed square box of side 26 turned by atan(p/q) in a 40 x 40 periodic box (walls close it), nu 0.01, WALE on, wall model y_min 0.75; start: density pulse 1e-3 (sound) or Gaussian vortex 0.05",
    );
    tee(
        &mut f,
        &format!(
            "mass = (total mass - start) / fluid volume at steps {checkpoints:?}; |u|max at the same steps"
        ),
    );
    let d = WallModelVariant::default();
    let lme = WallModelVariant {
        no_lambda: true,
        full_m: true,
        even_eq: true,
        ..d
    };
    let cases: Vec<(&str, WallRule, WallModelVariant, f64)> = vec![
        ("bounce-back (spec 5.1)", WallRule::BounceBack, d, 0.1),
        ("wall model, previous spec (lambda per node, q 0.2)", wm(0.75), d, 0.2),
        ("wall model, lambda 0, M, even eq (q 0)", wm(0.75), lme, 0.0),
        (
            "wall model, lambda 0, M, even eq, flux (q 0)",
            wm(0.75),
            WallModelVariant {
                flux_mass: true,
                ..lme
            },
            0.0,
        ),
        (
            "wall model, flux, g_t off-wall (q 0)",
            wm(0.75),
            WallModelVariant {
                flux_mass: true,
                g_tangent_wallless: true,
                ..lme
            },
            0.0,
        ),
        (
            "wall model, flux, g 0 unanchored (q 0)",
            wm(0.75),
            WallModelVariant {
                flux_mass: true,
                g_zero_unanchored: true,
                ..lme
            },
            0.0,
        ),
        (
            "wall model, spec, stress by capacity (q 0)",
            wm(0.75),
            WallModelVariant {
                phi_capacity: true,
                ..WallModelVariant::SPEC
            },
            0.0,
        ),
        ("wall model, wall elements (surfels)", wm(0.75), WallModelVariant::SURFEL, 0.0),
    ];
    // LBM_BOX_PICK: indices into the cases (default all)
    let cases: Vec<_> = match std::env::var("LBM_BOX_PICK") {
        Ok(v) => {
            let pick: Vec<usize> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            cases.into_iter().enumerate().filter(|(i, _)| pick.contains(i)).map(|(_, c)| c).collect()
        }
        Err(_) => cases,
    };
    let geoms = [(0u32, 1u32), (1, 3), (1, 2), (2, 3), (1, 1)];
    let mut runs = Vec::new();
    for (gi, _) in geoms.iter().enumerate() {
        for swirl in [false, true] {
            for (ci, _) in cases.iter().enumerate() {
                runs.push((gi, swirl, ci));
            }
        }
    }
    let started = std::time::Instant::now();
    let res: Vec<BoxRun> = runs
        .par_iter()
        .map(|&(gi, swirl, ci)| {
            let (p, q) = geoms[gi];
            closed_box_run(p, q, swirl, cases[ci].1, cases[ci].2, cases[ci].3, &checkpoints)
        })
        .collect();
    tee(
        &mut f,
        &format!("{} runs in {:.0} s", runs.len(), started.elapsed().as_secs_f64()),
    );
    let mut last = (usize::MAX, false);
    for (&(gi, swirl, ci), r) in runs.iter().zip(&res) {
        if (gi, swirl) != last {
            let (p, q) = geoms[gi];
            tee(
                &mut f,
                &format!(
                    "tan {p}/{q}, {} ({} wall nodes):",
                    if swirl { "vortex" } else { "sound" },
                    r.wall_nodes
                ),
            );
            last = (gi, swirl);
        }
        let mass: Vec<String> = r.mass.iter().map(|m| format!("{m:+.2e}")).collect();
        let umax: Vec<String> = r.umax.iter().map(|m| format!("{m:.1e}")).collect();
        tee(
            &mut f,
            &format!(
                "    {:<46} mass {}  |u|max {}  finite {}",
                cases[ci].0,
                mass.join(" "),
                umax.join(" "),
                r.finite
            ),
        );
        if let Some(s) = r.stats {
            tee(
                &mut f,
                &format!(
                    "        graph: {} nodes, {} edges, {} groups ({} open), closed |sum s_t| {:.1e}, max |s_t| {:.3}, residual {:.1e}, max |h| {:.3}, {} CG iterations, {} unanchored",
                    s.nodes,
                    s.edges,
                    s.components,
                    s.open_components,
                    s.closed_imbalance,
                    s.max_st,
                    s.max_residual,
                    s.max_h,
                    s.iterations,
                    s.unanchored
                ),
            );
        }
    }
}

/// `LBM_BOX_DBG=p,q,swirl,steps`: the flux variant in the closed box, with the node of the
/// largest density deviation every 200 steps (`LBM_VAR` overrides the variant).
#[test]
#[ignore = "diagnostic"]
fn closed_box_debug() {
    let a: Vec<f64> = std::env::var("LBM_BOX_DBG")
        .unwrap_or_else(|_| "1,2,0,3000".into())
        .split(',')
        .filter_map(|t| t.parse().ok())
        .collect();
    let (p, q, swirl, steps) = (a[0] as u32, a[1] as u32, a[2] != 0.0, a[3] as usize);
    let n = 40;
    let geo = closed_box(n, 26.0, p, q);
    let params = Params::<f64>::new(0.01, 0.6);
    let mut sim = WallSim::new(geo, params, FP, wm(0.75));
    sim.set_wall_node_eddy(WallNodeEddy::Subgrid); // measured before spec 5.3
    sim.set_min_quality(0.0);
    let var = if std::env::var("LBM_VAR").is_ok() {
        variant_from_env()
    } else {
        WallModelVariant {
            no_lambda: true,
            full_m: true,
            even_eq: true,
            flux_mass: true,
            ..WallModelVariant::default()
        }
    };
    sim.set_wall_model_variant(var);
    println!("{:?}", sim.mass_graph_stats());
    let lat = lbm_ref::Lattice::<f64>::new();
    let c0 = [0.5 * n as f64 + 2.3, 0.5 * n as f64 - 1.7];
    let xs: Vec<[f64; 3]> = sim.geometry().nodes.iter().map(|x| x.centroid).collect();
    for (b, x) in xs.iter().enumerate() {
        let (dx, dy) = (x[0] - c0[0], x[1] - c0[1]);
        let r2 = dx * dx + dy * dy;
        let (rho, u) = if swirl {
            let g = (-r2 / 72.0).exp();
            (1.0, [-0.05 * dy / 6.0 * g, 0.05 * dx / 6.0 * g, 0.0])
        } else {
            (1.0 + 1e-3 * (-r2 / 18.0).exp(), [0.0; 3])
        };
        sim.populations_mut()[b] = equilibrium(&lat, rho, &u);
    }
    let mut done = 0;
    while done < steps {
        sim.run(200);
        done += 200;
        let mac = sim.macroscopic();
        let geo = sim.geometry();
        let mut best = (0.0, 0usize);
        let mut mean = 0.0;
        let mut vol = 0.0;
        for (b, m) in mac.iter().enumerate() {
            mean += m[0] * geo.nodes[b].volume;
            vol += geo.nodes[b].volume;
        }
        mean /= vol;
        for (b, m) in mac.iter().enumerate() {
            let d = (m[0] - mean).abs();
            if d > best.0 {
                best = (d, b);
            }
        }
        let b = best.1;
        let nd = &geo.nodes[b];
        let um = mac
            .iter()
            .map(|m| (m[1] * m[1] + m[2] * m[2]).sqrt())
            .fold(0.0, f64::max);
        println!(
            "step {done:5}  max |drho - mean| {:.2e} at node {b} cell {:?} V {:.4} wall {} normal {:?}  |u|max {um:.2e}",
            best.0,
            nd.cell,
            nd.volume,
            geo.collected[b].iter().any(|&c| c > 0.0),
            sim.node_walls()[b].normal.map(|v| (v * 1000.0).round() / 1000.0)
        );
    }
}

// ---------------------------------------------------------------------------------------
// Turbulent plate near the leading edge: the same physical plate on grids 1, 2 and 4 times
// finer, to tell a resolution error (falls with the boundary-layer thickness in cells) from
// an error tied to the position along the plate.
// ---------------------------------------------------------------------------------------

/// The plate of `turbulent_plate_case` (U 0.1, nu 2e-5 per coarse cell, wall at y = 0, the
/// spec reflection) with every length `r` times as many cells: `nu = 2e-5 r`, leading edge at
/// `40 r`, plate length `300 r`, height `24 r`. Returns the report lines.
fn plate_refined_case(r: usize) -> Vec<String> {
    let rf = r as f64;
    let (u, nu) = (0.1, 2.0e-5 * rf);
    let (nx, ny, x_le) = (340 * r, 24 * r, 40.0 * rf);
    let coarse = [25.0, 50.0, 100.0, 150.0, 200.0, 250.0];
    let stations: Vec<f64> = coarse.iter().map(|x| x * rf).collect();
    let (reference, ref_prof) = bl_reference(u, nu, &stations);
    let mut params = Params::<f64>::new(nu, 0.6);
    params.c_wale = 0.0;
    let y_wall = 0.0;
    let mut sim = plate_sim(nx, ny, x_le, y_wall, u, params, wm(0.75));
    // LBM_REFINE_VAR: reflection as LBM_VAR letters (unset: the spec)
    let var_label = match std::env::var("LBM_REFINE_VAR") {
        Ok(v) if !v.is_empty() => {
            sim.set_wall_model_variant(variant_from_env_str(&v));
            v
        }
        _ => "spec".to_string(),
    };
    sim.set_mixing_length(Some(MixingLength {
        kappa: KAPPA,
        distance: Box::new(move |p| {
            if p[0] >= x_le {
                (p[1] - y_wall).max(0.0)
            } else {
                1e9
            }
        }),
        l_max: Box::new(move |p| 0.09 * delta99(p[0] - x_le, u, nu)),
    }));
    let flow_through = (nx as f64 / u) as usize;
    let t = std::time::Instant::now();
    let mut finite = true;
    for _ in 0..3 {
        sim.run(flow_through / 2);
        finite &= sim.macroscopic().iter().all(|m| m.iter().all(|v| v.is_finite()));
        if !finite {
            break;
        }
    }
    let mut lines = vec![format!(
        "refinement {r} ({nx} x {ny}, nu {nu:.1e}), reflection {var_label}: {} steps in {:.0} s, finite {finite}",
        sim.steps(),
        t.elapsed().as_secs_f64()
    )];
    if !finite {
        return lines;
    }
    let mut acc = ColumnStress::new(nx);
    for _ in 0..(500 * r) {
        sim.step();
        acc.add(&sim);
    }
    let walls = sim.node_walls();
    let geo = sim.geometry();
    let mac = sim.macroscopic();
    for (k, &xs) in stations.iter().enumerate() {
        let x = (x_le + xs) as usize;
        let xd = x as f64 + 0.5 - x_le;
        let re = u * xd / nu;
        let cf = acc.tau(x) / (0.5 * u * u);
        let mut ypl = Vec::new();
        for (b, node) in geo.nodes.iter().enumerate() {
            if node.cell[0] == x as i64 && walls[b].u_tau > 0.0 && !node.ghost {
                ypl.push(format!(
                    "{:.0}(y {:.2})",
                    walls[b].sample.1 * walls[b].u_tau / nu,
                    walls[b].sample.1
                ));
            }
        }
        let d99 = delta99(xd, u, nu);
        lines.push(format!(
            "  x - x_le = {:6.1} coarse cells  Re_x {re:8.0}  delta99 ~ {d99:5.1} cells  Cf = {cf:.4e}  reference {:.4e} ({:+.3})  White {:+.3}  samples y+ {}",
            xd / rf,
            reference[k],
            cf / reference[k] - 1.0,
            cf / white(re) - 1.0,
            ypl.join(",")
        ));
    }
    // profiles against the reference, by node centroid, in coarse units
    for (k, &xs) in stations.iter().enumerate() {
        if coarse[k] != 100.0 && coarse[k] != 200.0 {
            continue;
        }
        let xc = (x_le + xs) as i64;
        let mut prof = Vec::new();
        for (b, node) in geo.nodes.iter().enumerate() {
            if node.cell[0] == xc && !node.ghost && node.cell[1] < (5 * r) as i64 {
                let d = node.centroid[1] - y_wall;
                let rr = interp(&ref_prof[k], d) / u;
                prof.push(format!(
                    "y {:.3} u/U {:.3} (ref {rr:.3}) v/U {:+.4}",
                    d / rf,
                    mac[b][1] / u,
                    mac[b][2] / u
                ));
            }
        }
        lines.push(format!(
            "  profile at x - x_le = {} coarse cells (y in coarse cells): {}",
            coarse[k],
            prof.join(" | ")
        ));
    }
    lines
}

#[test]
#[ignore = "about 20 minutes on 8 threads (refinement 4 dominates); writes runs/wall_choices/plate_le_refine.txt"]
fn plate_le_refinement() {
    // LBM_REFINE = "1,2,4" (default)
    let rs: Vec<usize> = std::env::var("LBM_REFINE")
        .unwrap_or_else(|_| "1,2,4".into())
        .split(',')
        .filter_map(|t| t.trim().parse().ok())
        .collect();
    let name = std::env::var("LBM_REFINE_OUT").unwrap_or_else(|_| "plate_le_refine.txt".into());
    let mut f = out(&name);
    tee(
        &mut f,
        "turbulent plate near the leading edge (U 0.1, nu 2e-5 per coarse cell, mixing length, wall at y = 0, wall model of the spec, y_min 0.75 cells) on grids refined by r; Cf from the momentum the wall takes, averaged over 500 r steps",
    );
    let results: Vec<Vec<String>> = rs.par_iter().map(|&r| plate_refined_case(r)).collect();
    for res in results {
        for l in res {
            tee(&mut f, &l);
        }
    }
}

/// A reflection variant from `LBM_VAR` letters (see [`variant_from_env`]).
fn variant_from_env_str(v: &str) -> WallModelVariant {
    WallModelVariant {
        group_exact: v.contains('g'),
        normal_fixed: v.contains('n'),
        no_lambda: v.contains('l'),
        normal_min: 0.0,
        full_m: v.contains('m'),
        lambda_global: v.contains('G'),
        even_eq: v.contains('e'),
        flux_mass: v.contains('F'),
        g_tangent_wallless: v.contains('T'),
        g_zero_unanchored: v.contains('U'),
        phi_capacity: v.contains('C'),
        x_seen: v.contains('X'),
        surfel: v.contains('S'),
    }
}

/// Where the wall takes or gives mass along the plate (`plate_refined_case` at r = 1, short):
/// the per-column wall mass source averaged over 200 steps, and the sum of `g = s + a / 6`
/// over the wall nodes. `LBM_PMD = "y_wall;var;var..."` (var as `LBM_VAR`, default
/// `0;lme;lmeF`).
#[test]
#[ignore = "debugging aid; writes runs/wall_choices/plate_mass_debug.txt"]
fn plate_mass_debug() {
    let spec = std::env::var("LBM_PMD").unwrap_or_else(|_| "0;lme;lmeF".into());
    let parts: Vec<&str> = spec.split(';').collect();
    let y_wall: f64 = parts[0].parse().unwrap();
    let vars: Vec<String> = parts[1..].iter().map(|s| s.to_string()).collect();
    let name = std::env::var("LBM_PMD_OUT").unwrap_or_else(|_| "plate_mass_debug.txt".into());
    let mut f = out(&name);
    let (u, nu) = (0.1, 2.0e-5);
    let (nx, ny, x_le) = (340usize, 24usize, 40.0);
    let lat = lbm_ref::Lattice::<f64>::new();
    let run = |v: &str| -> Vec<String> {
        let var = variant_from_env_str(v);
        let mut params = Params::<f64>::new(nu, 0.6);
        params.c_wale = 0.0;
        let mut sim = plate_sim(nx, ny, x_le, y_wall, u, params, wm(0.75));
        sim.set_wall_model_variant(var);
        sim.set_mixing_length(Some(MixingLength {
            kappa: KAPPA,
            distance: Box::new(move |p| {
                if p[0] >= x_le {
                    (p[1] - y_wall).max(0.0)
                } else {
                    1e9
                }
            }),
            l_max: Box::new(move |p| 0.09 * delta99(p[0] - x_le, u, nu)),
        }));
        let flow_through = (nx as f64 / u) as usize;
        sim.run(3 * flow_through / 2);
        let nn = sim.geometry().nodes.len();
        let mut src = vec![0.0; nn];
        let mut acc = ColumnStress::new(nx);
        let steps = 200;
        for _ in 0..steps {
            sim.step();
            acc.add(&sim);
            for (s, m) in src.iter_mut().zip(sim.wall_mass_source()) {
                *s += m / steps as f64;
            }
        }
        let geo = sim.geometry();
        let walls = sim.node_walls();
        let mac = sim.macroscopic();
        let mut col = vec![0.0; nx];
        let mut gsum = [0.0; 3];
        let mut lines = vec![format!("variant {v}, wall at y = {y_wall}, {} steps", sim.steps())];
        for (b, node) in geo.nodes.iter().enumerate() {
            if node.ghost || !geo.collected[b].iter().any(|&c| c > 0.0) {
                continue;
            }
            col[node.cell[0] as usize] += src[b];
            let mut g = node.wall_vector.map(|a| a / 6.0);
            for p in 0..lbm_core::Q {
                for a in 0..3 {
                    g[a] += geo.collected[b][p] * lat.w[p] * f64::from(lbm_core::C[p][a]);
                }
            }
            for a in 0..3 {
                gsum[a] += g[a];
            }
            if (node.cell[0] as f64) < x_le + 3.0 {
                lines.push(format!(
                    "  node cell ({}, {}) V {:.3} g ({:+.4}, {:+.4}) normal ({:+.2}, {:+.2}) u_tau {:.2e} u/U ({:+.3}, {:+.3}) source {:+.3e}",
                    node.cell[0],
                    node.cell[1],
                    node.volume,
                    g[0],
                    g[1],
                    walls[b].normal[0],
                    walls[b].normal[1],
                    walls[b].u_tau,
                    mac[b][1] / u,
                    mac[b][2] / u,
                    src[b]
                ));
            }
        }
        lines.push(format!(
            "  sum of g over the wall nodes ({:+.4e}, {:+.4e}, {:+.4e})",
            gsum[0], gsum[1], gsum[2]
        ));
        if let Some(s) = sim.mass_graph_stats() {
            lines.push(format!(
                "  graph: {} nodes, {} groups ({} open), {} unanchored, max |h| {:.3}",
                s.nodes, s.components, s.open_components, s.unanchored, s.max_h
            ));
        }
        let total: f64 = col.iter().sum();
        let le: f64 = col[..(x_le as usize + 3)].iter().sum();
        lines.push(format!(
            "  wall mass source per step: total {total:+.3e}, columns x < x_le + 3 {le:+.3e}, rest {:+.3e} (rho U = {u})",
            total - le
        ));
        let mut cs = Vec::new();
        for x in (x_le as usize + 3..nx).step_by(25) {
            cs.push(format!(
                "x-x_le {} src {:+.2e} (v_w/U {:+.1e}) Cf {:.3e}",
                x as f64 - x_le,
                col[x],
                col[x] / u,
                acc.tau(x) / (0.5 * u * u)
            ));
        }
        lines.push(format!("  along the plate: {}", cs.join(" | ")));
        lines
    };
    let res: Vec<Vec<String>> = vars.par_iter().map(|v| run(v)).collect();
    for r in res {
        for l in r {
            tee(&mut f, &l);
        }
    }
}

/// A solid polygon (extruded) in a 40 x 40 periodic box: a closed wall with convex corners,
/// unlike `closed_box`. The corners given on cell faces leave nodes that touch the body only
/// through a diagonal link.
fn obstacle(n: usize, poly: &[(f64, f64)]) -> lbm_wall::WallGeometry {
    let mesh = prism(poly, -2.0, 3.0);
    let surface = Surface::new(
        &mesh,
        SurfaceOptions {
            sign: None,
            fluid: FluidSide::Outside,
        },
    );
    let frame = GridFrame::new(vec3(0.0, 0.0, 0.0), 1.0);
    lbm_wall::WallGeometry::from_surface(&surface, &frame, 1, [n, n, 1], P3, |_| [0.0; 3])
}

/// Mass and stability around closed solid bodies with convex corners (`flux` against
/// `flux` with `g = 0` on unanchored nodes): sound pulse and a vortex around the body, and the
/// wall-node graph (closed imbalance of `g`, unanchored nodes).
#[test]
#[ignore = "about a minute; writes runs/wall_choices/obstacle_mass.txt"]
fn obstacle_mass() {
    let mut f = out("obstacle_mass.txt");
    let n = 40usize;
    let checkpoints = [1000usize, 3000, 10_000];
    let c = 0.5 * n as f64;
    let turned = |h: f64, p: f64, q: f64, d: [f64; 2]| -> Vec<(f64, f64)> {
        let a = p.atan2(q);
        let (co, si) = (a.cos(), a.sin());
        [(-h, -h), (h, -h), (h, h), (-h, h)]
            .iter()
            .map(|&(x, y)| (c + d[0] + co * x - si * y, c + d[1] + si * x + co * y))
            .collect()
    };
    let shapes: Vec<(&str, Vec<(f64, f64)>)> = vec![
        ("square 10 on cell faces", turned(5.0, 0.0, 1.0, [0.0, 0.0])),
        ("square 10 off the cell faces", turned(5.0, 0.0, 1.0, [0.137, -0.211])),
        ("square 10 turned tan 1/2", turned(5.0, 1.0, 2.0, [0.137, -0.211])),
        (
            "plate 16 x 1 on cell faces",
            vec![(12.0, 20.0), (28.0, 20.0), (28.0, 21.0), (12.0, 21.0)],
        ),
        (
            "triangle, legs 12 on cell faces (45 deg face)",
            vec![(14.0, 14.0), (26.0, 14.0), (14.0, 26.0)],
        ),
        (
            "triangle 16 x 8 (tan 1/2 face)",
            vec![(12.0, 15.3), (28.0, 15.3), (12.0, 23.3)],
        ),
    ];
    let lme = WallModelVariant {
        no_lambda: true,
        full_m: true,
        even_eq: true,
        ..WallModelVariant::default()
    };
    let vars = [
        ("flux (spec 5.2a)", WallModelVariant { flux_mass: true, ..lme }),
        (
            "flux, g 0 unanchored",
            WallModelVariant {
                flux_mass: true,
                g_zero_unanchored: true,
                ..lme
            },
        ),
    ];
    let mut runs = Vec::new();
    for si in 0..shapes.len() {
        for swirl in [false, true] {
            for vi in 0..vars.len() {
                runs.push((si, swirl, vi));
            }
        }
    }
    tee(
        &mut f,
        "solid polygon in a 40 x 40 periodic box (closed wall, convex corners), nu 0.01, WALE on, wall model y_min 0.75, q 0; start: density pulse 1e-3 off the body (sound) or Gaussian vortex 0.05 around it",
    );
    tee(
        &mut f,
        &format!("mass = (total mass - start) / fluid volume at steps {checkpoints:?}; |u|max at the same steps"),
    );
    let started = std::time::Instant::now();
    let res: Vec<BoxRun> = runs
        .par_iter()
        .map(|&(si, swirl, vi)| {
            let geo = obstacle(n, &shapes[si].1);
            let params = Params::<f64>::new(0.01, 0.6);
            let mut sim = WallSim::new(geo, params, FP, wm(0.75));
            sim.set_wall_model_variant(vars[vi].1);
            // measured with WALE at the wall-model nodes (before spec 5.3)
            sim.set_wall_node_eddy(WallNodeEddy::Subgrid);
            let lat = lbm_ref::Lattice::<f64>::new();
            let xs: Vec<[f64; 3]> = sim.geometry().nodes.iter().map(|x| x.centroid).collect();
            for (b, x) in xs.iter().enumerate() {
                let (rho, u) = if swirl {
                    let (dx, dy) = (x[0] - c - 0.7, x[1] - c + 0.4);
                    let g = (-(dx * dx + dy * dy) / 128.0).exp();
                    (1.0, [-0.05 * dy / 8.0 * g, 0.05 * dx / 8.0 * g, 0.0])
                } else {
                    let (dx, dy) = (x[0] - 6.3, x[1] - 7.1);
                    (1.0 + 1e-3 * (-(dx * dx + dy * dy) / 18.0).exp(), [0.0; 3])
                };
                sim.populations_mut()[b] = equilibrium(&lat, rho, &u);
            }
            let geo = sim.geometry();
            let vol: f64 = geo.nodes.iter().filter(|x| !x.ghost).map(|x| x.volume).sum();
            let wall_nodes = geo
                .collected
                .iter()
                .zip(&geo.nodes)
                .filter(|(c, x)| !x.ghost && c.iter().any(|&v| v > 0.0))
                .count();
            let m0 = sim.totals().0;
            let (mut done, mut mass, mut umax, mut finite) = (0, Vec::new(), Vec::new(), true);
            for &cp in &checkpoints {
                sim.run(cp - done);
                done = cp;
                finite &= sim
                    .populations()
                    .iter()
                    .all(|f| f.iter().all(|v| v.is_finite()));
                mass.push((sim.totals().0 - m0).to_f64() / vol);
                let mac = sim.macroscopic();
                umax.push(
                    mac.iter()
                        .map(|m| (m[1] * m[1] + m[2] * m[2]).sqrt())
                        .fold(0.0, f64::max),
                );
                if !finite {
                    break;
                }
            }
            BoxRun {
                mass,
                umax,
                finite,
                stats: sim.mass_graph_stats(),
                wall_nodes,
            }
        })
        .collect();
    tee(
        &mut f,
        &format!("{} runs in {:.0} s", runs.len(), started.elapsed().as_secs_f64()),
    );
    let mut last = (usize::MAX, false);
    for (&(si, swirl, vi), r) in runs.iter().zip(&res) {
        if (si, swirl) != last {
            tee(
                &mut f,
                &format!(
                    "{}, {} ({} wall nodes):",
                    shapes[si].0,
                    if swirl { "vortex" } else { "sound" },
                    r.wall_nodes
                ),
            );
            last = (si, swirl);
        }
        let m: Vec<String> = r.mass.iter().map(|v| format!("{v:+.2e}")).collect();
        let u: Vec<String> = r.umax.iter().map(|v| format!("{v:.1e}")).collect();
        tee(
            &mut f,
            &format!(
                "    {:<24} mass {}  |u|max {}  finite {}",
                vars[vi].0,
                m.join(" "),
                u.join(" "),
                r.finite
            ),
        );
        if let Some(s) = r.stats {
            tee(
                &mut f,
                &format!(
                    "        graph: {} nodes, {} groups ({} open), closed |sum g| {:.1e}, max |g| {:.3}, residual {:.1e}, max |h| {:.3}, {} unanchored",
                    s.nodes,
                    s.components,
                    s.open_components,
                    s.closed_imbalance,
                    s.max_st,
                    s.max_residual,
                    s.max_h,
                    s.unanchored
                ),
            );
        }
    }
}


// ---------------------------------------------------------------------------------------
// Pictures of the plate (`plate_slices`): drawn with the canvas, font and colour maps of
// lbm-io, one PNG per wall position.
// ---------------------------------------------------------------------------------------

use lbm_io::Colormap;
use lbm_io::font::{Canvas, text_height, text_width};

const INK: [u8; 3] = [40, 40, 40];
const SOLID: [u8; 3] = [120, 120, 120];
const EMPTY: [u8; 3] = [235, 235, 235];

/// Steady plate fields of one run, averaged over the last steps.
struct PlateFields {
    label: String,
    nx: usize,
    ny: usize,
    /// Per cell (volume-weighted over its nodes): rho - 1, u / U, v / U; `None` if solid.
    cell: Vec<Option<[f64; 3]>>,
    /// Wall mass source per column per step (`wall_mass_source`), and the column Cf.
    source: Vec<f64>,
    cf: Vec<f64>,
}

impl PlateFields {
    fn at(&self, x: i64, y: i64) -> Option<[f64; 3]> {
        if x < 0 || y < 0 || x >= self.nx as i64 || y >= self.ny as i64 {
            return None;
        }
        self.cell[y as usize * self.nx + x as usize]
    }
}

#[allow(clippy::too_many_arguments)]
fn plate_fields(
    v: &str,
    label: &str,
    nx: usize,
    ny: usize,
    x_le: f64,
    y_wall: f64,
    u: f64,
    nu: f64,
) -> PlateFields {
    let mut params = Params::<f64>::new(nu, 0.6);
    params.c_wale = 0.0;
    let mut sim = plate_sim(nx, ny, x_le, y_wall, u, params, wm(0.75));
    sim.set_wall_model_variant(variant_from_env_str(v));
    sim.set_mixing_length(Some(MixingLength {
        kappa: KAPPA,
        distance: Box::new(move |p| {
            if p[0] >= x_le {
                (p[1] - y_wall).max(0.0)
            } else {
                1e9
            }
        }),
        l_max: Box::new(move |p| 0.09 * delta99(p[0] - x_le, u, nu)),
    }));
    let flow_through = (nx as f64 / u) as usize;
    sim.run(3 * flow_through / 2);
    let nn = sim.geometry().nodes.len();
    let steps = 200;
    let mut src = vec![0.0; nn];
    let mut mean = vec![[0.0; 3]; nn];
    let mut acc = ColumnStress::new(nx);
    for _ in 0..steps {
        sim.step();
        acc.add(&sim);
        for (s, m) in src.iter_mut().zip(sim.wall_mass_source()) {
            *s += m / steps as f64;
        }
        for (a, m) in mean.iter_mut().zip(sim.macroscopic()) {
            a[0] += m[0] / steps as f64; // density deviation
            a[1] += m[1] / u / steps as f64;
            a[2] += m[2] / u / steps as f64;
        }
    }
    let geo = sim.geometry();
    let mut sum = vec![[0.0; 4]; nx * ny];
    let mut source = vec![0.0; nx];
    for (b, node) in geo.nodes.iter().enumerate() {
        if node.ghost {
            continue;
        }
        let (x, y) = (node.cell[0] as usize, node.cell[1] as usize);
        source[x] += src[b];
        let c = &mut sum[y * nx + x];
        for k in 0..3 {
            c[k] += node.volume * mean[b][k];
        }
        c[3] += node.volume;
    }
    let cell = sum
        .iter()
        .map(|c| (c[3] > 0.0).then(|| [c[0] / c[3], c[1] / c[3], c[2] / c[3]]))
        .collect();
    let cf = (0..nx).map(|x| acc.tau(x) / (0.5 * u * u)).collect();
    PlateFields {
        label: label.to_string(),
        nx,
        ny,
        cell,
        source,
        cf,
    }
}

/// Symmetric colour range `+-m` with `m` the 99th percentile of `|values|`.
fn robust_sym(values: &[f64]) -> f64 {
    let mut a: Vec<f64> = values.iter().map(|v| v.abs()).filter(|v| v.is_finite()).collect();
    if a.is_empty() {
        return 1.0;
    }
    a.sort_by(f64::total_cmp);
    let m = a[((a.len() - 1) as f64 * 0.99) as usize];
    if m > 0.0 { m } else { 1e-30 }
}

fn fmt_num(v: f64) -> String {
    if v == 0.0 {
        "0".into()
    } else if v.abs() >= 0.01 && v.abs() < 100.0 {
        format!("{v:+.3}")
    } else {
        format!("{v:+.1e}")
    }
}

/// Line from `a` to `b` of width `w` pixels, clipped to the canvas.
fn draw_line(cv: &mut Canvas, a: (f64, f64), b: (f64, f64), w: usize, color: [u8; 3]) {
    let n = ((b.0 - a.0).abs().max((b.1 - a.1).abs()).ceil() as usize).max(1);
    for i in 0..=n {
        let t = i as f64 / n as f64;
        let x = a.0 + t * (b.0 - a.0) - (w as f64 - 1.0) / 2.0;
        let y = a.1 + t * (b.1 - a.1) - (w as f64 - 1.0) / 2.0;
        if x >= 0.0 && y >= 0.0 {
            cv.fill_rect(x.round() as usize, y.round() as usize, w, w, color);
        }
    }
}

/// One coloured slice of the plate: cells `[x0, x1) x [0, y1)` at `s` pixels per cell, the
/// solid (`x >= x_le`, `y < y_wall`) in grey and the wall line in black, with a title above
/// and a colour bar on the right. Returns the height used.
#[allow(clippy::too_many_arguments)]
fn slice_panel(
    cv: &mut Canvas,
    left: usize,
    top: usize,
    title: &str,
    value: &dyn Fn(i64, i64) -> Option<f64>,
    win: [f64; 3],
    s: usize,
    geom: (f64, f64),
    map: Colormap,
    range: (f64, f64),
) -> usize {
    let [x0, x1, y1] = win;
    let (x_le, y_wall) = geom;
    cv.text(left, top, title, 2, INK);
    let top = top + text_height(2) + 4;
    let (w, h) = (((x1 - x0) * s as f64) as usize, (y1 * s as f64) as usize);
    for py in 0..h {
        for px in 0..w {
            let x = x0 + (px as f64 + 0.5) / s as f64;
            let y = y1 - (py as f64 + 0.5) / s as f64;
            let color = if x >= x_le && y < y_wall {
                SOLID
            } else {
                match value(x.floor() as i64, y.floor() as i64) {
                    Some(v) if v.is_finite() => map.color((v - range.0) / (range.1 - range.0)),
                    Some(_) => [255, 0, 255],
                    None => EMPTY,
                }
            };
            cv.set(left + px, top + py, color);
        }
    }
    let to_px = |x: f64, y: f64| (left as f64 + (x - x0) * s as f64, top as f64 + (y1 - y) * s as f64);
    // wall: top face and leading-edge face; symmetry plane dashed
    draw_line(cv, to_px(x_le.max(x0), y_wall), to_px(x1, y_wall), 2, [0, 0, 0]);
    if x_le >= x0 {
        draw_line(cv, to_px(x_le, 0.0), to_px(x_le, y_wall), 2, [0, 0, 0]);
        let mut x = x0;
        while x < x_le {
            draw_line(cv, to_px(x, 0.0), to_px((x + 0.5).min(x_le), 0.0), 2, [0, 0, 0]);
            x += 1.0;
        }
    }
    cv.frame(left, top, w, h, INK);
    // colour bar
    let bx = left + w + 10;
    for py in 0..h {
        let t = 1.0 - (py as f64 + 0.5) / h as f64;
        let c = map.color(t);
        cv.fill_rect(bx, top + py, 14, 1, c);
    }
    cv.frame(bx, top, 14, h, INK);
    let th = text_height(1);
    cv.text(bx + 18, top, &fmt_num(range.1), 1, INK);
    cv.text(bx + 18, top + h / 2 - th / 2, &fmt_num(0.5 * (range.0 + range.1)), 1, INK);
    cv.text(bx + 18, top + h - th, &fmt_num(range.0), 1, INK);
    text_height(2) + 4 + h
}

/// A line plot in the box `(left, top, w, h)`: curves of `(x, y)` points in data units,
/// mapped through `ty` on the vertical axis (range `yr` after the map).
#[allow(clippy::too_many_arguments)]
fn line_panel(
    cv: &mut Canvas,
    left: usize,
    top: usize,
    (w, h): (usize, usize),
    title: &str,
    xr: (f64, f64),
    yr: (f64, f64),
    ty: &dyn Fn(f64) -> f64,
    xticks: &[f64],
    yticks: &[(f64, String)],
    curves: &[(&[(f64, f64)], [u8; 3], usize, String)],
) -> usize {
    cv.text(left, top, title, 2, INK);
    let top = top + text_height(2) + 4;
    let px = |x: f64| left as f64 + (x - xr.0) / (xr.1 - xr.0) * w as f64;
    let py = |y: f64| {
        let t = (ty(y) - yr.0) / (yr.1 - yr.0);
        top as f64 + (1.0 - t.clamp(-0.01, 1.01)) * h as f64
    };
    for &x in xticks {
        let p = px(x).round() as usize;
        cv.fill_rect(p, top, 1, h, [225, 225, 225]);
        let l = format!("{x:.0}");
        cv.text(p.saturating_sub(text_width(&l, 1) / 2), top + h + 3, &l, 1, INK);
    }
    for (y, l) in yticks {
        let p = py(*y).round() as usize;
        cv.fill_rect(left, p, w, 1, [225, 225, 225]);
        cv.text(left.saturating_sub(text_width(l, 1) + 4), p.saturating_sub(3), l, 1, INK);
    }
    for (pts, color, width, _) in curves {
        for pair in pts.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if a.0 < xr.0 || b.0 > xr.1 {
                continue;
            }
            draw_line(cv, (px(a.0), py(a.1)), (px(b.0), py(b.1)), *width, *color);
        }
    }
    cv.frame(left, top, w, h, INK);
    // legend, top right inside the box
    let mut ly = top + 6;
    for (_, color, _, name) in curves {
        if name.is_empty() {
            continue;
        }
        let lx = left + w - text_width(name, 1) - 40;
        cv.fill_rect(lx, ly + 3, 24, 3, *color);
        cv.text(lx + 30, ly, name, 1, INK);
        ly += 12;
    }
    text_height(2) + 4 + h + 14
}

fn write_canvas(cv: &Canvas, name: &str) {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/wall_choices");
    let image = lbm_io::SliceImage {
        width: cv.width as u32,
        height: cv.height as u32,
        rgb: cv.rgb.clone(),
        plot: lbm_io::slice::PlotRect {
            x: 0,
            y: 0,
            width: cv.width as u32,
            height: cv.height as u32,
        },
        colorbar: None,
        extent: [0.0, 1.0, 0.0, 1.0],
        pixel_size: 1.0,
        range: (0.0, 1.0),
        data_range: None,
        cells: 0,
        non_finite: 0,
    };
    image
        .write_png(std::path::Path::new(&format!("{dir}/{name}")))
        .expect("write png");
}

/// Slices of the plate of `plate_mass_debug` (340 x 24, U 0.1, nu 2e-5, mixing length) for
/// the spec reflection, the spec with `g = 0` on unanchored nodes, and `lme` (no 5.2a):
/// u, v and rho near the leading edge, the differences to `lme`, the wall mass source and
/// Cf along the plate. `LBM_SLICE_Y = "0,0.9"` (default) gives the wall positions; writes
/// `runs/wall_choices/plate_slices_y<y>.png`.
#[test]
#[ignore = "about a minute on 12 threads; writes runs/wall_choices/plate_slices_y*.png"]
fn plate_slices() {
    let ys: Vec<f64> = std::env::var("LBM_SLICE_Y")
        .unwrap_or_else(|_| "0,0.9".into())
        .split(',')
        .map(|v| v.trim().parse().unwrap())
        .collect();
    let (u, nu) = (0.1, 2.0e-5);
    let (nx, ny, x_le) = (340usize, 24usize, 40.0);
    let vars = [
        ("lmeF", "spec (5.2 + 5.2a)"),
        ("lmeFU", "spec, g = 0 on unanchored nodes"),
        ("lme", "lambda 0 without 5.2a (lme)"),
    ];
    let jobs: Vec<(f64, usize)> = ys
        .iter()
        .flat_map(|&y| (0..vars.len()).map(move |k| (y, k)))
        .collect();
    let runs: Vec<PlateFields> = jobs
        .par_iter()
        .map(|&(y, k)| plate_fields(vars[k].0, vars[k].1, nx, ny, x_le, y, u, nu))
        .collect();
    let stations: Vec<f64> = (1..(nx - x_le as usize)).map(|i| i as f64 + 0.5).collect();
    let (reference, _) = bl_reference(u, nu, &stations);
    for (yi, &y_wall) in ys.iter().enumerate() {
        let r = &runs[yi * vars.len()..(yi + 1) * vars.len()];
        let (left, s_full, s_zoom) = (80usize, 3usize, 17usize);
        let zoom = [30.0, 90.0, 8.0];
        let panel_w = (340.0 * s_full as f64) as usize;
        let width = left + panel_w + 100;
        let mut cv = Canvas::new(width, 2900, [255, 255, 255]);
        let mut top = 10;
        cv.text(
            left,
            top,
            &format!("plate, U 0.1, nu 2e-5, mixing length, wall at y = {y_wall}"),
            2,
            INK,
        );
        top += 20;
        cv.text(
            left,
            top,
            "5100 steps, then the mean of 200. grey: solid (plate from x = 40; y = 0 before it is a symmetry plane, dashed), black: wall. zoom: x 30..90, y 0..8.",
            1,
            INK,
        );
        top += 12;
        cv.text(
            left,
            top,
            "v and rho: colour range = 99th percentile of |value| in the zoom, shared by the three reflections; the difference spec - lme has its own.",
            1,
            INK,
        );
        top += 18;
        let geom = (x_le, y_wall);
        let full = [0.0, 340.0, 24.0];
        let f0 = &r[0];
        top += slice_panel(
            &mut cv,
            left,
            top,
            &format!("u/U, {} (whole box)", f0.label),
            &|x, y| f0.at(x, y).map(|c| c[1]),
            full,
            s_full,
            geom,
            Colormap::Viridis,
            (0.0, 1.05),
        ) + 12;
        top += slice_panel(
            &mut cv,
            left,
            top,
            &format!("u/U, {} (zoom)", f0.label),
            &|x, y| f0.at(x, y).map(|c| c[1]),
            zoom,
            s_zoom,
            geom,
            Colormap::Viridis,
            (0.0, 1.05),
        ) + 12;
        // values in the zoom window, for the ranges
        let window = |f: &PlateFields, k: usize| -> Vec<f64> {
            let mut v = Vec::new();
            for y in 0..zoom[2] as i64 {
                for x in zoom[0] as i64..zoom[1] as i64 {
                    if let Some(c) = f.at(x, y) {
                        v.push(c[k]);
                    }
                }
            }
            v
        };
        for (k, name, scale) in [(2usize, "v/U", 1.0), (0, "1000 (rho - 1)", 1000.0)] {
            let all: Vec<f64> = r.iter().flat_map(|f| window(f, k)).map(|v| v * scale).collect();
            let m = robust_sym(&all);
            for f in r {
                top += slice_panel(
                    &mut cv,
                    left,
                    top,
                    &format!("{name}, {}", f.label),
                    &|x, y| f.at(x, y).map(|c| c[k] * scale),
                    zoom,
                    s_zoom,
                    geom,
                    Colormap::Diverging,
                    (-m, m),
                ) + 12;
            }
            let (a, b) = (&r[0], &r[2]);
            let diff: Vec<f64> = window(a, k)
                .iter()
                .zip(window(b, k))
                .map(|(p, q)| (p - q) * scale)
                .collect();
            let md = robust_sym(&diff);
            top += slice_panel(
                &mut cv,
                left,
                top,
                &format!("{name}: spec - lme"),
                &|x, y| match (a.at(x, y), b.at(x, y)) {
                    (Some(p), Some(q)) => Some((p[k] - q[k]) * scale),
                    _ => None,
                },
                zoom,
                s_zoom,
                geom,
                Colormap::Diverging,
                (-md, md),
            ) + 12;
        }
        // along the plate
        let colors = [[214, 39, 40], [31, 119, 180], [44, 160, 44]];
        let widths = [4usize, 2, 7];
        let xs = |g: &dyn Fn(usize) -> f64| -> Vec<(f64, f64)> {
            (x_le as usize - 10..nx)
                .map(|x| (x as f64 + 0.5 - x_le, g(x)))
                .filter(|p| p.1.is_finite())
                .collect()
        };
        let src: Vec<Vec<(f64, f64)>> = r.iter().map(|f| xs(&|x| f.source[x] / u)).collect();
        let lin = 1e-6;
        let sl = move |v: f64| v.signum() * (1.0 + v.abs() / lin).log10();
        let mut yt = vec![(0.0, "0".to_string())];
        for e in [-5, -4, -3, -2] {
            let v = 10f64.powi(e);
            yt.push((v, format!("+1e{e}")));
            yt.push((-v, format!("-1e{e}")));
        }
        let xt = [0.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0];
        // lme drawn first (wide, light), the others over it
        let order = [2usize, 0, 1];
        let curves: Vec<(&[(f64, f64)], [u8; 3], usize, String)> = order
            .iter()
            .map(|&k| (src[k].as_slice(), colors[k], widths[k], r[k].label.clone()))
            .collect();
        top += 6;
        top += line_panel(
            &mut cv,
            left,
            top,
            (panel_w, 220),
            "v_w/U per column (wall mass source / rho U), symmetric log",
            (-10.0, 300.0),
            (sl(-1e-2), sl(1e-2)),
            &sl,
            &xt,
            &yt,
            &curves,
        ) + 14;
        let cfs: Vec<Vec<(f64, f64)>> = r.iter().map(|f| xs(&|x| f.cf[x] * 1e3)).collect();
        let refc: Vec<(f64, f64)> = stations.iter().zip(&reference).map(|(&x, &c)| (x, c * 1e3)).collect();
        let mut curves: Vec<(&[(f64, f64)], [u8; 3], usize, String)> = order
            .iter()
            .map(|&k| (cfs[k].as_slice(), colors[k], widths[k], r[k].label.clone()))
            .collect();
        curves.push((refc.as_slice(), [0, 0, 0], 1, "wall-resolved reference".into()));
        let cft: Vec<(f64, String)> = (0..=6).map(|v| (v as f64, format!("{v}"))).collect();
        top += line_panel(
            &mut cv,
            left,
            top,
            (panel_w, 220),
            "1000 Cf per column (momentum the wall takes)",
            (-10.0, 300.0),
            (0.0, 6.0),
            &|v| v,
            &xt,
            &cft,
            &curves,
        );
        let height = (top + 10).min(cv.height);
        let mut out = Canvas::new(width, height, [255, 255, 255]);
        out.rgb.copy_from_slice(&cv.rgb[..width * height * 3]);
        let name = format!("plate_slices_y{}.png", format!("{y_wall}").replace('.', ""));
        write_canvas(&out, &name);
        println!("wrote runs/wall_choices/{name} ({width} x {height})");
    }
}
