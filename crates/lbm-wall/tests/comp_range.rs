//! Values the wall nodes hold at the RAE 2822 operating point (`docs/spec/wall_kernel.md` 8.5,
//! test 5): the ranges R1 (density deviation), R2 (velocity), R3 (non-equilibrium second
//! moment) and R5 (stored deviations `f - w` by weight class) of `compressible.md` 11 and
//! `wall_kernel.md` 9.3, at the three stages the integer kernel checks (post-collision values,
//! reflected values `R_p`, stored values after gathering and the 5.2a mass), with the stored
//! total energy and the eddy viscosity of the wall nodes. Regular nodes of the same runs are
//! measured alongside. Written to `runs/wall/w4a_comp_range.txt`.

mod common;

use common::{Channel, geometry, out_file, tee};
use lbm_comp::params::CompParams;
use lbm_comp::thermo::energy_to_f64;
use lbm_core::{C, Q};
use lbm_geom::{GridFrame, Surface, SurfaceOptions, shapes, vec3};
use lbm_wall::{
    AxisKind, CompWallSim, Face, Spalding, WallGeometry, WallModelVariant, WallRule, WallSim,
};

const P3: [AxisKind; 3] = [AxisKind::Periodic; 3];
const FP: [[Face; 2]; 3] = [[Face::Periodic; 2]; 3];

const GAMMA: f64 = 1.4;
/// RAE 2822 operating point (`compressible.md` 11, 12): free stream theta, Mach, density 1.
const THETA_INF: f64 = 0.55;
const MACH_INF: f64 = 0.75;
/// Limits of `compressible.md` 11: R1 `|drho|`, R2 `|u_a|`, R3 `|N_ab|`, R5 `|f - w|` by class.
const R1: f64 = 0.5;
/// R1 the wall region needs (spec 8.5, test 5): under the supersonic region the adiabatic wall
/// heats the layer at the pressure of the outer flow, `rho_w = p_e / theta_aw` with
/// `theta_aw = theta_e + r (theta_0 - theta_e)`: `drho = -0.58` at local Mach 1.4 and `-0.61` at
/// 1.45 (r = Pr_t), beyond the `1/2` of the outer flow. `5/8` keeps `1/rho^2 < 8`.
const R1_WALL: f64 = 0.625;
const R2: f64 = 0.75;
const R3: f64 = 0.25;
const R5: [f64; 4] = [0.5, 0.25, 0.125, 1.0 / 32.0];
/// Range of the stored total energy (`fixedpoint.md` small format, S = 60).
const E_MAX: f64 = 8.0;

fn sound(theta: f64) -> f64 {
    (GAMMA * theta / 3.0).sqrt()
}

/// The state on the adiabatic curve of the operating point at local Mach `mach`:
/// `(rho, |u|, theta)` with the free-stream total enthalpy and entropy.
fn adiabatic(mach: f64) -> (f64, f64, f64) {
    let ratio = (1.0 + 0.5 * (GAMMA - 1.0) * MACH_INF * MACH_INF)
        / (1.0 + 0.5 * (GAMMA - 1.0) * mach * mach);
    let theta = THETA_INF * ratio;
    let rho = ratio.powf(1.0 / (GAMMA - 1.0));
    (rho, mach * sound(theta), theta)
}

fn wall_model() -> WallRule {
    WallRule::WallModel {
        law: Spalding::default(),
        y_min: 0.75,
    }
}

/// The model of the RAE runs (`lbm-comp` `tests/fixed_range.rs`), with WALE on.
fn params() -> CompParams {
    CompParams::air(1.255e-4, 0.6)
}

/// The channel with `tan alpha = 1/2` (box `2 k x k`), walls at rest.
fn channel(k: usize) -> (Channel, WallGeometry) {
    let (p, q) = (1u32, 2u32);
    let r = f64::from(p * p + q * q).sqrt();
    let alpha = f64::from(p).atan2(f64::from(q));
    let n = [q as usize * k, p as usize * k, 1];
    let period = f64::from(p * q) * k as f64 / r;
    let ch = Channel {
        alpha,
        a: 0.3,
        h: 0.75 * period,
        period,
    };
    let mesh = ch.mesh(n[0] as f64, n[1] as f64, -2.0, 3.0);
    (ch, geometry(&mesh, n, P3, 1, |_| [0.0; 3]))
}

/// A sphere of radius `r` in the periodic box `n`, a quarter of the length from the inlet.
fn sphere(n: [usize; 3], r: f64) -> WallGeometry {
    let c = vec3(0.4 * n[0] as f64 + 0.13, 0.5 * n[1] as f64 - 0.21, 0.5 * n[2] as f64 + 0.07);
    let mesh = shapes::icosphere(c, r, 4);
    let surface = Surface::new(&mesh, SurfaceOptions::default());
    let frame = GridFrame::new(vec3(0.0, 0.0, 0.0), 1.0);
    WallGeometry::from_surface(&surface, &frame, 1, n, P3, |_| [0.0; 3])
}

/// The compressible stepper on `geo`; `surfel` selects the reflection of the wall elements.
fn comp_sim(geo: WallGeometry, rule: WallRule, surfel: bool) -> CompWallSim {
    let par = params();
    let mut sim = WallSim::new(geo, par.base, FP, rule);
    if surfel {
        sim.set_wall_model_variant(WallModelVariant::SURFEL);
    }
    CompWallSim::new(sim, par)
}

fn class_of(q: usize) -> usize {
    C[q].iter().filter(|c| **c != 0).count()
}

/// Largest magnitudes of one group of nodes.
#[derive(Clone, Copy, Debug)]
struct Env {
    /// `|f - w|` of the rest, face, edge and corner directions: stored, post-collision,
    /// reflected.
    stored: [f64; 4],
    post: [f64; 4],
    refl: [f64; 4],
    drho: (f64, f64),
    u: f64,
    theta: (f64, f64),
    a: (f64, f64),
    /// Stored total energy per volume `E` and as stored `V E`.
    e: (f64, f64),
    ve: f64,
    n_diag: f64,
    n_off: f64,
    nu_t: f64,
    finite: bool,
}

impl Env {
    fn new() -> Self {
        Env {
            stored: [0.0; 4],
            post: [0.0; 4],
            refl: [0.0; 4],
            drho: (f64::INFINITY, f64::NEG_INFINITY),
            u: 0.0,
            theta: (f64::INFINITY, f64::NEG_INFINITY),
            a: (f64::INFINITY, f64::NEG_INFINITY),
            e: (f64::INFINITY, f64::NEG_INFINITY),
            ve: 0.0,
            n_diag: 0.0,
            n_off: 0.0,
            nu_t: 0.0,
            finite: true,
        }
    }

    fn classes(into: &mut [f64; 4], f: &[f64; Q], keep: impl Fn(usize) -> bool, finite: &mut bool) {
        for q in 0..Q {
            if keep(q) {
                *finite &= f[q].is_finite();
                let k = class_of(q);
                into[k] = into[k].max(f[q].abs());
            }
        }
    }

    fn lo_hi(v: &mut (f64, f64), x: f64) {
        v.0 = v.0.min(x);
        v.1 = v.1.max(x);
    }

    /// Adds node `b` of `comp` after a step.
    fn add(&mut self, comp: &CompWallSim, b: usize) {
        let geo = comp.wall_sim().geometry();
        let f = &comp.populations()[b];
        let (post, refl) = comp.stage_values();
        let mut fin = self.finite;
        Self::classes(&mut self.stored, f, |_| true, &mut fin);
        Self::classes(&mut self.post, &post[b], |_| true, &mut fin);
        let cvol = &geo.collected[b];
        Self::classes(&mut self.refl, &refl[b], |p| cvol[p] > 0.0, &mut fin);
        let m = comp.macroscopic()[b];
        fin &= m.iter().all(|v| v.is_finite());
        Self::lo_hi(&mut self.drho, m[0]);
        self.u = m[1..4].iter().fold(self.u, |s, v| s.max(v.abs()));
        Self::lo_hi(&mut self.theta, m[4]);
        Self::lo_hi(&mut self.a, m[5]);
        let e = comp.stored_energy()[b];
        if e != lbm_comp::thermo::ENERGY_NONE {
            let ve = energy_to_f64(e);
            self.ve = self.ve.max(ve.abs());
            Self::lo_hi(&mut self.e, ve / geo.nodes[b].volume);
        }
        // non-equilibrium second moment of the stored state: sum c c (w + df) minus the
        // equilibrium rho u u + rho theta / 3 (sum c c w = 1/3)
        let rho = 1.0 + m[0];
        for i in 0..3 {
            for k in 0..3 {
                let mut s = 0.0;
                for q in 0..Q {
                    s += f64::from(C[q][i] * C[q][k]) * f[q];
                }
                let iso = if i == k { (1.0 - rho * m[4]) / 3.0 } else { 0.0 };
                let n = s + iso - rho * m[1 + i] * m[1 + k];
                if i == k {
                    self.n_diag = self.n_diag.max(n.abs());
                } else {
                    self.n_off = self.n_off.max(n.abs());
                }
            }
        }
        self.nu_t = self.nu_t.max(comp.eddy_viscosity()[b]);
        self.finite = fin;
    }

    fn line(&self, name: &str) -> String {
        let c = |v: &[f64; 4]| format!("{:.4} {:.4} {:.4} {:.4}", v[0], v[1], v[2], v[3]);
        format!(
            "  {name}: |f-w| stored {} | post {} | refl {}\n    drho {:+.4} .. {:+.4}, |u_a| {:.4}, \
             theta {:.4} .. {:.4}, A {:.4} .. {:.4}, E {:.4} .. {:.4} (|V E| {:.4}), |N| diag {:.2e} \
             off {:.2e}, nu_t {:.2e}, finite {}",
            c(&self.stored),
            c(&self.post),
            c(&self.refl),
            self.drho.0,
            self.drho.1,
            self.u,
            self.theta.0,
            self.theta.1,
            self.a.0,
            self.a.1,
            self.e.0,
            self.e.1,
            self.ve,
            self.n_diag,
            self.n_off,
            self.nu_t,
            self.finite
        )
    }

    /// The first limit this group exceeds, if any, with `r1` for R1.
    fn over(&self, r1: f64) -> Option<String> {
        if !self.finite {
            return Some("not finite".into());
        }
        if self.drho.0 < -r1 || self.drho.1 > r1 {
            return Some(format!("R1 drho {:?}", self.drho));
        }
        if self.u > R2 {
            return Some(format!("R2 u {}", self.u));
        }
        if self.n_diag.max(self.n_off) > R3 {
            return Some(format!("R3 N {} {}", self.n_diag, self.n_off));
        }
        for (name, v) in [("stored", &self.stored), ("post", &self.post), ("refl", &self.refl)] {
            for k in 0..4 {
                if v[k] > R5[k] {
                    return Some(format!("R5 {name} class {k}: {} > {}", v[k], R5[k]));
                }
            }
        }
        if self.e.0 < -E_MAX || self.e.1 >= E_MAX || self.ve >= E_MAX {
            return Some(format!("E {:?} {}", self.e, self.ve));
        }
        None
    }
}

struct Run {
    wall: Env,
    bulk: Env,
    failures: usize,
    energy_change: Option<i128>,
    wall_nodes: usize,
    /// First step after which a group was out of range, and the limit.
    first_out: Option<(usize, String)>,
}

/// Runs `steps` steps of `comp` from `state`, with the body-force acceleration `accel(step)`,
/// measuring after every step.
fn run(
    mut comp: CompWallSim,
    state: impl Fn([f64; 3]) -> (f64, [f64; 3], f64),
    steps: usize,
    accel: impl Fn(usize) -> [f64; 3],
) -> Run {
    comp.set_state(state);
    let mut out = Run {
        wall: Env::new(),
        bulk: Env::new(),
        failures: 0,
        energy_change: None,
        wall_nodes: comp.wall_nodes().iter().filter(|w| **w).count(),
        first_out: None,
    };
    let mut e0 = None;
    for s in 0..steps {
        comp.set_force(lbm_core::force::Force::uniform(accel(s)));
        comp.step();
        if s == 0 {
            e0 = comp.totals().2;
        }
        let wall = comp.wall_nodes();
        for b in 0..wall.len() {
            if wall[b] {
                out.wall.add(&comp, b);
            } else {
                out.bulk.add(&comp, b);
            }
        }
        out.failures = out.failures.max(comp.energy_failures());
        if out.first_out.is_none() {
            if let Some(why) = out.wall.over(R1_WALL) {
                out.first_out = Some((s + 1, format!("wall nodes: {why}")));
            } else if let Some(why) = out.bulk.over(R1) {
                out.first_out = Some((s + 1, format!("regular nodes: {why}")));
            }
        }
        if !(out.wall.finite && out.bulk.finite) {
            break;
        }
    }
    comp.step();
    out.energy_change = match (e0, comp.totals().2) {
        (Some(a), Some(b)) => Some(b - a),
        _ => None,
    };
    out
}

fn report(out: &mut std::fs::File, title: &str, r: &Run) {
    tee(
        out,
        &format!(
            "{title}: {} wall nodes, nodes without E (largest per step) {}, total energy change {}, {}",
            r.wall_nodes,
            r.failures,
            r.energy_change.map_or("-".into(), |d| format!("{d} units")),
            r.first_out
                .as_ref()
                .map_or("in range throughout".into(), |(s, why)| format!("out of range after step {s} ({why})")),
        ),
    );
    tee(out, &r.wall.line("wall nodes"));
    tee(out, &r.bulk.line("regular   "));
}

fn header(out: &mut std::fs::File) {
    tee(
        out,
        &format!(
            "RAE 2822 operating point theta_inf {THETA_INF}, M_inf {MACH_INF}, density 1, nu 1.255e-4, WALE; \
             |f - w| by class rest face edge corner (w of theta 1); limits R1 {R1}, R2 {R2}, R3 {R3}, \
             R5 {R5:?}, |E| < {E_MAX}; R1 of the wall nodes {R1_WALL} (spec 8.5, 5)"
        ),
    );
}

/// The inclined channel with walls at rest and a uniform flow along it started at once, at
/// local Mach `mach` on the adiabatic curve of the operating point, `steps` steps.
fn channel_run(rule: WallRule, mach: f64, steps: usize) -> (String, Run) {
    channel_run_with(rule, false, mach, steps)
}

fn channel_run_with(rule: WallRule, surfel: bool, mach: f64, steps: usize) -> (String, Run) {
    let (rho, speed, theta) = adiabatic(mach);
    let (ch, geo) = channel(8);
    let u = ch.tangent().map(|v| speed * v);
    let comp = comp_sim(geo, rule, surfel);
    let title = format!(
        "channel tan 1/2 (16 x 8), uniform start along the walls at rest at local M {mach} (rho {rho:.4}, \
         |u| {speed:.4}, theta {theta:.4}), {steps} steps"
    );
    (title, run(comp, |_| (rho, u, theta), steps, |_| [0.0; 3]))
}

/// A sphere of radius 4 in a periodic box, the flow brought to the free stream of the operating
/// point by a body force over 300 steps and left for 300 more (transonic pockets on the
/// shoulders).
fn sphere_run(rule: WallRule) -> (String, Run) {
    sphere_run_with(rule, false)
}

fn sphere_run_with(rule: WallRule, surfel: bool) -> (String, Run) {
    let (n, r, ramp, steps) = ([40, 24, 24], 4.0, 300, 600);
    let u_inf = MACH_INF * sound(THETA_INF);
    let a = u_inf / ramp as f64;
    let comp = comp_sim(sphere(n, r), rule, surfel);
    let title = format!(
        "sphere r {r} in {n:?}, body force to u {u_inf:.4} (M {MACH_INF}) over {ramp} steps, {steps} steps"
    );
    let res = run(
        comp,
        |_| (1.0, [0.0; 3], THETA_INF),
        steps,
        |s| if s < ramp { [a, 0.0, 0.0] } else { [0.0; 3] },
    );
    (title, res)
}

/// Bounce-back walls at the operating point: the inclined channel at the free stream and at
/// local Mach 1.4 (the supersonic region of the RAE case), and the sphere. Every stage of the
/// wall nodes stays inside the limits, with R1 of the wall region (`R1_WALL`: the wall nodes
/// under the local Mach 1.4 stream reach `drho = -0.58`, as the heated adiabatic layer does);
/// the closed channel keeps its total energy to the unit.
#[test]
fn bounce_back_walls_stay_in_range_at_the_rae_point() {
    let mut out = out_file("w4a_comp_range.txt");
    header(&mut out);
    for mach in [MACH_INF, 1.4] {
        let (title, r) = channel_run(WallRule::BounceBack, mach, 400);
        report(&mut out, &format!("bounce-back, {title}"), &r);
        assert_eq!(r.energy_change, Some(0), "{mach}");
        assert!(r.first_out.is_none(), "{mach}: {:?}", r.first_out);
    }
    let (title, r) = sphere_run(WallRule::BounceBack);
    report(&mut out, &format!("bounce-back, {title}"), &r);
    assert!(r.first_out.is_none(), "sphere: {:?}", r.first_out);
}

/// The wall model at the operating point (open problem, spec 8.5 test 5): on inclined and
/// curved walls it leaves the range within tens of steps, from the tangential speed of the
/// operating point at the RAE viscosity (the isothermal wall model has the same limit on
/// inclined walls, `docs/reports/wall_lambda.md` 4.1; walls aligned with the lattice are
/// stable). Reported, not asserted.
#[test]
#[ignore]
fn wall_model_at_the_rae_point() {
    let mut out = out_file("w4a_comp_range_wall_model.txt");
    header(&mut out);
    for mach in [MACH_INF, 1.4] {
        let (title, r) = channel_run(wall_model(), mach, 400);
        report(&mut out, &format!("wall model, {title}"), &r);
    }
    let (title, r) = sphere_run(wall_model());
    report(&mut out, &format!("wall model, {title}"), &r);
}

/// The wall model with the reflection of the wall elements (`WallModelVariant::SURFEL`, spec
/// 5.2) at the operating point: the inclined channel started at once at the free stream and at
/// local Mach 1.4, the same channel brought there by a body force over 400 steps, and the
/// sphere.
#[test]
fn wall_model_surfels_at_the_rae_point() {
    let mut out = out_file("w4a_comp_range_surfels.txt");
    header(&mut out);
    for mach in [MACH_INF, 1.4] {
        let (title, r) = channel_run_with(wall_model(), true, mach, 400);
        report(&mut out, &format!("wall model (surfels), {title}"), &r);
    }
    for mach in [MACH_INF, 1.4] {
        let (rho, speed, theta) = adiabatic(mach);
        let (ch, geo) = channel(8);
        let t = ch.tangent();
        let ramp = 400usize;
        let a = speed / ramp as f64;
        let comp = comp_sim(geo, wall_model(), true);
        let r = run(comp, |_| (rho, [0.0; 3], theta), 2 * ramp, |s| if s < ramp { t.map(|v| v * a) } else { [0.0; 3] });
        report(
            &mut out,
            &format!(
                "wall model (surfels), channel tan 1/2 (16 x 8), body force to local M {mach} (rho {rho:.4}, |u| {speed:.4},                  theta {theta:.4}) over {ramp} steps, {} steps",
                2 * ramp
            ),
            &r,
        );
    }
    let (title, r) = sphere_run_with(wall_model(), true);
    report(&mut out, &format!("wall model (surfels), {title}"), &r);
}
