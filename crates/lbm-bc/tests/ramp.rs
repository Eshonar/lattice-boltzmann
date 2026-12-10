//! Soft start (`docs/DESIGN.md` section 4.9): a free stream accelerated from rest by a
//! uniform body force while the boundary values follow the same curve.

mod common;

use common::{params, smooth_step};
use lbm_bc::{BoxSim, Condition, Face, FarFieldRule, Prescribed, Source};
use lbm_core::C;

const RAMP: f64 = 300.0;
const TARGET: [f64; 3] = [0.094, 0.034, 0.0];

/// Commanded free-stream velocity at time `t` (steps).
fn command(t: f64) -> [f64; 3] {
    TARGET.map(|v| v * smooth_step(t / RAMP))
}

/// Largest density deviation and largest `|V - U(t)|` over the cells, with `V = j / rho + a / 2`
/// the velocity at the end of the step: the stored populations have not yet received the
/// remaining half step of the last force `a` (`docs/spec/force.md` 2.1).
fn deviation(sim: &BoxSim, u: [f64; 3], a: [f64; 3]) -> (f64, f64) {
    let mut worst = (0.0f64, 0.0f64);
    for f in sim.populations() {
        let drho: f64 = f.iter().sum();
        worst.0 = worst.0.max(drho.abs());
        for k in 0..3 {
            let j: f64 = (0..f.len()).map(|q| f64::from(C[q][k]) * f[q]).sum();
            worst.1 = worst.1.max((j / (1.0 + drho) + 0.5 * a[k] - u[k]).abs());
        }
    }
    worst
}

/// Runs the ramp and 100 steps more in a box with a velocity inlet, a pressure outlet and
/// far-field sides. `shift` moves the time at which the boundary values are read, `force`
/// switches the body force of section 4.9 on, and `far` is the rule of the far-field faces.
fn open_box(shift: f64, force: bool, far: FarFieldRule) -> (f64, f64) {
    let value = move |t: f64| Prescribed::state(0.0, command(t + shift));
    let cond = [
        Condition::Velocity(Source::uniform(value)),
        Condition::Pressure(Source::uniform(value)),
        Condition::FarField(Source::uniform(value)),
        Condition::FarField(Source::uniform(value)),
        Condition::Periodic,
        Condition::Periodic,
    ];
    let mut sim = BoxSim::new([24, 16, 4], cond, params(1e-3)).unwrap();
    sim.set_far_field_rule(far);
    sim.set_equilibrium(|_, _, _| (1.0, [0.0; 3]));
    let mut worst = (0.0f64, 0.0f64);
    for n in 0..(RAMP as usize + 100) {
        let (now, next) = (command(n as f64), command(n as f64 + 1.0));
        let accel = if force {
            [0, 1, 2].map(|a| next[a] - now[a])
        } else {
            [0.0; 3]
        };
        sim.set_accel(accel);
        sim.step();
        let d = deviation(&sim, next, accel);
        worst = (worst.0.max(d.0), worst.1.max(d.1));
    }
    worst
}

#[test]
fn accelerated_free_stream_stays_uniform() {
    let spec = open_box(0.0, true, FarFieldRule::Shift);
    let late = open_box(0.5, true, FarFieldRule::Shift);
    let early = open_box(-0.5, true, FarFieldRule::Shift);
    let no_force = open_box(0.0, false, FarFieldRule::Shift);
    let equilibrium = open_box(0.0, true, FarFieldRule::Equilibrium);
    println!(
        "free stream accelerated from rest to {TARGET:?} over {RAMP} steps with the curve of \
         DESIGN 4.9,\nbox 24 x 16 x 4 with velocity inlet, pressure outlet and far-field \
         sides; largest values over the run:"
    );
    for (name, r) in [
        ("boundary values at mid-step (the spec)", spec),
        ("boundary values half a step late (end of step)", late),
        ("boundary values half a step early (start of step)", early),
        ("boundary values at mid-step, no body force", no_force),
        (
            "mid-step, far field sends the equilibrium only",
            equilibrium,
        ),
    ] {
        println!(
            "  {name:<50} max |drho| = {:.2e}, max |u - U(t)| = {:.2e}",
            r.0, r.1
        );
    }
    println!("  limit for the spec: 1e-13 for both");
    assert!(spec.0 < 1e-13 && spec.1 < 1e-13);
    assert!(late.0 > 1e3 * spec.0 && early.0 > 1e3 * spec.0);
}

/// Plug flow between two walls that move with the commanded velocity, periodic along the
/// flow. `wall_shift` is 0.5 for wall velocity at mid-step and 1 for the end of the step.
fn moving_walls(wall_shift: f64) -> (f64, f64) {
    let dir = [1.0, 0.0, 0.0];
    let speed = |t: f64| 0.05 * smooth_step(t / RAMP);
    let wall = || Condition::Wall { velocity: [0.0; 3] };
    let p = || Condition::Periodic;
    let mut sim = BoxSim::new(
        [12, 10, 4],
        [p(), p(), wall(), wall(), p(), p()],
        params(0.01),
    )
    .unwrap();
    sim.set_equilibrium(|_, _, _| (1.0, [0.0; 3]));
    let mut worst = (0.0f64, 0.0f64);
    for n in 0..(RAMP as usize + 100) {
        let (now, next) = (speed(n as f64), speed(n as f64 + 1.0));
        let accel = dir.map(|d| d * (next - now));
        sim.set_accel(accel);
        let at = now + wall_shift * (next - now);
        for face in [Face::Ymin, Face::Ymax] {
            sim.set_wall_velocity(face, dir.map(|d| d * at)).unwrap();
        }
        sim.step();
        let d = deviation(&sim, dir.map(|d| d * next), accel);
        worst = (worst.0.max(d.0), worst.1.max(d.1));
    }
    worst
}

#[test]
fn walls_that_move_with_the_stream_need_the_mid_step_velocity() {
    let mid = moving_walls(0.5);
    let end = moving_walls(1.0);
    println!(
        "plug flow between two walls accelerated together with the fluid to 0.05 over {RAMP} \
         steps:\n  wall velocity at mid-step     : max |drho| = {:.2e}, max |u - U(t)| = \
         {:.2e} (limit 1e-13)\n  wall velocity at end of step  : max |drho| = {:.2e}, max \
         |u - U(t)| = {:.2e}",
        mid.0, mid.1, end.0, end.1
    );
    assert!(mid.0 < 1e-13 && mid.1 < 1e-13);
}
