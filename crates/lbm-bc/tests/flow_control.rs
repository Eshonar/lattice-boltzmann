//! Holding a prescribed mass flow (`docs/spec/boundary.md` section 10): how close the
//! counted mass flow comes to the target, and what the controller adds to the pressure.

mod common;

use std::f64::consts::PI;

use common::{CS, params, pool, pressure, smooth_step};
use lbm_bc::{
    BoxSim, Condition, Face, FlowControl, FlowGoal, Layer, Prescribed, Source, SpongeMode,
};
use rayon::prelude::*;

const H: usize = 16;
const L: usize = 48;
const NU: f64 = 0.05;
/// Mean velocity of the duct flow.
const U: f64 = 0.02 * 2.0 / 3.0;
/// Target: mass through a cross-section per step.
const M: f64 = H as f64 * U;

/// What drives the duct and where the controller sits.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Drive {
    /// Uniform velocity profile at the inlet, pressure outlet; the level of the velocity is
    /// corrected.
    VelocityInlet,
    /// Pressure inlet and outlet; the density of the inlet is corrected.
    PressureInlet,
    /// Parabolic velocity inlet, outflow face at the outlet; the outflow is corrected until
    /// the mass in the duct stays what it was.
    OutflowBalance,
    /// Periodic duct; the body force is corrected.
    PeriodicForce,
}

/// How the target changes in time.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Target {
    Steady,
    /// From zero to `M` over this many steps with the curve of DESIGN 4.9.
    Ramp(f64),
    /// `M (1 + 0.2 sin(2 pi t / period))`.
    Pulsating(f64),
}

impl Target {
    fn level(self, t: f64) -> f64 {
        match self {
            Target::Steady => 1.0,
            Target::Ramp(length) => smooth_step(t / length),
            Target::Pulsating(period) => 1.0 + 0.2 * (2.0 * PI * t / period).sin(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Outcome {
    /// Mean over the last 2000 steps of (mass flow - target) / M.
    mean_error: f64,
    /// Largest |mass flow - target| / M over the last 2000 steps.
    worst_error: f64,
    /// Largest |mass flow - target| / M over the whole run after the first 10 steps.
    worst_ever: f64,
    /// Sum over the run of (mass flow - target), in units of M: steps of flow missing.
    accumulated: f64,
    /// Largest minus smallest density at the probe (mid-duct) over the last 2000 steps.
    ripple: f64,
    /// Largest change of the density at the probe from one step to the next over the last
    /// 2000 steps.
    jump: f64,
}

fn poiseuille(y: usize) -> f64 {
    let (eta, hf) = (y as f64 + 0.5, H as f64);
    U * 6.0 * eta * (hf - eta) / (hf * hf)
}

/// Runs the duct. `time_constant` is `None` for no controller.
fn duct(drive: Drive, target: Target, time_constant: Option<f64>, steps: usize) -> Outcome {
    let wall = Condition::wall;
    // Density drop that drives the Poiseuille flow `M`, used as the first guess.
    let drop = 12.0 * NU * L as f64 * M / ((H as f64).powi(3) * CS * CS);
    let level = move |t: f64| target.level(t);
    let cond = match drive {
        Drive::VelocityInlet => [
            Condition::Velocity(Source::uniform(move |t| {
                Prescribed::velocity([U * level(t), 0.0, 0.0])
            })),
            pressure(0.0),
            wall(),
            wall(),
            Condition::Periodic,
            Condition::Periodic,
        ],
        Drive::PressureInlet => [
            // Started 20 % too low on purpose.
            Condition::Pressure(Source::uniform(move |t| {
                Prescribed::density(0.8 * drop * level(t))
            })),
            pressure(0.0),
            wall(),
            wall(),
            Condition::Periodic,
            Condition::Periodic,
        ],
        Drive::OutflowBalance => [
            Condition::Velocity(Source::field(move |t, pos| {
                Prescribed::velocity([poiseuille(pos[1] as usize) * level(t), 0.0, 0.0])
            })),
            Condition::outflow(),
            wall(),
            wall(),
            Condition::Periodic,
            Condition::Periodic,
        ],
        Drive::PeriodicForce => [
            Condition::Periodic,
            Condition::Periodic,
            wall(),
            wall(),
            Condition::Periodic,
            Condition::Periodic,
        ],
    };
    let mut sim = BoxSim::new([L, H, 1], cond, params(NU)).expect("box");
    sim.set_parallel(false);
    let start = target.level(0.0);
    sim.set_equilibrium(|_, y, _| (1.0, [poiseuille(y) * start, 0.0, 0.0]));
    let goal = move |t: f64| M * level(t);
    if drive == Drive::PeriodicForce {
        // The force that balances the wall friction of the Poiseuille flow: the first guess
        // of the controller.
        sim.set_accel([12.0 * NU * U * start / (H as f64).powi(2), 0.0, 0.0]);
    }
    if let Some(tc) = time_constant {
        match drive {
            Drive::VelocityInlet | Drive::PressureInlet => sim
                .set_flow_control(Face::Xmin, FlowControl::new(FlowGoal::function(goal), tc))
                .expect("controller"),
            Drive::OutflowBalance => sim
                .set_flow_control(Face::Xmax, FlowControl::new(FlowGoal::Balance, tc))
                .expect("controller"),
            Drive::PeriodicForce => sim.set_duct_mass_flow(0, goal, tc).expect("controller"),
        }
    }
    let probe = sim.index(L / 2, H / 2, 0);
    let density = |sim: &BoxSim| sim.populations()[probe].iter().sum::<f64>();
    let mut out = Outcome::default();
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut last = density(&sim);
    let mut sum = 0.0;
    for n in 0..steps {
        let before = *sim.counters();
        sim.step();
        let after = sim.counters();
        let through =
            |f: Face| (after.faces[f.index()].mass - before.faces[f.index()].mass).to_f64();
        let (flow, want) = match drive {
            Drive::PeriodicForce => (
                sim.duct_mass_flow(0),
                0.5 * (goal(n as f64) + goal(n as f64 + 1.0)),
            ),
            // What leaves must equal what entered in the same step.
            Drive::OutflowBalance => (-through(Face::Xmax), through(Face::Xmin)),
            _ => (
                through(Face::Xmin),
                0.5 * (goal(n as f64) + goal(n as f64 + 1.0)),
            ),
        };
        let error = (flow - want) / M;
        out.accumulated += error;
        if n >= 10 {
            out.worst_ever = out.worst_ever.max(error.abs());
        }
        let rho = density(&sim);
        if n + 2000 >= steps {
            out.jump = out.jump.max((rho - last).abs());
            sum += error;
            out.worst_error = out.worst_error.max(error.abs());
            lo = lo.min(rho);
            hi = hi.max(rho);
        }
        last = rho;
    }
    out.mean_error = sum / 2000.0;
    out.ripple = hi - lo;
    out
}

fn print(name: &str, o: &Outcome) {
    println!(
        "  {name:<44} {:+10.2e} {:10.2e} {:10.2e} {:+10.2e} {:10.2e} {:10.2e}",
        o.mean_error, o.worst_error, o.worst_ever, o.accumulated, o.ripple, o.jump
    );
}

const HEAD: &str = "                                                 mean error      worst  worst ever  accumulated   ripple       jump";

#[test]
fn controller_holds_the_mass_flow_of_a_duct() {
    let steps = 16_000;
    let cases = [
        (Drive::VelocityInlet, None),
        (Drive::VelocityInlet, Some(300.0)),
        (Drive::PeriodicForce, None),
        (Drive::PeriodicForce, Some(300.0)),
    ];
    let r: Vec<Outcome> = pool().install(|| {
        cases
            .par_iter()
            .map(|&(drive, tc)| duct(drive, Target::Steady, tc, steps))
            .collect()
    });
    println!(
        "duct {H} x {L}, nu = {NU}, target {M:.6e} per step, {steps} steps. Errors of the \
         mass flow relative to the target (mean and worst over the last 2000 steps, worst \
         after step 10, sum over the run in steps of flow), then the density at mid-duct: \
         largest minus smallest over the last 2000 steps and largest change in one step\n{HEAD}"
    );
    for ((drive, tc), o) in cases.iter().zip(&r) {
        let name = match tc {
            Some(t) => format!("{drive:?}, time constant {t}"),
            None => format!("{drive:?}, no controller"),
        };
        print(&name, o);
    }
    println!(
        "  limits with the controller: mean error below 1e-12, worst below 1e-11; without: \
         the velocity inlet is more than 0.5 % short"
    );
    assert!(r[0].mean_error < -0.005);
    for o in [&r[1], &r[3]] {
        assert!(o.mean_error.abs() < 1e-12);
        assert!(o.worst_error < 1e-11);
    }
}

/// All four kinds of control, three time constants, and targets that change in time.
#[test]
#[ignore = "long: table of docs/reports/boundary.md"]
fn flow_control_table() {
    let drives = [
        Drive::VelocityInlet,
        Drive::PressureInlet,
        Drive::OutflowBalance,
        Drive::PeriodicForce,
    ];
    let mut cases: Vec<(String, Drive, Target, Option<f64>, usize)> = Vec::new();
    for drive in drives {
        for tc in [None, Some(100.0), Some(300.0), Some(1000.0), Some(3000.0)] {
            let name = match tc {
                Some(t) => format!("{drive:?}, time constant {t}"),
                None => format!("{drive:?}, no controller"),
            };
            cases.push((name, drive, Target::Steady, tc, 40_000));
        }
    }
    for drive in [Drive::VelocityInlet, Drive::PeriodicForce] {
        for (what, target) in [
            ("ramp over 2000 steps", Target::Ramp(2000.0)),
            ("pulsating, period 2000 steps", Target::Pulsating(2000.0)),
            ("pulsating, period 200 steps", Target::Pulsating(200.0)),
        ] {
            for tc in [None, Some(30.0), Some(300.0)] {
                let name = match tc {
                    Some(t) => format!("{drive:?}, {what}, T {t}"),
                    None => format!("{drive:?}, {what}, none"),
                };
                cases.push((name, drive, target, tc, 20_000));
            }
        }
    }
    let r: Vec<Outcome> = pool().install(|| {
        cases
            .par_iter()
            .map(|(_, drive, target, tc, steps)| duct(*drive, *target, *tc, *steps))
            .collect()
    });
    println!(
        "duct {H} x {L}, nu = {NU}, target {M:.6e} per step; 40000 steps (steady) or 20000 \
         steps. Columns as in the short test\n{HEAD}"
    );
    for ((name, ..), o) in cases.iter().zip(&r) {
        print(name, o);
    }
}

/// A sound pulse meets a velocity inlet that holds its mass flow. What the controller adds
/// is the difference to the same run without controller.
fn sound_at_a_controlled_inlet(time_constant: f64, max_rate: f64) -> f64 {
    let (nx, amp, width, centre) = (480usize, 1e-5, 8.0, 120.0);
    let u0 = [0.1 * CS, 0.0, 0.0];
    let build = |controlled: bool| {
        let mut cond: [Condition; 6] = std::array::from_fn(|_| Condition::Periodic);
        cond[Face::Xmin.index()] = Condition::Velocity(Source::constant(Prescribed::velocity(u0)));
        cond[Face::Xmax.index()] =
            Condition::FarField(Source::constant(Prescribed::state(0.0, u0)));
        let mut sim = BoxSim::new([nx, 1, 1], cond, params(1e-5)).expect("box");
        sim.set_parallel(false);
        sim.set_sponge(
            &[Layer::new(Face::Xmax, 64.0, 5.0 / 64.0)],
            Source::constant(Prescribed::state(0.0, u0)),
            SpongeMode::Both,
        )
        .expect("layer");
        // A pulse that travels towards the inlet.
        sim.set_equilibrium(|x, _, _| {
            let s = amp * (-((x as f64 - centre) / width).powi(2)).exp();
            (1.0 + s, [u0[0] - CS * s, 0.0, 0.0])
        });
        if controlled {
            sim.set_flow_control(
                Face::Xmin,
                FlowControl::new(FlowGoal::constant(u0[0]), time_constant).with_max_rate(max_rate),
            )
            .expect("controller");
        }
        sim
    };
    let (mut free, mut held) = (build(false), build(true));
    let mut worst = 0.0f64;
    for _ in 0..1500 {
        free.step();
        held.step();
        for x in 0..nx - 64 {
            let d: f64 = held.populations()[x].iter().sum::<f64>()
                - free.populations()[x].iter().sum::<f64>();
            worst = worst.max(d.abs());
        }
    }
    worst / amp
}

#[test]
#[ignore = "long: table of docs/reports/boundary.md"]
fn sound_added_by_the_controller() {
    println!(
        "sound pulse (amplitude 1e-5, width 8 cells) meets a velocity inlet at Mach 0.1 that \
         holds its mass flow: largest density difference to the run without controller, \
         relative to the amplitude of the pulse"
    );
    for tc in [30.0, 100.0, 300.0, 1000.0, 3000.0] {
        let r = sound_at_a_controlled_inlet(tc, f64::INFINITY);
        println!(
            "  time constant {tc:>6}: {r:.3e} = {:6.1} dB",
            20.0 * r.log10()
        );
    }
    let r = sound_at_a_controlled_inlet(300.0, 1e-9);
    println!(
        "  time constant 300, change limited to 1e-9 per step: {r:.3e} = {:6.1} dB",
        20.0 * r.log10()
    );
}
