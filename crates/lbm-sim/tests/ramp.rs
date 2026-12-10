//! The smooth start of `docs/DESIGN.md` section 4.9: the lid of a cavity, the uniform
//! acceleration of the frame, restarts in the middle of a transition, and the pressure
//! wave an impulsive start sends past a body.

mod common;

use common::{Case, advance, differing, distribution_bits, fresh_dir, sim_options};
use lbm_core::{FLAG_FLUID, PATCH_CELLS, macro_index};
use lbm_io::CheckpointStore;
use lbm_sim::{Owner, SimOptions, Simulation, smooth_step};

/// The rows of the wall table that are not at rest.
fn moving_rows(sim: &Simulation) -> Vec<[f64; 3]> {
    sim.wall_table(0)
        .iter()
        .copied()
        .filter(|u| *u != [0.0; 3])
        .collect()
}

#[test]
fn lid_follows_the_curve_and_arrives_exactly() {
    let ramp_steps = 80.0;
    let mut case = Case::cube("lid_ramp", 8);
    case.ramp_time = ramp_steps * case.dt();
    let mut sim = case.simulation(Owner::Cpu);
    assert!((sim.ramp_steps() - ramp_steps).abs() < 1e-9);
    let lid = 0.05;
    let mut worst = 0.0f64;
    for step in 0..100u64 {
        advance(&mut sim, 1);
        // step `step` ran with the value commanded for its middle
        let s = |n: u64| smooth_step(n as f64 / sim.ramp_steps());
        let expected = lid * 0.5 * (s(step) + s(step + 1));
        let rows = moving_rows(&sim);
        // the lid, its four edges and its four corners
        assert_eq!(rows.len(), 9, "step {step}");
        for row in rows {
            assert_eq!(row[1], 0.0);
            assert_eq!(row[2], 0.0);
            worst = worst.max((row[0] - expected).abs());
        }
        assert_eq!(sim.commands_settled(), step + 1 >= 80, "step {step}");
    }
    let tolerance = 1e-16;
    println!(
        "lid over a ramp of {ramp_steps} steps: largest |wall velocity - U (s(n/N) + s((n+1)/N)) / 2| = {worst:.3e} lattice units (tolerance {tolerance:e}); after the ramp {:?}",
        moving_rows(&sim)[0]
    );
    assert!(worst < tolerance);
    assert!(moving_rows(&sim).iter().all(|row| *row == [lid, 0.0, 0.0]));

    // without a ramp the lid moves at full speed in the first step
    let mut direct = Case::cube("lid_direct", 8).simulation(Owner::Cpu);
    assert!(direct.commands_settled());
    assert!(
        moving_rows(&direct)
            .iter()
            .all(|row| *row == [lid, 0.0, 0.0])
    );
    advance(&mut direct, 1);
    assert!(
        moving_rows(&direct)
            .iter()
            .all(|row| *row == [lid, 0.0, 0.0])
    );
}

/// A fully periodic box of fluid at rest.
fn periodic_box(name: &str, cells: [u32; 3], ramp_steps: f64) -> Case {
    let mut case = Case::cube(name, cells[2]);
    case.cells = cells;
    case.periodic = [true; 3];
    case.lid = [0.0; 3];
    case.ramp_time = ramp_steps * case.dt();
    case
}

/// Largest and smallest density deviation and the mean and the spread of the velocity
/// over the fluid cells, from the host M buffer.
struct Field {
    drho: (f64, f64),
    velocity: [f64; 3],
    velocity_spread: f64,
}

fn field(sim: &mut Simulation) -> Field {
    sim.sync_macros().unwrap();
    let (m, flags) = (sim.macros(0), sim.flags(0));
    let mut drho = (f64::INFINITY, f64::NEG_INFINITY);
    let mut sum = [0.0f64; 3];
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    let mut cells = 0.0;
    for p in 0..flags.len() / PATCH_CELLS {
        for c in 0..PATCH_CELLS {
            if flags[p * PATCH_CELLS + c] != FLAG_FLUID {
                continue;
            }
            let d = m[macro_index(p, 0, c)];
            drho = (drho.0.min(d), drho.1.max(d));
            for k in 0..3 {
                let u = m[macro_index(p, 1 + k, c)];
                sum[k] += u;
                low[k] = low[k].min(u);
                high[k] = high[k].max(u);
            }
            cells += 1.0;
        }
    }
    Field {
        drho,
        velocity: sum.map(|s| s / cells),
        velocity_spread: (0..3).map(|k| high[k] - low[k]).fold(0.0, f64::max),
    }
}

/// The frame acceleration alone: a periodic box without walls is brought from rest to a
/// free-stream velocity. The momentum of the fluid must follow the commanded velocity and
/// the density must stay uniform.
#[test]
fn frame_acceleration_carries_a_periodic_box_without_a_density_change() {
    let target = [0.8, -0.4, 0.2]; // m/s; 0.05 lattice units per m/s
    for ramp_steps in [100.0, 0.0] {
        let case = periodic_box("frame", [16, 8, 8], ramp_steps);
        let mut sim = case.simulation(Owner::Cpu);
        assert_eq!(sim.fluid_cells(0), 16 * 8 * 8);
        sim.command_frame_velocity(target);
        let cells = sim.fluid_cells(0) as f64;
        let lattice = 0.05;
        let (mut worst_momentum, mut worst_velocity, mut worst_drho, mut worst_spread) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        // the acceleration of the last step, half of which the stored distributions carry
        let mut a_prev = [0.0f64; 3];
        for step in 0..130u64 {
            let commanded = sim.commands().frame.value_before(step);
            let next = sim.commands().frame.value_at(step + 1);
            // the velocity of the fluid at the start of the step, V = j / rho + a_prev / 2
            // (docs/spec/force.md 2.4): the commanded velocity
            sim.sync_distributions().unwrap();
            let (mass, momentum) = sim.mass_and_momentum(0);
            // velocity of the cells: it includes half the body force of the step
            let now = field(&mut sim);
            for k in 0..3 {
                let v = momentum[k] / cells + 0.5 * a_prev[k];
                worst_momentum = worst_momentum.max((v - lattice * commanded[k]).abs());
                let midpoint = 0.5 * lattice * (commanded[k] + next[k]);
                worst_velocity = worst_velocity.max((now.velocity[k] - midpoint).abs());
            }
            worst_drho = worst_drho
                .max(now.drho.0.abs())
                .max(now.drho.1.abs())
                .max(mass.abs() / cells);
            worst_spread = worst_spread.max(now.velocity_spread);
            // the increment the step gives (`frame_increment`)
            let after = sim.commands().frame.value_before(step + 1);
            a_prev = std::array::from_fn(|k| lattice * (after[k] - commanded[k]));
            advance(&mut sim, 1);
        }
        assert_eq!(sim.frame_velocity(), target);
        assert!(sim.commands_settled());
        let end = field(&mut sim);
        let tolerance = 1e-15;
        println!(
            "periodic box, frame brought to {target:?} m/s over {ramp_steps} steps: largest |j / rho + a_prev / 2 - U(t_n)| = {worst_momentum:.3e}, largest |cell velocity - (U(t_n) + U(t_n+1)) / 2| = {worst_velocity:.3e}, largest |drho| = {worst_drho:.3e}, largest velocity difference between cells = {worst_spread:.3e} (lattice units, tolerance {tolerance:e}); velocity at the end {:?}",
            end.velocity
        );
        assert!(worst_momentum < tolerance);
        assert!(worst_velocity < tolerance);
        assert!(worst_drho < tolerance);
        assert!(worst_spread < tolerance);
    }
}

/// A checkpoint written in the middle of the start-up ramp of the lid carries the
/// transition; the continued run is the run in one piece.
#[test]
fn restart_in_the_middle_of_a_lid_ramp_is_bit_identical() {
    let mut case = Case::cube("lid_ramp_restart", 16);
    case.ramp_time = 150.0 * case.dt();
    let config = case.config();
    let store = CheckpointStore::new(fresh_dir("lid_ramp_restart"));

    let mut whole = case.simulation(Owner::Gpu);
    advance(&mut whole, 220);
    let expected = distribution_bits(&mut whole);

    let mut first = case.simulation(Owner::Gpu);
    advance(&mut first, 90);
    assert!(!first.commands_settled());
    let info = first.write_checkpoint(&store, &config, false).unwrap();
    let mut different = Vec::new();
    for owner in [Owner::Gpu, Owner::Cpu] {
        let mut second = case.simulation(owner);
        second.restore(&info.path).unwrap();
        assert_eq!(second.commands(), first.commands());
        advance(&mut second, 130);
        assert!(second.commands_settled());
        different.push(differing(&distribution_bits(&mut second), &expected));
    }
    println!(
        "16^3 cavity, lid ramp of 150 steps: 220 steps against 90 + checkpoint + 130: {} distribution slots differ continued on the GPU, {} on the CPU (of {})",
        different[0],
        different[1],
        expected.len()
    );
    assert_eq!(different, [0, 0]);
}

/// The lid velocity is changed while the run is in progress, and the run is stopped and
/// continued while the lid is still on its way to the new value.
#[test]
fn restart_in_the_middle_of_a_runtime_transition_is_bit_identical() {
    let mut case = Case::cube("runtime_ramp_restart", 16);
    case.ramp_time = 100.0 * case.dt();
    let mut changed = case.clone();
    changed.lid = [-0.5, 0.75, 0.0];
    let store = CheckpointStore::new(fresh_dir("runtime_ramp_restart"));

    // in one piece: the change comes at step 60, in the middle of the start-up ramp
    let mut whole = case.simulation(Owner::Gpu);
    advance(&mut whole, 60);
    whole.apply_runtime(&changed.config()).unwrap();
    advance(&mut whole, 150);
    let expected = distribution_bits(&mut whole);
    assert!(whole.commands_settled());

    // the same with a stop at step 110, half way through the second transition
    let mut first = case.simulation(Owner::Gpu);
    advance(&mut first, 60);
    first.apply_runtime(&changed.config()).unwrap();
    advance(&mut first, 50);
    let lid_at_stop = moving_rows(&first)[0];
    let info = first
        .write_checkpoint(&store, &changed.config(), false)
        .unwrap();
    let mut second = changed.simulation(Owner::Gpu);
    second.restore(&info.path).unwrap();
    advance(&mut second, 100);
    let different = differing(&distribution_bits(&mut second), &expected);

    // and with the change made between the two runs instead of during the first
    let mut early = case.simulation(Owner::Gpu);
    advance(&mut early, 60);
    let info = early
        .write_checkpoint(&store, &case.config(), false)
        .unwrap();
    let mut late = changed.simulation(Owner::Gpu);
    late.restore(&info.path).unwrap();
    advance(&mut late, 150);
    let different_between = differing(&distribution_bits(&mut late), &expected);
    println!(
        "lid sent to a new velocity at step 60 of a 100-step start-up ramp (lid at the stop, step 110: {lid_at_stop:?} lattice units): {different} distribution slots differ after a restart at step 110, {different_between} when the change is made between two runs at step 60"
    );
    assert_eq!(different, 0);
    assert_eq!(different_between, 0);
}

/// A periodic box with a solid block in it, for the experiment below.
const BLOCK_BOX: [u32; 3] = [64, 32, 32];
const BLOCK: [[i64; 3]; 2] = [[28, 12, 12], [36, 20, 20]];
/// Lattice viscosity of the block experiment.
const BLOCK_VISCOSITY: f64 = 0.01;

fn block_case(name: &str, ramp_steps: f64) -> (Case, SimOptions) {
    let mut case = periodic_box(name, BLOCK_BOX, ramp_steps);
    // lattice viscosity = viscosity * dt / dx^2 = viscosity * lattice_velocity * cells
    case.viscosity = BLOCK_VISCOSITY / (case.lattice_velocity * BLOCK_BOX[2] as f64);
    let mut options = sim_options(Owner::Gpu);
    options.solid_box = Some(BLOCK);
    (case, options)
}

/// The frame transition is part of the checkpoint too.
#[test]
fn restart_in_the_middle_of_a_frame_acceleration_is_bit_identical() {
    let (case, options) = block_case("frame_restart", 120.0);
    let config = case.config();
    let store = CheckpointStore::new(fresh_dir("frame_restart"));
    let target = [1.0, 0.0, 0.0];

    let mut whole = case.simulation_with(&options);
    assert_eq!(whole.fluid_cells(0), 64 * 32 * 32 - 8 * 8 * 8);
    whole.command_frame_velocity(target);
    advance(&mut whole, 200);
    let expected = distribution_bits(&mut whole);

    let mut first = case.simulation_with(&options);
    first.command_frame_velocity(target);
    advance(&mut first, 70);
    let info = first.write_checkpoint(&store, &config, false).unwrap();
    // The continuing run is not told about the frame velocity: it is in the checkpoint.
    let mut second = case.simulation_with(&options);
    second.restore(&info.path).unwrap();
    advance(&mut second, 130);
    let different = differing(&distribution_bits(&mut second), &expected);
    println!(
        "block in a periodic box, frame ramp of 120 steps: 200 steps against 70 + checkpoint + 130: {different} of {} distribution slots differ",
        expected.len()
    );
    assert_eq!(different, 0);
    assert_eq!(second.frame_velocity(), target);

    // a grid without the block does not accept the checkpoint
    let other = case.simulation(Owner::Gpu).restore(&info.path);
    assert!(other.is_err());
}

/// Density deviation at the probe points after every step.
fn probe_history(sim: &mut Simulation, probes: &[[i64; 3]], steps: u64) -> Vec<Vec<f64>> {
    let places: Vec<(usize, usize)> = probes
        .iter()
        .map(|x| sim.grid().locate(0, *x).expect("probe inside the grid"))
        .collect();
    let mut history = Vec::with_capacity(steps as usize);
    for _ in 0..steps {
        sim.step().unwrap();
        sim.sync_macros().unwrap();
        let m = sim.macros(0);
        history.push(
            places
                .iter()
                .map(|(p, c)| m[macro_index(*p, 0, *c)])
                .collect(),
        );
    }
    history
}

/// Largest swing (maximum minus minimum) of any probe within `window`.
fn swing(history: &[Vec<f64>], window: std::ops::Range<usize>) -> f64 {
    let probes = history[0].len();
    (0..probes)
        .map(|k| {
            let values = history[window.clone()].iter().map(|row| row[k]);
            let (low, high) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| {
                (l.min(v), h.max(v))
            });
            high - low
        })
        .fold(0.0, f64::max)
}

/// Steps of the block experiment unless [`BLOCK_STEPS_ENV`] says otherwise.
const BLOCK_STEPS: u64 = 4000;
/// Environment variable that lengthens the block experiment, to see how long the wave of
/// the impulsive start lives.
const BLOCK_STEPS_ENV: &str = "LBM_RAMP_DEMO_STEPS";

/// Why the smooth start exists: a block in a periodic box, once brought to the free-stream
/// velocity along the ramp and once started at that velocity within one step. The
/// pressure at points away from the block shows the wave of the impulsive start.
#[test]
fn smooth_start_sends_no_pressure_wave_past_a_block() {
    let lattice_velocity = 0.05;
    let block_edge = (BLOCK[1][0] - BLOCK[0][0]) as f64;
    // design default: five times reference length over reference velocity, with the edge
    // of the block as the length
    let ramp_steps = 5.0 * block_edge / lattice_velocity;
    let probes = [
        [4, 16, 16],
        [60, 16, 16],
        [32, 2, 16],
        [32, 16, 30],
        [12, 6, 6],
    ];
    let steps = std::env::var(BLOCK_STEPS_ENV)
        .ok()
        .and_then(|text| text.parse().ok())
        .unwrap_or(BLOCK_STEPS);
    // one passage of sound along the longest edge of the box
    let period = (BLOCK_BOX[0] as f64 * 3f64.sqrt()).round() as usize;
    let dynamic = 0.5 * lattice_velocity * lattice_velocity * 3.0; // rho U^2 / 2 as drho

    let run = |name: &str, ramp_steps: f64| -> Vec<Vec<f64>> {
        let (case, options) = block_case(name, ramp_steps);
        let mut sim = case.simulation_with(&options);
        sim.command_frame_velocity([1.0, 0.0, 0.0]);
        probe_history(&mut sim, &probes, steps)
    };
    let smooth = run("block_smooth", ramp_steps);
    let abrupt = run("block_abrupt", 0.0);

    let peak = |history: &[Vec<f64>]| history.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
    let (peak_smooth, peak_abrupt) = (peak(&smooth), peak(&abrupt));
    println!(
        "block of {block_edge}^3 cells in a periodic box of {BLOCK_BOX:?} cells, free stream {lattice_velocity} lattice units (Mach {:.3}), lattice viscosity {BLOCK_VISCOSITY}; density deviation at {} probes; rho U^2 / 2 corresponds to drho = {dynamic:.3e}",
        lattice_velocity * 3f64.sqrt(),
        probes.len()
    );
    println!(
        "  peak |drho| over {steps} steps: ramp of {ramp_steps} steps {peak_smooth:.3e} ({:.2} rho U^2 / 2), impulsive start {peak_abrupt:.3e} ({:.2} rho U^2 / 2), ratio {:.1}",
        peak_smooth / dynamic,
        peak_abrupt / dynamic,
        peak_abrupt / peak_smooth
    );
    // The swing within one passage of sound separates the wave from the slowly changing
    // pressure field of the flow around the block.
    println!(
        "  largest swing of drho at a probe within {period} steps (one passage of sound along the box):"
    );
    let windows: Vec<usize> = (0..steps as usize - period).step_by(period).collect();
    let shown = (windows.len() / 10).max(1);
    let abrupt_swings: Vec<f64> = windows
        .iter()
        .map(|start| swing(&abrupt, *start..start + period))
        .collect();
    for (i, start) in windows.iter().enumerate() {
        if i % shown == 0 || i < 3 || i + 1 == windows.len() {
            println!(
                "    steps {start:5}..{:5}: ramp {:.3e}, impulsive {:.3e} ({:.2} rho U^2 / 2)",
                start + period,
                swing(&smooth, *start..start + period),
                abrupt_swings[i],
                abrupt_swings[i] / dynamic
            );
        }
    }
    // What is left of the wave: against its first swing and against the dynamic pressure.
    let below =
        |limit: f64| (0..windows.len()).find(|i| abrupt_swings[*i..].iter().all(|a| *a < limit));
    for (limit, name) in [
        (0.1 * dynamic, "10% of rho U^2 / 2"),
        (0.01 * abrupt_swings[0], "1% of its first value"),
    ] {
        match below(limit) {
            Some(i) => println!(
                "  impulsive start: the swing stays below {name} ({limit:.3e}) from step {} on ({i} passages of sound)",
                windows[i]
            ),
            None => println!(
                "  impulsive start: the swing has not fallen below {name} ({limit:.3e}) within {steps} steps ({} passages of sound)",
                windows.len()
            ),
        }
    }
    // Decay over the second half of the run, as the number of steps for a factor e.
    let (half, last) = (windows.len() / 2, windows.len() - 1);
    let decay =
        (windows[last] - windows[half]) as f64 / (abrupt_swings[half] / abrupt_swings[last]).ln();
    println!(
        "  impulsive start: between step {} and step {} the swing falls by a factor e every {decay:.0} steps",
        windows[half], windows[last]
    );
    // With the ramp the swing is largest while the flow around the block builds up.
    let (smooth_at, smooth_largest) = windows
        .iter()
        .map(|start| (*start, swing(&smooth, *start..start + period)))
        .fold((0, 0.0f64), |a, b| if b.1 > a.1 { b } else { a });
    println!(
        "  with the ramp: the largest swing of the whole run is {smooth_largest:.3e} ({:.3} rho U^2 / 2), in steps {smooth_at}..{}",
        smooth_largest / dynamic,
        smooth_at + period
    );
    // After the ramp has ended the flow that was started smoothly is quiet.
    let after_ramp = windows
        .iter()
        .filter(|start| **start as f64 >= ramp_steps)
        .map(|start| swing(&smooth, *start..start + period))
        .fold(0.0f64, f64::max);
    let abrupt_after = windows
        .iter()
        .zip(&abrupt_swings)
        .filter(|(start, _)| **start as f64 >= ramp_steps)
        .map(|(_, a)| *a)
        .fold(0.0f64, f64::max);
    println!(
        "  after step {ramp_steps}, the end of the ramp: largest swing {after_ramp:.3e} with the ramp, {abrupt_after:.3e} after the impulsive start, ratio {:.0}",
        abrupt_after / after_ramp
    );
    assert!(abrupt_after > 20.0 * after_ramp);
    assert!(peak_abrupt > 5.0 * peak_smooth);
}

/// A uniform flow between two walls that move with it, accelerated from rest: the walls
/// and the body force follow the same commanded velocity. With the walls at the value in
/// the middle of the step the flow stays uniform; half a step ahead they shear it.
#[test]
fn accelerating_flow_between_walls_that_move_with_it_stays_uniform() {
    let target = [0.8, -0.4, 0.0]; // m/s, parallel to the walls; 0.05 lattice units per m/s
    let lattice = 0.05;
    // What is left with the walls in the middle of the step is not round-off: it builds up
    // while the acceleration lasts and decays afterwards, and it falls with the length of
    // the ramp. The tolerance is set above the measured 2.8e-13 of the shortest ramp.
    let tolerance = 1e-12;
    for ramp_steps in [100.0, 200.0, 400.0] {
        let mut measured = Vec::new();
        for wall_at_step_end in [false, true] {
            let mut case = Case::cube("uniform_between_walls", 16);
            case.cells = [16, 8, 16];
            case.periodic = [true, true, false];
            case.lid = target;
            case.floor = target;
            case.ramp_time = ramp_steps * case.dt();
            let mut sim = case.simulation_with(&SimOptions {
                wall_at_step_end,
                ..sim_options(Owner::Cpu)
            });
            sim.command_frame_velocity(target);
            let (mut worst_drho, mut worst_spread, mut worst_velocity) = (0.0f64, 0.0f64, 0.0f64);
            for step in 0..ramp_steps as u64 + 50 {
                let (now, next) = (
                    sim.commands().frame.value_before(step),
                    sim.commands().frame.value_at(step + 1),
                );
                let state = field(&mut sim);
                worst_drho = worst_drho.max(state.drho.0.abs()).max(state.drho.1.abs());
                worst_spread = worst_spread.max(state.velocity_spread);
                for k in 0..3 {
                    let midpoint = 0.5 * lattice * (now[k] + next[k]);
                    worst_velocity = worst_velocity.max((state.velocity[k] - midpoint).abs());
                }
                advance(&mut sim, 1);
            }
            assert!(sim.commands_settled());
            println!(
                "uniform flow between moving walls, 16 x 8 x 16, ramp of {ramp_steps} steps, walls at the {} of the step: largest |drho| = {worst_drho:.3e}, largest velocity difference between cells = {worst_spread:.3e}, largest |mean velocity - (U(t_n) + U(t_n+1)) / 2| = {worst_velocity:.3e} (lattice units)",
                if wall_at_step_end { "end" } else { "middle" }
            );
            measured.push((worst_drho, worst_spread, worst_velocity));
        }
        println!(
            "ramp of {ramp_steps} steps: tolerance for the walls in the middle of the step {tolerance:e}; the velocity difference between cells is {:.1e} times smaller than with the walls at the end",
            measured[1].1 / measured[0].1
        );
        assert!(measured[0].0 < tolerance);
        assert!(measured[0].1 < tolerance);
        assert!(measured[0].2 < tolerance);
        // the walls half a step ahead leave a shear far above that
        assert!(measured[1].1 > 1e6 * measured[0].1);
    }
}
