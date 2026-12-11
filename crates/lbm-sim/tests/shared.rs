//! A grid shared by the GPU and the CPU gives the distributions of a run on one device,
//! bit for bit: for any cut between the devices, any sequence of moves of the cut and
//! any restart point (`docs/DESIGN.md` section 7).

mod common;

use common::{Case, advance, differing, distribution_bits, fresh_dir, sim_options};
use lbm_io::CheckpointStore;
use lbm_sim::{
    BalanceAction, BalanceSettings, BalanceTuning, Owner, SimOptions, Simulation, Tuning,
};

/// The same sequence of numbers on every run (xorshift64*).
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A number in `0..n`.
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }

    /// A number in `low..=high`.
    fn between(&mut self, low: i64, high: i64) -> i64 {
        low + self.below((high - low + 1) as u64) as i64
    }
}

/// A simulation of `case` on both devices with the cut at `split`. It is built with the
/// share of the GPU that `options` name and the cut is moved from there: from a small
/// share the GPU's buffers have to grow on the way.
fn shared_at(case: &Case, options: &SimOptions, split: usize) -> Simulation {
    let mut sim = case.simulation_with(options);
    let now = sim.split(0).expect("the level is shared");
    sim.move_split(0, split as i64 - now as i64).unwrap();
    assert_eq!(sim.split(0), Some(split));
    let work = sim.work(0);
    assert_eq!(work.len(), 2);
    assert_eq!((work[0].device, work[0].patches.clone()), (0, 0..split));
    assert_eq!(
        (work[1].device, work[1].patches.clone()),
        (1, split..sim.level_patches(0))
    );
    sim
}

fn macro_bits(sim: &mut Simulation) -> Vec<u64> {
    sim.sync_macros().unwrap();
    sim.macros(0).iter().map(|v| v.to_bits()).collect()
}

/// What a test case does besides stepping: a body in the box and a frame that is
/// accelerated.
#[derive(Clone)]
struct Setup {
    case: Case,
    solid_box: Option<[[i64; 3]; 2]>,
    frame: Option<[f64; 3]>,
}

impl Setup {
    fn options(&self, owner: Owner) -> SimOptions {
        SimOptions {
            solid_box: self.solid_box,
            ..sim_options(owner)
        }
    }

    /// As [`Setup::options`] for both devices, the GPU starting with `share` of the
    /// patches.
    fn options_from(&self, share: f64) -> SimOptions {
        SimOptions {
            gpu_share: Some(share),
            ..self.options(Owner::Both)
        }
    }

    fn start(&self, sim: &mut Simulation) {
        if let Some(velocity) = self.frame {
            sim.command_frame_velocity(velocity);
        }
    }

    fn single(&self, owner: Owner) -> Simulation {
        let mut sim = self.case.simulation_with(&self.options(owner));
        self.start(&mut sim);
        sim
    }

    /// On both devices with the cut at `split`, reached from a GPU share of `from`.
    fn shared(&self, split: usize, from: f64) -> Simulation {
        let mut sim = shared_at(&self.case, &self.options_from(from), split);
        self.start(&mut sim);
        sim
    }
}

/// The cases: walls with a lid that is being brought up to speed; a periodic box with a
/// body whose frame is being accelerated; fixed-point storage; a slab one patch thick, in
/// which a patch is its own neighbour across the periodic direction.
fn setups() -> Vec<Setup> {
    let mut cavity = Case::cube("shared_cavity", 16);
    cavity.ramp_time = 60.0 * cavity.dt();
    let mut wake = Case::cube("shared_periodic_body", 16);
    wake.cells = [32, 16, 16];
    wake.periodic = [true; 3];
    wake.lid = [0.0; 3];
    wake.ramp_time = 80.0 * wake.dt();
    let mut fixed = Case::cube("shared_cavity_fx64", 16);
    fixed.storage = "format = \"fx64\"\nfrac_bits = 56";
    let mut slab = Case::cube("shared_slab", 32);
    slab.cells = [32, 4, 32];
    slab.periodic = [false, true, false];
    vec![
        Setup {
            case: cavity,
            solid_box: None,
            frame: None,
        },
        Setup {
            case: wake,
            solid_box: Some([[8, 4, 4], [14, 10, 12]]),
            frame: Some([1.0, 0.3, -0.2]),
        },
        Setup {
            case: fixed,
            solid_box: None,
            frame: None,
        },
        Setup {
            case: slab,
            solid_box: None,
            frame: None,
        },
    ]
}

#[test]
fn any_cut_gives_the_distributions_of_one_device() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let mut random = Random(0x5EED_0001);
    let steps = 120;
    for setup in setups() {
        let mut reference = setup.single(Owner::Gpu);
        advance(&mut reference, steps);
        let expected = distribution_bits(&mut reference);
        let expected_m = macro_bits(&mut reference);
        let n = reference.level_patches(0);
        // the two extremes and cuts at random
        let mut cuts = vec![1, n - 1];
        cuts.extend((0..5).map(|_| random.between(2, n as i64 - 2) as usize));
        let mut worst = (0, 0);
        let mut bytes = Vec::new();
        for (i, &cut) in cuts.iter().enumerate() {
            // built near the cut, or with one GPU patch and grown to it
            let from = if i % 2 == 0 {
                cut as f64 / n as f64
            } else {
                0.0
            };
            let mut sim = setup.shared(cut, from);
            advance(&mut sim, steps);
            let different = (
                differing(&distribution_bits(&mut sim), &expected),
                differing(&macro_bits(&mut sim), &expected_m),
            );
            worst = (worst.0.max(different.0), worst.1.max(different.1));
            bytes.push(sim.exchange_sizes(0).unwrap().bytes_per_step());
        }
        println!(
            "{}: {n} patches, {steps} steps, GPU patches {cuts:?}: at most {} of {} distribution slots and {} of {} macroscopic values differ from the run on the GPU alone; bytes across the cut per step {bytes:?}",
            setup.case.name,
            worst.0,
            expected.len(),
            worst.1,
            expected_m.len()
        );
        assert_eq!(worst, (0, 0));
    }
}

/// What a random walk of the cut did.
#[derive(Default)]
struct Walk {
    moves: usize,
    patches: usize,
    reallocations: usize,
    lowest: usize,
    highest: usize,
}

/// Advances `sim` by `steps` steps and between them, at random: moves the cut by a few
/// patches, by many or to an end; reads the buffers back; switches the device timers and
/// the order of the step.
fn wander(sim: &mut Simulation, steps: u64, random: &mut Random, walk: &mut Walk) {
    let n = sim.level_patches(0) as i64;
    for _ in 0..steps {
        sim.step().unwrap();
        match random.below(12) {
            0..=2 => {
                let k = match random.below(8) {
                    0 => random.between(-n, n),
                    1 | 2 => random.between(-n / 3, n / 3),
                    _ => random.between(-6, 6),
                };
                let recut = sim.move_split(0, k).unwrap();
                walk.moves += usize::from(recut.moved > 0);
                walk.patches += recut.moved;
                walk.reallocations += usize::from(recut.reallocated);
                let split = sim.split(0).unwrap();
                walk.lowest = walk.lowest.min(split);
                walk.highest = walk.highest.max(split);
            }
            3 => sim.sync_macros().unwrap(),
            4 => sim.sync_distributions().unwrap(),
            5 => sim.set_device_timing(random.below(2) == 0),
            6 => sim
                .set_tuning(Tuning {
                    gpu_lead: random.below(5) as f64 / 4.0,
                    cpu_whole: random.below(2) == 0,
                })
                .unwrap(),
            _ => {}
        }
    }
    sim.flush().unwrap();
}

#[test]
fn moving_the_cut_between_steps_does_not_change_the_result() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let mut random = Random(0x5EED_0002);
    let steps = 300;
    let mut reallocations = 0;
    for setup in setups() {
        let mut reference = setup.single(Owner::Cpu);
        advance(&mut reference, steps);
        let expected = distribution_bits(&mut reference);
        let expected_m = macro_bits(&mut reference);
        let n = reference.level_patches(0);
        for round in 0..2 {
            let start = random.between(1, n as i64 - 1) as usize;
            let mut sim = setup.shared(start, start as f64 / n as f64);
            let mut walk = Walk {
                lowest: start,
                highest: start,
                ..Walk::default()
            };
            wander(&mut sim, steps, &mut random, &mut walk);
            let different = (
                differing(&distribution_bits(&mut sim), &expected),
                differing(&macro_bits(&mut sim), &expected_m),
            );
            println!(
                "{} (walk {round}): {n} patches, {steps} steps, cut from {start} through {} moves of {} patches in all between {} and {} ({} with new GPU buffers), ends at {}: {} of {} distribution slots and {} of {} macroscopic values differ from the run on the CPU alone",
                setup.case.name,
                walk.moves,
                walk.patches,
                walk.lowest,
                walk.highest,
                walk.reallocations,
                sim.split(0).unwrap(),
                different.0,
                expected.len(),
                different.1,
                expected_m.len()
            );
            assert!(walk.moves > 20, "the walk hardly moved");
            assert_eq!(different, (0, 0));
            reallocations += walk.reallocations;
        }
    }
    // both ways of moving the cut were taken: inside the GPU's buffers and into new ones
    assert!(reallocations > 0, "the GPU's buffers never had to grow");
}

#[test]
fn restarts_at_any_point_with_any_cut_continue_bit_for_bit() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let mut random = Random(0x5EED_0003);
    let steps = 240u64;
    for setup in setups().into_iter().take(3) {
        let config = setup.case.config();
        let mut reference = setup.single(Owner::Gpu);
        advance(&mut reference, steps);
        let expected = distribution_bits(&mut reference);
        let n = reference.level_patches(0) as i64;
        let mut report = Vec::new();
        for round in 0..4 {
            let store = CheckpointStore::new(fresh_dir(&format!("{}_{round}", setup.case.name)));
            let at = random.between(1, steps as i64 - 1) as u64;
            let cuts = [
                random.between(1, n - 1) as usize,
                random.between(1, n - 1) as usize,
            ];
            // the part before the checkpoint, on both devices or on one
            let mut first = match round {
                3 => setup.single(Owner::Gpu),
                _ => setup.shared(cuts[0], 0.5),
            };
            let mut walk = Walk::default();
            if round == 3 {
                advance(&mut first, at);
            } else {
                wander(&mut first, at, &mut random, &mut walk);
            }
            let info = first.write_checkpoint(&store, &config, false).unwrap();
            assert_eq!(info.step, at);
            // the part after it, in a new simulation with another cut
            let mut second = match round {
                2 => setup.case.simulation_with(&setup.options(Owner::Cpu)),
                _ => shared_at(&setup.case, &setup.options_from(0.0), cuts[1]),
            };
            second.restore(&info.path).unwrap();
            assert_eq!(second.step_count(), at);
            if round == 2 {
                advance(&mut second, steps - at);
            } else {
                // the checkpoint brought the cut it was written with; go on from another
                let now = second.split(0).unwrap() as i64;
                second.move_split(0, cuts[1] as i64 - now).unwrap();
                wander(&mut second, steps - at, &mut random, &mut walk);
            }
            let different = differing(&distribution_bits(&mut second), &expected);
            report.push(format!(
                "restart at step {at} ({} -> {}, {} moves of the cut): {different}",
                match round {
                    3 => "GPU alone".to_string(),
                    _ => format!("both, cut {}", cuts[0]),
                },
                match round {
                    2 => "CPU alone".to_string(),
                    _ => format!("both, cut {}", cuts[1]),
                },
                walk.moves
            ));
            assert_eq!(different, 0, "{}", report.last().unwrap());
        }
        println!(
            "{}: {steps} steps in one piece on the GPU against two pieces; distribution slots that differ (of {}): {}",
            setup.case.name,
            expected.len(),
            report.join("; ")
        );
    }
}

/// The load balancing reads the clock, so what it does differs from run to run. The
/// result must not: here it starts from a cut that gives the CPU all patches but one, with
/// a short cycle and a narrow dead band so that it moves often.
#[test]
fn the_load_balancing_moves_patches_without_changing_the_result() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let steps = 400;
    let mut case = Case::cube("shared_balanced", 32);
    case.ramp_time = 100.0 * case.dt();
    let mut reference = case.simulation(Owner::Gpu);
    advance(&mut reference, steps);
    let expected = distribution_bits(&mut reference);
    let n = reference.level_patches(0);

    let mut sim = shared_at(
        &case,
        &SimOptions {
            gpu_share: Some(0.0),
            ..sim_options(Owner::Both)
        },
        1,
    );
    sim.set_balance(BalanceSettings {
        enabled: true,
        window: 5,
        tolerance: 0.02,
        max_patches: 200,
    });
    // On a grid this small a move costs more than it saves in a few hundred steps and
    // the controller would rightly leave the cut alone; here it is to move.
    sim.set_balance_tuning(BalanceTuning {
        horizon: 1e9,
        ..BalanceTuning::default()
    });
    let mut moves = Vec::new();
    let mut decisions = 0;
    for _ in 0..steps {
        sim.step().unwrap();
        for event in sim.take_balance_events(0) {
            decisions += 1;
            if let BalanceAction::Move(k) = event.action {
                moves.push((event.step, k));
            }
        }
    }
    sim.flush().unwrap();
    let different = differing(&distribution_bits(&mut sim), &expected);
    println!(
        "32^3 cavity, {n} patches, {steps} steps, load balancing from a cut at 1: {decisions} decisions, {} moves, cut at {} at the end; first moves (step, patches) {:?}; {different} of {} distribution slots differ from the run on the GPU alone",
        moves.len(),
        sim.split(0).unwrap(),
        &moves[..moves.len().min(8)],
        expected.len()
    );
    assert!(!moves.is_empty(), "the load balancing never moved the cut");
    assert!(moves.iter().all(|m| m.1.unsigned_abs() <= 200));
    assert_eq!(different, 0);
}

#[test]
fn both_devices_are_the_default_and_keep_a_patch_each() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    assert_eq!(SimOptions::default().owner, Owner::Both);
    // 32 cells are 8 patches along an edge, 10 with the boundary layer
    let case = Case::cube("shared_default", 32);
    for (share, expected) in [(0.0, 1), (1.0, 999), (0.5, 500)] {
        let sim = case.simulation_with(&SimOptions {
            gpu_share: Some(share),
            ..sim_options(Owner::Both)
        });
        assert_eq!(sim.level_patches(0), 1000);
        assert_eq!(sim.split(0), Some(expected), "share {share}");
    }
    let mut sim = case.simulation_with(&sim_options(Owner::Both));
    assert_eq!(sim.split(0), Some(850));
    // the cut stops one patch before either end
    sim.move_split(0, -5000).unwrap();
    assert_eq!(sim.split(0), Some(1));
    sim.move_split(0, 5000).unwrap();
    assert_eq!(sim.split(0), Some(999));
    let sizes = sim.exchange_sizes(0).unwrap();
    println!("32^3 cavity with the CPU on its last patch: {sizes:?}");
    assert_eq!((sizes.gpu_owned, sizes.cpu_owned), (999, 1));
    // a grid one device owns has no cut
    let mut single = case.simulation(Owner::Gpu);
    assert_eq!(single.split(0), None);
    assert!(single.move_split(0, 1).is_err());
}
