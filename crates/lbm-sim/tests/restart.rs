//! A run continued from a checkpoint goes on bit for bit.

mod common;

use common::{
    Case, advance, differing, distribution_bits, fresh_dir, run_options, run_options_with_probe,
};
use lbm_ctl::StopReason;
use lbm_io::{CheckpointReader, CheckpointStore};
use lbm_sim::{Owner, RunOptions, SimError, run};

fn restore(case: &Case) {
    let config = case.config();
    let store = CheckpointStore::new(fresh_dir(&case.name));

    // one run without interruption
    let mut whole = case.simulation(Owner::Gpu);
    advance(&mut whole, 200);
    let expected = distribution_bits(&mut whole);

    // the same run with a checkpoint written on the way
    let mut first = case.simulation(Owner::Gpu);
    advance(&mut first, 120);
    let info = first.write_checkpoint(&store, &config, false).unwrap();
    assert_eq!(info.step, 120);
    advance(&mut first, 80);
    let undisturbed = differing(&distribution_bits(&mut first), &expected);

    // continued from the checkpoint on the GPU and on the CPU
    let mut different = Vec::new();
    for owner in [Owner::Gpu, Owner::Cpu] {
        let mut second = case.simulation(owner);
        second.restore(&info.path).unwrap();
        assert_eq!(second.step_count(), 120);
        assert_eq!(second.time().to_bits(), first.units().time(120).to_bits());
        advance(&mut second, 80);
        different.push(differing(&distribution_bits(&mut second), &expected));
    }
    println!(
        "{}: 200 steps against 120 + checkpoint + 80 ({} distribution slots): {undisturbed} differ in the run that wrote the checkpoint, {} continued on the GPU, {} continued on the CPU",
        case.name,
        expected.len(),
        different[0],
        different[1]
    );
    assert_eq!(undisturbed, 0);
    assert_eq!(different, [0, 0]);
}

#[test]
fn checkpoint_restores_the_bits_on_either_device() {
    restore(&Case::cube("restore_fp64", 16));
}

#[test]
fn checkpoint_restores_the_bits_in_fixed_point_storage() {
    let mut case = Case::cube("restore_fx64", 16);
    case.storage = "format = \"fx64\"
frac_bits = 56";
    restore(&case);
}

/// `run()` to step 250 in one go, and `run()` to step 100 followed by a second `run()`
/// that continues from the checkpoint of the stop. `ramp_steps` is the length of the
/// smooth start in steps; the restart falls into it when it is longer than 100.
fn split_run(label: &str, owner: Owner, options: fn(Owner) -> RunOptions, ramp_steps: f64) {
    let mut case = Case::cube("split", 16);
    case.max_steps = 250;
    case.ramp_time = ramp_steps * case.dt();
    let name = |part: &str| format!("split_{label}_{part}");
    let run_options = options;

    let (whole_path, _) = case.write(&name("whole"));
    let whole = run(&whole_path, run_options(owner), &mut |_| {}).unwrap();
    assert_eq!(whole.last_step, 250);

    case.max_steps = 100;
    case.restart = "auto";
    let (path, output) = case.write(&name("parts"));
    let first = run(&path, run_options(owner), &mut |_| {}).unwrap();
    assert_eq!((first.first_step, first.last_step), (0, 100));
    assert_eq!(
        first.finalised.reason,
        StopReason::StepLimit { max_steps: 100 }
    );
    assert_eq!(first.finalised.checkpoint.step, 100);
    drop(first);

    case.max_steps = 250;
    std::fs::write(&path, case.toml(&output)).unwrap();
    let mut log = Vec::new();
    let second = run(&path, run_options(owner), &mut |line| log.push(line)).unwrap();
    assert_eq!((second.first_step, second.last_step), (100, 250));
    assert!(log.iter().any(|line| line.contains("continuing from")));

    // the final checkpoints of the two ways hold the same distributions, step and time
    let mut a = CheckpointReader::open(&whole.finalised.checkpoint.path).unwrap();
    let mut b = CheckpointReader::open(&second.finalised.checkpoint.path).unwrap();
    let (fa, fb) = (
        a.read_vec::<u64>("level0/f").unwrap(),
        b.read_vec::<u64>("level0/f").unwrap(),
    );
    let different = differing(&fa, &fb);
    println!(
        "run() on the {} ({label}, ramp of {ramp_steps} steps): 250 steps against 100 + restart + 150: {different} of {} distribution slots of the final checkpoints differ; time {} s against {} s",
        owner.name(),
        fa.len(),
        a.time(),
        b.time()
    );
    assert_eq!(different, 0);
    assert_eq!((a.step(), b.step()), (250, 250));
    assert_eq!(a.time().to_bits(), b.time().to_bits());
    // and so does the state in memory
    let (mut whole_sim, mut second_sim) = (whole.sim, second.sim);
    assert_eq!(
        differing(
            &distribution_bits(&mut whole_sim),
            &distribution_bits(&mut second_sim)
        ),
        0
    );
    assert_eq!(fa, distribution_bits(&mut whole_sim));
}

/// The way a real run goes: the GPU steps, the probe thread of the control watches the
/// files.
#[test]
fn run_split_by_a_restart_is_bit_identical_on_the_gpu() {
    split_run("gpu_probe", Owner::Gpu, run_options_with_probe, 0.0);
}

#[test]
fn run_split_by_a_restart_is_bit_identical_on_the_cpu() {
    split_run("cpu", Owner::Cpu, run_options, 0.0);
}

/// The run stops at step 100 of a start-up ramp of 180 steps and goes on from there.
#[test]
fn run_split_in_the_middle_of_the_ramp_is_bit_identical() {
    split_run("gpu_ramp", Owner::Gpu, run_options_with_probe, 180.0);
    split_run("cpu_ramp", Owner::Cpu, run_options, 180.0);
}

#[test]
fn checkpoint_of_another_case_is_refused() {
    let case = Case::cube("refuse", 8);
    let config = case.config();
    let store = CheckpointStore::new(fresh_dir("refuse"));
    let mut sim = case.simulation(Owner::Cpu);
    advance(&mut sim, 10);
    let info = sim.write_checkpoint(&store, &config, false).unwrap();
    let expected = distribution_bits(&mut sim);

    let refused = |other: &Case, what: &str| {
        let mut sim = other.simulation(Owner::Cpu);
        advance(&mut sim, 3);
        let before = distribution_bits(&mut sim);
        match sim.restore(&info.path) {
            Err(SimError::CheckpointMismatch { reason, .. }) => {
                println!("{what}: refused, {reason}");
            }
            other => panic!("{what}: expected a mismatch, got {:?}", other.err()),
        }
        // a refused checkpoint leaves the run as it was
        assert_eq!(sim.step_count(), 3);
        assert_eq!(distribution_bits(&mut sim), before);
    };
    let mut other = case.clone();
    other.cells = [8, 8, 12];
    refused(&other, "another grid");
    let mut other = case.clone();
    other.periodic = [false, true, false];
    refused(&other, "another periodicity");
    let mut other = case.clone();
    other.storage = "format = \"fx64\"\nfrac_bits = 56";
    refused(&other, "another storage format");
    let mut other = case.clone();
    other.lattice_velocity = 0.04;
    refused(&other, "another time step");

    // a changed runtime key is no obstacle
    let mut other = case.clone();
    other.viscosity = 0.02;
    other.lid = [0.5, 0.0, 0.0];
    let mut sim = other.simulation(Owner::Cpu);
    sim.restore(&info.path).unwrap();
    assert_eq!(distribution_bits(&mut sim), expected);

    // a diverged state is kept but not continued from
    let mut sim = case.simulation(Owner::Cpu);
    advance(&mut sim, 12);
    let diverged = sim.write_checkpoint(&store, &config, true).unwrap();
    assert!(
        info.path.exists(),
        "the diverged checkpoint removed an older one"
    );
    match sim.restore(&diverged.path) {
        Err(SimError::CheckpointMismatch { reason, .. }) => {
            println!("diverged state: refused, {reason}")
        }
        other => panic!("expected a refusal, got {:?}", other.err()),
    }
}
