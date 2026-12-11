//! Built with CUDA, a run that finds no CUDA device ends with an error at its start; it
//! does not go on with the CPU alone (user decision of 2026-12-11,
//! `Owner::on_this_machine`).
//!
//! The CUDA runtime reads `CUDA_VISIBLE_DEVICES` once in a process, so the devices are
//! hidden from a child: the test runs its own binary again with the variable set.

mod common;

use std::process::Command;

use lbm_sim::comp::pool::{CompPoolRun, PoolDevice};
use lbm_sim::comp::{CompRun, run as comp_run, run_pool};
use lbm_sim::{Owner, RunOptions, SimError, SimOptions, Simulation};

use common::{Case, run_options, sim_options};

/// Set in the child that has the CUDA devices hidden.
const CHILD: &str = "LBM_TEST_NO_DEVICE_CHILD";
const TEST: &str = "a_run_that_finds_no_cuda_device_ends_at_its_start";
const NO_DEVICE: &str = "no CUDA device is visible";

/// The message of the error of `result`; a success is the failure of the test.
fn error_of<T>(what: &str, result: Result<T, SimError>) -> String {
    match result {
        Ok(_) => panic!("{what}: went on where an error was expected"),
        Err(error) => error.to_string(),
    }
}

/// The options of a run on `owner` as it is, also in a build without CUDA.
fn options(owner: Owner) -> RunOptions {
    RunOptions {
        sim: SimOptions {
            owner,
            ..sim_options(Owner::Cpu)
        },
        ..run_options(Owner::Cpu)
    }
}

fn small_case() -> Case {
    Case {
        max_steps: 4,
        ..Case::cube("no_device", 8)
    }
}

/// The checks of the child, which sees no CUDA device.
fn without_a_device() {
    assert!(
        !lbm_kernels::gpu_count().is_ok_and(|n| n > 0),
        "the child sees no CUDA device"
    );
    let case = small_case();
    let (path, output) = case.write("no_device");
    let config = case.config();
    for owner in [Owner::Both, Owner::Gpu] {
        let errors = [
            (
                "Owner::on_this_machine",
                error_of("owner", owner.on_this_machine()),
            ),
            (
                "run",
                error_of("run", lbm_sim::run(&path, options(owner), &mut |_| {})),
            ),
            (
                "comp::run",
                error_of("comp::run", comp_run(&path, options(owner), &mut |_| {})),
            ),
            (
                "comp::run_pool",
                error_of(
                    "comp::run_pool",
                    run_pool(&path, options(owner), &mut |_| {}),
                ),
            ),
            (
                "Simulation::new",
                error_of(
                    "Simulation::new",
                    Simulation::new(&config, &options(owner).sim),
                ),
            ),
            (
                "CompRun::new",
                error_of("CompRun::new", CompRun::new(&config, owner, Some(2))),
            ),
            (
                "CompPoolRun::new",
                error_of(
                    "CompPoolRun::new",
                    CompPoolRun::new(&config, owner, Some(2)),
                ),
            ),
        ];
        for (what, error) in &errors {
            assert!(
                error.contains(NO_DEVICE),
                "{what} on `{}`: {error}",
                owner.name()
            );
        }
        println!("child: `{}`: {}", owner.name(), errors[0].1);
    }
    assert!(
        !output.exists(),
        "nothing of a run was started: {}",
        output.display()
    );
    // the CPU alone, asked for by name, runs
    assert_eq!(
        Owner::Cpu.on_this_machine().expect("the CPU alone"),
        Owner::Cpu
    );
    let outcome =
        lbm_sim::run(&path, options(Owner::Cpu), &mut |_| {}).expect("a run on the CPU alone");
    assert_eq!(outcome.last_step, 4);
    println!("child: `cpu` ran {} steps", outcome.last_step);
}

#[test]
fn a_run_that_finds_no_cuda_device_ends_at_its_start() {
    if std::env::var_os(CHILD).is_some() {
        return without_a_device();
    }
    assert_eq!(
        Owner::Cpu.on_this_machine().expect("the CPU alone"),
        Owner::Cpu
    );
    if !lbm_kernels::gpu_built() {
        // built without CUDA: both devices are the CPU, and the GPU alone is refused
        assert_eq!(
            Owner::Both.on_this_machine().expect("both devices"),
            Owner::Cpu
        );
        let error = error_of("the GPU alone", Owner::Gpu.on_this_machine());
        assert!(error.contains("built without CUDA"), "{error}");
        println!("built without CUDA: both devices are the CPU; the GPU alone: {error}");
        return;
    }
    if lbm_kernels::gpu_count().is_ok_and(|n| n > 0) {
        assert_eq!(
            Owner::Both.on_this_machine().expect("both devices"),
            Owner::Both
        );
        assert_eq!(
            Owner::Gpu.on_this_machine().expect("the GPU alone"),
            Owner::Gpu
        );
    }
    let child = Command::new(std::env::current_exe().expect("the path of the test binary"))
        .args([TEST, "--exact", "--nocapture", "--test-threads", "1"])
        .env(CHILD, "1")
        .env("CUDA_VISIBLE_DEVICES", "-1")
        .output()
        .expect("the test runs itself");
    let stdout = String::from_utf8_lossy(&child.stdout);
    println!("{stdout}");
    assert!(
        child.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&child.stderr)
    );
    assert!(
        stdout.contains("child: `cpu` ran 4 steps"),
        "the child made its checks: {stdout}"
    );
}

/// A run of both devices on the pool whose `devices.gpus` names no device of this machine
/// does not go on with the CPU alone either.
#[test]
fn a_pool_run_whose_listed_gpus_do_not_exist_is_refused() {
    let mut config = small_case().config();
    config.devices.gpus = vec![63];
    if !lbm_kernels::gpu_for_test() {
        assert_eq!(
            PoolDevice::of_run(Owner::Both, &config).expect("built without CUDA"),
            vec![PoolDevice::Cpu]
        );
        return;
    }
    let error = error_of(
        "devices.gpus = [63]",
        PoolDevice::of_run(Owner::Both, &config),
    );
    assert!(
        error.contains("devices.gpus = [63]") && error.contains("CPU alone"),
        "{error}"
    );
    println!("{error}");
    assert!(CompPoolRun::new(&config, Owner::Both, Some(2)).is_err());
    // one that exists is enough (C-D37: the listed devices that exist)
    config.devices.gpus = vec![63, 0];
    assert_eq!(
        PoolDevice::of_run(Owner::Both, &config).expect("GPU 0 exists"),
        vec![PoolDevice::Gpu(0), PoolDevice::Cpu]
    );
    assert_eq!(
        PoolDevice::of_run(Owner::Cpu, &config).expect("the CPU alone"),
        vec![PoolDevice::Cpu]
    );
}
