//! Where the steps of the RAE 2822 start-up trial (`runs/pool/rae2/rae_start.toml`, wall level
//! c/128) spend their time on the GPU alone and on the GPU with the CPU (`amr_pool.md` 14.33):
//! the per-device step times of `lbm_pool::comp_devices`. `--ignored`: it needs the GPU and
//! builds the wing's wall table; a measurement, not a check.

use std::path::Path;
use std::time::Instant;

use lbm_io::Config;
use lbm_sim::comp::pool::{CompPoolRun, Placing, PoolDevice};

fn case_text() -> String {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let text = std::fs::read_to_string(root.join("runs/pool/rae2/rae_start.toml")).expect("rae_start.toml");
    text.replace(
        "../../../cases/geometry/rae2822_ar138.stl",
        &root.join("cases/geometry/rae2822_ar138.stl").display().to_string().replace('\\', "/"),
    )
}

fn case(extra: &str) -> Config {
    Config::from_toml_str(&(case_text() + extra)).expect("valid")
}

#[test]
#[ignore]
fn rae_start_step_times() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let config = case("");
    // a GPU short of memory (14.39, C-D49, C-D51): its pool is what 0.4 GiB hold beside the
    // wall table, Rule P fills it from the finest level and the CPU takes the rest
    let memory = case("
[devices.balance]
gpu_memory_gb = 0.4
");
    let steps: u64 = std::env::var("RAE_TIMES_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
    let gpu_cpu = [PoolDevice::Gpu(0), PoolDevice::Cpu];
    let runs: Vec<(&str, &Config, Vec<PoolDevice>, Option<Vec<f64>>)> = vec![
        ("GPU alone", &config, vec![PoolDevice::Gpu(0)], None),
        ("GPU + CPU, measured shares", &config, gpu_cpu.to_vec(), None),
        ("GPU + CPU, the CPU owns nothing", &config, gpu_cpu.to_vec(), Some(vec![1.0, 0.0])),
        ("GPU + CPU, the CPU 2 %", &config, gpu_cpu.to_vec(), Some(vec![0.98, 0.02])),
        ("GPU + CPU, a GPU pool of 0.4 GiB", &memory, gpu_cpu.to_vec(), None),
    ];
    for (name, config, devices, shares) in runs {
        let t0 = Instant::now();
        let mut run = CompPoolRun::new_on(config, &devices, shares.as_deref(), Some(48), &root).expect("run");
        let built = t0.elapsed().as_secs_f64();
        // two steps to settle, then the measured ones (no regrid: the trial regrids every 8)
        run.step().unwrap();
        run.step().unwrap();
        let _ = lbm_pool::comp_devices::take_times();
        let t1 = Instant::now();
        for _ in 0..steps {
            run.step().unwrap();
        }
        let per = t1.elapsed().as_secs_f64() / steps as f64;
        println!("{name}: built in {built:.1} s; {}; {per:.3} s per level-0 step", run.devices_summary());
        println!("  {}", run.step_times().unwrap_or_default());
    }
}

// ==================== own exchange peers: begin (amr_pool.md 14.45, C-D75)
/// Two CPUs split by level as the main run's GPU and CPU are (`amr_pool.md` 14.45): device 0 is
/// fast and its pool holds the levels above 0 and no more, so device 1 takes level 0 (C-D51).
/// The walls are all on device 0. Prints the step times with the own exchanges between devices
/// that have rows for each other only (C-D75) and, with `LBM_OWN_EXCHANGE_ALL` set, as before.
/// `RAE_TIMES_THREADS` threads a device (8), `RAE_TIMES_POOL` slots of device 0,
/// `RAE_TIMES_WIDE` = 1: a domain twice as wide in x and y, so that the pass of level 0 takes
/// several sub-steps of the finest level (as in the main run, where it takes thirty).
#[test]
#[ignore]
fn rae_start_level_split_times() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let env = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let wide = env("RAE_TIMES_WIDE", 0) != 0;
    let config = if wide {
        let text = case_text();
        let wider = text
            .replace("min = [-7.5, -8.0, -0.125]", "min = [-15.5, -16.0, -0.125]")
            .replace("max = [8.5, 8.0, 0.125]", "max = [16.5, 16.0, 0.125]")
            .replace("max_cells = 1500000", "max_cells = 3000000");
        assert_ne!(wider, text, "the keys of the domain");
        Config::from_toml_str(&wider).expect("valid")
    } else {
        case("")
    };
    let steps = env("RAE_TIMES_STEPS", 6);
    let threads = env("RAE_TIMES_THREADS", 8) as usize;
    let speeds = [50.0, 1.0];
    let slots = if wide { [env("RAE_TIMES_POOL", 8000), 60000] } else { [env("RAE_TIMES_POOL", 9000), 16000] };
    let devices = [PoolDevice::Cpu, PoolDevice::Cpu];
    let placing = Placing::Given {
        speeds: &speeds,
        slots: &slots,
    };
    let t0 = Instant::now();
    let mut run = CompPoolRun::new_placed(&config, &devices, placing, Some(threads), &root).expect("run");
    let built = t0.elapsed().as_secs_f64();
    println!("built in {built:.1} s; {}", run.devices_summary());
    println!("real patches per level {:?}, owned {:?}, held {:?}", run.real_patches(), run.owned_patches(), run.held_patches());
    run.step().unwrap();
    run.step().unwrap();
    let _ = lbm_pool::comp_devices::take_times();
    let t1 = Instant::now();
    for _ in 0..steps {
        run.step().unwrap();
    }
    let per = t1.elapsed().as_secs_f64() / steps as f64;
    println!("{per:.3} s per level-0 step ({threads} threads a device)");
    println!("  {}", run.step_times().unwrap_or_default());
}
// ==================== own exchange peers: end
