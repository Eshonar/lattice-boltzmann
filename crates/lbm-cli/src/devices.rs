//! `lbm devices`: what the GPU and the CPU do on a case, measured without output.
//!
//! * `scan` steps the case on the GPU alone, on the CPU alone and on both with the cut at
//!   each of a list of GPU shares, and prints throughput, the three timers of each device
//!   and the bytes that cross per step.
//! * `balance` starts from a given share with the load balancing on and prints every
//!   decision it takes, with the throughput in between.
//!
//! The case starts at rest each time; what the flow does has no part in the numbers.

use std::path::Path;
use std::time::Instant;

use lbm_io::Config;
use lbm_sim::{
    BalanceAction, BalanceSettings, BalanceTuning, Owner, SimError, SimOptions, Simulation,
    TRACE_HEADER, Tuning,
};

type AnyError = Box<dyn std::error::Error>;

pub const USAGE: &str =
    "  lbm devices scan <case.toml> [--shares <percent,...>] [--seconds <s>] [--rounds <n>]
                   [--threads <n>] [--lead <0..1>] [--whole] [--no-single] [--only <gpu|cpu>]
      Steps the case on the GPU alone, on the CPU alone and on both devices with the GPU
      owning each of the given shares of the patches (load balancing off), <rounds> times
      <seconds> each, and prints throughput, device timers and bytes per step.
      --no-single leaves the single devices out, --only steps on that device alone
      (also a way to load it while another run is measured).

  lbm devices balance <case.toml> [--from <percent>] [--steps <n> | --seconds <s>]
                   [--window <steps>] [--tolerance <x>] [--max-patches <n>] [--ratio <x>]
                   [--report <steps>] [--threads <n>] [--lead <0..1>] [--whole]
      Steps the case on both devices with the load balancing on, starting with the GPU
      owning <percent> of the patches, and prints its decisions and the throughput of
      every <report> steps. Settings not given are those of [devices.balance]; <ratio>
      is the time of the CPU's side of a step over the GPU's compute time that the
      balancing aims at.

  The case starts at rest each time and nothing is written. --lead and --whole change
  the order of a step (GPU lead, whole CPU phases); --threads sets the CPU threads.";

/// The arguments after `lbm devices <mode> <case>`.
struct Flags {
    shares: Vec<f64>,
    seconds: Option<f64>,
    rounds: usize,
    threads: Option<usize>,
    tuning: Tuning,
    single: bool,
    only: Option<Owner>,
    from: Option<f64>,
    steps: Option<u64>,
    window: Option<u32>,
    tolerance: Option<f64>,
    max_patches: Option<u64>,
    ratio: Option<f64>,
    report: u64,
}

fn parse(args: &[String]) -> Result<Flags, String> {
    let mut flags = Flags {
        shares: vec![80.0, 84.0, 86.0, 88.0, 90.0, 92.0],
        seconds: None,
        rounds: 3,
        threads: None,
        tuning: Tuning::default(),
        single: true,
        only: None,
        from: None,
        steps: None,
        window: None,
        tolerance: None,
        max_patches: None,
        ratio: None,
        report: 200,
    };
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let mut value = |what: &str| -> Result<f64, String> {
            rest.next()
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .ok_or_else(|| format!("{arg} needs {what}"))
        };
        match arg.as_str() {
            "--shares" => {
                let list = rest.next().ok_or("--shares needs a list of percentages")?;
                flags.shares = list
                    .split(',')
                    .map(|s| s.trim().parse::<f64>())
                    .collect::<Result<_, _>>()
                    .map_err(|_| format!("--shares: `{list}` is not a list of numbers"))?;
            }
            "--seconds" => flags.seconds = Some(value("a number of seconds")?),
            "--rounds" => flags.rounds = value("a count")?.max(1.0) as usize,
            "--threads" => flags.threads = Some(value("a count")?.max(1.0) as usize),
            "--lead" => flags.tuning.gpu_lead = value("a share between 0 and 1")?.min(1.0),
            "--whole" => flags.tuning.cpu_whole = true,
            "--no-single" => flags.single = false,
            "--only" => {
                flags.only = Some(match rest.next().map(String::as_str) {
                    Some("gpu") => Owner::Gpu,
                    Some("cpu") => Owner::Cpu,
                    _ => return Err("--only needs `gpu` or `cpu`".into()),
                });
            }
            "--from" => flags.from = Some(value("a percentage")?),
            "--steps" => flags.steps = Some(value("a count")? as u64),
            "--window" => flags.window = Some(value("a count")?.max(1.0) as u32),
            "--tolerance" => flags.tolerance = Some(value("a fraction")?),
            "--max-patches" => flags.max_patches = Some(value("a count")?.max(1.0) as u64),
            "--ratio" => flags.ratio = Some(value("a ratio")?),
            "--report" => flags.report = value("a count")?.max(1.0) as u64,
            other => return Err(format!("unexpected argument `{other}`")),
        }
    }
    Ok(flags)
}

/// What `lbm devices <args>` asks for.
pub struct Request {
    /// `scan`, or else `balance`.
    scan: bool,
    case: String,
    flags: Flags,
}

/// Reads the arguments after `lbm devices`. The error says what is wrong with them.
pub fn request(args: &[String]) -> Result<Request, String> {
    let (Some(mode), Some(case)) = (args.first(), args.get(1)) else {
        return Err("`lbm devices` needs `scan` or `balance` and a case file".into());
    };
    let scan = match mode.as_str() {
        "scan" => true,
        "balance" => false,
        other => {
            return Err(format!(
                "`lbm devices {other}`: expected `scan` or `balance`"
            ));
        }
    };
    Ok(Request {
        scan,
        case: case.clone(),
        flags: parse(&args[2..])?,
    })
}

/// Runs `lbm devices`.
pub fn run(request: &Request) -> Result<(), AnyError> {
    let config = Config::load(Path::new(&request.case))?;
    if request.scan {
        scan(&config, &request.flags)
    } else {
        balance(&config, &request.flags)
    }
}

/// Steps `sim` for about `seconds` and returns the million cell updates per second.
fn throughput(sim: &mut Simulation, seconds: f64) -> Result<f64, SimError> {
    sim.flush()?;
    let cells = sim.fluid_cells(0) as f64;
    let start = Instant::now();
    let mut steps = 0u64;
    loop {
        for _ in 0..8 {
            sim.step()?;
        }
        steps += 8;
        if start.elapsed().as_secs_f64() >= seconds {
            break;
        }
    }
    sim.flush()?;
    Ok(cells * steps as f64 / start.elapsed().as_secs_f64() / 1e6)
}

/// The best and the median of `rounds` measurements of the throughput.
fn rounds(sim: &mut Simulation, seconds: f64, rounds: usize) -> Result<(f64, f64), SimError> {
    let mut values = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        values.push(throughput(sim, seconds)?);
    }
    values.sort_by(f64::total_cmp);
    Ok((values[values.len() - 1], values[values.len() / 2]))
}

fn describe(config: &Config, sim: &Simulation) -> String {
    let cells = sim.grid().cells(0);
    format!(
        "case `{}`: {} x {} x {} cells, {} fluid cells in {} patches (boundary layer included), storage {:?}",
        config.case.name,
        cells[0],
        cells[1],
        cells[2],
        sim.fluid_cells(0),
        sim.level_patches(0),
        config.storage.format
    )
}

fn scan(config: &Config, flags: &Flags) -> Result<(), AnyError> {
    let seconds = flags.seconds.unwrap_or(1.0);
    let options = |owner| SimOptions {
        owner,
        cpu_threads: flags.threads,
        balance: Some(false),
        tuning: flags.tuning,
        ..SimOptions::default()
    };
    let singles: &[Owner] = match flags.only {
        Some(Owner::Cpu) => &[Owner::Cpu],
        Some(_) => &[Owner::Gpu],
        None if flags.single => &[Owner::Gpu, Owner::Cpu],
        None => &[],
    };
    for (i, &owner) in singles.iter().enumerate() {
        let mut sim = Simulation::new(config, &options(owner))?;
        if i == 0 {
            println!("{}", describe(config, &sim));
        }
        throughput(&mut sim, 0.2 * seconds)?;
        let (best, median) = rounds(&mut sim, seconds, flags.rounds)?;
        println!(
            "single {}: best {best:.1} MLUPS, median {median:.1} of {} rounds of {seconds} s{}",
            owner.name(),
            flags.rounds,
            if owner == Owner::Cpu {
                format!(" ({} threads)", sim.cpu_threads())
            } else {
                String::new()
            }
        );
    }
    if flags.only.is_some() {
        return Ok(());
    }
    let first = flags.shares.first().copied().unwrap_or(85.0) / 100.0;
    let mut sim = Simulation::new(
        config,
        &SimOptions {
            gpu_share: Some(first.clamp(0.0, 1.0)),
            ..options(Owner::Both)
        },
    )?;
    if singles.is_empty() {
        println!("{}", describe(config, &sim));
    }
    let n = sim.level_patches(0);
    println!(
        "both devices: {} CPU threads, GPU lead {}, CPU phases {}; untimed = {} rounds of {seconds} s without device timers, timed = one round with them; times in ms per step",
        sim.cpu_threads(),
        flags.tuning.gpu_lead,
        if flags.tuning.cpu_whole {
            "whole"
        } else {
            "border then interior"
        },
        flags.rounds
    );
    println!(
        "{:>7} {:>8} {:>7} {:>7} {:>7} {:>7} {:>9} {:>9} {:>8} {:>8} {:>7} {:>7} {:>8} {:>8} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
        "share%",
        "gpu",
        "cpu",
        "g_brd",
        "c_brd",
        "copies",
        "B_g2c",
        "B_c2g",
        "best",
        "median",
        "step",
        "c_wait",
        "timed",
        "t_step",
        "g_comp",
        "g_xfer",
        "g_wait",
        "c_comp",
        "c_xfer",
        "c_wait"
    );
    for share in &flags.shares {
        let target = ((share / 100.0 * n as f64).round() as i64).clamp(1, n as i64 - 1);
        let now = sim.split(0).ok_or("the grid is not shared")? as i64;
        sim.move_split(0, target - now)?;
        let sizes = sim.exchange_sizes(0).ok_or("the grid is not shared")?;
        throughput(&mut sim, 0.2 * seconds)?;
        sim.take_device_report();
        let (best, median) = rounds(&mut sim, seconds, flags.rounds)?;
        let untimed = sim.take_device_report();
        sim.set_device_timing(true);
        let timed_mlups = throughput(&mut sim, seconds)?;
        let timed = sim.take_device_report().timed;
        sim.set_device_timing(false);
        let ms = |s: f64| s * 1e3;
        println!(
            "{:>7.2} {:>8} {:>7} {:>7} {:>7} {:>7} {:>9} {:>9} {:>8.1} {:>8.1} {:>7.3} {:>7.3} {:>8.1} {:>8.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3}",
            100.0 * sizes.gpu_owned as f64 / n as f64,
            sizes.gpu_owned,
            sizes.cpu_owned,
            sizes.gpu_border,
            sizes.cpu_border,
            sizes.gpu_copies,
            sizes.gpu_to_cpu.iter().sum::<u64>(),
            sizes.cpu_to_gpu.iter().sum::<u64>(),
            best,
            median,
            ms(untimed.wall),
            ms(untimed.cpu_wait),
            timed_mlups,
            ms(timed.wall),
            ms(timed.gpu.compute),
            ms(timed.gpu.transfer),
            ms(timed.gpu.wait),
            ms(timed.cpu.compute),
            ms(timed.cpu.transfer),
            ms(timed.cpu.wait)
        );
    }
    println!(
        "GPU memory of the shared grid at the last share: {:.1} MiB",
        sim.gpu_memory_bytes()? as f64 / (1 << 20) as f64
    );
    Ok(())
}

fn balance(config: &Config, flags: &Flags) -> Result<(), AnyError> {
    let from = flags.from.unwrap_or(100.0 * lbm_sim::DEFAULT_GPU_SHARE) / 100.0;
    let tuning = BalanceTuning {
        cpu_ratio: flags.ratio.unwrap_or(BalanceTuning::default().cpu_ratio),
        ..BalanceTuning::default()
    };
    let mut sim = Simulation::new(
        config,
        &SimOptions {
            owner: Owner::Both,
            cpu_threads: flags.threads,
            gpu_share: Some(from.clamp(0.0, 1.0)),
            balance: Some(true),
            balance_tuning: tuning,
            tuning: flags.tuning,
            ..SimOptions::default()
        },
    )?;
    let mut settings = BalanceSettings::from_config(config);
    settings.enabled = true;
    if let Some(window) = flags.window {
        settings.window = window;
    }
    if let Some(tolerance) = flags.tolerance {
        settings.tolerance = tolerance;
    }
    if let Some(max_patches) = flags.max_patches {
        settings.max_patches = max_patches;
    }
    sim.set_balance(settings);
    println!("{}", describe(config, &sim));
    println!(
        "load balancing from a GPU share of {:.2} %: window {} steps, tolerance {}, at most {} patches per move, host busy time / GPU compute time aimed at {}, {} timed steps per cycle; {} CPU threads",
        100.0 * sim.split(0).ok_or("the grid is not shared")? as f64 / sim.level_patches(0) as f64,
        settings.window,
        settings.tolerance,
        settings.max_patches,
        tuning.cpu_ratio,
        tuning.timed_steps,
        sim.cpu_threads()
    );
    println!("decision,seconds,{TRACE_HEADER}");
    println!("interval,seconds,step,gpu_share,mlups,step_ms,cpu_compute_ms,cpu_wait_ms");
    let cells = sim.fluid_cells(0) as f64;
    let start = Instant::now();
    let mut interval = (Instant::now(), 0u64);
    let mut moves = 0;
    let mut step = 0u64;
    loop {
        let done = match (flags.steps, flags.seconds) {
            (Some(steps), _) => step >= steps,
            (None, Some(seconds)) => start.elapsed().as_secs_f64() >= seconds,
            (None, None) => step >= 4000,
        };
        if done {
            break;
        }
        sim.step()?;
        step += 1;
        for event in sim.take_balance_events(0) {
            moves += usize::from(matches!(event.action, BalanceAction::Move(_)));
            println!(
                "decision,{:.3},{}",
                start.elapsed().as_secs_f64(),
                event.csv()
            );
        }
        if step.is_multiple_of(flags.report) {
            let report = sim.take_device_report();
            let (since, from_step) = interval;
            println!(
                "interval,{:.3},{step},{:.5},{:.1},{:.4},{:.4},{:.4}",
                start.elapsed().as_secs_f64(),
                sim.split(0).unwrap_or(0) as f64 / sim.level_patches(0) as f64,
                cells * (step - from_step) as f64 / since.elapsed().as_secs_f64() / 1e6,
                report.wall * 1e3,
                report.cpu_compute * 1e3,
                report.cpu_wait * 1e3
            );
            interval = (Instant::now(), step);
        }
    }
    sim.flush()?;
    println!(
        "{step} steps in {:.1} s: {:.1} MLUPS over all, {moves} moves of the cut, GPU share {:.2} % at the end",
        start.elapsed().as_secs_f64(),
        cells * step as f64 / start.elapsed().as_secs_f64() / 1e6,
        100.0 * sim.split(0).unwrap_or(0) as f64 / sim.level_patches(0) as f64
    );
    Ok(())
}
