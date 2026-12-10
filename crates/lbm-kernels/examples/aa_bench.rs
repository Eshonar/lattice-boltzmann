//! Speed and memory of one-buffer (AA pattern) streaming against the two-buffer kernels, for
//! `docs/reports/aa_streaming.md`.
//!
//! ```text
//! cargo run -p lbm-kernels --release --example aa_bench -- cpu [n] [rounds] [t ...]
//! cargo run -p lbm-kernels --release --example aa_bench -- gpu [n] [rounds]
//! cargo run -p lbm-kernels --release --example aa_bench -- cpu-parts [n] [rounds] [t ...]
//! ```
//! `cpu-parts` times phase (a) and phase (b) separately, for the one-buffer level by parity.
//! Each round measures both schemes one after the other (the order alternates) on the same
//! box, so the ratio of a round is less disturbed by other work on the machine than either
//! number. Cases: a periodic box with a Taylor-Green vortex and the box with walls on two
//! axes; fp64 and integer arithmetic; default parameters (gradient blend and WALE).

use std::f64::consts::PI;
use std::time::Instant;

use lbm_core::{FLAG_FLUID, PATCH_CELLS};
use lbm_kernels::aa::level_bytes_per_cell;
use lbm_kernels::{
    AaLevel, Arithmetic, AxisBc, CpuStepper, GpuAaLevel, GpuLevel, HostLevel, KernelError, Params,
    Storage, UniformBox,
};

type Res<T> = Result<T, KernelError>;

/// Seconds one measurement should take.
const TARGET_SECONDS: f64 = 0.4;

fn build(n: usize, walls: bool, storage: Storage) -> Res<HostLevel> {
    let np = n / 4;
    let (bc, wall_u) = if walls {
        (
            [
                AxisBc::Periodic,
                AxisBc::Walls { lo: 0, hi: 1 },
                AxisBc::Walls { lo: 0, hi: 2 },
            ],
            vec![[0.0; 3], [0.05, 0.0, 0.0], [0.0, 0.03, 0.0]],
        )
    } else {
        ([AxisBc::Periodic; 3], vec![[0.0; 3]])
    };
    let grid = UniformBox::new([np; 3], bc, true)?;
    let mut level = grid.build(storage, wall_u)?;
    let k = 2.0 * PI / n as f64;
    grid.init_equilibrium(&mut level, |x| {
        let (sx, cx) = (k * x[0] as f64).sin_cos();
        let (sy, cy) = (k * x[1] as f64).sin_cos();
        (1.0, [0.03 * sx * cy, -0.03 * cx * sy, 0.0])
    })?;
    Ok(level)
}

fn fluid_cells(level: &HostLevel) -> usize {
    level.flags().iter().filter(|&&f| f == FLAG_FLUID).count()
}

fn params(int: bool) -> Params {
    let mut p = Params::new(1e-3, 0.6);
    if int {
        p.arithmetic = Arithmetic::INT64;
    }
    p
}

fn storage(int: bool) -> Storage {
    if int {
        Storage::Fx64 { frac: 60 }
    } else {
        Storage::Fp64
    }
}

/// Runs `step` in pairs of steps until about TARGET_SECONDS have passed; returns million
/// fluid-cell updates per second.
fn mlups(cells: usize, mut step: impl FnMut() -> Res<()>) -> Res<f64> {
    for _ in 0..2 {
        step()?;
    }
    let start = Instant::now();
    let mut steps = 0usize;
    while start.elapsed().as_secs_f64() < TARGET_SECONDS || steps < 4 {
        step()?;
        step()?;
        steps += 2;
    }
    Ok((cells * steps) as f64 / start.elapsed().as_secs_f64() / 1e6)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn cpu(n: usize, rounds: usize, threads: &[usize]) -> Res<()> {
    println!("## CPU, {n}^3 cells, {rounds} rounds, {TARGET_SECONDS} s per measurement\n");
    println!(
        "memory per cell (F, M, flags, neighbour table, interior mask): two buffers {:.1} B, one buffer {:.1} B\n",
        level_bytes_per_cell(2),
        level_bytes_per_cell(1)
    );
    println!(
        "| box | arithmetic | threads | two buffers MLUPS (median) | one buffer MLUPS (median) | ratio per round | median ratio |"
    );
    println!("|---|---|---:|---:|---:|---|---:|");
    for walls in [false, true] {
        for int in [false, true] {
            let prm = params(int);
            for &t in threads {
                let stepper = CpuStepper::new(t)?;
                let mut two = build(n, walls, storage(int))?;
                let mut one = AaLevel::from_host(&two)?;
                let cells = fluid_cells(&two);
                let (mut a, mut b, mut r) = (Vec::new(), Vec::new(), Vec::new());
                for round in 0..rounds {
                    let (x, y) = if round % 2 == 0 {
                        let x = mlups(cells, || stepper.step(&mut two, &prm))?;
                        let y = mlups(cells, || stepper.aa_step(&mut one, &prm))?;
                        (x, y)
                    } else {
                        let y = mlups(cells, || stepper.aa_step(&mut one, &prm))?;
                        let x = mlups(cells, || stepper.step(&mut two, &prm))?;
                        (x, y)
                    };
                    a.push(x);
                    b.push(y);
                    r.push(y / x);
                }
                let per_round: Vec<String> = r.iter().map(|v| format!("{v:.2}")).collect();
                println!(
                    "| {} | {} | {t} | {:.1} | {:.1} | {} | {:.2} |",
                    if walls { "walls" } else { "periodic" },
                    if int { "int64" } else { "fp64" },
                    median(a),
                    median(b),
                    per_round.join(" "),
                    median(r)
                );
            }
        }
    }
    Ok(())
}

fn gpu(n: usize, rounds: usize) -> Res<()> {
    println!("## GPU, {n}^3 cells, {rounds} rounds, device time\n");
    println!(
        "| box | arithmetic | two buffers MLUPS (median) | one buffer MLUPS (median) | ratio per round | median ratio | device bytes per cell two / one |"
    );
    println!("|---|---|---:|---:|---|---:|---|");
    for walls in [false, true] {
        for int in [false, true] {
            let prm = params(int);
            let mut host = build(n, walls, storage(int))?;
            let cells = fluid_cells(&host);
            let all = (host.n_patches() * PATCH_CELLS) as f64;
            let mut one_host = AaLevel::from_host(&host)?;
            let mut two = GpuLevel::from_host(0, &mut host)?;
            let mut one = GpuAaLevel::from_host(0, &mut one_host)?;
            let bytes = (two.bytes()? as f64 / all, one.bytes()? as f64 / all);
            // steps per measurement from a short run
            two.timer_start()?;
            for _ in 0..10 {
                two.step(&prm)?;
            }
            let s = two.timer_stop()?;
            let steps = (((TARGET_SECONDS / (s / 10.0)) as usize) / 2 * 2).clamp(10, 20000);
            let (mut a, mut b, mut r) = (Vec::new(), Vec::new(), Vec::new());
            for round in 0..rounds {
                let mut run_two = || -> Res<f64> {
                    two.timer_start()?;
                    for _ in 0..steps {
                        two.step(&prm)?;
                    }
                    Ok((cells * steps) as f64 / two.timer_stop()? / 1e6)
                };
                let mut run_one = || -> Res<f64> {
                    one.timer_start()?;
                    for _ in 0..steps {
                        one.step(&prm)?;
                    }
                    Ok((cells * steps) as f64 / one.timer_stop()? / 1e6)
                };
                let (x, y) = if round % 2 == 0 {
                    let x = run_two()?;
                    (x, run_one()?)
                } else {
                    let y = run_one()?;
                    (run_two()?, y)
                };
                a.push(x);
                b.push(y);
                r.push(y / x);
            }
            let per_round: Vec<String> = r.iter().map(|v| format!("{v:.2}")).collect();
            println!(
                "| {} | {} | {:.0} | {:.0} | {} | {:.2} | {:.1} / {:.1} |",
                if walls { "walls" } else { "periodic" },
                if int { "int64" } else { "fp64" },
                median(a),
                median(b),
                per_round.join(" "),
                median(r),
                bytes.0,
                bytes.1
            );
        }
    }
    Ok(())
}

/// Seconds per step of the phases: two buffers (a), (b); one buffer (a) even, (b) even,
/// (a) odd, (b) odd. `pairs` pairs of steps per scheme.
fn cpu_phase_times(
    stepper: &CpuStepper,
    two: &mut HostLevel,
    one: &mut AaLevel,
    prm: &Params,
    pairs: usize,
) -> Res<[f64; 6]> {
    let mut t = [0.0f64; 6];
    for _ in 0..pairs {
        for _ in 0..2 {
            let s = Instant::now();
            stepper.macro_pass(two, prm)?;
            let a = s.elapsed().as_secs_f64();
            stepper.collide_push(two, prm)?;
            t[0] += a;
            t[1] += s.elapsed().as_secs_f64() - a;
            two.swap();
        }
        for k in 0..2 {
            let s = Instant::now();
            stepper.aa_macro_pass(one, prm)?;
            let a = s.elapsed().as_secs_f64();
            stepper.aa_collide_push(one, prm)?;
            t[2 + 2 * k] += a;
            t[3 + 2 * k] += s.elapsed().as_secs_f64() - a;
            one.advance();
        }
    }
    let steps = 2.0 * pairs as f64;
    Ok([
        t[0] / steps,
        t[1] / steps,
        2.0 * t[2] / steps,
        2.0 * t[3] / steps,
        2.0 * t[4] / steps,
        2.0 * t[5] / steps,
    ])
}

fn cpu_parts(n: usize, rounds: usize, threads: &[usize]) -> Res<()> {
    println!(
        "## CPU phases, {n}^3 cells, periodic box, fp64, {rounds} rounds (median)
"
    );
    println!(
        "MLUPS of each phase alone; the one-buffer level by parity of the step.
"
    );
    println!(
        "| threads | two buffers (a) | two buffers (b) | one buffer (a) even | (b) even | (a) odd | (b) odd |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|");
    let prm = params(false);
    for &th in threads {
        let stepper = CpuStepper::new(th)?;
        let mut two = build(n, false, Storage::Fp64)?;
        let mut one = AaLevel::from_host(&two)?;
        let cells = fluid_cells(&two) as f64;
        // pairs of steps for about TARGET_SECONDS per scheme
        let probe = cpu_phase_times(&stepper, &mut two, &mut one, &prm, 1)?;
        let per_pair = 2.0 * (probe[0] + probe[1]);
        let pairs = ((TARGET_SECONDS / per_pair) as usize).clamp(1, 1000);
        let mut rows: Vec<[f64; 6]> = Vec::new();
        for _ in 0..rounds {
            rows.push(cpu_phase_times(&stepper, &mut two, &mut one, &prm, pairs)?);
        }
        let med: Vec<String> = (0..6)
            .map(|i| {
                format!(
                    "{:.1}",
                    cells / median(rows.iter().map(|r| r[i]).collect()) / 1e6
                )
            })
            .collect();
        println!("| {th} | {} |", med.join(" | "));
    }
    Ok(())
}

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let num =
        |i: usize, d: usize| -> usize { args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d) };
    match args.first().map(String::as_str) {
        Some("cpu") => {
            let threads: Vec<usize> = args.iter().skip(3).filter_map(|s| s.parse().ok()).collect();
            let threads = if threads.is_empty() {
                vec![1, 8]
            } else {
                threads
            };
            cpu(num(1, 48), num(2, 3), &threads)
        }
        Some("gpu") => gpu(num(1, 64), num(2, 3)),
        Some("cpu-parts") => {
            let threads: Vec<usize> = args.iter().skip(3).filter_map(|s| s.parse().ok()).collect();
            let threads = if threads.is_empty() {
                vec![1, 8]
            } else {
                threads
            };
            cpu_parts(num(1, 48), num(2, 3), &threads)
        }
        _ => {
            eprintln!("usage: aa_bench cpu|cpu-parts [n] [rounds] [t ...] | gpu [n] [rounds]");
            Ok(())
        }
    }
}
