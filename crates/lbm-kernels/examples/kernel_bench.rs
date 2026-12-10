//! Throughput measurements for `docs/reports/kernel_bench.md`.
//!
//! ```text
//! cargo run -p lbm-kernels --release --example kernel_bench -- <mode> [args]
//!   gpu-size   [n ...]      GPU throughput against the box size (cells per edge)
//!   gpu-layout [n]          the four thread-block layouts at one size
//!   gpu-config [n]          parameter sets and storage formats at one size
//!   cpu        [n] [t ...]  CPU throughput against the thread count
//!   cpu-config [n] [t]      parameter sets and storage formats on the CPU
//!   arith                   fp64 / fp32 / 64-bit fixed-point arithmetic on the GPU
//!   split      [n] [t] [share% ...]   one level on GPU and CPU at once with the exchange of
//!                           DESIGN.md 7.2, against each device alone; overlapped and
//!                           synchronous exchange, with the timers
//!   split-quick [n] [t] [share% ...]  the same in three short rounds, for a machine that is
//!                           quiet only for seconds
//!   list       [n]          cost of stepping through a patch list instead of a range
//!   cpu-part   [n] [share%] [t ...]   the CPU's part of a split level without a GPU: the
//!                           cost of its sections against the thread count
//!   compare    [n] [rounds] [t]       fp64 against integer arithmetic, alternating: on the
//!                           GPU and on the CPU with 1, 16, 32, 48 and 64 threads, in a
//!                           periodic box and one with walls, with and without the subgrid
//!                           model and the range checks, and both devices together (CPU
//!                           with t threads); every row with the load of the machine
//!   compare-gpu, compare-cpu, compare-split   one part of the same
//!   gpu-int-parts [n] [rounds]        what each part of the integer step costs on the GPU
//!   variants   [n] [rounds] the compiled copies of phase (b) (generic, specialised, subgrid
//!                           pass) on the GPU in a periodic box, a cavity and a channel with a
//!                           ball, fp64 and integer, with and without WALE
//!   variants-cpu [n] [t] [rounds]     the same on the CPU with t threads
//!   variant-run <box> <blend|wale> <fp64|int|int-off> <generic|specialised|pass> [n] [steps]
//!                           one configuration of the same, for a profiler
//! ```
//! Every mode prints a Markdown table. The flow is a Taylor-Green vortex in a periodic box
//! unless the mode says otherwise.

use std::f64::consts::PI;
use std::time::Instant;

use lbm_core::{C, FLAG_FLUID, FLAG_INACTIVE, PATCH_CELLS, Q, W};
use lbm_kernels::bench::{ArithElem, ArithOp, cpu_arith, gpu_arith};
use lbm_kernels::{
    Arithmetic, AxisBc, CPU_PARTS, CoupledLevel, CpuStepper, ExchangeMode, GPU_PARTS, GpuLayout,
    GpuLevel, GpuPatchList, HostLevel, KernelError, Kernels, Params, PatchList, RangeCheck,
    StepCounters, Storage, UniformBox, direction_lists, gpu_fmad_enabled, gpu_info, split_level,
};
use rayon::prelude::*;

type Res<T> = Result<T, KernelError>;

/// Seconds a benchmark section should take.
const TARGET_SECONDS: f64 = 1.5;

fn default_params() -> Params {
    Params::new(1e-3, 0.6)
}

fn cumulant_only() -> Params {
    Params::without_gradient(1e-3, 0.6)
}

/// Product-form equilibrium as a deviation from the weights.
fn equilibrium(rho: f64, u: [f64; 3]) -> [f64; Q] {
    let phi: [[f64; 3]; 3] = std::array::from_fn(|a| {
        [
            (u[a] * u[a] - u[a] + 1.0 / 3.0) / 2.0,
            2.0 / 3.0 - u[a] * u[a],
            (u[a] * u[a] + u[a] + 1.0 / 3.0) / 2.0,
        ]
    });
    std::array::from_fn(|q| {
        let c = C[q];
        rho * phi[0][(c[0] + 1) as usize]
            * phi[1][(c[1] + 1) as usize]
            * phi[2][(c[2] + 1) as usize]
            - W[q]
    })
}

/// A periodic box of `n^3` cells holding a Taylor-Green vortex.
fn build(n: usize, storage: Storage) -> Res<(UniformBox, HostLevel)> {
    build_box(n, storage, false)
}

/// A box of `n^3` cells holding a Taylor-Green vortex: periodic, or with `walls` across y
/// and z, the upper y wall moving along x.
fn build_box(n: usize, storage: Storage, walls: bool) -> Res<(UniformBox, HostLevel)> {
    let (bc, wall_u) = if walls {
        (
            [
                AxisBc::Periodic,
                AxisBc::Walls { lo: 0, hi: 1 },
                AxisBc::Walls { lo: 0, hi: 0 },
            ],
            vec![[0.0; 3], [0.05, 0.0, 0.0]],
        )
    } else {
        ([AxisBc::Periodic; 3], vec![])
    };
    let grid = UniformBox::new([n / 4; 3], bc, true)?;
    let mut level = grid.build(storage, wall_u)?;
    let flags = level.flags().to_vec();
    let k = 2.0 * PI / n as f64;
    let u0 = 0.05;
    let scale = match storage {
        Storage::Fp64 => None,
        Storage::Fx64 { frac } => Some((1u64 << frac) as f64),
    };
    level
        .f_src_bits_mut()
        .par_chunks_mut(Q * PATCH_CELLS)
        .enumerate()
        .for_each(|(p, f)| {
            for c in 0..PATCH_CELLS {
                if flags[p * PATCH_CELLS + c] != FLAG_FLUID {
                    continue;
                }
                let x = grid.position(p, c);
                let (x, y, z) = (k * x[0] as f64, k * x[1] as f64, k * x[2] as f64);
                let u = [
                    u0 * x.sin() * y.cos() * z.cos(),
                    -u0 * x.cos() * y.sin() * z.cos(),
                    0.0,
                ];
                let p3 = 3.0 * u0 * u0 / 16.0
                    * ((2.0 * x).cos() + (2.0 * y).cos())
                    * ((2.0 * z).cos() + 2.0);
                let df = equilibrium(1.0 + p3, u);
                for q in 0..Q {
                    f[q * PATCH_CELLS + c] = match scale {
                        None => df[q].to_bits(),
                        Some(s) => (df[q] * s).round_ties_even() as i64 as u64,
                    };
                }
            }
        });
    Ok((grid, level))
}

/// Million cell updates per second of phase (a), phase (b) and the whole step.
struct Rates {
    macro_pass: f64,
    collide_push: f64,
    step: f64,
    steps: usize,
}

fn gpu_rates(gpu: &mut GpuLevel, params: &Params, cells: usize) -> Res<Rates> {
    // warm-up, and an estimate of the step time
    gpu.step(params)?;
    gpu.sync()?;
    gpu.timer_start()?;
    gpu.step(params)?;
    gpu.step(params)?;
    let estimate = gpu.timer_stop()? / 2.0;
    let steps = ((TARGET_SECONDS / estimate) as usize).clamp(4, 2000);

    // whole steps queued back to back
    gpu.timer_start()?;
    for _ in 0..steps {
        gpu.step(params)?;
    }
    let t_step = gpu.timer_stop()?;

    // the phases, each timed on the device
    let phase_steps = (steps / 2).max(2);
    let (mut t_a, mut t_b) = (0.0, 0.0);
    for _ in 0..phase_steps {
        gpu.timer_start()?;
        gpu.macro_pass(params)?;
        t_a += gpu.timer_stop()?;
        gpu.timer_start()?;
        gpu.collide_push(params)?;
        t_b += gpu.timer_stop()?;
        gpu.swap()?;
    }
    let mlups = |n: usize, t: f64| (cells * n) as f64 / t / 1e6;
    Ok(Rates {
        macro_pass: mlups(phase_steps, t_a),
        collide_push: mlups(phase_steps, t_b),
        step: mlups(steps, t_step),
        steps,
    })
}

fn cpu_rates(
    stepper: &CpuStepper,
    level: &mut HostLevel,
    params: &Params,
    cells: usize,
) -> Res<Rates> {
    stepper.step(level, params)?;
    let t0 = Instant::now();
    stepper.step(level, params)?;
    let estimate = t0.elapsed().as_secs_f64();
    let steps = ((TARGET_SECONDS / estimate) as usize).clamp(2, 400);

    let t0 = Instant::now();
    for _ in 0..steps {
        stepper.step(level, params)?;
    }
    let t_step = t0.elapsed().as_secs_f64();

    let phase_steps = (steps / 2).max(2);
    let (mut t_a, mut t_b) = (0.0, 0.0);
    for _ in 0..phase_steps {
        let t0 = Instant::now();
        stepper.macro_pass(level, params)?;
        t_a += t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        stepper.collide_push(level, params)?;
        t_b += t0.elapsed().as_secs_f64();
        level.swap();
    }
    let mlups = |n: usize, t: f64| (cells * n) as f64 / t / 1e6;
    Ok(Rates {
        macro_pass: mlups(phase_steps, t_a),
        collide_push: mlups(phase_steps, t_b),
        step: mlups(steps, t_step),
        steps,
    })
}

/// Kinetic energy per cell from M of a few patches, to show the flow is still sane.
fn sample_energy(gpu: &mut GpuLevel, params: &Params) -> Res<f64> {
    gpu.macro_pass(params)?;
    let patches = gpu.n_patches().min(64);
    let mut m = vec![0.0f64; patches * 4 * PATCH_CELLS];
    gpu.download(lbm_kernels::Buffer::M, 0, &mut m)?;
    let mut e = 0.0;
    for p in 0..patches {
        for c in 0..PATCH_CELLS {
            let at = |k: usize| m[p * 4 * PATCH_CELLS + k * PATCH_CELLS + c];
            e += 0.5 * (at(1) * at(1) + at(2) * at(2) + at(3) * at(3));
        }
    }
    Ok(e / (patches * PATCH_CELLS) as f64)
}

fn header() -> Res<()> {
    let info = gpu_info(0)?;
    println!(
        "GPU0: {} (sm_{}{}, {} SMs), {:.1} GiB total, {:.1} GiB free; FMA contraction in the GPU build: {}",
        info.name,
        info.sm_major,
        info.sm_minor,
        info.multiprocessor_count,
        info.total_bytes as f64 / (1u64 << 30) as f64,
        info.free_bytes as f64 / (1u64 << 30) as f64,
        if gpu_fmad_enabled() {
            "on (LBM_FMAD=1)"
        } else {
            "off"
        }
    );
    Ok(())
}

fn gpu_size(sizes: &[usize]) -> Res<()> {
    header()?;
    let params = default_params();
    println!(
        "\n| box | cells | device memory | macro pass | gradient + collision + push | whole step | steps timed |"
    );
    println!("|---|---|---|---|---|---|---|");
    for &n in sizes {
        let (_, mut host) = build(n, Storage::Fp64)?;
        let cells = host.n_patches() * PATCH_CELLS;
        let mut gpu = GpuLevel::from_host(0, &mut host)?;
        drop(host);
        let r = gpu_rates(&mut gpu, &params, cells)?;
        let e = sample_energy(&mut gpu, &params)?;
        assert!(
            e.is_finite() && e > 0.0 && e < 1e-2,
            "flow is not sane: energy {e}"
        );
        println!(
            "| {n}^3 | {:.2} M | {:.2} GB | {:.0} | {:.0} | **{:.0}** | {} |",
            cells as f64 / 1e6,
            gpu.bytes()? as f64 / 1e9,
            r.macro_pass,
            r.collide_push,
            r.step,
            r.steps
        );
    }
    println!(
        "\nRates in million cell updates per second (MLUPS); defaults: sigma 0.98, WALE, fp64 storage, one patch per 64-thread block."
    );
    Ok(())
}

fn gpu_layout(n: usize) -> Res<()> {
    header()?;
    let params = default_params();
    let (_, mut host) = build(n, Storage::Fp64)?;
    let cells = host.n_patches() * PATCH_CELLS;
    println!(
        "\n| layout | threads per block | cells per thread | macro pass | gradient + collision + push | whole step | relative |"
    );
    println!("|---|---|---|---|---|---|---|");
    let mut base = 0.0;
    let rows = [
        (GpuLayout::PatchPerBlock, "1 patch per block", 64, 1),
        (
            GpuLayout::FourPatchesPerBlock,
            "4 patches per block",
            256,
            1,
        ),
        (GpuLayout::WarpPerPatch, "1 warp per patch", 32, 2),
        (
            GpuLayout::FourWarpsPerBlock,
            "4 patches per block, 1 warp each",
            128,
            2,
        ),
    ];
    for (layout, label, threads, per_thread) in rows {
        let mut gpu = GpuLevel::from_host(0, &mut host)?;
        gpu.set_layout(layout)?;
        let r = gpu_rates(&mut gpu, &params, cells)?;
        if base == 0.0 {
            base = r.step;
        }
        println!(
            "| {label} | {threads} | {per_thread} | {:.0} | {:.0} | **{:.0}** | {:.3} |",
            r.macro_pass,
            r.collide_push,
            r.step,
            r.step / base
        );
    }
    println!(
        "\nBox {n}^3 ({:.2} M cells), MLUPS, defaults (sigma 0.98, WALE, fp64 storage).",
        cells as f64 / 1e6
    );
    Ok(())
}

fn gpu_config(n: usize) -> Res<()> {
    header()?;
    println!("\n| configuration | macro pass | gradient + collision + push | whole step |");
    println!("|---|---|---|---|");
    let mut no_wale = default_params();
    no_wale.c_wale = 0.0;
    let rows = [
        (
            "defaults: blend sigma 0.98 + WALE, fp64",
            default_params(),
            Storage::Fp64,
        ),
        ("blend sigma 0.98, no WALE, fp64", no_wale, Storage::Fp64),
        (
            "cumulant only (no gradients), fp64",
            cumulant_only(),
            Storage::Fp64,
        ),
        (
            "defaults, fx64 store-only (frac 60)",
            default_params(),
            Storage::Fx64 { frac: 60 },
        ),
        (
            "blend sigma 63/64, no WALE, fp64",
            compare_features()[0].1,
            Storage::Fp64,
        ),
        (
            "blend sigma 63/64, no WALE, integer, range checks off",
            compare_variants(&compare_features()[0].1)[2],
            INT_STORAGE,
        ),
        (
            "blend sigma 63/64, no WALE, integer, range checks on",
            compare_variants(&compare_features()[0].1)[1],
            INT_STORAGE,
        ),
        (
            "defaults, integer, range checks on",
            compare_variants(&default_params())[1],
            INT_STORAGE,
        ),
        (
            "cumulant only (no gradients), integer, range checks on",
            compare_variants(&cumulant_only())[1],
            INT_STORAGE,
        ),
    ];
    let mut cells = 0;
    for (label, params, storage) in rows {
        let (_, mut host) = build(n, storage)?;
        cells = host.n_patches() * PATCH_CELLS;
        let mut gpu = GpuLevel::from_host(0, &mut host)?;
        drop(host);
        let r = gpu_rates(&mut gpu, &params, cells)?;
        println!(
            "| {label} | {:.0} | {:.0} | **{:.0}** |",
            r.macro_pass, r.collide_push, r.step
        );
    }
    println!(
        "\nBox {n}^3 ({:.2} M cells), MLUPS, one patch per 64-thread block.",
        cells as f64 / 1e6
    );
    Ok(())
}

fn cpu(n: usize, threads: &[usize]) -> Res<()> {
    let params = default_params();
    let (_, mut level) = build(n, Storage::Fp64)?;
    let cells = level.n_patches() * PATCH_CELLS;
    println!(
        "\n| threads | macro pass | gradient + collision + push | whole step | per thread | speed-up |"
    );
    println!("|---|---|---|---|---|---|");
    let mut base = 0.0;
    for &t in threads {
        let stepper = CpuStepper::new(t)?;
        let r = cpu_rates(&stepper, &mut level, &params, cells)?;
        if base == 0.0 {
            base = r.step / t as f64;
        }
        println!(
            "| {t} | {:.1} | {:.1} | **{:.1}** | {:.2} | {:.1} |",
            r.macro_pass,
            r.collide_push,
            r.step,
            r.step / t as f64,
            r.step / base
        );
    }
    println!(
        "\nBox {n}^3 ({:.2} M cells, {:.2} GB of host buffers), MLUPS, defaults (sigma 0.98, WALE, fp64 storage); \
         speed-up relative to the first row scaled to one thread.",
        cells as f64 / 1e6,
        (cells as f64 * 466.7) / 1e9
    );
    Ok(())
}

fn cpu_config(n: usize, threads: usize) -> Res<()> {
    println!(
        "
| configuration | macro pass | gradient + collision + push | whole step |"
    );
    println!("|---|---|---|---|");
    let mut no_wale = default_params();
    no_wale.c_wale = 0.0;
    let rows = [
        (
            "defaults: blend sigma 0.98 + WALE, fp64",
            default_params(),
            Storage::Fp64,
        ),
        ("blend sigma 0.98, no WALE, fp64", no_wale, Storage::Fp64),
        (
            "cumulant only (no gradients), fp64",
            cumulant_only(),
            Storage::Fp64,
        ),
        (
            "defaults, fx64 store-only (frac 60)",
            default_params(),
            Storage::Fx64 { frac: 60 },
        ),
    ];
    let stepper = CpuStepper::new(threads)?;
    let mut cells = 0;
    for (label, params, storage) in rows {
        let (_, mut level) = build(n, storage)?;
        cells = level.n_patches() * PATCH_CELLS;
        let r = cpu_rates(&stepper, &mut level, &params, cells)?;
        println!(
            "| {label} | {:.1} | {:.1} | **{:.1}** |",
            r.macro_pass, r.collide_push, r.step
        );
    }
    println!(
        "
Box {n}^3 ({:.2} M cells), {threads} threads, MLUPS.",
        cells as f64 / 1e6
    );
    Ok(())
}

/// SplitMix64, as in the tests.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Times one operation on the GPU with two chain lengths and checks the result against the
/// CPU. Returns (operations per second at the long chain, time ratio long / short).
fn arith_case<T: ArithElem + PartialEq + Send + Sync>(
    op: ArithOp,
    x: &[T],
    y: &[T],
    frac: i32,
    same: impl Fn(&T, &T) -> bool,
) -> Res<(f64, f64, usize)> {
    const SHORT: u32 = 256;
    const LONG: u32 = 1024;
    const CHECKED: usize = 1 << 18;
    let n = x.len();
    let mut out = vec![T::default(); n];
    // the fastest of five runs: other programs use the same GPU
    let mut fastest = |iters: u32| -> Res<f64> {
        let mut best = f64::INFINITY;
        for _ in 0..5 {
            best = best.min(gpu_arith(0, op, x, y, &mut out, iters, frac)?);
        }
        Ok(best)
    };
    let t_short = fastest(SHORT)?;
    let t_long = fastest(LONG)?;
    // the first CHECKED results recomputed on the CPU
    let mut want = vec![T::default(); CHECKED];
    cpu_arith(op, &x[..CHECKED], &y[..CHECKED], &mut want, LONG, frac)?;
    let differing = out[..CHECKED]
        .iter()
        .zip(&want)
        .filter(|(a, b)| !same(a, b))
        .count();
    Ok((n as f64 * LONG as f64 / t_long, t_long / t_short, differing))
}

fn arith() -> Res<()> {
    header()?;
    const N: usize = 1 << 24;
    const FRAC: i32 = 60;
    let mut rng = Rng(0xA417);
    let scale = (1u64 << FRAC) as f64;
    // multiply-add chains contract (|x| < 1), so every value stays finite and in range
    let xd: Vec<f64> = (0..N).map(|_| 0.5 + 0.45 * rng.unit()).collect();
    let yd: Vec<f64> = (0..N).map(|_| 0.02 + 0.05 * rng.unit()).collect();
    let xs: Vec<f32> = xd.iter().map(|v| *v as f32).collect();
    let ys: Vec<f32> = yd.iter().map(|v| *v as f32).collect();
    let xi: Vec<i64> = xd.iter().map(|v| (v * scale) as i64).collect();
    let yi: Vec<i64> = yd.iter().map(|v| (v * scale) as i64).collect();
    // division and square root chains: operands of order one
    let xq: Vec<f64> = (0..N).map(|_| 1.0 + rng.unit()).collect();
    let yq: Vec<f64> = (0..N).map(|_| 0.5 + 0.5 * rng.unit()).collect();

    let bits64 = |a: &f64, b: &f64| a.to_bits() == b.to_bits();
    let bits32 = |a: &f32, b: &f32| a.to_bits() == b.to_bits();
    let int = |a: &i64, b: &i64| a == b;
    let rows = [
        (
            "fp64 multiply-add",
            arith_case(ArithOp::Fp64MulAdd, &xd, &yd, 0, bits64)?,
        ),
        (
            "fp64 fused multiply-add",
            arith_case(ArithOp::Fp64Fma, &xd, &yd, 0, bits64)?,
        ),
        (
            "fp32 multiply-add",
            arith_case(ArithOp::Fp32MulAdd, &xs, &ys, 0, bits32)?,
        ),
        (
            "fp32 fused multiply-add",
            arith_case(ArithOp::Fp32Fma, &xs, &ys, 0, bits32)?,
        ),
        (
            "64-bit fixed-point multiply (fx_mul) + add",
            arith_case(ArithOp::Fx64MulAdd, &xi, &yi, FRAC, int)?,
        ),
        (
            "64-bit integer multiply (low half) + add",
            arith_case(ArithOp::I64MulAdd, &xi, &yi, 0, int)?,
        ),
        (
            "fp64 divide + add",
            arith_case(ArithOp::Fp64DivAdd, &xq, &yq, 0, bits64)?,
        ),
        (
            "fp64 square root + add",
            arith_case(ArithOp::Fp64SqrtAdd, &xq, &yq, 0, bits64)?,
        ),
    ];
    let base = rows[0].1.0;
    println!(
        "\n| operation chain | 10^9 steps per second | relative to fp64 multiply-add | time ratio 1024 / 256 steps | results differing from the CPU |"
    );
    println!("|---|---|---|---|---|");
    for (label, (rate, ratio, differing)) in rows {
        println!(
            "| {label} | {:.1} | {:.2} | {:.2} | {differing} of 262144 |",
            rate / 1e9,
            rate / base,
            ratio
        );
    }
    println!(
        "\n{} elements, each a dependent chain of 1024 steps `acc = op(acc, x) + y` with its own x and y; \
         the rate is elements x 1024 / device time.",
        N
    );
    Ok(())
}

/// One timed section of the coupled step: million cell updates per second by the host's
/// clock, with the mean counters of the section.
fn coupled_section(
    pair: &mut CoupledLevel,
    params: &Params,
    mode: ExchangeMode,
    timing: bool,
    cells: usize,
    steps: usize,
) -> Res<(f64, StepCounters)> {
    pair.set_timing(timing);
    // one step to settle after a change of mode
    pair.step(params, mode)?;
    pair.sync()?;
    pair.take_counters();
    let t0 = Instant::now();
    for _ in 0..steps {
        pair.step(params, mode)?;
    }
    pair.sync()?;
    let rate = (cells * steps) as f64 / t0.elapsed().as_secs_f64() / 1e6;
    Ok((rate, pair.take_counters().0))
}

/// The share of the GPU's interior set that goes ahead of its border set in the rows with a
/// lead.
const GPU_LEAD: f64 = 0.5;
/// The level split between GPU and CPU at the given GPU shares (percent). `rounds` rounds
/// over all rows of a split point, sections of `seconds`: every row keeps its best round, so
/// a disturbance from other work on the machine has to last for all rounds to show.
fn split(n: usize, threads: usize, shares: &[usize], rounds: usize, seconds: f64) -> Res<()> {
    header()?;
    let params = default_params();
    let (_, mut host) = build(n, Storage::Fp64)?;
    let patches = host.n_patches();
    let cells = patches * PATCH_CELLS;
    let mlups = |steps: usize, seconds: f64| (cells * steps) as f64 / seconds / 1e6;

    // each device alone on the whole level: an estimate for the split points and the
    // section lengths; measured again in every round below
    let mut gpu = GpuLevel::from_host(0, &mut host)?;
    let stepper = CpuStepper::new(threads)?;
    let mut cpu_level = host.clone();
    gpu.step(&params)?;
    gpu.timer_start()?;
    for _ in 0..4 {
        gpu.step(&params)?;
    }
    let gpu_first = mlups(4, gpu.timer_stop()?);
    stepper.step(&mut cpu_level, &params)?;
    let t0 = Instant::now();
    for _ in 0..2 {
        stepper.step(&mut cpu_level, &params)?;
    }
    let cpu_first = mlups(2, t0.elapsed().as_secs_f64());
    let gpu_steps = ((seconds * gpu_first * 1e6 / cells as f64) as usize).clamp(4, 2000);
    let cpu_steps = ((seconds * cpu_first * 1e6 / cells as f64) as usize).clamp(2, 400);
    let balanced = gpu_first / (gpu_first + cpu_first);
    println!(
        "\nBox {n}^3 ({:.2} M cells, {patches} patches, Morton order), defaults (sigma 0.98, WALE, fp64), \
         CPU with {threads} threads. First estimate alone on the whole level: GPU {gpu_first:.1} MLUPS, \
         CPU {cpu_first:.1} MLUPS; their sum {:.1}; equal step times at a GPU share of {:.1} %.",
        cells as f64 / 1e6,
        gpu_first + cpu_first,
        100.0 * balanced
    );
    let shares: Vec<f64> = if shares.is_empty() {
        [0.0, 0.04, 0.08].iter().map(|d| balanced + d).collect()
    } else {
        shares.iter().map(|&s| s as f64 / 100.0).collect()
    };

    println!(
        "\n| GPU share | patches GPU / CPU | border GPU / CPU | bytes per step G->C / C->G | GPU alone (rounds) | CPU alone (rounds) | exchange | timers | MLUPS (rounds) | vs GPU alone | step ms | GPU compute | GPU transfer | GPU wait | CPU compute | CPU transfer | CPU wait | GPU lag |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    // (exchange, GPU lead, CPU phases in one go, device timers)
    let rows = [
        (ExchangeMode::Overlapped, 0.0, false, false),
        (ExchangeMode::Overlapped, 0.0, false, true),
        (ExchangeMode::Overlapped, GPU_LEAD, false, true),
        (ExchangeMode::Overlapped, GPU_LEAD, true, false),
        (ExchangeMode::Overlapped, GPU_LEAD, true, true),
        (ExchangeMode::Synchronous, 0.0, false, true),
    ];
    let schedule = |mode: ExchangeMode, lead: f64, whole: bool| match (mode, lead > 0.0, whole) {
        (ExchangeMode::Synchronous, _, _) => "synchronous".to_string(),
        (_, false, false) => "overlapped, order of the table".to_string(),
        (_, true, false) => format!("overlapped, GPU lead {:.0} %", 100.0 * lead),
        (_, _, true) => format!(
            "overlapped, GPU lead {:.0} %, CPU phases whole",
            100.0 * lead
        ),
    };
    let mut time_lines = Vec::new();
    for share in shares {
        let cut = ((share * patches as f64).round() as usize).clamp(1, patches - 1);
        let owner: Vec<u8> = (0..patches).map(|p| (p >= cut) as u8).collect();
        let mut pair = CoupledLevel::new(0, &host, &owner, threads)?;
        let sz = pair.sizes();
        // section length from two steps
        pair.step(&params, ExchangeMode::Overlapped)?;
        pair.sync()?;
        let t0 = Instant::now();
        for _ in 0..2 {
            pair.step(&params, ExchangeMode::Overlapped)?;
        }
        pair.sync()?;
        let steps = ((seconds * 2.0 / t0.elapsed().as_secs_f64()) as usize).clamp(4, 1000);

        // (best, worst) over the rounds
        let mut gpu_alone = (0.0f64, f64::MAX);
        let mut cpu_alone = (0.0f64, f64::MAX);
        let mut best = [(0.0f64, f64::MAX, StepCounters::default()); 6];
        for _ in 0..rounds {
            gpu.timer_start()?;
            for _ in 0..gpu_steps {
                gpu.step(&params)?;
            }
            let rate = mlups(gpu_steps, gpu.timer_stop()?);
            gpu_alone = (gpu_alone.0.max(rate), gpu_alone.1.min(rate));

            let t0 = Instant::now();
            for _ in 0..cpu_steps {
                stepper.step(&mut cpu_level, &params)?;
            }
            let rate = mlups(cpu_steps, t0.elapsed().as_secs_f64());
            cpu_alone = (cpu_alone.0.max(rate), cpu_alone.1.min(rate));

            for (row, &(mode, lead, whole, timing)) in best.iter_mut().zip(&rows) {
                pair.set_gpu_lead(lead)?;
                pair.set_cpu_whole(whole);
                let (rate, c) = coupled_section(&mut pair, &params, mode, timing, cells, steps)?;
                if rate > row.0 {
                    (row.0, row.2) = (rate, c);
                }
                row.1 = row.1.min(rate);
            }
        }

        for (&(rate, worst, c), &(mode, lead, whole, timing)) in best.iter().zip(&rows) {
            if timing && mode == ExchangeMode::Overlapped {
                time_lines.push((
                    100.0 * cut as f64 / patches as f64,
                    schedule(mode, lead, whole),
                    c,
                ));
            }
            let ms = |v: f64| format!("{:.3}", v * 1e3);
            let dev = |v: f64| if timing { ms(v) } else { "-".to_string() };
            println!(
                "| {:.1} % | {} / {} | {} / {} | {} / {} | {:.1} ({:.1}..) | {:.1} ({:.1}..) | {} | {} | **{rate:.1}** ({worst:.1}..) | {:+.1} % | {} | {} | {} | {} | {} | {} | {} | {} |",
                100.0 * cut as f64 / patches as f64,
                sz.gpu_owned,
                sz.cpu_owned,
                sz.gpu_border,
                sz.cpu_border,
                c.gpu.bytes_sent,
                c.cpu.bytes_sent,
                gpu_alone.0,
                gpu_alone.1,
                cpu_alone.0,
                cpu_alone.1,
                schedule(mode, lead, whole),
                if timing { "on" } else { "off" },
                100.0 * (rate / gpu_alone.0 - 1.0),
                ms(c.wall),
                dev(c.gpu.compute),
                dev(c.gpu.transfer),
                // without the device timers only the synchronous exchange time is known
                if timing || mode == ExchangeMode::Synchronous {
                    ms(c.gpu.wait)
                } else {
                    "-".to_string()
                },
                ms(c.cpu.compute),
                dev(c.cpu.transfer),
                ms(c.cpu.wait),
                dev(c.gpu_lag),
            );
        }
    }
    println!(
        "\nEvery value is the best of {rounds} rounds of about {seconds} s; a round measures the GPU alone, \
         the CPU alone and every row once, and the worst round is in parentheses. Times are milliseconds per step, \
         means over the best round. compute: the two phases plus packing and unpacking; transfer: the copies of what \
         the device sent, on the bus; wait: the device stood still for data of the other device (synchronous: the \
         whole exchange); GPU lead: the share of the GPU's interior set that it collides and pushes before its border \
         set; CPU phases whole: the CPU runs each phase on all its patches and packs afterwards; GPU lag: the host waited for the GPU at the end of the step to read the device timers."
    );

    println!("\nThe parts of the overlapped step with timers, milliseconds per step:\n");
    print!("| device | part |");
    for (share, name, _) in &time_lines {
        print!(" share {share:.1} %: {name} |");
    }
    println!();
    println!("|---|---|{}", "---|".repeat(time_lines.len()));
    for (i, name) in GPU_PARTS.iter().enumerate() {
        print!("| GPU | {name} |");
        for (_, _, c) in &time_lines {
            print!(" {:.3} |", c.gpu_parts[i] * 1e3);
        }
        println!();
    }
    for (i, name) in CPU_PARTS.iter().enumerate() {
        print!("| CPU | {name} |");
        for (_, _, c) in &time_lines {
            print!(" {:.3} |", c.cpu_parts[i] * 1e3);
        }
        println!();
    }
    Ok(())
}

/// The CPU's side of a coupled step without a GPU: the CPU part of a level split at
/// `share` percent, stepped with the sections of the overlapped exchange. What the GPU would
/// send is replaced by fluid at rest, so the flow near the cut is not that of the whole
/// box; the cost per section is what this measures.
fn cpu_part(n: usize, share: usize, threads: &[usize]) -> Res<()> {
    header()?;
    let params = default_params();
    let (_, host) = build(n, Storage::Fp64)?;
    let patches = host.n_patches();
    let cut = (share * patches / 100).clamp(1, patches - 1);
    let owner: Vec<u8> = (0..patches).map(|p| (p >= cut) as u8).collect();
    let [gp, cp] = split_level(&host, &owner)?;
    let (border, interior) = cp.view().border_and_interior()?;
    let all = PatchList::from_range(0..cp.n_owned)?;
    let send = direction_lists(&cp.view(), &gp.view())?;
    let recv = direction_lists(&gp.view(), &cp.view())?;
    drop(gp);
    let cells = cp.n_owned * PATCH_CELLS;
    // density 1, velocity 0 for the copies; their F slots stay 0 (equilibrium at rest)
    let in_m: Vec<u64> = recv
        .m_dst
        .as_slice()
        .iter()
        .map(|&i| {
            if (i as usize / PATCH_CELLS).is_multiple_of(4) {
                1.0f64.to_bits()
            } else {
                0
            }
        })
        .collect();
    let in_f = vec![0u64; recv.f_dst.len()];
    let mut out_m = vec![0u64; send.m_src.len()];
    let mut out_f = vec![0u64; send.f_src.len()];
    println!(
        "\nBox {n}^3 cut at {share} % of the Morton order; the CPU part: {} patches ({:.2} M cells), {} of them \
         in the border set; per step it packs {} and unpacks {} bytes.\n",
        cp.n_owned,
        cells as f64 / 1e6,
        border.len(),
        send.bytes_per_step(),
        recv.bytes_per_step()
    );
    print!("| threads | phases | MLUPS | step ms |");
    for name in CPU_PARTS {
        print!(" {name} |");
    }
    println!();
    println!("|---|---|---|---|{}", "---|".repeat(CPU_PARTS.len()));

    for &t in threads {
        let stepper = CpuStepper::new(t)?;
        for whole in [false, true] {
            let mut level = cp.level.clone();
            let (first, second) = if whole {
                (&all, None)
            } else {
                (&border, Some(&interior))
            };
            let mut step = |level: &mut HostLevel, parts: &mut [f64; 8]| -> Res<()> {
                let mut timed = |i: usize, t0: Instant| parts[i] += t0.elapsed().as_secs_f64();
                let t0 = Instant::now();
                stepper.macro_list(level, &params, first)?;
                timed(0, t0);
                let t0 = Instant::now();
                stepper.pack_m(level.m(), &send.m_src, &mut out_m)?;
                timed(1, t0);
                if let Some(rest) = second {
                    let t0 = Instant::now();
                    stepper.macro_list(level, &params, rest)?;
                    timed(2, t0);
                }
                let t0 = Instant::now();
                stepper.unpack_m(level.m_mut(), &recv.m_dst, &in_m)?;
                timed(3, t0);
                let t0 = Instant::now();
                stepper.collide_push_list(level, &params, first)?;
                timed(4, t0);
                let t0 = Instant::now();
                stepper.pack(level.f_dst_bits(), &send.f_src, &mut out_f)?;
                timed(5, t0);
                if let Some(rest) = second {
                    let t0 = Instant::now();
                    stepper.collide_push_list(level, &params, rest)?;
                    timed(6, t0);
                }
                level.swap();
                let t0 = Instant::now();
                stepper.unpack(level.f_src_bits_mut(), &recv.f_dst, &in_f)?;
                timed(7, t0);
                Ok(())
            };
            let mut warm = [0.0f64; 8];
            for _ in 0..3 {
                step(&mut level, &mut warm)?;
            }
            let estimate = warm.iter().sum::<f64>() / 3.0;
            let steps = ((0.7 / estimate) as usize).clamp(4, 2000);
            let mut best = [f64::MAX; 8];
            for _ in 0..3 {
                let mut parts = [0.0f64; 8];
                for _ in 0..steps {
                    step(&mut level, &mut parts)?;
                }
                if parts.iter().sum::<f64>() < best.iter().sum::<f64>() {
                    best = parts;
                }
            }
            let total = best.iter().sum::<f64>() / steps as f64;
            print!(
                "| {t} | {} | **{:.1}** | {:.3} |",
                if whole { "whole" } else { "border, interior" },
                cells as f64 / total / 1e6,
                total * 1e3
            );
            for v in best {
                print!(" {:.3} |", v / steps as f64 * 1e3);
            }
            println!();
            if level.m()[..cp.n_owned * 4 * PATCH_CELLS]
                .iter()
                .any(|v| !v.is_finite())
            {
                println!("(the run above ended with values that are not finite)");
            }
        }
    }
    println!(
        "\nMilliseconds per step, best of three sections of about 0.7 s. MLUPS counts the cells of the CPU part \
         against the sum of the sections. With whole phases the border columns hold the whole phase."
    );
    Ok(())
}

/// The whole level stepped through a patch list of all patches against the plain range.
/// (macro pass, collide + push, whole step) in MLUPS through the list entry points.
fn gpu_list_rates(
    gpu: &mut GpuLevel,
    params: &Params,
    list: &GpuPatchList,
    cells: usize,
    steps: usize,
) -> Res<[f64; 3]> {
    gpu.timer_start()?;
    for _ in 0..steps {
        gpu.macro_list(params, list)?;
        gpu.collide_push_list(params, list)?;
        gpu.swap()?;
    }
    let t_step = gpu.timer_stop()?;
    let phase_steps = (steps / 2).max(2);
    let (mut t_a, mut t_b) = (0.0, 0.0);
    for _ in 0..phase_steps {
        gpu.timer_start()?;
        gpu.macro_list(params, list)?;
        t_a += gpu.timer_stop()?;
        gpu.timer_start()?;
        gpu.collide_push_list(params, list)?;
        t_b += gpu.timer_stop()?;
        gpu.swap()?;
    }
    let mlups = |k: usize, t: f64| (cells * k) as f64 / t / 1e6;
    Ok([
        mlups(phase_steps, t_a),
        mlups(phase_steps, t_b),
        mlups(steps, t_step),
    ])
}

/// Rounds of the list measurement.
const LIST_ROUNDS: usize = 4;

fn list_cost(n: usize) -> Res<()> {
    header()?;
    let params = default_params();
    let (_, mut host) = build(n, Storage::Fp64)?;
    let patches = host.n_patches();
    let cells = patches * PATCH_CELLS;
    let all = PatchList::from_range(0..patches)?;
    println!(
        "\n| device | patches given as | macro pass | gradient + collision + push | whole step (rounds) |"
    );
    println!("|---|---|---|---|---|");
    let mut gpu = GpuLevel::from_host(0, &mut host)?;
    let g_all = gpu.create_patch_list(&all)?;
    // [range, list]: the best of each column, and the slowest whole step
    let mut best = [[0.0f64; 3]; 2];
    let mut worst = [f64::MAX; 2];
    // range and list take turns at going first: on a shared device the first section after
    // a pause is not disturbed the way the later ones are
    for round in 0..LIST_ROUNDS {
        let order = if round % 2 == 0 { [0, 1] } else { [1, 0] };
        for which in order {
            let now = if which == 0 {
                let r = gpu_rates(&mut gpu, &params, cells)?;
                [r.macro_pass, r.collide_push, r.step]
            } else {
                let steps = ((TARGET_SECONDS * best[0][2].max(100.0) * 1e6 / cells as f64)
                    as usize)
                    .clamp(4, 2000);
                gpu_list_rates(&mut gpu, &params, &g_all, cells, steps)?
            };
            for (b, v) in best[which].iter_mut().zip(now) {
                *b = b.max(v);
            }
            worst[which] = worst[which].min(now[2]);
        }
    }
    for (which, name) in ["range", "list"].into_iter().enumerate() {
        println!(
            "| GPU | {name} | {:.0} | {:.0} | **{:.1}** ({:.1}..) |",
            best[which][0], best[which][1], best[which][2], worst[which]
        );
    }
    drop(gpu);

    let threads = std::thread::available_parallelism().map_or(1, |v| v.get());
    let stepper = CpuStepper::new(threads)?;
    let mut best = [[0.0f64; 3]; 2];
    let mut worst = [f64::MAX; 2];
    for _ in 0..LIST_ROUNDS {
        let r = cpu_rates(&stepper, &mut host, &params, cells)?;
        for (b, v) in best[0]
            .iter_mut()
            .zip([r.macro_pass, r.collide_push, r.step])
        {
            *b = b.max(v);
        }
        worst[0] = worst[0].min(r.step);
        let steps = r.steps;
        let (mut t_a, mut t_b) = (0.0, 0.0);
        for _ in 0..steps {
            let t0 = Instant::now();
            stepper.macro_list(&mut host, &params, &all)?;
            t_a += t0.elapsed().as_secs_f64();
            let t0 = Instant::now();
            stepper.collide_push_list(&mut host, &params, &all)?;
            t_b += t0.elapsed().as_secs_f64();
            host.swap();
        }
        let mlups = |t: f64| (cells * steps) as f64 / t / 1e6;
        let now = [mlups(t_a), mlups(t_b), mlups(t_a + t_b)];
        for (b, v) in best[1].iter_mut().zip(now) {
            *b = b.max(v);
        }
        worst[1] = worst[1].min(now[2]);
    }
    for (which, name) in ["range", "list"].into_iter().enumerate() {
        println!(
            "| CPU, {threads} threads | {name} | {:.0} | {:.1} | **{:.1}** ({:.1}..) |",
            best[which][0], best[which][1], best[which][2], worst[which]
        );
    }
    println!(
        "\nBox {n}^3 ({:.2} M cells), MLUPS, the best of {LIST_ROUNDS} rounds and in brackets the slowest whole \
         step, defaults. The list holds every patch of the level in order.",
        cells as f64 / 1e6
    );
    Ok(())
}

// ------------------------------------------------------------------ fp64 against integer

/// What other processes do to the machine while a measurement runs.
mod load {
    use std::time::Instant;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    impl FileTime {
        /// Units of 100 ns.
        fn ticks(self) -> u64 {
            (u64::from(self.high) << 32) | u64::from(self.low)
        }
    }

    #[cfg(windows)]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetSystemTimes(idle: *mut FileTime, kernel: *mut FileTime, user: *mut FileTime) -> i32;
        fn GetProcessTimes(
            process: *mut std::ffi::c_void,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
    }

    /// Processor time used so far by everything and by this process.
    pub struct Snapshot {
        at: Instant,
        busy: u64,
        own: u64,
    }

    #[cfg(windows)]
    pub fn snapshot() -> Option<Snapshot> {
        let mut t = [FileTime::default(); 7];
        let [idle, kernel, user, creation, exit, own_kernel, own_user] = &mut t;
        // SAFETY: every pointer is to a FILETIME-sized value that lives across the calls; the
        // pseudo handle of the current process needs no closing.
        let ok = unsafe {
            GetSystemTimes(idle, kernel, user) != 0
                && GetProcessTimes(GetCurrentProcess(), creation, exit, own_kernel, own_user) != 0
        };
        // the kernel time of the system includes the idle time
        ok.then(|| Snapshot {
            at: Instant::now(),
            busy: (t[1].ticks() + t[2].ticks()).saturating_sub(t[0].ticks()),
            own: t[5].ticks() + t[6].ticks(),
        })
    }

    #[cfg(not(windows))]
    pub fn snapshot() -> Option<Snapshot> {
        None
    }

    /// Percent of all logical processors that other processes kept busy since `from`.
    pub fn others_since(from: &Option<Snapshot>) -> Option<f64> {
        let (a, b) = (from.as_ref()?, snapshot()?);
        let cpus = std::thread::available_parallelism().ok()?.get() as f64;
        let wall = b.at.duration_since(a.at).as_secs_f64() * 1e7;
        let others = (b.busy - a.busy).saturating_sub(b.own - a.own) as f64;
        (wall > 0.0).then(|| 100.0 * others / (cpus * wall))
    }

    /// Percent of the last sample period the GPU was busy, from `nvidia-smi`. The period is
    /// up to a second, so the caller lets the GPU rest that long first: the value is then the
    /// work of other processes.
    pub fn gpu_busy() -> Option<u32> {
        let out = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
            ])
            .output()
            .ok()?;
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .next()?
            .trim()
            .parse()
            .ok()
    }
}

/// The load of the machine around one round of a row: the GPU before it, the processors
/// during it.
struct RoundLoad {
    gpu_before: Option<u32>,
    start: Option<load::Snapshot>,
}

impl RoundLoad {
    /// `rest_gpu`: wait until the last sample period of the GPU holds none of this
    /// process's own work.
    fn begin(rest_gpu: bool) -> Self {
        if rest_gpu {
            std::thread::sleep(std::time::Duration::from_millis(1100));
        }
        RoundLoad {
            gpu_before: load::gpu_busy(),
            start: load::snapshot(),
        }
    }

    /// `other processors %/GPU % before`.
    fn end(self) -> String {
        let show = |v: Option<String>| v.unwrap_or_else(|| "?".to_string());
        format!(
            "{}/{}",
            show(load::others_since(&self.start).map(|v| format!("{v:.0}"))),
            show(self.gpu_before.map(|v| v.to_string()))
        )
    }
}

fn list<T: std::fmt::Display>(values: impl IntoIterator<Item = T>) -> String {
    values
        .into_iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

fn rates_list(values: &[f64]) -> String {
    list(values.iter().map(|v| format!("{v:.1}")))
}

fn best(values: &[f64]) -> f64 {
    values.iter().copied().fold(0.0, f64::max)
}

/// The collision settings of the comparison, as fp64 parameters.
fn compare_features() -> [(&'static str, Params); 3] {
    let force = lbm_kernels::force::ForceStep::uniform([1e-6, 0.0, 0.0], [1e-6, 0.0, 0.0]);
    [
        (
            "blend 63/64",
            Params {
                sigma: 63.0 / 64.0,
                c_wale: 0.0,
                ..default_params()
            },
        ),
        (
            "blend 0.98, force",
            Params {
                c_wale: 0.0,
                force,
                ..default_params()
            },
        ),
        (
            "blend 0.98, force, WALE",
            Params {
                force,
                ..default_params()
            },
        ),
    ]
}

const INT_STORAGE: Storage = Storage::Fx64 { frac: 60 };

/// fp64, integer with the range checks, integer without them.
fn compare_variants(base: &Params) -> [Params; 3] {
    let int = |check| Params {
        arithmetic: Arithmetic::Int64 {
            unit_bits: 60,
            check,
        },
        ..*base
    };
    [*base, int(RangeCheck::On), int(RangeCheck::Off)]
}

const VARIANT_NAMES: [&str; 3] = ["fp64", "integer, checks on", "integer, checks off"];

fn box_name(walls: bool) -> &'static str {
    if walls { "walls" } else { "periodic" }
}

const COMPARE_NOTE: &str = "MLUPS of whole steps; the value in bold type is the best round, \
     the rounds follow in the order they ran. Load, per round: percent of all logical \
     processors used by other processes during the round / percent of the sample period \
     before the round in which the GPU was busy.";

/// fp64 against integer arithmetic on the GPU: for both boxes and every collision setting,
/// `rounds` rounds of fp64, integer with checks, integer without, one after the other.
fn compare_gpu(n: usize, rounds: usize, seconds: f64) -> Res<()> {
    println!(
        "\n### GPU, {n}^3, {rounds} rounds of {seconds} s per variant, alternating\n\n{COMPARE_NOTE}\n"
    );
    println!(
        "| box | collision | fp64 | integer, checks on | integer, checks off | checked / fp64 (rounds) | unchecked / fp64 | cost of the checks | load |"
    );
    println!("|---|---|---|---|---|---|---|---|---|");
    for walls in [false, true] {
        let (_, mut host_fp) = build_box(n, Storage::Fp64, walls)?;
        let (_, mut host_int) = build_box(n, INT_STORAGE, walls)?;
        let cells = host_fp.n_patches() * PATCH_CELLS;
        let mut gpu_fp = GpuLevel::from_host(0, &mut host_fp)?;
        let mut gpu_int = GpuLevel::from_host(0, &mut host_int)?;
        for (name, base) in compare_features() {
            let variants = compare_variants(&base);
            let mut steps = [0usize; 3];
            for (v, p) in variants.iter().enumerate() {
                let gpu = if v == 0 { &mut gpu_fp } else { &mut gpu_int };
                gpu.step(p)?;
                gpu.timer_start()?;
                for _ in 0..4 {
                    gpu.step(p)?;
                }
                steps[v] = ((seconds * 4.0 / gpu.timer_stop()?) as usize).clamp(4, 4000);
            }
            let mut rates = [const { Vec::new() }; 3];
            let mut loads = Vec::new();
            for _ in 0..rounds {
                let round = RoundLoad::begin(true);
                for (v, p) in variants.iter().enumerate() {
                    let gpu = if v == 0 { &mut gpu_fp } else { &mut gpu_int };
                    gpu.timer_start()?;
                    for _ in 0..steps[v] {
                        gpu.step(p)?;
                    }
                    rates[v].push((cells * steps[v]) as f64 / gpu.timer_stop()? / 1e6);
                }
                loads.push(round.end());
            }
            let b = [best(&rates[0]), best(&rates[1]), best(&rates[2])];
            let per_round = list((0..rounds).map(|r| format!("{:.2}", rates[1][r] / rates[0][r])));
            println!(
                "| {} | {name} | **{:.1}** ({}) | **{:.1}** ({}) | **{:.1}** ({}) | **{:.2}** ({per_round}) | {:.2} | {:.1} % | {} |",
                box_name(walls),
                b[0],
                rates_list(&rates[0]),
                b[1],
                rates_list(&rates[1]),
                b[2],
                rates_list(&rates[2]),
                b[1] / b[0],
                b[2] / b[0],
                100.0 * (1.0 - b[1] / b[2]),
                list(loads),
            );
        }
        let record = gpu_int.range_flags()?;
        println!(
            "| {} | range record of the integer level after all rows | | {record} | | | | | |",
            box_name(walls)
        );
    }
    Ok(())
}

/// The same comparison on the CPU for every thread count.
fn compare_cpu(n: usize, threads: &[usize], rounds: usize, seconds: f64) -> Res<()> {
    println!(
        "\n### CPU, {n}^3, {rounds} rounds of about {seconds} s per variant (at least two steps), alternating\n\n{COMPARE_NOTE}\n"
    );
    println!(
        "| threads | box | collision | fp64 | integer, checks on | integer, checks off | checked / fp64 (rounds) | unchecked / fp64 | cost of the checks | load |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
    for walls in [false, true] {
        let (_, mut host_fp) = build_box(n, Storage::Fp64, walls)?;
        let (_, mut host_int) = build_box(n, INT_STORAGE, walls)?;
        let cells = host_fp.n_patches() * PATCH_CELLS;
        for &t in threads {
            let stepper = CpuStepper::new(t)?;
            for (name, base) in compare_features() {
                let variants = compare_variants(&base);
                let mut steps = [0usize; 3];
                for (v, p) in variants.iter().enumerate() {
                    let level = if v == 0 { &mut host_fp } else { &mut host_int };
                    stepper.step(level, p)?;
                    let t0 = Instant::now();
                    stepper.step(level, p)?;
                    steps[v] = ((seconds / t0.elapsed().as_secs_f64()) as usize).clamp(2, 400);
                }
                let mut rates = [const { Vec::new() }; 3];
                let mut loads = Vec::new();
                for _ in 0..rounds {
                    let round = RoundLoad::begin(false);
                    for (v, p) in variants.iter().enumerate() {
                        let level = if v == 0 { &mut host_fp } else { &mut host_int };
                        let t0 = Instant::now();
                        for _ in 0..steps[v] {
                            stepper.step(level, p)?;
                        }
                        rates[v].push((cells * steps[v]) as f64 / t0.elapsed().as_secs_f64() / 1e6);
                    }
                    loads.push(round.end());
                }
                let b = [best(&rates[0]), best(&rates[1]), best(&rates[2])];
                let per_round =
                    list((0..rounds).map(|r| format!("{:.2}", rates[1][r] / rates[0][r])));
                let digits = if t == 1 { 2 } else { 1 };
                let show = |v: &[f64]| list(v.iter().map(|x| format!("{x:.digits$}")));
                println!(
                    "| {t} | {} | {name} | **{:.digits$}** ({}) | **{:.digits$}** ({}) | **{:.digits$}** ({}) | **{:.2}** ({per_round}) | {:.2} | {:.1} % | {} |",
                    box_name(walls),
                    b[0],
                    show(&rates[0]),
                    b[1],
                    show(&rates[1]),
                    b[2],
                    show(&rates[2]),
                    b[1] / b[0],
                    b[2] / b[0],
                    100.0 * (1.0 - b[1] / b[2]),
                    list(loads),
                );
            }
        }
        println!(
            "| | {} | range record of the integer level after all rows | | {} | | | | | |",
            box_name(walls),
            host_int.range_flags()
        );
    }
    Ok(())
}

/// The level on GPU and CPU at once, fp64 against integer (checks on), each at GPU shares
/// around the point where its two devices would take equal time. A round measures both
/// arithmetics one after the other: GPU alone, CPU alone, the coupled step in two schedules.
fn compare_split(n: usize, threads: usize, rounds: usize, seconds: f64) -> Res<()> {
    let (name, base) = compare_features()[2];
    let variants = compare_variants(&base);
    let params = [variants[0], variants[1]];
    println!(
        "\n### GPU and CPU together, {n}^3 periodic, {name}, CPU with {threads} threads, {rounds} rounds of {seconds} s\n\n{COMPARE_NOTE}\n"
    );
    let (_, mut host_fp) = build_box(n, Storage::Fp64, false)?;
    let (_, mut host_int) = build_box(n, INT_STORAGE, false)?;
    let patches = host_fp.n_patches();
    let cells = patches * PATCH_CELLS;
    let mlups = |steps: usize, seconds: f64| (cells * steps) as f64 / seconds / 1e6;
    let stepper = CpuStepper::new(threads)?;
    let mut gpus = [
        GpuLevel::from_host(0, &mut host_fp)?,
        GpuLevel::from_host(0, &mut host_int)?,
    ];
    let hosts = [host_fp, host_int];
    let mut cpus = [hosts[0].clone(), hosts[1].clone()];

    // each device alone: the step counts of the sections and the balanced share
    let mut gpu_steps = [0usize; 2];
    let mut cpu_steps = [0usize; 2];
    let mut balanced = [0.0f64; 2];
    for a in 0..2 {
        gpus[a].step(&params[a])?;
        gpus[a].timer_start()?;
        for _ in 0..4 {
            gpus[a].step(&params[a])?;
        }
        let g = mlups(4, gpus[a].timer_stop()?);
        stepper.step(&mut cpus[a], &params[a])?;
        let t0 = Instant::now();
        for _ in 0..2 {
            stepper.step(&mut cpus[a], &params[a])?;
        }
        let c = mlups(2, t0.elapsed().as_secs_f64());
        gpu_steps[a] = ((seconds * g * 1e6 / cells as f64) as usize).clamp(4, 4000);
        cpu_steps[a] = ((seconds * c * 1e6 / cells as f64) as usize).clamp(2, 400);
        balanced[a] = g / (g + c);
    }
    println!(
        "Equal step times of the two devices alone at a GPU share of {:.1} % (fp64) and {:.1} % (integer).\n",
        100.0 * balanced[0],
        100.0 * balanced[1]
    );
    println!(
        "| arithmetic | GPU share | GPU alone | CPU alone | together, order of the table | together, GPU lead and CPU phases whole | best / GPU alone | load |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    // (GPU lead, CPU phases in one go)
    let schedules = [(0.0, false), (GPU_LEAD, true)];
    let mut top = [(0.0f64, 0.0f64, 0.0f64); 2];
    let mut record = 0;
    for offset in [-0.04, 0.0, 0.04, 0.08] {
        let mut pairs = Vec::new();
        let mut cuts = [0usize; 2];
        let mut steps = [0usize; 2];
        for a in 0..2 {
            let share = (balanced[a] + offset).clamp(0.02, 0.985);
            cuts[a] = ((share * patches as f64).round() as usize).clamp(1, patches - 1);
            let owner: Vec<u8> = (0..patches).map(|p| (p >= cuts[a]) as u8).collect();
            let mut pair = CoupledLevel::new(0, &hosts[a], &owner, threads)?;
            pair.set_timing(false);
            pair.step(&params[a], ExchangeMode::Overlapped)?;
            pair.sync()?;
            let t0 = Instant::now();
            for _ in 0..2 {
                pair.step(&params[a], ExchangeMode::Overlapped)?;
            }
            pair.sync()?;
            steps[a] = ((seconds * 2.0 / t0.elapsed().as_secs_f64()) as usize).clamp(4, 2000);
            pairs.push(pair);
        }
        // [arithmetic][GPU alone, CPU alone, schedule 0, schedule 1]
        let mut rates = [const { [const { Vec::new() }; 4] }; 2];
        let mut loads = Vec::new();
        for _ in 0..rounds {
            let round = RoundLoad::begin(true);
            for a in 0..2 {
                gpus[a].timer_start()?;
                for _ in 0..gpu_steps[a] {
                    gpus[a].step(&params[a])?;
                }
                rates[a][0].push(mlups(gpu_steps[a], gpus[a].timer_stop()?));
                let t0 = Instant::now();
                for _ in 0..cpu_steps[a] {
                    stepper.step(&mut cpus[a], &params[a])?;
                }
                rates[a][1].push(mlups(cpu_steps[a], t0.elapsed().as_secs_f64()));
                for (s, &(lead, whole)) in schedules.iter().enumerate() {
                    pairs[a].set_gpu_lead(lead)?;
                    pairs[a].set_cpu_whole(whole);
                    let (rate, _) = coupled_section(
                        &mut pairs[a],
                        &params[a],
                        ExchangeMode::Overlapped,
                        false,
                        cells,
                        steps[a],
                    )?;
                    rates[a][2 + s].push(rate);
                }
            }
            loads.push(round.end());
        }
        for a in 0..2 {
            let b: [f64; 4] = std::array::from_fn(|i| best(&rates[a][i]));
            let together = b[2].max(b[3]);
            if together > top[a].0 {
                top[a] = (together, b[0], 100.0 * cuts[a] as f64 / patches as f64);
            }
            println!(
                "| {} | {:.1} % | **{:.1}** ({}) | **{:.1}** ({}) | **{:.1}** ({}) | **{:.1}** ({}) | {:+.1} % | {} |",
                VARIANT_NAMES[a],
                100.0 * cuts[a] as f64 / patches as f64,
                b[0],
                rates_list(&rates[a][0]),
                b[1],
                rates_list(&rates[a][1]),
                b[2],
                rates_list(&rates[a][2]),
                b[3],
                rates_list(&rates[a][3]),
                100.0 * (together / b[0] - 1.0),
                list(loads.iter()),
            );
        }
        record |= pairs[1].range_flags()?;
    }
    println!(
        "\nBest together: fp64 {:.1} MLUPS at a GPU share of {:.1} % (GPU alone {:.1}), integer {:.1} MLUPS at {:.1} % (GPU alone {:.1}): integer / fp64 = {:.2} together, {:.2} for the GPU alone. Range record of the integer runs: {record}.",
        top[0].0,
        top[0].2,
        top[0].1,
        top[1].0,
        top[1].2,
        top[1].1,
        top[1].0 / top[0].0,
        top[1].1 / top[0].1,
    );
    Ok(())
}

/// What each part of the integer step costs on the GPU: the same level stepped with one
/// feature more per row, `rounds` times through all rows.
fn gpu_int_parts(n: usize, rounds: usize) -> Res<()> {
    header()?;
    let int = |p: Params, check| Params {
        arithmetic: Arithmetic::Int64 {
            unit_bits: 60,
            check,
        },
        ..p
    };
    let blend = compare_features()[0].1;
    let rows = [
        (
            "cumulant only, no gradients, checks off",
            int(cumulant_only(), RangeCheck::Off),
        ),
        (
            "+ gradients computed (not used)",
            int(
                Params {
                    use_grad: Some(true),
                    ..cumulant_only()
                },
                RangeCheck::Off,
            ),
        ),
        ("+ blend 63/64", int(blend, RangeCheck::Off)),
        ("+ range checks", int(blend, RangeCheck::On)),
        (
            "+ body force",
            int(
                Params {
                    force: lbm_kernels::force::ForceStep::uniform([1e-6, 0.0, 0.0], [1e-6, 0.0, 0.0]),
                    ..blend
                },
                RangeCheck::On,
            ),
        ),
        (
            "+ WALE (blend 0.98)",
            int(compare_features()[2].1, RangeCheck::On),
        ),
        ("fp64: blend 63/64", blend),
        ("fp64: blend 0.98, force, WALE", compare_features()[2].1),
    ];
    for walls in [false, true] {
        let (_, mut host_fp) = build_box(n, Storage::Fp64, walls)?;
        let (_, mut host_int) = build_box(n, INT_STORAGE, walls)?;
        let cells = host_fp.n_patches() * PATCH_CELLS;
        let mut gpu_fp = GpuLevel::from_host(0, &mut host_fp)?;
        let mut gpu_int = GpuLevel::from_host(0, &mut host_int)?;
        // [row][macro pass, collide + push, whole step]
        let mut best = vec![[0.0f64; 3]; rows.len()];
        let mut loads = Vec::new();
        for _ in 0..rounds {
            let round = RoundLoad::begin(true);
            for (row, (_, p)) in best.iter_mut().zip(&rows) {
                let gpu = if p.arithmetic == Arithmetic::Fp64 {
                    &mut gpu_fp
                } else {
                    &mut gpu_int
                };
                let r = gpu_rates(gpu, p, cells)?;
                for (b, v) in row.iter_mut().zip([r.macro_pass, r.collide_push, r.step]) {
                    *b = b.max(v);
                }
            }
            loads.push(round.end());
        }
        println!(
            "\nBox {n}^3, {}, best of {rounds} rounds, MLUPS; load per round {}; range record of the integer level {}.\n",
            box_name(walls),
            list(loads),
            gpu_int.range_flags()?
        );
        println!(
            "| integer kernel with | macro pass | gradient + collision + push | whole step | ns per cell and step |"
        );
        println!("|---|---|---|---|---|");
        for ((name, _), b) in rows.iter().zip(&best) {
            println!(
                "| {name} | {:.0} | {:.0} | **{:.0}** | {:.2} |",
                b[0],
                b[1],
                b[2],
                1e3 / b[2]
            );
        }
    }
    Ok(())
}

/// The whole comparison of fp64 and integer arithmetic in one run.
fn compare(n: usize, rounds: usize, threads: usize, mode: &str) -> Res<()> {
    header()?;
    let all = mode == "compare";
    if all || mode == "compare-gpu" {
        compare_gpu(n, rounds, 1.0)?;
        // a larger box too when the device has room for it
        if all
            && n < 192
            && let Err(e) = compare_gpu(192, rounds, 1.0)
        {
            println!("\n192^3 on the GPU was not measured: {e}");
        }
    }
    if all || mode == "compare-cpu" {
        compare_cpu(n, &[1, 16, 32, 48, 64], rounds, 1.0)?;
    }
    if all || mode == "compare-split" {
        compare_split(n, threads, rounds, 1.0)?;
    }
    Ok(())
}

// ------------------------------------------------------- compiled copies of phase (b)

/// The boxes of the comparison of the compiled copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scene {
    /// Periodic: every patch interior.
    Periodic,
    /// Walls on all six faces, the upper y wall moving along x.
    Cavity,
    /// Periodic along x, walls across y and z (the upper y wall moving), and a resting ball
    /// of diameter n/4 in the middle.
    Sphere,
    /// Controls for `variant-run`: the periodic box with a small random velocity added to
    /// every cell (no exact symmetry of the flow), and the periodic box with one inactive
    /// cell in the middle of about 18 % of the patches, scattered (only those patches are
    /// not interior).
    PeriodicNoise,
    PeriodicDots,
}

impl Scene {
    const ALL: [Scene; 3] = [Scene::Periodic, Scene::Cavity, Scene::Sphere];

    fn name(self) -> &'static str {
        match self {
            Scene::Periodic => "periodic",
            Scene::Cavity => "cavity",
            Scene::Sphere => "sphere",
            Scene::PeriodicNoise => "periodic-noise",
            Scene::PeriodicDots => "periodic-dots",
        }
    }

    fn parse(s: &str) -> Option<Scene> {
        [Scene::PeriodicNoise, Scene::PeriodicDots]
            .into_iter()
            .chain(Scene::ALL)
            .find(|v| v.name() == s)
    }
}

/// A box of `n^3` cells for `scene`, holding the Taylor-Green vortex in its fluid cells.
fn build_scene(n: usize, storage: Storage, scene: Scene) -> Res<(UniformBox, HostLevel)> {
    match scene {
        Scene::Periodic => return build_box(n, storage, false),
        Scene::PeriodicNoise => {
            let (grid, mut level) = build_box(n, storage, false)?;
            let mut rng = Rng(0x5eed);
            for p in 0..level.n_patches() {
                for c in 0..PATCH_CELLS {
                    let df = level.cell_df(p, c);
                    let rho = 1.0 + df.iter().sum::<f64>();
                    let mut u = [0.0; 3];
                    for (q, f) in df.iter().enumerate() {
                        for (a, ua) in u.iter_mut().enumerate() {
                            *ua += C[q][a] as f64 * f / rho;
                        }
                    }
                    for ua in u.iter_mut() {
                        *ua += 0.005 * (2.0 * rng.unit() - 1.0);
                    }
                    level.set_cell_df(p, c, &equilibrium(rho, u));
                }
            }
            return Ok((grid, level));
        }
        Scene::PeriodicDots => {
            let (grid, mut level) = build_box(n, storage, false)?;
            let mut rng = Rng(0xd075);
            let n_p = level.n_patches();
            let flags = level.flags_mut();
            for p in 0..n_p {
                if rng.unit() < 0.18 {
                    flags[p * PATCH_CELLS + lbm_core::cell_index(2, 2, 2)] = FLAG_INACTIVE;
                }
            }
            level.validate()?;
            return Ok((grid, level));
        }
        _ => {}
    }
    let (grid, mut level) = build_box(n, storage, true)?;
    if scene == Scene::Cavity {
        // the x walls as well: rebuild the flags of the box with walls on all faces
        let cavity = UniformBox::new(
            [n / 4; 3],
            [
                AxisBc::Walls { lo: 0, hi: 0 },
                AxisBc::Walls { lo: 0, hi: 1 },
                AxisBc::Walls { lo: 0, hi: 0 },
            ],
            true,
        )?;
        let walled = cavity.build(storage, vec![[0.0; 3], [0.05, 0.0, 0.0]])?;
        level.nbr_mut().copy_from_slice(walled.nbr());
        level.flags_mut().copy_from_slice(walled.flags());
    } else {
        let r = n as f64 / 8.0;
        let mid = n as f64 / 2.0 - 0.5;
        let flags = level.flags_mut();
        for p in 0..grid.n_patches() {
            for c in 0..PATCH_CELLS {
                let x = grid.position(p, c);
                let d2: f64 = x.iter().map(|&v| (v as f64 - mid).powi(2)).sum();
                if d2 < r * r {
                    flags[p * PATCH_CELLS + c] = 1;
                }
            }
        }
    }
    level.validate()?;
    Ok((grid, level))
}

/// The two collision settings of the comparison: without and with the subgrid model.
fn variant_settings() -> [(&'static str, Params); 2] {
    let f = compare_features();
    [("blend, force", f[1].1), ("blend, force, WALE", f[2].1)]
}

fn int_of(p: Params, check: RangeCheck) -> Params {
    Params {
        arithmetic: Arithmetic::Int64 {
            unit_bits: 60,
            check,
        },
        ..p
    }
}

fn kernels_name(k: Kernels) -> &'static str {
    match k {
        Kernels::Generic => "generic",
        Kernels::Specialised => "specialised",
        Kernels::SubgridPass => "SGS pass",
        Kernels::Shared => "shared",
    }
}

/// Generic against specialised copies (and the subgrid pass with WALE, and the shared-memory
/// interior copy for integers) on the GPU for the three boxes, fp64 and integer arithmetic;
/// whole steps and phase (b), best of `rounds`.
fn variants(n: usize, rounds: usize) -> Res<()> {
    header()?;
    println!(
        "\nBox {n}^3. MLUPS over all cells of the box (solid ones included), best of {rounds} rounds; \
         whole step / phase (b) alone. Load per round: other processes % / GPU % before.\n"
    );
    println!(
        "| box | fluid % | interior patches % | collision | arithmetic | generic | specialised | SGS pass | shared | specialised / generic (step) | SGS pass / specialised (step) | shared / specialised (step) |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    let mut ratio_rows = Vec::new();
    for scene in Scene::ALL {
        let (_, mut host_fp) = build_scene(n, Storage::Fp64, scene)?;
        let (_, mut host_int) = build_scene(n, INT_STORAGE, scene)?;
        let cells = host_fp.n_patches() * PATCH_CELLS;
        let fluid = host_fp.flags().iter().filter(|&&f| f == FLAG_FLUID).count();
        let mask = host_fp.interior_mask()?;
        let interior = mask.iter().filter(|&&v| v != 0).count() as f64 / mask.len() as f64;
        let mut gpu_fp = GpuLevel::from_host(0, &mut host_fp)?;
        let mut gpu_int = GpuLevel::from_host(0, &mut host_int)?;
        drop(host_fp);
        drop(host_int);
        // (setting, arithmetic name, params, kernels to run)
        let mut rows: Vec<(&str, &str, Params, Vec<Kernels>)> = Vec::new();
        for (name, base) in variant_settings() {
            let wale = base.c_wale > 0.0;
            let all = if wale {
                vec![Kernels::Generic, Kernels::Specialised, Kernels::SubgridPass]
            } else {
                vec![Kernels::Generic, Kernels::Specialised]
            };
            let mut all_int = all.clone();
            all_int.push(Kernels::Shared);
            rows.push((name, "fp64", base, all));
            rows.push((
                name,
                "integer, checks on",
                int_of(base, RangeCheck::On),
                all_int,
            ));
            rows.push((
                name,
                "integer, checks off",
                int_of(base, RangeCheck::Off),
                vec![Kernels::Specialised, Kernels::Shared],
            ));
        }
        // [row][kernels index] -> (best step, best phase b)
        let mut best = vec![[(0.0f64, 0.0f64); 4]; rows.len()];
        let mut loads = Vec::new();
        for _ in 0..rounds {
            let round = RoundLoad::begin(true);
            for (row, (_, _, p, ks)) in rows.iter().enumerate() {
                let gpu = if p.arithmetic == Arithmetic::Fp64 {
                    &mut gpu_fp
                } else {
                    &mut gpu_int
                };
                for &k in ks {
                    gpu.set_kernels(k)?;
                    let r = gpu_rates(gpu, p, cells)?;
                    let slot = &mut best[row][k as usize];
                    slot.0 = slot.0.max(r.step);
                    slot.1 = slot.1.max(r.collide_push);
                }
            }
            loads.push(round.end());
        }
        gpu_fp.set_kernels(Kernels::Specialised)?;
        gpu_int.set_kernels(Kernels::Specialised)?;
        let cell = |row: usize, k: Kernels| {
            let (s, b) = best[row][k as usize];
            if s == 0.0 {
                "–".to_string()
            } else {
                format!("**{s:.0}** / {b:.0}")
            }
        };
        for (row, (name, arith, _, ks)) in rows.iter().enumerate() {
            let g = best[row][Kernels::Generic as usize].0;
            let s = best[row][Kernels::Specialised as usize].0;
            let pz = best[row][Kernels::SubgridPass as usize].0;
            let sh = best[row][Kernels::Shared as usize].0;
            let ratio = |a: f64, b: f64| {
                if a > 0.0 && b > 0.0 {
                    format!("{:.2}", a / b)
                } else {
                    "–".to_string()
                }
            };
            let maybe = |k: Kernels| {
                if ks.contains(&k) {
                    cell(row, k)
                } else {
                    "–".to_string()
                }
            };
            println!(
                "| {} | {:.0} | {:.0} | {name} | {arith} | {} | {} | {} | {} | {} | {} | {} |",
                scene.name(),
                100.0 * fluid as f64 / cells as f64,
                100.0 * interior,
                maybe(Kernels::Generic),
                cell(row, Kernels::Specialised),
                maybe(Kernels::SubgridPass),
                maybe(Kernels::Shared),
                ratio(s, g),
                ratio(pz, s),
                ratio(sh, s),
            );
        }
        println!(
            "| {} | | | load per round: {}; range record of the integer level: {} | | | | | | | | |",
            scene.name(),
            list(loads),
            gpu_int.range_flags()?
        );
        // integer / fp64 for each copy
        for (setting, _) in variant_settings() {
            let fp = rows
                .iter()
                .position(|r| r.0 == setting && r.1 == "fp64")
                .unwrap();
            let on = rows
                .iter()
                .position(|r| r.0 == setting && r.1 == "integer, checks on")
                .unwrap();
            let off = rows
                .iter()
                .position(|r| r.0 == setting && r.1 == "integer, checks off")
                .unwrap();
            let q = |row: usize, k: Kernels| best[row][k as usize].0;
            ratio_rows.push(format!(
                "| {} | {setting} | {:.2} | {:.2} | {:.1} % |",
                scene.name(),
                q(on, Kernels::Generic) / q(fp, Kernels::Generic),
                q(on, Kernels::Specialised) / q(fp, Kernels::Specialised),
                100.0 * (1.0 - q(on, Kernels::Specialised) / q(off, Kernels::Specialised)),
            ));
        }
    }
    println!(
        "\n| box | collision | integer / fp64, generic | integer / fp64, specialised | cost of the range checks (specialised) |"
    );
    println!("|---|---|---|---|---|");
    for r in ratio_rows {
        println!("{r}");
    }
    Ok(())
}

/// The same comparison on the CPU with `threads` threads: whole steps, best of `rounds`.
fn variants_cpu(n: usize, threads: usize, rounds: usize) -> Res<()> {
    println!(
        "\nCPU, {threads} threads, box {n}^3. MLUPS of whole steps over all cells, best of \
         {rounds} rounds. Load per round: other processes % / GPU % before.\n"
    );
    println!(
        "| box | collision | arithmetic | generic | specialised | SGS pass | specialised / generic | load |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    let mut stepper = CpuStepper::new(threads)?;
    for scene in Scene::ALL {
        let (_, mut host_fp) = build_scene(n, Storage::Fp64, scene)?;
        let (_, mut host_int) = build_scene(n, INT_STORAGE, scene)?;
        let cells = host_fp.n_patches() * PATCH_CELLS;
        for (name, base) in variant_settings() {
            let kinds = [Kernels::Generic, Kernels::Specialised, Kernels::SubgridPass];
            for (arith, p) in [
                ("fp64", base),
                ("integer, checks on", int_of(base, RangeCheck::On)),
            ] {
                let level = if p.arithmetic == Arithmetic::Fp64 {
                    &mut host_fp
                } else {
                    &mut host_int
                };
                let mut best = [0.0f64; 3];
                let mut loads = Vec::new();
                for _ in 0..rounds {
                    let round = RoundLoad::begin(false);
                    for (i, &k) in kinds.iter().enumerate() {
                        if k == Kernels::SubgridPass && base.c_wale == 0.0 {
                            continue;
                        }
                        stepper.set_kernels(k);
                        best[i] = best[i].max(cpu_rates(&stepper, level, &p, cells)?.step);
                    }
                    loads.push(round.end());
                }
                println!(
                    "| {} | {name} | {arith} | {:.1} | {:.1} | {} | {:.2} | {} |",
                    scene.name(),
                    best[0],
                    best[1],
                    if best[2] > 0.0 {
                        format!("{:.1}", best[2])
                    } else {
                        "–".to_string()
                    },
                    best[1] / best[0],
                    list(loads)
                );
            }
        }
    }
    stepper.set_kernels(Kernels::Specialised);
    Ok(())
}

/// One configuration for a profiler: `steps` whole steps after two of warm-up.
/// `variant-run <scene> <wale|blend> <fp64|int|int-off> <generic|specialised|pass|shared> [n] [steps]`
fn variant_run(args: &[String]) -> Res<()> {
    let usage = || {
        KernelError::invalid(
            "variant-run <periodic|cavity|sphere> <blend|wale> <fp64|int|int-off> \
             <generic|specialised|pass|shared> [n] [steps]",
        )
    };
    let scene = args
        .first()
        .and_then(|s| Scene::parse(s))
        .ok_or_else(usage)?;
    let base = match args.get(1).map(String::as_str) {
        Some("blend") => variant_settings()[0].1,
        Some("wale") => variant_settings()[1].1,
        _ => return Err(usage()),
    };
    let params = match args.get(2).map(String::as_str) {
        Some("fp64") => base,
        Some("int") => int_of(base, RangeCheck::On),
        Some("int-off") => int_of(base, RangeCheck::Off),
        _ => return Err(usage()),
    };
    let kernels = match args.get(3).map(String::as_str) {
        Some("generic") => Kernels::Generic,
        Some("specialised") => Kernels::Specialised,
        Some("pass") => Kernels::SubgridPass,
        Some("shared") => Kernels::Shared,
        _ => return Err(usage()),
    };
    let n = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(128);
    let steps = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(4);
    let storage = if params.arithmetic == Arithmetic::Fp64 {
        Storage::Fp64
    } else {
        INT_STORAGE
    };
    let (_, mut host) = build_scene(n, storage, scene)?;
    let cells = host.n_patches() * PATCH_CELLS;
    let mut gpu = GpuLevel::from_host(0, &mut host)?;
    gpu.set_kernels(kernels)?;
    for _ in 0..2 {
        gpu.step(&params)?;
    }
    gpu.sync()?;
    gpu.timer_start()?;
    for _ in 0..steps {
        gpu.step(&params)?;
    }
    let t = gpu.timer_stop()?;
    println!(
        "{} {} {:?} {}: {steps} steps, {:.1} MLUPS, range record {}",
        scene.name(),
        args[1],
        params.arithmetic,
        kernels_name(kernels),
        (cells * steps) as f64 / t / 1e6,
        gpu.range_flags()?
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let numbers: Vec<usize> = args.iter().skip(1).filter_map(|a| a.parse().ok()).collect();
    let mode = args.first().map(String::as_str).unwrap_or("");
    let result = match mode {
        "gpu-size" => {
            let sizes = if numbers.is_empty() {
                vec![64, 128, 192, 256, 288]
            } else {
                numbers
            };
            gpu_size(&sizes)
        }
        "gpu-layout" => gpu_layout(numbers.first().copied().unwrap_or(192)),
        "gpu-config" => gpu_config(numbers.first().copied().unwrap_or(192)),
        "cpu" => {
            let n = numbers.first().copied().unwrap_or(128);
            let threads = if numbers.len() > 1 {
                numbers[1..].to_vec()
            } else {
                vec![1, 8, 16, 32, 64]
            };
            cpu(n, &threads)
        }
        "cpu-config" => cpu_config(
            numbers.first().copied().unwrap_or(128),
            numbers.get(1).copied().unwrap_or(32),
        ),
        "arith" => arith(),
        "split" | "split-quick" => {
            let (rounds, seconds) = if mode == "split" { (4, 1.0) } else { (3, 0.4) };
            split(
                numbers.first().copied().unwrap_or(128),
                numbers.get(1).copied().unwrap_or(48),
                numbers.get(2..).unwrap_or(&[]),
                rounds,
                seconds,
            )
        }
        "list" => list_cost(numbers.first().copied().unwrap_or(128)),
        "cpu-part" => cpu_part(
            numbers.first().copied().unwrap_or(128),
            numbers.get(1).copied().unwrap_or(86),
            numbers
                .get(2..)
                .filter(|t| !t.is_empty())
                .unwrap_or(&[16, 32, 64]),
        ),
        "gpu-int-parts" => gpu_int_parts(
            numbers.first().copied().unwrap_or(128),
            numbers.get(1).copied().unwrap_or(2),
        ),
        "variants" => variants(
            numbers.first().copied().unwrap_or(128),
            numbers.get(1).copied().unwrap_or(2),
        ),
        "variant-run" => variant_run(&args[1..]),
        "variants-cpu" => variants_cpu(
            numbers.first().copied().unwrap_or(128),
            numbers.get(1).copied().unwrap_or(32),
            numbers.get(2).copied().unwrap_or(2),
        ),
        "compare" | "compare-gpu" | "compare-cpu" | "compare-split" => compare(
            numbers.first().copied().unwrap_or(128),
            numbers.get(1).copied().unwrap_or(3),
            numbers.get(2).copied().unwrap_or(48),
            mode,
        ),
        _ => {
            eprintln!(
                "usage: kernel_bench <gpu-size|gpu-layout|gpu-config|cpu|cpu-config|arith|split|split-quick|list|cpu-part|compare|compare-gpu|compare-cpu|compare-split|gpu-int-parts|variants|variants-cpu|variant-run> [args]"
            );
            std::process::exit(2);
        }
    };
    if let Err(e) = result {
        eprintln!("kernel_bench: {e}");
        std::process::exit(1);
    }
}
