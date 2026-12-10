//! Throughput of the full time step with the all-integer kernel against the fp64 kernel of
//! `lbm-kernels`, on the same periodic box of patches, measured in one session; and what
//! the range checks of `docs/spec/fixedpoint.md` section 9 cost.
//!
//! ```text
//! cargo run -p lbm-fxgpu --release --example fx_bench -- gpu [--n 128] [--repeats 3]
//! cargo run -p lbm-fxgpu --release --example fx_bench -- cpu [--n 128] [--threads 1,16,32,64]
//! ```
//!
//! Prints Markdown tables: million lattice updates per second (MLUPS) of the macroscopic
//! pass, of gradients + collision + push, and of the whole step. Every number is the best of
//! `--repeats` measurements; the configurations are measured in turn inside each repeat, so
//! a disturbance by other load hits them alike.

use std::cell::RefCell;
use std::error::Error;
use std::rc::Rc;
use std::time::Instant;

use lbm_core::PATCH_CELLS;
use lbm_fxexp::intk::{IntKernel, Recip};
use lbm_fxgpu::{Consts, CpuFx, FxBox, GpuFx, Mode};
use lbm_kernels::{AxisBc, CpuStepper, GpuLevel, HostLevel, Params, Storage, UniformBox, gpu_info};
use lbm_ref::{Dd, Real};

type Res<T> = Result<T, Box<dyn Error>>;

/// Velocity amplitude of the Taylor-Green vortex, in lattice units.
const U0: f64 = 0.05;

struct Options {
    command: String,
    n: usize,
    threads: Vec<usize>,
    repeats: usize,
    seconds: f64,
}

const USAGE: &str = "usage: fx_bench <gpu|cpu> [--n CELLS] [--threads LIST] [--repeats N] \
                     [--seconds S]";

fn parse_args() -> Res<Options> {
    let mut opts = Options {
        command: String::new(),
        n: 128,
        threads: vec![1, 16, 32, 64],
        repeats: 3,
        seconds: 1.5,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().ok_or(format!("{name} needs a value"));
        match arg.as_str() {
            "--n" => opts.n = value("--n")?.parse()?,
            "--repeats" => opts.repeats = value("--repeats")?.parse()?,
            "--seconds" => opts.seconds = value("--seconds")?.parse()?,
            "--threads" => {
                opts.threads = value("--threads")?
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<_, _>>()?
            }
            cmd if !cmd.starts_with('-') && opts.command.is_empty() => {
                opts.command = cmd.to_string()
            }
            other => return Err(format!("unknown argument {other}\n{USAGE}").into()),
        }
    }
    if opts.command.is_empty() || opts.n == 0 || !opts.n.is_multiple_of(4) || opts.repeats == 0 {
        return Err(USAGE.into());
    }
    Ok(opts)
}

/// Parameters of the fp64 kernel that match the integer kernel: `nu = 2^-10`,
/// `r_zeta = 5/8`, blend factor `sigma`, no subgrid model.
fn fp64_params(sigma: f64) -> Params {
    Params {
        sigma,
        c_wale: 0.0,
        ..Params::new(1.0 / 1024.0, 0.625)
    }
}

/// The integer kernel (60, 60) with the same parameters and the division-free reciprocal.
fn int_consts(sigma: f64, c_wale: f64) -> Res<Consts> {
    let (s, w) = (60, 60);
    let par = lbm_ref::Params::<Dd> {
        nu: Dd::from_ratio(1, 1024),
        bulk_ratio: Dd::from_ratio(5, 8),
        omega2: None,
        sigma: Dd::from_f64(sigma),
        c_wale: Dd::from_f64(c_wale),
        galilean_correction: true,
        fd_defect: true,
        momentum_closure: false,
        rest_from_sum: false,
        post_correction: true,
    };
    Ok(Consts::new(&IntKernel::new(&par, s, w, Recip::Series)?)?)
}

/// A periodic `n^3` box with a Taylor-Green vortex: the fp64 level and the integer box with
/// the same values rounded to `s` fractional bits.
fn build(n: usize, storage: Storage, s: u32) -> Res<(HostLevel, FxBox)> {
    let np = n / 4;
    let grid = UniformBox::new([np; 3], [AxisBc::Periodic; 3], true)?;
    let mut level = grid.build(storage, Vec::new())?;
    let k = 2.0 * std::f64::consts::PI / n as f64;
    grid.init_equilibrium(&mut level, |x| {
        let (x, y, z) = (k * x[0] as f64, k * x[1] as f64, k * x[2] as f64);
        let p = U0 * U0 / 16.0 * ((2.0 * x).cos() + (2.0 * y).cos()) * ((2.0 * z).cos() + 2.0);
        (
            1.0 + 3.0 * p,
            [
                U0 * x.sin() * y.cos() * z.cos(),
                -U0 * x.cos() * y.sin() * z.cos(),
                0.0,
            ],
        )
    })?;
    let mut fx = FxBox::from_level(&level)?;
    let scale = 2f64.powi(s as i32);
    for p in 0..grid.n_patches() {
        for c in 0..PATCH_CELLS {
            let df = level.cell_df(p, c);
            fx.set_cell(p, c, &df.map(|v| (v * scale).round() as i64));
        }
    }
    Ok((level, fx))
}

/// Something that runs the phases of a step and times them.
trait Stepper {
    fn macro_pass(&mut self) -> Res<()>;
    fn collide_push(&mut self) -> Res<()>;
    fn swap(&mut self) -> Res<()>;
    /// Starts a time measurement.
    fn start(&mut self) -> Res<()>;
    /// Seconds since [`Self::start`], once everything started since then has finished.
    fn stop(&mut self) -> Res<f64>;

    fn step(&mut self) -> Res<()> {
        self.macro_pass()?;
        self.collide_push()?;
        self.swap()
    }
}

struct GpuFp64 {
    gpu: GpuLevel,
    params: Params,
}

impl Stepper for GpuFp64 {
    fn macro_pass(&mut self) -> Res<()> {
        Ok(self.gpu.macro_pass(&self.params)?)
    }
    fn collide_push(&mut self) -> Res<()> {
        Ok(self.gpu.collide_push(&self.params)?)
    }
    fn swap(&mut self) -> Res<()> {
        Ok(self.gpu.swap()?)
    }
    fn start(&mut self) -> Res<()> {
        Ok(self.gpu.timer_start()?)
    }
    fn stop(&mut self) -> Res<f64> {
        Ok(self.gpu.timer_stop()?)
    }
}

/// One configuration of the integer kernel on a device box that the configurations share:
/// they differ in the constants only, and the flow they advance stays a smooth vortex.
struct GpuInt {
    gpu: Rc<RefCell<GpuFx>>,
    consts: Consts,
}

impl Stepper for GpuInt {
    fn macro_pass(&mut self) -> Res<()> {
        Ok(self.gpu.borrow_mut().macro_pass(&self.consts)?)
    }
    fn collide_push(&mut self) -> Res<()> {
        Ok(self.gpu.borrow_mut().collide_push(&self.consts)?)
    }
    fn swap(&mut self) -> Res<()> {
        Ok(self.gpu.borrow_mut().swap()?)
    }
    fn start(&mut self) -> Res<()> {
        Ok(self.gpu.borrow_mut().timer_start()?)
    }
    fn stop(&mut self) -> Res<f64> {
        Ok(self.gpu.borrow_mut().timer_stop()?)
    }
}

struct CpuFp64<'a> {
    stepper: &'a CpuStepper,
    level: &'a mut HostLevel,
    params: Params,
    t0: Instant,
}

impl Stepper for CpuFp64<'_> {
    fn macro_pass(&mut self) -> Res<()> {
        Ok(self.stepper.macro_pass(self.level, &self.params)?)
    }
    fn collide_push(&mut self) -> Res<()> {
        Ok(self.stepper.collide_push(self.level, &self.params)?)
    }
    fn swap(&mut self) -> Res<()> {
        self.level.swap();
        Ok(())
    }
    fn start(&mut self) -> Res<()> {
        self.t0 = Instant::now();
        Ok(())
    }
    fn stop(&mut self) -> Res<f64> {
        Ok(self.t0.elapsed().as_secs_f64())
    }
}

struct CpuInt<'a> {
    cpu: &'a CpuFx,
    fx: &'a mut FxBox,
    consts: Consts,
    t0: Instant,
}

impl Stepper for CpuInt<'_> {
    fn macro_pass(&mut self) -> Res<()> {
        Ok(self.cpu.macro_pass(self.fx, &self.consts)?)
    }
    fn collide_push(&mut self) -> Res<()> {
        Ok(self.cpu.collide_push(self.fx, &self.consts)?)
    }
    fn swap(&mut self) -> Res<()> {
        self.fx.swap();
        Ok(())
    }
    fn start(&mut self) -> Res<()> {
        self.t0 = Instant::now();
        Ok(())
    }
    fn stop(&mut self) -> Res<f64> {
        Ok(self.t0.elapsed().as_secs_f64())
    }
}

/// MLUPS of the two phases and of the whole step.
#[derive(Clone, Copy, Default)]
struct Rates {
    macro_pass: f64,
    collide_push: f64,
    step: f64,
}

impl Rates {
    fn best(self, o: Rates) -> Rates {
        Rates {
            macro_pass: self.macro_pass.max(o.macro_pass),
            collide_push: self.collide_push.max(o.collide_push),
            step: self.step.max(o.step),
        }
    }
}

/// One measurement of about `seconds` for the whole step and half of that for the phases.
fn measure(dev: &mut dyn Stepper, cells: usize, seconds: f64, max_steps: usize) -> Res<Rates> {
    dev.start()?;
    dev.step()?;
    let estimate = dev.stop()?;
    let steps = ((seconds / estimate) as usize).clamp(2, max_steps);

    // whole steps back to back
    dev.start()?;
    for _ in 0..steps {
        dev.step()?;
    }
    let t_step = dev.stop()?;

    // the phases, each timed on its own
    let phase_steps = (steps / 2).max(2);
    let (mut t_a, mut t_b) = (0.0, 0.0);
    for _ in 0..phase_steps {
        dev.start()?;
        dev.macro_pass()?;
        t_a += dev.stop()?;
        dev.start()?;
        dev.collide_push()?;
        t_b += dev.stop()?;
        dev.swap()?;
    }
    let mlups = |n: usize, t: f64| (cells * n) as f64 / t / 1e6;
    Ok(Rates {
        macro_pass: mlups(phase_steps, t_a),
        collide_push: mlups(phase_steps, t_b),
        step: mlups(steps, t_step),
    })
}

fn print_header(first: &str) {
    println!(
        "| {first} | macro pass | gradient + collision + push | whole step | ns per cell and step |"
    );
    println!("|---|---|---|---|---|");
}

fn print_row(name: &str, r: Rates) {
    println!(
        "| {name} | {:.0} | {:.1} | {:.1} | {:.2} |",
        r.macro_pass,
        r.collide_push,
        r.step,
        1e3 / r.step
    );
}

fn gpu(opts: &Options) -> Res<()> {
    let info = gpu_info(0)?;
    let cells = opts.n.pow(3);
    println!(
        "GPU 0: {} ({:.1} GB). Box {n}^3 = {cells} cells, periodic, Taylor-Green vortex, \
         best of {} repeats of about {} s.",
        info.name,
        info.total_bytes as f64 / 2f64.powi(30),
        opts.repeats,
        opts.seconds,
        n = opts.n
    );
    let blend = 63.0 / 64.0;
    let mut rows: Vec<(String, Box<dyn Stepper>)> = Vec::new();
    let mut bytes = Vec::new();

    let fp64 = [
        (
            "fp64 kernel, blend sigma 63/64, no WALE",
            fp64_params(63.0 / 64.0),
            Storage::Fp64,
        ),
        (
            "fp64 kernel, cumulant only (sigma 1)",
            fp64_params(1.0),
            Storage::Fp64,
        ),
        (
            "fp64 kernel, spec defaults (sigma 0.98, WALE)",
            Params::new(1.0 / 1024.0, 0.625),
            Storage::Fp64,
        ),
        (
            "fp64 kernel, blend, fx64 store-only (60 bits)",
            fp64_params(63.0 / 64.0),
            Storage::Fx64 { frac: 60 },
        ),
    ];
    for (name, params, storage) in fp64 {
        let (mut level, _) = build(opts.n, storage, 60)?;
        let gpu = GpuLevel::from_host(0, &mut level)?;
        bytes.push((name.to_string(), gpu.bytes()?));
        rows.push((name.to_string(), Box::new(GpuFp64 { gpu, params })));
    }
    let (_, fx) = build(opts.n, Storage::Fp64, 60)?;
    let ints = [
        (
            "integer kernel, blend sigma 63/64, no WALE, range checks",
            int_consts(blend, 0.0)?,
        ),
        (
            "integer kernel, blend sigma 63/64, no WALE, no range checks",
            int_consts(blend, 0.0)?.with_range_checks(false),
        ),
        (
            "integer kernel, cumulant only (sigma 1), range checks",
            int_consts(1.0, 0.0)?,
        ),
        (
            "integer kernel, cumulant only (sigma 1), no range checks",
            int_consts(1.0, 0.0)?.with_range_checks(false),
        ),
        (
            "integer kernel, spec defaults (sigma 0.98, WALE), range checks",
            int_consts(0.98, 0.325)?,
        ),
        (
            "integer kernel, spec defaults (sigma 0.98, WALE), no range checks",
            int_consts(0.98, 0.325)?.with_range_checks(false),
        ),
        (
            "integer kernel, no collision (load and push only)",
            int_consts(blend, 0.0)?.with_mode(Mode::StreamOnly),
        ),
    ];
    let shared = Rc::new(RefCell::new(GpuFx::new(0, &fx)?));
    bytes.push(("integer kernel".to_string(), shared.borrow().bytes()?));
    for (name, consts) in ints {
        let gpu = Rc::clone(&shared);
        rows.push((name.to_string(), Box::new(GpuInt { gpu, consts })));
    }

    let mut best = vec![Rates::default(); rows.len()];
    let mut all = vec![Vec::new(); rows.len()];
    for _ in 0..opts.repeats {
        for (i, (_, dev)) in rows.iter_mut().enumerate() {
            let r = measure(dev.as_mut(), cells, opts.seconds, 4000)?;
            best[i] = best[i].best(r);
            all[i].push(r.step);
        }
    }
    println!();
    print_header("configuration (GPU)");
    for ((name, _), r) in rows.iter().zip(&best) {
        print_row(name, *r);
    }
    println!("\nwhole step, every repeat (MLUPS):");
    for ((name, _), v) in rows.iter().zip(&all) {
        let list: Vec<String> = v.iter().map(|x| format!("{x:.1}")).collect();
        println!("  {name}: {}", list.join(", "));
    }
    let record = shared.borrow_mut().range(false)?;
    println!("\nrange record of the integer runs: {record} (0: nothing left the range)");
    println!("\ndevice memory:");
    for (name, b) in bytes.iter().filter(|(n, _)| !n.contains("cumulant")) {
        println!(
            "  {name}: {:.3} GB, {:.1} bytes per cell",
            *b as f64 / 2f64.powi(30),
            *b as f64 / cells as f64
        );
    }
    Ok(())
}

fn cpu(opts: &Options) -> Res<()> {
    let cells = opts.n.pow(3);
    println!(
        "CPU. Box {n}^3 = {cells} cells, periodic, Taylor-Green vortex, blend sigma 63/64, no \
         WALE, best of {} repeats of about {} s.\n",
        opts.repeats,
        opts.seconds,
        n = opts.n
    );
    let (mut level, mut fx) = build(opts.n, Storage::Fp64, 60)?;
    let params = fp64_params(63.0 / 64.0);
    let consts = int_consts(63.0 / 64.0, 0.0)?;
    let unchecked = consts.with_range_checks(false);
    let stream = consts.with_mode(Mode::StreamOnly);
    print_header("threads, kernel (CPU)");
    for &threads in &opts.threads {
        let stepper = CpuStepper::new(threads)?;
        let cpu = CpuFx::new(threads)?;
        let mut best = [Rates::default(); 4];
        for _ in 0..opts.repeats {
            let mut a = CpuFp64 {
                stepper: &stepper,
                level: &mut level,
                params,
                t0: Instant::now(),
            };
            best[0] = best[0].best(measure(&mut a, cells, opts.seconds, 400)?);
            for (slot, k) in [(1, consts), (2, unchecked), (3, stream)] {
                let mut b = CpuInt {
                    cpu: &cpu,
                    fx: &mut fx,
                    consts: k,
                    t0: Instant::now(),
                };
                best[slot] = best[slot].best(measure(&mut b, cells, opts.seconds, 400)?);
            }
        }
        print_row(&format!("{threads}, fp64"), best[0]);
        print_row(&format!("{threads}, integer, range checks"), best[1]);
        print_row(&format!("{threads}, integer, no range checks"), best[2]);
        print_row(&format!("{threads}, integer, no collision"), best[3]);
    }
    println!(
        "\nrange record of the integer runs: {} (0: nothing left the range)",
        fx.range()
    );
    println!(
        "\nhost memory: fp64 {:.1} bytes per cell, integer {:.1} bytes per cell",
        (level.n_patches() * (2 * 27 * 64 * 8 + 4 * 64 * 8 + 64 + 27 * 4)) as f64 / cells as f64,
        fx.bytes() as f64 / cells as f64
    );
    Ok(())
}

fn main() -> Res<()> {
    let opts = parse_args()?;
    match opts.command.as_str() {
        "gpu" => gpu(&opts),
        "cpu" => cpu(&opts),
        other => Err(format!("unknown command {other}\n{USAGE}").into()),
    }
}
