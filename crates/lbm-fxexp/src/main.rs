//! Experiment: is 64-bit fixed point more accurate than fp64 for the collision operator of
//! `docs/spec/collision.md`, and at which binary point?
//!
//! ```text
//! cargo run -p lbm-fxexp --release -- <tgv|sound|drift|limits|bench|opcount|all> [--quick]
//!     [--threads N] [--out DIR]
//! cargo run -p lbm-fxexp --release -- <weak|long|mulbench>
//! cargo run -p lbm-fxexp --release --features unchecked -- bench
//! ```
//!
//! Every subcommand prints a summary and writes CSV files to `runs/fxexp/`. The results are
//! discussed in `docs/reports/fixedpoint.md`.

mod extra;
mod opcount;
mod problems;
mod report;
mod run;
mod scheme;

use std::error::Error;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use lbm_fxexp::intk;
use rayon::prelude::*;

use crate::intk::Recip;
use crate::report::{CSV_HEADER, Record, csv_rows, matrix, summary, write_file};
use crate::run::{Grid, NAIVE_BITS, Problem, Spec};

struct Options {
    command: String,
    quick: bool,
    threads: usize,
    out: PathBuf,
}

const USAGE: &str = "usage: lbm-fxexp \
                     <tgv|sound|drift|limits|bench|opcount|all|weak|long|mulbench> [--quick] \
                     [--threads N] [--out DIR]";

fn parse_args() -> Result<Options, Box<dyn Error>> {
    let mut opts = Options {
        command: String::new(),
        quick: false,
        threads: 16,
        out: PathBuf::from("runs/fxexp"),
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--quick" => opts.quick = true,
            "--threads" => opts.threads = args.next().ok_or("--threads needs a number")?.parse()?,
            "--out" => opts.out = PathBuf::from(args.next().ok_or("--out needs a directory")?),
            cmd if !cmd.starts_with('-') && opts.command.is_empty() => {
                opts.command = cmd.to_string()
            }
            other => return Err(format!("unknown argument {other}\n{USAGE}").into()),
        }
    }
    if opts.command.is_empty() {
        return Err(USAGE.into());
    }
    Ok(opts)
}

/// Stored fractional bits swept for the fixed-point schemes.
const STORE_BITS: [u32; 16] = [
    32, 40, 44, 48, 50, 52, 54, 56, 58, 60, 61, 62, 63, 64, 65, 66,
];

/// The full sweep: the floating-point baselines and every fixed-point mode at every binary
/// point up to its overflow limit.
fn sweep() -> Vec<Spec> {
    let mut v = vec![
        Spec::F64Full,
        Spec::F64Dev,
        Spec::F64DevOpen,
        Spec::F64DevClosed,
        Spec::F64DevSum,
        Spec::F32Dev,
    ];
    v.extend(STORE_BITS.map(Spec::Store));
    v.extend(STORE_BITS.map(Spec::Delta));
    v.extend(STORE_BITS.map(Spec::DeltaCons));
    v.extend(
        NAIVE_BITS
            .iter()
            .filter(|&&f| f != 36)
            .map(|&f| Spec::Naive(f)),
    );
    v.extend(STORE_BITS.map(|s| Spec::Int {
        s,
        w: 62,
        recip: Recip::Divide,
    }));
    v.extend([40, 48, 52, 56, 60, 61].map(|w| Spec::Int {
        s: 62,
        w,
        recip: Recip::Divide,
    }));
    v.extend([62, 63].map(|s| Spec::Int {
        s,
        w: 62,
        recip: Recip::Series,
    }));
    v
}

/// Runs the ground truth and then every scheme on the problem.
fn run_problem(prob: &Problem, specs: &[Spec], with_truth: bool) -> Vec<Record> {
    let grid = Grid::new(prob.n);
    let start = Instant::now();
    let truth = with_truth.then(|| Spec::Truth.run(prob, &grid, None));
    let reference = truth.as_ref().and_then(|d| d.truth.as_ref());
    let records: Vec<Record> = specs
        .par_iter()
        .map(|&spec| Record {
            spec,
            data: spec.run(prob, &grid, reference),
        })
        .collect();
    eprintln!(
        "{}: {} runs in {:.1} s",
        prob.name,
        records.len(),
        start.elapsed().as_secs_f64()
    );
    records
}

/// The records of every scheme, per problem.
type Runs = Vec<(Problem, Vec<Record>)>;

/// Runs the problems, prints the summaries and writes `<name>.csv` and `<name>_summary.txt`.
fn experiment(
    opts: &Options,
    name: &str,
    problems: Vec<Problem>,
    specs: &[Spec],
    with_truth: bool,
) -> Result<Runs, Box<dyn Error>> {
    let mut csv = String::from(CSV_HEADER);
    let mut text = String::new();
    let mut runs = Vec::new();
    for prob in problems {
        let records = run_problem(&prob, specs, with_truth);
        csv_rows(&mut csv, &prob, &records);
        let s = summary(&prob, &records);
        println!("{s}");
        text.push_str(&s);
        text.push('\n');
        runs.push((prob, records));
    }
    write_file(&opts.out.join(format!("{name}.csv")), &csv)?;
    write_file(&opts.out.join(format!("{name}_summary.txt")), &text)?;
    Ok(runs)
}

fn tgv(opts: &Options) -> Result<(), Box<dyn Error>> {
    let steps = if opts.quick { 256 } else { 2048 };
    experiment(
        opts,
        "tgv",
        vec![problems::taylor_green(16, 0.05, steps)],
        &sweep(),
        true,
    )?;
    Ok(())
}

fn sound(opts: &Options) -> Result<(), Box<dyn Error>> {
    let steps = if opts.quick { 256 } else { 2048 };
    let mut probs = Vec::new();
    for mach in [0.0, 0.01, 0.1] {
        for amplitude in [1e-3, 1e-6, 1e-9, 1e-12] {
            probs.push(problems::sound(32, amplitude, mach, steps));
        }
    }
    let runs = experiment(opts, "sound", probs, &sweep(), true)?;
    let mut text = matrix(
        "sound waves: final L2 density error / amplitude",
        &runs,
        |m| m.l2_rho,
    );
    text.push('\n');
    text.push_str(&matrix(
        "sound waves: final L2 velocity error / amplitude",
        &runs,
        |m| m.l2_u,
    ));
    println!("{text}");
    write_file(&opts.out.join("sound_matrix.txt"), &text)?;
    Ok(())
}

fn drift(opts: &Options) -> Result<(), Box<dyn Error>> {
    let steps = if opts.quick { 2000 } else { 100_000 };
    let int = |s, recip| Spec::Int { s, w: 62, recip };
    let specs = [
        Spec::F64Full,
        Spec::F64Dev,
        Spec::F64DevOpen,
        Spec::F64DevClosed,
        Spec::F64DevSum,
        Spec::F32Dev,
        Spec::Store(52),
        Spec::Store(62),
        Spec::Delta(62),
        Spec::DeltaCons(62),
        Spec::Naive(60),
        Spec::Naive(61),
        int(62, Recip::Divide),
        int(63, Recip::Divide),
        int(62, Recip::Series),
    ];
    let probs = vec![
        problems::drift(8, 0.0, 1e-3, steps),
        problems::drift(8, 0.1, 1e-3, steps),
        problems::drift(8, 0.1, 0.0, steps),
    ];
    experiment(opts, "drift", probs, &specs, false)?;
    Ok(())
}

/// Where overflow starts: a perturbed uniform flow at rising Mach number, for the largest
/// binary points of every fixed-point mode.
fn limits(opts: &Options) -> Result<(), Box<dyn Error>> {
    let int = |s, w| Spec::Int {
        s,
        w,
        recip: Recip::Divide,
    };
    let specs = [
        Spec::Store(63),
        Spec::Naive(60),
        Spec::Naive(61),
        Spec::Naive(62),
        int(62, 62),
        int(63, 62),
        int(64, 62),
        int(65, 62),
        int(66, 62),
        Spec::Store(64),
        Spec::Store(66),
    ];
    let machs = [0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8];
    let steps = if opts.quick { 50 } else { 300 };
    let mut text = format!(
        "== overflow: 8^3 box, uniform flow with 1e-2 perturbation, {steps} steps; entry = first \
         step with overflow ==\n{:<22}",
        "scheme"
    );
    for m in machs {
        let _ = write!(text, " {:>8}", format!("Ma {m}"));
    }
    text.push('\n');
    let mut csv = String::from("scheme,mach,overflow_step\n");
    let runs: Vec<Vec<Record>> = machs
        .iter()
        .map(|&m| run_problem(&problems::drift(8, m, 1e-2, steps), &specs, false))
        .collect();
    for (row, spec) in specs.iter().enumerate() {
        let _ = write!(text, "{:<22}", spec.label());
        for (m, records) in machs.iter().zip(&runs) {
            let cell = records[row]
                .data
                .overflow_step
                .map_or("ok".to_string(), |s| s.to_string());
            let _ = write!(text, " {cell:>8}");
            let _ = writeln!(csv, "{},{m},{cell}", spec.label().replace(',', ";"));
        }
        text.push('\n');
    }
    println!("{text}");
    write_file(&opts.out.join("limits.csv"), &csv)?;
    write_file(&opts.out.join("limits_summary.txt"), &text)?;
    Ok(())
}

/// Single-thread time per cell update of a full time step on the 16^3 Taylor-Green state.
fn bench(opts: &Options) -> Result<(), Box<dyn Error>> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let int = |recip| Spec::Int {
        s: 62,
        w: 62,
        recip,
    };
    let specs = [
        (Spec::F64Full, 24),
        (Spec::F64Dev, 24),
        (Spec::F64DevOpen, 24),
        (Spec::F64DevClosed, 24),
        (Spec::F64DevSum, 24),
        (Spec::F32Dev, 24),
        (Spec::Store(62), 24),
        (Spec::Delta(62), 24),
        (Spec::DeltaCons(62), 24),
        (Spec::Naive(60), 12),
        (int(Recip::Divide), 24),
        (int(Recip::Series), 24),
        (Spec::Truth, 3),
    ];
    let mut text = format!(
        "== single-thread time per cell update, 16^3 Taylor-Green, best of 3{} ==\n",
        if intk::CHECKED {
            ""
        } else {
            ", integer kernel without overflow checks"
        }
    );
    let mut csv = String::from("scheme,ns_per_cell_update\n");
    for (spec, steps) in specs {
        let mut prob = problems::taylor_green(16, 0.05, steps);
        prob.samples.clear();
        let grid = Grid::new(prob.n);
        let best = (0..3)
            .map(|_| pool.install(|| spec.run(&prob, &grid, None)).seconds)
            .fold(f64::INFINITY, f64::min);
        let ns = best / (steps * grid.cells()) as f64 * 1e9;
        let _ = writeln!(text, "{:<22} {ns:>9.1} ns", spec.label());
        let _ = writeln!(csv, "{},{ns:.2}", spec.label());
    }
    println!("{text}");
    let name = if intk::CHECKED {
        "bench"
    } else {
        "bench_unchecked"
    };
    write_file(&opts.out.join(format!("{name}.csv")), &csv)?;
    write_file(&opts.out.join(format!("{name}_summary.txt")), &text)?;
    Ok(())
}

fn opcount(opts: &Options) -> Result<(), Box<dyn Error>> {
    let par = problems::base_params();
    let mut text = String::from("== 64x64-bit multiplications and divisions per collision ==\n");
    let mut csv = String::from("kernel,gradient_blend,multiplications,divisions\n");
    let mut row = |name: &str, blend: bool, n: intk::OpCount| {
        let _ = writeln!(
            text,
            "{name:<34} blend {:<3} {:>4} multiplications {:>3} divisions",
            if blend { "on" } else { "off" },
            n.mul,
            n.div
        );
        let _ = writeln!(csv, "{name},{blend},{},{}", n.mul, n.div);
    };
    for blend in [true, false] {
        row(
            "reference operator as written",
            blend,
            opcount::reference_count(&par, blend),
        );
        for (name, recip) in [
            ("integer kernel", Recip::Divide),
            ("integer kernel, series 1/rho", Recip::Series),
        ] {
            let n = opcount::kernel_count(&par, recip, blend)
                .ok_or("integer kernel rejected the parameters")?;
            row(name, blend, n);
        }
    }
    println!("{text}");
    write_file(&opts.out.join("opcount.csv"), &csv)?;
    write_file(&opts.out.join("opcount_summary.txt"), &text)?;
    Ok(())
}

fn real_main() -> Result<(), Box<dyn Error>> {
    let opts = parse_args()?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(opts.threads)
        .build_global()?;
    match opts.command.as_str() {
        "tgv" => tgv(&opts),
        "sound" => sound(&opts),
        "drift" => drift(&opts),
        "limits" => limits(&opts),
        "bench" => bench(&opts),
        "opcount" => opcount(&opts),
        "weak" => extra::weak(&opts),
        "long" => extra::long(&opts),
        "mulbench" => extra::mulbench(&opts),
        "all" => {
            tgv(&opts)?;
            sound(&opts)?;
            drift(&opts)?;
            limits(&opts)?;
            bench(&opts)?;
            opcount(&opts)
        }
        other => Err(format!("unknown subcommand {other}\n{USAGE}").into()),
    }
}

fn main() -> ExitCode {
    match real_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
