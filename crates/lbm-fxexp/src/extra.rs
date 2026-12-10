//! Follow-up measurements for the questions answered in `docs/reports/fixedpoint.md`: why the
//! integer kernel loses to fp64 deviations for weak sound in a medium at rest, how the errors
//! of both grow over many steps, and what one fixed-point product costs.

use std::error::Error;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use lbm_ref::fx::{raise_overflow, take_overflow};
use rayon::prelude::*;

use crate::intk::{CHECKED, IntKernel, Recip};
use crate::report::{CSV_HEADER, Record, csv_rows, growth_exponent, matrix, write_file};
use crate::run::{Grid, Problem, Sample, Spec};
use crate::scheme::{AllInteger, Dev, Scheme};
use crate::{Options, experiment, problems};

fn int(s: u32) -> Spec {
    Spec::Int {
        s,
        w: 62,
        recip: Recip::Divide,
    }
}

/// Sound in a medium at rest and in a flow: stored bits beyond 63 where the values are small
/// enough, the amplitude at which fp64 deviations and the integer kernel cross, and the effect
/// of a background flow on both.
pub fn weak(opts: &Options) -> Result<(), Box<dyn Error>> {
    let steps = if opts.quick { 256 } else { 2048 };
    let mut text = String::new();

    let mut specs = vec![Spec::F64Dev];
    specs.extend([58, 62, 66, 70, 74, 78, 82, 86, 90, 94, 98, 102].map(int));
    let probs: Vec<Problem> = [1e-3, 1e-6, 1e-9]
        .map(|a| problems::sound(32, a, 0.0, steps))
        .into();
    let runs = experiment(opts, "weak_bits", probs, &specs, true)?;
    text.push_str(&matrix(
        "medium at rest: final L2 density error / amplitude against the stored bits",
        &runs,
        |m| m.l2_rho,
    ));
    text.push('\n');

    let specs = [Spec::F64Dev, int(62), int(63), int(64)];
    let probs: Vec<Problem> = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 1e-6]
        .map(|a| problems::sound(32, a, 0.0, steps))
        .into();
    let runs = experiment(opts, "weak_amplitude", probs, &specs, true)?;
    text.push_str(&matrix(
        "medium at rest: final L2 density error / amplitude against the amplitude",
        &runs,
        |m| m.l2_rho,
    ));
    text.push('\n');

    let specs = [
        Spec::F64Dev,
        Spec::F64DevOpen,
        Spec::F64DevClosed,
        Spec::F64DevSum,
        int(62),
        int(63),
        int(64),
    ];
    let probs: Vec<Problem> = [0.0, 1e-4, 1e-3, 1e-2, 0.03, 0.1, 0.3]
        .map(|m| problems::sound(32, 1e-6, m, steps))
        .into();
    let runs = experiment(opts, "weak_mach", probs, &specs, true)?;
    for (title, pick) in [
        (
            "amplitude 1e-6: final L2 density error / amplitude against the background Mach number",
            (|m: &Sample| m.l2_rho) as fn(&Sample) -> f64,
        ),
        (
            "amplitude 1e-6: final L2 velocity error / amplitude against the background Mach number",
            |m: &Sample| m.l2_u,
        ),
    ] {
        text.push_str(&matrix(title, &runs, pick));
        text.push('\n');
    }
    println!("{text}");
    write_file(&opts.out.join("weak_matrix.txt"), &text)?;
    Ok(())
}

/// Error against the number of steps for a sound wave that stays alive: 2^20 steps at a
/// viscosity of 2^-16.
pub fn long(opts: &Options) -> Result<(), Box<dyn Error>> {
    let steps: usize = if opts.quick { 1 << 14 } else { 1 << 20 };
    let nu = 2f64.powi(-16);
    let probs = [(1e-6, 0.0), (1e-6, 0.1), (1e-3, 0.0), (1e-3, 0.1)]
        .map(|(a, mach)| problems::sound_with_viscosity(32, a, mach, steps, nu));
    let specs = [
        Spec::F64Dev,
        Spec::F64DevOpen,
        Spec::F64DevClosed,
        Spec::F64DevSum,
        Spec::DeltaCons(62),
        int(62),
        int(63),
    ];
    let start = Instant::now();
    let results: Vec<(Vec<f64>, Vec<Record>)> = probs
        .par_iter()
        .map(|prob| {
            let grid = Grid::new(prob.n);
            let truth = Spec::Truth.run(prob, &grid, None);
            let reference = truth.truth.as_ref();
            let signal = reference.map(|t| t.density_rms()).unwrap_or_default();
            let records = specs
                .par_iter()
                .map(|&spec| Record {
                    spec,
                    data: spec.run(prob, &grid, reference),
                })
                .collect();
            (signal, records)
        })
        .collect();
    eprintln!("long: {:.1} s", start.elapsed().as_secs_f64());

    let shown: Vec<usize> = (8..=20)
        .step_by(3)
        .map(|e| 1usize << e)
        .filter(|&s| s <= steps)
        .collect();
    let fit_from = 1usize << 8;
    let mut csv = String::from(CSV_HEADER);
    let mut text = String::new();
    for (prob, (signal, records)) in probs.iter().zip(&results) {
        csv_rows(&mut csv, prob, records);
        let at = |step: usize| prob.samples.iter().position(|&s| s == step);
        let _ = writeln!(
            text,
            "== {}: {} cells, {} steps, nu = {nu:.3e} ==",
            prob.name, prob.n[0], prob.steps
        );
        let _ = write!(text, "{:<30}", "step");
        for s in &shown {
            let _ = write!(text, " {s:>10}");
        }
        let _ = writeln!(text, " {:>7} {:>12}", "growth", "final/signal");
        let _ = write!(text, "{:<30}", "density signal (rms)");
        for &s in &shown {
            let v = at(s)
                .and_then(|i| signal.get(i))
                .copied()
                .unwrap_or(f64::NAN);
            let _ = write!(text, " {v:>10.3e}");
        }
        let final_signal = signal.last().copied().unwrap_or(f64::NAN);
        let _ = writeln!(text);
        for (what, pick) in [
            ("L2 rho", (|m: &Sample| m.l2_rho) as fn(&Sample) -> f64),
            ("L2 u", |m: &Sample| m.l2_u),
            ("mass", |m: &Sample| m.mass_drift.abs()),
            ("momentum", |m: &Sample| m.max_mom_drift()),
        ] {
            for r in records {
                let _ = write!(text, "{:<30}", format!("{} {what}", r.spec.label()));
                if r.data.overflow_step.is_some() {
                    let _ = writeln!(text, " overflow");
                    continue;
                }
                for &s in &shown {
                    let v = at(s)
                        .and_then(|i| r.data.samples.get(i))
                        .map_or(f64::NAN, pick);
                    let _ = write!(text, " {v:>10.2e}");
                }
                let growth = growth_exponent(&r.data.samples, fit_from, pick)
                    .map_or("-".to_string(), |g| format!("{g:.2}"));
                let last = r.data.samples.last().map_or(f64::NAN, pick);
                let _ = writeln!(text, " {growth:>7} {:>12.2e}", last / final_signal);
            }
        }
        text.push('\n');
    }
    println!("{text}");
    write_file(&opts.out.join("long.csv"), &csv)?;
    write_file(&opts.out.join("long_summary.txt"), &text)?;
    Ok(())
}

/// `round(a b / 2^62)`, ties toward +infinity, without a range check.
#[inline(always)]
fn fx_mul(a: i64, b: i64) -> i64 {
    ((i128::from(a) * i128::from(b) + (1i128 << 61)) >> 62) as i64
}

/// [`fx_mul`] with a shift count that is not known at compile time, as in the integer kernel.
#[inline(always)]
fn fx_mul_shift(a: i64, b: i64, shift: u32) -> i64 {
    ((i128::from(a) * i128::from(b) + (1i128 << (shift - 1))) >> shift) as i64
}

/// [`fx_mul`] with the range check of the integer kernel.
#[inline(always)]
fn fx_mul_checked(a: i64, b: i64) -> i64 {
    let r = (i128::from(a) * i128::from(b) + (1i128 << 61)) >> 62;
    if r != i128::from(r as i64) {
        raise_overflow();
    }
    r as i64
}

/// Best time per operation of `f`, which performs `ops` operations per call.
fn time_per_op(ops: usize, mut f: impl FnMut()) -> f64 {
    let calls = 2000;
    (0..7)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..calls {
                f();
            }
            start.elapsed().as_secs_f64() / (calls * ops) as f64 * 1e9
        })
        .fold(f64::INFINITY, f64::min)
}

/// Time in nanoseconds of the macroscopic pass and of gradients + collision of one cell, on
/// the cells of a 16^3 Taylor-Green vortex and without the rest of the time step.
fn cell_times<S: Scheme>(scheme: &S, prob: &Problem) -> Option<(f64, f64)> {
    let cells: Vec<[S::Store; lbm_core::Q]> = prob
        .init
        .iter()
        .map(|c| scheme.encode(c))
        .collect::<Option<_>>()?;
    let n = cells.len();
    let mac: Vec<S::Mac> = cells.iter().map(|c| scheme.macros(c)).collect();
    // any six other cells serve as neighbours: only their values matter here
    let nb: Vec<[[S::Mac; 2]; 3]> = (0..n)
        .map(|i| [1, 16, 256].map(|d| [mac[(i + n - d) % n], mac[(i + d) % n]]))
        .collect();
    let best = |f: &mut dyn FnMut()| {
        (0..7)
            .map(|_| {
                let start = Instant::now();
                for _ in 0..8 {
                    f();
                }
                start.elapsed().as_secs_f64() / (8 * n) as f64 * 1e9
            })
            .fold(f64::INFINITY, f64::min)
    };
    let t_macro = best(&mut || {
        for c in black_box(&cells) {
            black_box(scheme.macros(c));
        }
    });
    let t_collide = best(&mut || {
        for (c, nb) in black_box(&cells).iter().zip(&nb) {
            black_box(scheme.collide(c, nb));
        }
    });
    Some((t_macro, t_collide))
}

/// Cost of one fp64 product and of one 64x64 -> 128-bit product with rounding shift, as a
/// throughput (independent products) and as a latency (each product feeds the next), and
/// the time of one collision without the time step around it.
pub fn mulbench(opts: &Options) -> Result<(), Box<dyn Error>> {
    const N: usize = 4096;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut uniform = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let af: Vec<f64> = (0..N).map(|_| 0.25 + 0.5 * uniform()).collect();
    let bf: Vec<f64> = (0..N).map(|_| 0.25 + 0.5 * uniform()).collect();
    // factors next to one keep the dependent chains in range
    let cf: Vec<f64> = (0..N)
        .map(|i| if i % 2 == 0 { 1.0 + 1e-7 } else { 1.0 - 1e-7 })
        .collect();
    let scale = (1u64 << 62) as f64;
    let fixed = |v: &Vec<f64>| -> Vec<i64> { v.iter().map(|x| (x * scale) as i64).collect() };
    let (ai, bi, ci) = (fixed(&af), fixed(&bf), fixed(&cf));
    let mut of = vec![0.0f64; N];
    let mut oi = vec![0i64; N];

    let mut rows: Vec<(&str, f64)> = Vec::new();
    rows.push((
        "fp64 product, independent (compiler may vectorise)",
        time_per_op(N, || {
            let (a, b) = (black_box(&af), black_box(&bf));
            for ((o, x), y) in of.iter_mut().zip(a).zip(b) {
                *o = x * y;
            }
            black_box(&mut of);
        }),
    ));
    rows.push((
        "fp64 product, dependent chain (latency)",
        time_per_op(N, || {
            let mut x = 1.0f64;
            for c in black_box(&cf) {
                x *= c;
            }
            black_box(x);
        }),
    ));
    rows.push((
        "fixed 64x64->128 product with rounding shift, independent",
        time_per_op(N, || {
            let (a, b) = (black_box(&ai), black_box(&bi));
            for ((o, &x), &y) in oi.iter_mut().zip(a).zip(b) {
                *o = fx_mul(x, y);
            }
            black_box(&mut oi);
        }),
    ));
    rows.push((
        "the same with the range check",
        time_per_op(N, || {
            let (a, b) = (black_box(&ai), black_box(&bi));
            for ((o, &x), &y) in oi.iter_mut().zip(a).zip(b) {
                *o = fx_mul_checked(x, y);
            }
            black_box(&mut oi);
        }),
    ));
    rows.push((
        "fixed product, shift count read at run time, independent",
        time_per_op(N, || {
            let (a, b) = (black_box(&ai), black_box(&bi));
            let shift = black_box(62u32);
            for ((o, &x), &y) in oi.iter_mut().zip(a).zip(b) {
                *o = fx_mul_shift(x, y, shift);
            }
            black_box(&mut oi);
        }),
    ));
    rows.push((
        "fixed product, dependent chain (latency)",
        time_per_op(N, || {
            let mut x = 1i64 << 61;
            for &c in black_box(&ci) {
                x = fx_mul(x, c);
            }
            black_box(x);
        }),
    ));
    rows.push((
        "the same with the range check",
        time_per_op(N, || {
            let mut x = 1i64 << 61;
            for &c in black_box(&ci) {
                x = fx_mul_checked(x, c);
            }
            black_box(x);
        }),
    ));
    if take_overflow() {
        return Err("the multiplication benchmark overflowed".into());
    }

    let mut text = String::from("== time of one product, single thread, best of 7 ==\n");
    let mut csv = String::from("operation,ns\n");
    for (name, ns) in rows {
        let _ = writeln!(text, "{name:<60} {ns:>7.3} ns");
        let _ = writeln!(csv, "{name},{ns:.4}");
    }

    let prob = problems::taylor_green(16, 0.05, 1);
    let par = &prob.par;
    let kernel = |recip| IntKernel::new(par, 62, 62, recip).map(AllInteger::new);
    let cells = [
        ("fp64-dev", cell_times(&Dev::<f64>::new(par), &prob)),
        ("fp64-dev-open", cell_times(&Dev::<f64>::open(par), &prob)),
        (
            "fp64-dev-closed",
            cell_times(&Dev::<f64>::closed(par), &prob),
        ),
        (
            "fp64-dev-sum",
            cell_times(&Dev::<f64>::rest_from_sum(par), &prob),
        ),
        ("fx-int(62,62)", cell_times(&kernel(Recip::Divide)?, &prob)),
        (
            "fx-int-series(62,62)",
            cell_times(&kernel(Recip::Series)?, &prob),
        ),
    ];
    text.push('\n');
    let _ = writeln!(
        text,
        "== time per cell without the time step around it, single thread, best of 7{} ==",
        if CHECKED {
            ""
        } else {
            ", integer kernel without overflow checks"
        }
    );
    let _ = writeln!(
        text,
        "{:<24} {:>12} {:>24}",
        "scheme", "macro pass", "gradients + collision"
    );
    let _ = writeln!(csv, "scheme,macro_ns,collide_ns");
    for (name, times) in cells {
        let (a, b) = times.ok_or("the initial state does not fit the format")?;
        let _ = writeln!(text, "{name:<24} {a:>9.1} ns {b:>21.1} ns");
        let _ = writeln!(csv, "{name},{a:.2},{b:.2}");
    }
    if take_overflow() {
        return Err("the collision benchmark overflowed".into());
    }
    println!("{text}");
    let name = if CHECKED {
        "mulbench"
    } else {
        "mulbench_unchecked"
    };
    write_file(&opts.out.join(format!("{name}.csv")), &csv)?;
    write_file(&opts.out.join(format!("{name}_summary.txt")), &text)?;
    Ok(())
}
