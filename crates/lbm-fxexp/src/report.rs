//! CSV files and summary tables.

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

use crate::run::{Problem, RunData, Sample, Spec};

/// One scheme's run on one problem.
pub struct Record {
    pub spec: Spec,
    pub data: RunData,
}

impl Record {
    fn last(&self) -> Option<&Sample> {
        if self.data.overflow_step.is_some() {
            None
        } else {
            self.data.samples.last()
        }
    }
}

/// Exponent `p` of `error ~ step^p` from a least-squares fit over the samples at
/// `step >= from_step`.
pub fn growth_exponent(
    samples: &[Sample],
    from_step: usize,
    pick: impl Fn(&Sample) -> f64,
) -> Option<f64> {
    let pts: Vec<(f64, f64)> = samples
        .iter()
        .filter(|s| s.step >= from_step && pick(s) > 0.0)
        .map(|s| ((s.step as f64).ln(), pick(s).ln()))
        .collect();
    if pts.len() < 3 {
        return None;
    }
    let n = pts.len() as f64;
    let (mx, my) = (
        pts.iter().map(|p| p.0).sum::<f64>() / n,
        pts.iter().map(|p| p.1).sum::<f64>() / n,
    );
    let sxx: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
    let sxy: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    Some(sxy / sxx)
}

fn opt(v: Option<u32>) -> String {
    v.map_or(String::new(), |b| b.to_string())
}

/// Appends the samples of all records to a CSV table.
pub fn csv_rows(out: &mut String, prob: &Problem, records: &[Record]) {
    for r in records {
        let (s, w) = r.spec.bits();
        let head = format!("{},{},{},{}", prob.name, r.spec.mode(), opt(s), opt(w));
        let overflow = r
            .data
            .overflow_step
            .map_or(String::new(), |v| v.to_string());
        if r.data.samples.is_empty() {
            let _ = writeln!(out, "{head},,,,,,,,,,{overflow}");
        }
        for m in &r.data.samples {
            let _ = writeln!(
                out,
                "{head},{},{:e},{:e},{:e},{:e},{:e},{:e},{:e},{:e},{overflow}",
                m.step,
                m.l2_rho,
                m.max_rho,
                m.l2_u,
                m.max_u,
                m.mass_drift,
                m.mom_drift[0],
                m.mom_drift[1],
                m.mom_drift[2]
            );
        }
    }
}

pub const CSV_HEADER: &str = "problem,mode,store_bits,work_bits,step,l2_rho,max_rho,l2_u,max_u,\
                              mass_drift,mom_drift_x,mom_drift_y,mom_drift_z,overflow_step\n";

/// Writes a text file, creating its directory.
pub fn write_file(path: &Path, text: &str) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    fs::write(path, text)
}

fn sci(v: f64) -> String {
    if v.is_nan() {
        "-".into()
    } else {
        format!("{v:.2e}")
    }
}

/// Smallest number of stored bits from which every run of `mode` (without overflow) has a
/// smaller density and velocity error than `reference`.
fn crossover(records: &[Record], mode: &str, work: Option<u32>, reference: &Sample) -> Option<u32> {
    let mut runs: Vec<(u32, bool)> = records
        .iter()
        .filter(|r| r.spec.mode() == mode && (work.is_none() || r.spec.bits().1 == work))
        .filter_map(|r| {
            let s = r.spec.bits().0?;
            let m = r.last()?;
            Some((s, m.l2_rho < reference.l2_rho && m.l2_u < reference.l2_u))
        })
        .collect();
    runs.sort();
    let mut first = None;
    for (s, better) in runs {
        if !better {
            first = None;
        } else if first.is_none() {
            first = Some(s);
        }
    }
    first
}

/// Table of the final errors of every scheme on one problem.
pub fn summary(prob: &Problem, records: &[Record]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "== {}: box {}x{}x{}, {} steps, signal {:.1e} ==",
        prob.name, prob.n[0], prob.n[1], prob.n[2], prob.steps, prob.signal
    );
    let find = |spec: Spec| {
        records
            .iter()
            .find(|r| r.spec == spec)
            .and_then(Record::last)
            .copied()
    };
    let dev = find(Spec::F64Dev);
    let full = find(Spec::F64Full);
    let _ = writeln!(
        out,
        "{:<22} {:>9} {:>9} {:>9} {:>9} {:>6} {:>10} {:>10}  note",
        "scheme", "L2 rho", "L2 u", "rho/dev", "u/dev", "growth", "mass drift", "mom drift"
    );
    for r in records {
        let label = r.spec.label();
        let Some(m) = r.last() else {
            let step = r.data.overflow_step.unwrap_or(0);
            let _ = writeln!(
                out,
                "{label:<22} {:>71}",
                format!("overflow at step {step}")
            );
            continue;
        };
        let ratio = |v: f64, d: Option<f64>| match d {
            Some(d) if d > 0.0 && !v.is_nan() => format!("{:.2e}", v / d),
            _ => "-".into(),
        };
        let growth = growth_exponent(&r.data.samples, prob.steps / 16, |s| s.l2_u)
            .map_or("-".into(), |g| format!("{g:.2}"));
        let _ = writeln!(
            out,
            "{label:<22} {:>9} {:>9} {:>9} {:>9} {:>6} {:>10} {:>10}",
            sci(m.l2_rho),
            sci(m.l2_u),
            ratio(m.l2_rho, dev.map(|d| d.l2_rho)),
            ratio(m.l2_u, dev.map(|d| d.l2_u)),
            growth,
            format!("{:+.2e}", m.mass_drift),
            format!("{:.2e}", m.max_mom_drift()),
        );
    }
    let open = find(Spec::F64DevOpen);
    if let (Some(dev), Some(full), Some(open)) = (dev, full, open)
        && !dev.l2_rho.is_nan()
    {
        let _ = writeln!(
            out,
            "smallest stored bits from which a mode beats fp64 in both density and velocity:"
        );
        for (mode, work) in [
            ("fx-store", None),
            ("fx-delta", None),
            ("fx-delta-cons", None),
            ("fx-int-naive", None),
            ("fx-int", Some(62)),
        ] {
            let show = |v: Option<u32>| v.map_or("never".to_string(), |b| b.to_string());
            let _ = writeln!(
                out,
                "  {mode:<14} vs fp64-full: {:<6} vs fp64-dev: {:<6} vs fp64-dev-open: {}",
                show(crossover(records, mode, work, &full)),
                show(crossover(records, mode, work, &dev)),
                show(crossover(records, mode, work, &open))
            );
        }
    }
    out
}

/// One row per scheme and one column per problem: the final value of `pick` divided by the
/// problem's signal size.
pub fn matrix(
    title: &str,
    runs: &[(Problem, Vec<Record>)],
    pick: impl Fn(&Sample) -> f64,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "== {title} ==");
    let _ = write!(out, "{:<22}", "scheme");
    for (prob, _) in runs {
        let _ = write!(out, " {:>20}", prob.name);
    }
    let _ = writeln!(out);
    let Some((_, first)) = runs.first() else {
        return out;
    };
    for (row, r) in first.iter().enumerate() {
        let _ = write!(out, "{:<22}", r.spec.label());
        for (prob, records) in runs {
            let cell = match records[row].last() {
                Some(m) => sci(pick(m) / prob.signal),
                None => "overflow".into(),
            };
            let _ = write!(out, " {cell:>20}");
        }
        let _ = writeln!(out);
    }
    out
}
