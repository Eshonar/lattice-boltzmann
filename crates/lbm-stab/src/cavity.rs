//! Lid-driven cavity on [`StabSim`]: the run loop with the steady-state test of
//! `lbm cavity`, the centreline extraction of `docs/reports/cavity.md` section 4.5 and the
//! comparison with the reference tables in `cases/reference/`.
//!
//! The cavity lies in the x-y plane. The lid is the wall on the upper y face and moves in
//! +x. The z axis is periodic (quasi-two-dimensional, one cell) or closed by walls at rest.

use std::fmt;
use std::path::Path;

use crate::collide::Col;
use crate::sim::{AxisBc, StabSim};

/// Errors of the reference tables.
#[derive(Debug)]
pub enum CavityError {
    /// The file could not be read.
    Io(std::io::Error),
    /// The file does not have the expected form.
    Parse(String),
}

impl fmt::Display for CavityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CavityError::Io(e) => write!(f, "reference table: {e}"),
            CavityError::Parse(m) => write!(f, "reference table: {m}"),
        }
    }
}

impl std::error::Error for CavityError {}

/// One centreline table for one Reynolds number: `(coordinate, value, suspect)`.
#[derive(Clone, Debug)]
pub struct Table {
    /// Rows from the upper wall to the lower wall as in the file.
    pub rows: Vec<(f64, f64, bool)>,
}

/// The two centreline tables of a reference for one Reynolds number.
#[derive(Clone, Debug)]
pub struct Reference {
    /// `u` on the vertical centreline by height.
    pub u_vertical: Table,
    /// `v` on the horizontal centreline by horizontal position.
    pub v_horizontal: Table,
}

impl Reference {
    /// Reads the tables of the Reynolds number `re` from a file in the format of
    /// `cases/reference/*.dat`.
    pub fn load(path: &Path, re: f64) -> Result<Reference, CavityError> {
        let text = std::fs::read_to_string(path).map_err(CavityError::Io)?;
        Self::parse(&text, re)
    }

    /// Parses the text of a reference file.
    pub fn parse(text: &str, re: f64) -> Result<Reference, CavityError> {
        let bad = |m: String| CavityError::Parse(m);
        let mut tables: Vec<(String, Table)> = Vec::new();
        let mut column = 0usize;
        let mut grid = 0.0;
        for raw in text.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let words: Vec<&str> = line.split_whitespace().collect();
            if words[0] == "table" {
                // table <name> grid <intervals> re <Re> <Re> ...
                if words.len() < 6 || words[2] != "grid" || words[4] != "re" {
                    return Err(bad(format!("bad table line: {line}")));
                }
                grid = words[3]
                    .parse()
                    .map_err(|_| bad(format!("bad grid: {line}")))?;
                let found = words[5..]
                    .iter()
                    .position(|w| w.parse::<f64>().is_ok_and(|v| v == re));
                column = found.ok_or_else(|| bad(format!("no column for Re = {re}")))?;
                tables.push((words[1].to_string(), Table { rows: Vec::new() }));
                continue;
            }
            let Some((_, table)) = tables.last_mut() else {
                return Err(bad(format!("data before a table line: {line}")));
            };
            let point: f64 = words[0]
                .parse()
                .map_err(|_| bad(format!("bad point number: {line}")))?;
            let cell = words
                .get(2 + column)
                .ok_or_else(|| bad(format!("short row: {line}")))?;
            let suspect = cell.ends_with('?');
            let value: f64 = cell
                .trim_end_matches('?')
                .parse()
                .map_err(|_| bad(format!("bad value: {line}")))?;
            table.rows.push(((point - 1.0) / grid, value, suspect));
        }
        let mut take = |name: &str| {
            tables
                .iter()
                .position(|(n, _)| n == name)
                .map(|k| tables.remove(k).1)
                .ok_or_else(|| CavityError::Parse(format!("no table {name}")))
        };
        Ok(Reference {
            u_vertical: take("u_vertical")?,
            v_horizontal: take("v_horizontal")?,
        })
    }
}

/// Value at `x` of the cubic through the four nodes nearest to `x` (the rule of
/// `lbm_sim::probe::interpolate`).
fn interpolate(nodes: &[f64], values: &[f64], x: f64) -> f64 {
    let points = 4.min(nodes.len());
    let upper = nodes.partition_point(|n| *n < x);
    let first = upper.saturating_sub(points / 2).min(nodes.len() - points);
    let mut sum = 0.0;
    for i in first..first + points {
        let mut weight = 1.0;
        for j in first..first + points {
            if j != i {
                weight *= (x - nodes[j]) / (nodes[i] - nodes[j]);
            }
        }
        sum += weight * values[i];
    }
    sum
}

/// Velocities on the two centrelines over the lid speed, at the cell centres.
#[derive(Clone, Debug)]
pub struct Centrelines {
    /// `u(x = 1/2, y)` by cell row.
    pub u_vertical: Vec<f64>,
    /// `v(x, y = 1/2)` by cell column.
    pub v_horizontal: Vec<f64>,
}

/// Largest and root-mean-square difference to a table over its interior points (the two
/// wall points and points marked as suspect are left out).
#[derive(Clone, Copy, Debug)]
pub struct Error {
    /// Largest difference.
    pub max: f64,
    /// Root mean square difference.
    pub rms: f64,
}

impl Centrelines {
    /// Extracts the centrelines from a cavity of `n x n` cells (`n` even, at least 4). In
    /// three dimensions the mid-plane of the span is used.
    pub fn extract(sim: &StabSim, u_lid: f64) -> Centrelines {
        let [n, ny, nz] = sim.n();
        assert!(n == ny && n >= 4 && n % 2 == 0);
        let mac = sim.macroscopic();
        let mid = |v: [f64; 4]| (9.0 * (v[1] + v[2]) - (v[0] + v[3])) / 16.0;
        let at = |x: usize, y: usize, k: usize| -> f64 {
            if nz == 1 {
                mac[sim.index(x, y, 0)][1 + k] / u_lid
            } else {
                let m = nz / 2;
                mid([m - 2, m - 1, m, m + 1].map(|z| mac[sim.index(x, y, z)][1 + k])) / u_lid
            }
        };
        let m = n / 2;
        let cols = [m - 2, m - 1, m, m + 1];
        Centrelines {
            u_vertical: (0..n).map(|y| mid(cols.map(|x| at(x, y, 0)))).collect(),
            v_horizontal: (0..n).map(|x| mid(cols.map(|y| at(x, y, 1)))).collect(),
        }
    }

    fn compare(values: &[f64], upper_wall: f64, table: &Table) -> Error {
        let n = values.len();
        let mut nodes = vec![0.0];
        let mut data = vec![0.0];
        nodes.extend((0..n).map(|i| (i as f64 + 0.5) / n as f64));
        data.extend_from_slice(values);
        nodes.push(1.0);
        data.push(upper_wall);
        let (mut max, mut sum, mut count) = (0.0f64, 0.0f64, 0usize);
        for &(x, want, suspect) in &table.rows {
            if suspect || x <= 0.0 || x >= 1.0 {
                continue;
            }
            let d = interpolate(&nodes, &data, x) - want;
            max = max.max(d.abs());
            sum += d * d;
            count += 1;
        }
        Error {
            max,
            rms: (sum / count.max(1) as f64).sqrt(),
        }
    }

    /// Differences to a reference: `(u on the vertical line, v on the horizontal line)`.
    pub fn errors(&self, reference: &Reference) -> (Error, Error) {
        (
            Self::compare(&self.u_vertical, 1.0, &reference.u_vertical),
            Self::compare(&self.v_horizontal, 0.0, &reference.v_horizontal),
        )
    }
}

/// A cavity of `n x n` cells (`n x n x n` when `three_d`), lid speed `u_lid` in lattice
/// units, fluid at rest.
pub fn cavity(n: usize, three_d: bool, u_lid: f64, col: Col) -> StabSim {
    let rest = AxisBc::Walls {
        lo: [0.0; 3],
        hi: [0.0; 3],
    };
    let lid = AxisBc::Walls {
        lo: [0.0; 3],
        hi: [u_lid, 0.0, 0.0],
    };
    let (nz, z) = if three_d {
        (n, rest)
    } else {
        (1, AxisBc::Periodic)
    };
    StabSim::new([n, n, nz], [rest, lid, z], col)
}

/// One sample of a cavity run, taken every convective time `n / u_lid`.
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    /// Time in convective times.
    pub time: f64,
    /// Largest speed over the lid speed.
    pub max_speed: f64,
    /// Largest change of a velocity component since the last sample, over the lid speed.
    pub change: f64,
    /// Sum of the density deviations.
    pub mass: f64,
}

/// Outcome of [`run`].
#[derive(Clone, Debug)]
pub struct Outcome {
    /// The samples.
    pub samples: Vec<Sample>,
    /// The convective time at which two successive changes fell below the tolerance.
    pub steady_at: Option<f64>,
    /// A value stopped being finite.
    pub diverged: bool,
}

/// Runs a cavity until it is steady (`change < tolerance` in two successive samples), until
/// `max_times` convective times have passed, or until a value is not finite.
pub fn run(sim: &mut StabSim, u_lid: f64, max_times: usize, tolerance: f64) -> Outcome {
    let n = sim.n()[0];
    let per = (n as f64 / u_lid).round() as usize;
    let mut last = sim.macroscopic();
    let mut samples = Vec::new();
    let mut calm = 0;
    for t in 1..=max_times {
        sim.run(per);
        let mac = sim.macroscopic();
        let (mut speed, mut change) = (0.0f64, 0.0f64);
        let mut finite = true;
        for (a, b) in mac.iter().zip(&last) {
            let s = (a[1] * a[1] + a[2] * a[2] + a[3] * a[3]).sqrt();
            finite &= s.is_finite();
            speed = speed.max(s);
            for k in 1..4 {
                change = change.max((a[k] - b[k]).abs());
            }
        }
        samples.push(Sample {
            time: t as f64,
            max_speed: speed / u_lid,
            change: change / u_lid,
            mass: sim.mass(),
        });
        last = mac;
        if !finite {
            return Outcome {
                samples,
                steady_at: None,
                diverged: true,
            };
        }
        calm = if change / u_lid < tolerance {
            calm + 1
        } else {
            0
        };
        if calm >= 2 {
            return Outcome {
                samples,
                steady_at: Some(t as f64),
                diverged: false,
            };
        }
    }
    Outcome {
        samples,
        steady_at: None,
        diverged: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_are_read_by_reynolds_number() {
        let text = "# comment\n\
                    table u_vertical grid 128 re 100 400\n\
                    129 1.0 1.0 1.0\n 65 0.5 -0.2 -0.1?\n 1 0.0 0.0 0.0\n\
                    table v_horizontal grid 128 re 100 400\n\
                    129 1.0 0.0 0.0\n 33 0.25 0.3 0.4\n 1 0.0 0.0 0.0\n";
        let r = Reference::parse(text, 400.0).expect("parses");
        assert_eq!(r.u_vertical.rows[1], (0.5, -0.1, true));
        assert_eq!(r.v_horizontal.rows[1], (0.25, 0.4, false));
        assert!(Reference::parse(text, 1000.0).is_err());
    }

    #[test]
    fn interpolation_reproduces_a_cubic() {
        let n = 8;
        let mut nodes = vec![0.0];
        nodes.extend((0..n).map(|i| (i as f64 + 0.5) / n as f64));
        nodes.push(1.0);
        let cubic = |x: f64| 0.3 - 1.2 * x + 2.5 * x * x - 4.0 * x * x * x;
        let values: Vec<f64> = nodes.iter().map(|x| cubic(*x)).collect();
        let worst = (0..=64)
            .map(|k| k as f64 / 64.0)
            .map(|x| (interpolate(&nodes, &values, x) - cubic(x)).abs())
            .fold(0.0, f64::max);
        println!("cubic through 4 uneven nodes: max error {worst:.2e} (limit 1e-14)");
        assert!(worst < 1e-14);
    }
}
