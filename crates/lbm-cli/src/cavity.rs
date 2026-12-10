//! The lid-driven cavity validation: centreline velocities of a finished run against
//! tabulated reference solutions.
//!
//! The cavity is recognised from the configuration: exactly one wall moves, it is the
//! wall at the upper end of its axis (the "vertical" axis) and it slides in the positive
//! direction of another axis (the "horizontal" axis). The third axis is either periodic,
//! which makes the flow two-dimensional, or closed by walls, which makes it the cubic
//! cavity. Velocities are given over the lid speed and lengths over the edge of the
//! cavity.

use std::fmt::Write as _;

use lbm_io::Config;
use lbm_io::config::{BoundaryCondition, Face};
use lbm_sim::DenseMacros;
use lbm_sim::probe::interpolate;

/// Nodes used to interpolate between cell centres: a cubic through four values.
const INTERPOLATION_POINTS: usize = 4;

/// Which axis of the domain plays which part.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CavityGeometry {
    /// Axis along which the lid moves.
    pub horizontal: usize,
    /// Axis normal to the lid; the lid is at its upper end.
    pub vertical: usize,
    /// The remaining axis.
    pub spanwise: usize,
    /// True when the spanwise axis is periodic (two-dimensional flow).
    pub two_dimensional: bool,
    /// Speed of the lid in m/s.
    pub lid_speed: f64,
}

impl CavityGeometry {
    /// Reads the roles of the axes from the walls of `config`.
    pub fn from_config(config: &Config) -> Result<CavityGeometry, String> {
        let mut lid = None;
        for face in Face::ALL {
            if let BoundaryCondition::Wall { velocity } = config.face(face)
                && velocity != [0.0; 3]
            {
                if lid.is_some() {
                    return Err("more than one wall moves: this is not a lid-driven cavity".into());
                }
                lid = Some((face, velocity));
            }
        }
        let Some((face, velocity)) = lid else {
            return Err("no wall moves: this is not a lid-driven cavity".into());
        };
        let moving: Vec<usize> = (0..3).filter(|a| velocity[*a] != 0.0).collect();
        if !face.is_max() || moving.len() != 1 || velocity[moving[0]] < 0.0 {
            return Err(format!(
                "the lid must be the upper wall of its axis and slide in the positive direction of one axis (boundary.{}.velocity = {velocity:?})",
                face.key()
            ));
        }
        let (horizontal, vertical) = (moving[0], face.axis());
        let spanwise = 3 - horizontal - vertical;
        let periodic = config.domain.periodic;
        if periodic[horizontal] || periodic[vertical] {
            return Err("the cavity must be closed by walls in the plane of the flow".into());
        }
        let size = |a: usize| config.domain.max[a] - config.domain.min[a];
        if (size(horizontal) - size(vertical)).abs() > 1e-12 * size(vertical) {
            return Err("the cavity is not square".into());
        }
        Ok(CavityGeometry {
            horizontal,
            vertical,
            spanwise,
            two_dimensional: periodic[spanwise],
            lid_speed: velocity[horizontal],
        })
    }
}

/// Velocities on the two lines through the centre of the cavity, at the cell centres.
#[derive(Clone, Debug, PartialEq)]
pub struct Centrelines {
    /// Cell-centre coordinates along a centreline, over the edge of the cavity.
    pub coordinate: Vec<f64>,
    /// Horizontal velocity on the vertical centreline over the lid speed, by height.
    pub u_vertical: Vec<f64>,
    /// Vertical velocity on the horizontal centreline over the lid speed, by horizontal
    /// position.
    pub v_horizontal: Vec<f64>,
    /// Two-dimensional case: largest difference between the spanwise layers of a
    /// centreline value, over the lid speed. Zero in three dimensions.
    pub spanwise_spread: f64,
    /// Largest spanwise velocity anywhere, over the lid speed.
    pub max_spanwise_velocity: f64,
}

/// Value on the mid-plane between cells `n/2 - 1` and `n/2` from the four cells around
/// it (the cubic through them).
fn at_centre(n: usize, value: impl Fn(usize) -> f64) -> f64 {
    let m = n / 2;
    (9.0 * (value(m - 1) + value(m)) - (value(m - 2) + value(m + 1))) / 16.0
}

impl Centrelines {
    /// Extracts the centrelines from the dense field of a finished run. `lid_velocity`
    /// is the lid speed in lattice units.
    pub fn extract(
        dense: &DenseMacros,
        geometry: &CavityGeometry,
        lid_velocity: f64,
    ) -> Result<Centrelines, String> {
        let (h, v, s) = (geometry.horizontal, geometry.vertical, geometry.spanwise);
        let n = dense.cells[h];
        if dense.cells[v] != n || n < 4 || (!geometry.two_dimensional && dense.cells[s] < 4) {
            return Err(format!("unexpected grid of {:?} cells", dense.cells));
        }
        let ns = dense.cells[s];
        // velocity component `k` at horizontal index ih, vertical index iv, spanwise index is
        let at = |ih: usize, iv: usize, is: usize, k: usize| -> f64 {
            let mut x = [0usize; 3];
            x[h] = ih;
            x[v] = iv;
            x[s] = is;
            dense.at(x[0], x[1], x[2])[1 + k] / lid_velocity
        };
        let mut spread = 0.0f64;
        // The value on the line through the middle of the span: the mean over a periodic
        // span (the flow does not depend on it), the mid-plane value between walls.
        let mut across = |ih: usize, iv: usize, k: usize| -> f64 {
            if geometry.two_dimensional {
                let mean = (0..ns).map(|is| at(ih, iv, is, k)).sum::<f64>() / ns as f64;
                for is in 0..ns {
                    spread = spread.max((at(ih, iv, is, k) - mean).abs());
                }
                mean
            } else {
                at_centre(ns, |is| at(ih, iv, is, k))
            }
        };
        let u_vertical: Vec<f64> = (0..n)
            .map(|iv| {
                let line: Vec<f64> = (n / 2 - 2..n / 2 + 2).map(|ih| across(ih, iv, h)).collect();
                at_centre(4, |i| line[i])
            })
            .collect();
        let v_horizontal: Vec<f64> = (0..n)
            .map(|ih| {
                let line: Vec<f64> = (n / 2 - 2..n / 2 + 2).map(|iv| across(ih, iv, v)).collect();
                at_centre(4, |i| line[i])
            })
            .collect();
        let max_spanwise_velocity = dense
            .values
            .iter()
            .map(|m| (m[1 + s] / lid_velocity).abs())
            .fold(0.0, f64::max);
        Ok(Centrelines {
            coordinate: (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect(),
            u_vertical,
            v_horizontal,
            spanwise_spread: spread,
            max_spanwise_velocity,
        })
    }

    /// The horizontal velocity on the vertical centreline at height `y`, interpolated
    /// between the cell centres and the two walls (the lid moves with speed 1).
    pub fn u_at(&self, y: f64) -> f64 {
        self.between_walls(&self.u_vertical, 1.0, y)
    }

    /// The vertical velocity on the horizontal centreline at position `x`.
    pub fn v_at(&self, x: f64) -> f64 {
        self.between_walls(&self.v_horizontal, 0.0, x)
    }

    fn between_walls(&self, values: &[f64], upper_wall: f64, x: f64) -> f64 {
        let mut nodes = Vec::with_capacity(values.len() + 2);
        let mut data = Vec::with_capacity(values.len() + 2);
        nodes.push(0.0);
        data.push(0.0);
        nodes.extend_from_slice(&self.coordinate);
        data.extend_from_slice(values);
        nodes.push(1.0);
        data.push(upper_wall);
        interpolate(&nodes, &data, x, INTERPOLATION_POINTS)
    }

    /// The profiles as CSV: one line per cell centre.
    pub fn to_csv(&self) -> String {
        let mut text =
            String::from("coordinate,u_on_vertical_centreline,v_on_horizontal_centreline\n");
        for i in 0..self.coordinate.len() {
            let _ = writeln!(
                text,
                "{:.9},{:.12e},{:.12e}",
                self.coordinate[i], self.u_vertical[i], self.v_horizontal[i]
            );
        }
        text
    }
}

/// One value of a reference table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tabulated {
    pub value: f64,
    /// Marked in the file as a suspected misprint of the source.
    pub suspect: bool,
}

/// One tabulated profile of a reference solution.
#[derive(Clone, Debug, PartialEq)]
pub struct ReferenceTable {
    /// Reynolds numbers of the value columns.
    pub reynolds: Vec<f64>,
    /// Coordinate and one value per Reynolds number.
    pub rows: Vec<(f64, Vec<Tabulated>)>,
}

/// A reference solution: `u` on the vertical and `v` on the horizontal centreline.
#[derive(Clone, Debug, PartialEq)]
pub struct Reference {
    pub u_vertical: ReferenceTable,
    pub v_horizontal: ReferenceTable,
}

impl Reference {
    /// Parses a reference file. Lines starting with `#` are comments. A table starts with
    ///
    /// ```text
    /// table <u_vertical|v_horizontal> grid <intervals> re <Re> <Re> ...
    /// ```
    ///
    /// and each of its rows holds the number of the grid point (counted from 1 at
    /// coordinate 0), the coordinate as printed in the source, and one value per Reynolds
    /// number. The coordinate used is `(point - 1) / intervals`, which is exact where the
    /// printed one is rounded; a row whose printed coordinate differs from it by more
    /// than the rounding of four decimals is an error. A value followed by `?` is a
    /// suspected misprint of the source.
    pub fn parse(text: &str) -> Result<Reference, String> {
        let mut tables: Vec<(String, f64, ReferenceTable)> = Vec::new();
        for (number, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let fail = |what: &str| format!("line {}: {what}", number + 1);
            let words: Vec<&str> = line.split_whitespace().collect();
            if words[0] == "table" {
                if words.len() < 6 || words[2] != "grid" || words[4] != "re" {
                    return Err(fail("expected `table <name> grid <intervals> re <Re> ...`"));
                }
                let intervals: f64 = words[3].parse().map_err(|_| fail("bad grid size"))?;
                let reynolds = words[5..]
                    .iter()
                    .map(|w| w.parse::<f64>().map_err(|_| fail("bad Reynolds number")))
                    .collect::<Result<Vec<f64>, String>>()?;
                tables.push((
                    words[1].to_string(),
                    intervals,
                    ReferenceTable {
                        reynolds,
                        rows: Vec::new(),
                    },
                ));
                continue;
            }
            let Some((_, intervals, table)) = tables.last_mut() else {
                return Err(fail("a row before the first table"));
            };
            if words.len() != 2 + table.reynolds.len() {
                return Err(fail("wrong number of columns"));
            }
            let number = |w: &str| w.parse::<f64>().map_err(|_| fail("not a number"));
            let (point, printed) = (number(words[0])?, number(words[1])?);
            let coordinate = (point - 1.0) / *intervals;
            if (coordinate - printed).abs() > 0.5e-4 + 1e-12 {
                return Err(fail(&format!(
                    "grid point {point} is at {coordinate}, the printed coordinate is {printed}"
                )));
            }
            let values = words[2..]
                .iter()
                .map(|w| {
                    Ok(Tabulated {
                        value: number(w.trim_end_matches('?'))?,
                        suspect: w.ends_with('?'),
                    })
                })
                .collect::<Result<Vec<Tabulated>, String>>()?;
            table.rows.push((coordinate, values));
        }
        let mut take = |name: &str| {
            tables
                .iter()
                .position(|t| t.0 == name)
                .map(|i| tables.remove(i).2)
                .ok_or_else(|| format!("no table `{name}`"))
        };
        Ok(Reference {
            u_vertical: take("u_vertical")?,
            v_horizontal: take("v_horizontal")?,
        })
    }
}

impl ReferenceTable {
    /// Column of the Reynolds number `re`, if the table has it.
    pub fn column(&self, re: f64) -> Option<usize> {
        self.reynolds
            .iter()
            .position(|r| (r - re).abs() <= 1e-9 * re.abs())
    }
}

/// One point of a comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComparedPoint {
    pub coordinate: f64,
    pub reference: f64,
    pub computed: f64,
    /// The reference value is a suspected misprint.
    pub suspect: bool,
}

/// Largest and root-mean-square difference over a set of points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErrorNorms {
    pub points: usize,
    pub max: f64,
    pub rms: f64,
}

impl ErrorNorms {
    fn of(differences: &[f64]) -> ErrorNorms {
        ErrorNorms {
            points: differences.len(),
            max: differences.iter().fold(0.0f64, |m, d| m.max(d.abs())),
            rms: (differences.iter().map(|d| d * d).sum::<f64>() / differences.len().max(1) as f64)
                .sqrt(),
        }
    }
}

/// A computed profile next to a reference column.
#[derive(Clone, Debug, PartialEq)]
pub struct Comparison {
    pub rows: Vec<ComparedPoint>,
    /// Over the points inside the cavity. The two end points are wall values and agree
    /// by construction.
    pub all: ErrorNorms,
    /// The same without the points marked as suspected misprints.
    pub trusted: ErrorNorms,
}

impl Comparison {
    /// Evaluates `computed` at the coordinates of column `column` of `table`.
    pub fn new(table: &ReferenceTable, column: usize, computed: impl Fn(f64) -> f64) -> Comparison {
        let rows: Vec<ComparedPoint> = table
            .rows
            .iter()
            .map(|(x, values)| ComparedPoint {
                coordinate: *x,
                reference: values[column].value,
                computed: computed(*x),
                suspect: values[column].suspect,
            })
            .collect();
        let inner = |with_suspects: bool| -> Vec<f64> {
            rows.iter()
                .filter(|r| r.coordinate > 0.0 && r.coordinate < 1.0)
                .filter(|r| with_suspects || !r.suspect)
                .map(|r| r.computed - r.reference)
                .collect()
        };
        Comparison {
            all: ErrorNorms::of(&inner(true)),
            trusted: ErrorNorms::of(&inner(false)),
            rows,
        }
    }

    /// The comparison as a text table.
    pub fn to_text(&self, coordinate: &str, value: &str) -> String {
        let mut text = format!(
            "  {coordinate:>8}  {:>11}  {:>11}  {:>11}\n",
            format!("{value} ref"),
            format!("{value} lbm"),
            "difference"
        );
        for row in &self.rows {
            let _ = writeln!(
                text,
                "  {:>8.5}  {:>11.6}  {:>11.6}  {:>+11.6}{}",
                row.coordinate,
                row.reference,
                row.computed,
                row.computed - row.reference,
                if row.suspect {
                    "  ? suspected misprint of the reference"
                } else {
                    ""
                }
            );
        }
        let _ = writeln!(
            text,
            "  inside the cavity ({} points): max |difference| = {:.5}, rms = {:.5}",
            self.all.points, self.all.max, self.all.rms
        );
        if self.trusted.points != self.all.points {
            let _ = writeln!(
                text,
                "  without the suspected misprint ({} points): max |difference| = {:.5}, rms = {:.5}",
                self.trusted.points, self.trusted.max, self.trusted.rms
            );
        }
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_file_parses_and_checks_coordinates() {
        let text = "# comment\n\
                    table u_vertical grid 128 re 100 400\n\
                    129 1.0000 1.0 1.0\n\
                    126 0.9766 0.84123 0.75837  # trailing comment\n\
                    1 0.0000 0.0 0.0\n\
                    table v_horizontal grid 128 re 100\n\
                    65 0.5000 0.05454\n";
        let reference = Reference::parse(text).unwrap();
        assert_eq!(reference.u_vertical.rows.len(), 3);
        assert_eq!(reference.u_vertical.rows[1].0, 125.0 / 128.0);
        assert_eq!(reference.u_vertical.column(400.0), Some(1));
        assert_eq!(reference.u_vertical.column(1000.0), None);
        let plain = |value| Tabulated {
            value,
            suspect: false,
        };
        assert_eq!(reference.v_horizontal.rows[0], (0.5, vec![plain(0.05454)]));
        // a suspected misprint keeps its value and is left out of the trusted norms
        let marked = Reference::parse(&text.replace("0.84123", "0.84123?")).unwrap();
        assert!(marked.u_vertical.rows[1].1[0].suspect);
        assert_eq!(marked.u_vertical.rows[1].1[0].value, 0.84123);
        let comparison = Comparison::new(&marked.u_vertical, 0, |y| y);
        assert_eq!((comparison.all.points, comparison.trusted.points), (1, 0));
        assert!((comparison.all.max - (0.84123 - 125.0 / 128.0f64).abs()).abs() < 1e-15);
        // a grid point that does not match its printed coordinate is refused
        let bad = text.replace("126 0.9766", "125 0.9766");
        assert!(Reference::parse(&bad).unwrap_err().contains("line 4"));
        assert!(Reference::parse("table u_vertical grid 128 re 100\n").is_err());
    }

    #[test]
    fn centrelines_of_a_known_field_are_exact() {
        // u = z^2 (2 x - 1 + x^2), w = x (1 - x) (z - 0.5) + z: cubic or lower along every
        // line used, so the four-point formulas reproduce it.
        let n = 8;
        let lid = 0.05;
        let geometry = CavityGeometry {
            horizontal: 0,
            vertical: 2,
            spanwise: 1,
            two_dimensional: true,
            lid_speed: 1.0,
        };
        let u = |x: f64, z: f64| z * z * (2.0 * x - 1.0 + x * x);
        let w = |x: f64, z: f64| x * (1.0 - x) * (z - 0.5) + z;
        let mut dense = DenseMacros {
            cells: [n, 4, n],
            values: vec![[0.0; 4]; n * 4 * n],
        };
        for k in 0..n {
            for j in 0..4 {
                for i in 0..n {
                    let (x, z) = ((i as f64 + 0.5) / n as f64, (k as f64 + 0.5) / n as f64);
                    dense.values[i + n * (j + 4 * k)] = [0.0, lid * u(x, z), 0.0, lid * w(x, z)];
                }
            }
        }
        let lines = Centrelines::extract(&dense, &geometry, lid).unwrap();
        let mut worst = 0.0f64;
        for i in 0..n {
            let c = lines.coordinate[i];
            worst = worst
                .max((lines.u_vertical[i] - u(0.5, c)).abs())
                .max((lines.v_horizontal[i] - w(c, 0.5)).abs());
        }
        let tolerance = 1e-14;
        println!(
            "centreline extraction of a cubic field: max error {worst:.2e} (tolerance {tolerance:e})"
        );
        assert!(worst < tolerance);
        assert_eq!(lines.spanwise_spread, 0.0);
        assert_eq!(lines.max_spanwise_velocity, 0.0);
    }
}
