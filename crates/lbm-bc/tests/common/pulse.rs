//! Reflection of a compact pressure pulse from layers on several faces at once.
//!
//! The pulse starts at a point and spreads in every direction, so it meets the faces at all
//! angles, and it meets the edges and corners where two or three layers overlap. As in
//! [`super::reflect`], a reference box that continues far beyond the faces runs alongside
//! from the same state; the difference of the two density fields in the cells in front of
//! the layers is what the layers sent back.

use lbm_bc::{BoxSim, Condition, Face, Layer, PmlOptions, Prescribed, Source, SpongeMode};
use rayon::prelude::*;

use super::{CS, params};

/// The box in front of the layers and the pulse.
#[derive(Clone, Copy, Debug)]
pub struct Setup {
    /// 2 or 3. In two dimensions the box is one cell thick and periodic in z.
    pub dims: usize,
    /// Cells in front of the layers along each axis.
    pub interior: [usize; 3],
    /// `true`: the lower face of the axis is open with a layer like the upper one.
    /// `false`: it is a mirror plane, and the box is one half of a symmetric problem.
    pub open_lower: [bool; 3],
    /// Mean-flow Mach number along each axis. It must be zero across a mirror plane.
    pub mach: [f64; 3],
    /// Centre of the pulse, in cells from the lower end of the interior (cell centres at
    /// whole numbers). `-0.5` puts it on a mirror plane.
    pub source: [f64; 3],
    /// Width `b` of the pulse `(1 - r^2 / (d b^2)) exp(-r^2 / (2 b^2))` in cells. Its
    /// spectrum peaks at the wavelength `4.44 b`.
    pub width: f64,
    /// Peak density amplitude.
    pub amp: f64,
    pub steps: usize,
    pub nu: f64,
}

/// What the layer does.
#[derive(Clone, Copy, Debug)]
pub enum LayerKind {
    /// The layer that pulls density and velocity alike.
    Plain,
    /// The matched layer.
    Matched(PmlOptions),
}

/// One layer design, put on every open face.
#[derive(Clone, Copy, Debug)]
pub struct Design {
    pub thickness: usize,
    pub sigma_max: f64,
    pub kind: LayerKind,
}

/// What came back.
#[derive(Clone, Copy, Debug)]
pub struct Echo {
    /// Largest density difference to the reference in the interior, divided by the largest
    /// density deviation the pulse had on the surface where the layers begin.
    pub overall: f64,
    /// For the cells on that surface whose line to the source makes an angle of 0 to 30, 30
    /// to 60, 60 to 75 and 75 to 90 degrees with the normal of the face: the largest ratio
    /// of the density difference in the cell to the largest density deviation of the pulse
    /// in the same cell. `NAN` when no cell falls into the range.
    pub by_angle: [f64; 4],
    /// The `overall` measure over the last eighth of the run only.
    pub late: f64,
    /// `true` when a value stopped being finite.
    pub blew_up: bool,
}

impl Setup {
    fn u0(&self) -> [f64; 3] {
        self.mach.map(|m| m * CS)
    }

    fn state(&self, pos: [f64; 3]) -> (f64, [f64; 3]) {
        let b2 = self.width * self.width;
        let r2: f64 = (0..self.dims)
            .map(|a| (pos[a] - self.source[a]).powi(2))
            .sum();
        let shape = (1.0 - r2 / (self.dims as f64 * b2)) * (-r2 / (2.0 * b2)).exp();
        (1.0 + self.amp * shape, self.u0())
    }

    /// A box with `lower` and `upper` extra cells beyond the interior on the open faces.
    fn build(&self, extra: usize) -> (BoxSim, [usize; 3]) {
        let u0 = self.u0();
        let mut n = [1; 3];
        let mut lo = [0; 3];
        let mut cond: [Condition; 6] = std::array::from_fn(|_| Condition::Periodic);
        let open = || Condition::FarField(Source::constant(Prescribed::state(0.0, u0)));
        for a in 0..self.dims {
            lo[a] = if self.open_lower[a] { extra } else { 0 };
            n[a] = lo[a] + self.interior[a] + extra;
            cond[2 * a] = if self.open_lower[a] {
                open()
            } else {
                Condition::Symmetry
            };
            cond[2 * a + 1] = open();
        }
        let mut sim = BoxSim::new(n, cond, params(self.nu)).expect("box");
        sim.set_equilibrium(|x, y, z| {
            self.state([
                x as f64 - lo[0] as f64,
                y as f64 - lo[1] as f64,
                z as f64 - lo[2] as f64,
            ])
        });
        (sim, lo)
    }

    /// The faces that carry a layer.
    pub fn open_faces(&self) -> Vec<Face> {
        let mut faces = Vec::new();
        for (a, &open) in self.open_lower.iter().enumerate().take(self.dims) {
            if open {
                faces.push(Face::ALL[2 * a]);
            }
            faces.push(Face::ALL[2 * a + 1]);
        }
        faces
    }

    /// The test box of one design.
    pub fn test_box(&self, design: &Design) -> (BoxSim, [usize; 3]) {
        let (mut sim, lo) = self.build(design.thickness);
        let layers: Vec<Layer> = self
            .open_faces()
            .into_iter()
            .map(|f| Layer::new(f, design.thickness as f64, design.sigma_max))
            .collect();
        let target = Source::constant(Prescribed::state(0.0, self.u0()));
        match design.kind {
            LayerKind::Plain => sim.set_sponge(&layers, target, SpongeMode::Both),
            LayerKind::Matched(options) => sim.set_pml(&layers, target, options),
        }
        .expect("layer");
        (sim, lo)
    }

    /// Cells the reference box needs beyond the interior so that nothing returns from its
    /// faces during the run.
    fn extension(&self) -> usize {
        let fastest = CS * (1.0 + self.mach.iter().fold(0.0f64, |m, v| m.max(v.abs())));
        (0.5 * self.steps as f64 * fastest).ceil() as usize + 8
    }

    /// Interior cells, and for those on the surface where a layer begins the angle (in
    /// degrees) between the line to the source and the normal of that face.
    fn cells(&self) -> Vec<([usize; 3], Option<f64>)> {
        let n = self.interior;
        let mut out = Vec::with_capacity(n[0] * n[1] * n[2]);
        for z in 0..n[2] {
            for y in 0..n[1] {
                for x in 0..n[0] {
                    let p = [x, y, z];
                    let mut angle: Option<f64> = None;
                    for a in 0..self.dims {
                        let upper = p[a] + 1 == n[a];
                        let lower = p[a] == 0 && self.open_lower[a];
                        if !(upper || lower) {
                            continue;
                        }
                        let d: Vec<f64> = (0..self.dims)
                            .map(|k| p[k] as f64 - self.source[k])
                            .collect();
                        let r = d.iter().map(|v| v * v).sum::<f64>().sqrt();
                        let theta = (d[a].abs() / r).clamp(0.0, 1.0).acos().to_degrees();
                        angle = Some(angle.map_or(theta, |t| t.min(theta)));
                    }
                    out.push((p, angle));
                }
            }
        }
        out
    }
}

fn density(sim: &BoxSim, lo: [usize; 3], cells: &[([usize; 3], Option<f64>)]) -> Vec<f64> {
    let f = sim.populations();
    cells
        .iter()
        .map(|(p, _)| {
            f[sim.index(p[0] + lo[0], p[1] + lo[1], p[2] + lo[2])]
                .iter()
                .sum()
        })
        .collect()
}

/// Runs the designs next to the reference box and returns what each sent back.
pub fn measure(setup: &Setup, designs: &[Design]) -> Vec<Echo> {
    let (mut reference, ref_lo) = setup.build(setup.extension());
    let mut boxes: Vec<(BoxSim, [usize; 3])> = designs
        .iter()
        .map(|d| {
            let (mut sim, lo) = setup.test_box(d);
            sim.set_parallel(false);
            (sim, lo)
        })
        .collect();
    let cells = setup.cells();
    let surface: Vec<usize> = (0..cells.len()).filter(|&i| cells[i].1.is_some()).collect();
    let late_from = setup.steps - setup.steps / 8;
    // Per design: largest difference overall, in the late part, and per surface cell.
    let mut worst: Vec<(f64, f64, Vec<f64>, bool)> =
        vec![(0.0, 0.0, vec![0.0; surface.len()], false); designs.len()];
    let mut incident = vec![0.0f64; surface.len()];
    for step in 1..=setup.steps {
        rayon::join(
            || reference.step(),
            || boxes.par_iter_mut().for_each(|(sim, _)| sim.step()),
        );
        if step % 2 != 0 {
            continue;
        }
        let want = density(&reference, ref_lo, &cells);
        for (k, &i) in surface.iter().enumerate() {
            incident[k] = incident[k].max(want[i].abs());
        }
        worst.par_iter_mut().zip(&boxes).for_each(|(w, (sim, lo))| {
            let got = density(sim, *lo, &cells);
            let mut largest = 0.0f64;
            for (g, r) in got.iter().zip(&want) {
                if !g.is_finite() {
                    w.3 = true;
                }
                largest = largest.max((g - r).abs());
            }
            w.0 = w.0.max(largest);
            if step > late_from {
                w.1 = w.1.max(largest);
            }
            for (k, &i) in surface.iter().enumerate() {
                w.2[k] = w.2[k].max((got[i] - want[i]).abs());
            }
        });
    }
    let peak = incident.iter().fold(0.0f64, |m, v| m.max(*v));
    worst
        .into_iter()
        .map(|(overall, late, local, blew_up)| {
            let mut by_angle = [f64::NAN; 4];
            for (k, &i) in surface.iter().enumerate() {
                let theta = cells[i].1.unwrap_or(0.0);
                let bin = match theta {
                    t if t < 30.0 => 0,
                    t if t < 60.0 => 1,
                    t if t < 75.0 => 2,
                    _ => 3,
                };
                let ratio = local[k] / incident[k];
                if by_angle[bin].is_nan() || ratio > by_angle[bin] {
                    by_angle[bin] = ratio;
                }
            }
            Echo {
                overall: overall / peak,
                by_angle,
                late: late / peak,
                blew_up,
            }
        })
        .collect()
}

/// Runs one design alone for a long time and returns, for each of `samples` equal parts of
/// the run, the largest density deviation and the largest deviation of the velocity from
/// the mean flow over the whole box, layers included.
pub fn long_run(setup: &Setup, design: &Design, samples: usize) -> Vec<(f64, f64)> {
    let (mut sim, _) = setup.test_box(design);
    sim.set_parallel(false);
    let u0 = setup.u0();
    let part = setup.steps / samples;
    (0..samples)
        .map(|_| {
            sim.run(part);
            super::deviation_from(&sim, 0.0, u0)
        })
        .collect()
}
