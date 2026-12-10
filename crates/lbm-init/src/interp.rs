//! From scattered source points to the cell centres of a target.
//!
//! Each fluid cell is handled on its own, from the source points near it, so the work is
//! spread over threads and the result does not depend on how many there are.
//!
//! * A cell that holds many source points takes their average: a linear fit over the
//!   points inside the cell, evaluated at its centre, of the conserved quantities.
//! * Otherwise a quadratic is fitted to the nearest points with weights that fall to
//!   nearly zero at the farthest of them (moving least squares).
//! * A cell with no source point near enough takes the weighted mean of its nearest
//!   points, and, when the source is declared partial, is blended into the reference state.

use rayon::prelude::*;

use crate::conditions::Source;
use crate::error::InitError;
use crate::kdtree::{Images, KdTree, Neighbor};
use crate::mls::{Fit, basis_len, wendland};
use crate::target::Target;

/// Neighbours used to estimate the spacing of the source points around each of them.
const SPACING_NEIGHBORS: usize = 8;

/// Support radius of the weights over the distance of the farthest neighbour of a fit.
/// With 1 the farthest neighbour would weigh nothing, and with it every point at the same
/// distance: on a source that is a regular grid that is a whole shell of points, and the
/// few points left do not determine a quadratic.
const SUPPORT_FACTOR: f64 = 1.1;

/// What to do where the source does not reach.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blend {
    /// Reference state `[drho, u_x, u_y, u_z]` in lattice units.
    pub reference: [f64; 4],
    /// Reference temperature, used when the source has a temperature column.
    pub reference_temperature: f64,
    /// Width in metres over which the source values go over into the reference state,
    /// measured outwards from where the source stops covering the target.
    pub width: f64,
}

/// Options of the interpolation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterpOptions {
    /// Source points per fit. The weights fall with the distance and reach zero at 1.1
    /// times the distance of the farthest.
    pub neighbors: usize,
    /// Highest degree of the fitted polynomial: 0, 1 or 2.
    pub degree: u8,
    /// A cell that holds at least this many source points, standing as close as that many
    /// points filling the cell would, takes their average instead of the fit to the nearest
    /// points.
    pub average_min_points: usize,
    /// A cell counts as covered by the source when its nearest source point is no farther
    /// than this factor times the local spacing of the source points.
    pub cover_factor: f64,
    /// When set, replaces the rule of `cover_factor`: a cell is covered when its nearest
    /// source point is no farther than this distance in metres.
    pub cover_distance: Option<f64>,
    /// A cell whose nearest source point is closer than this fraction of the local spacing
    /// takes the value of that point unchanged, so reading a solution back on its own grid
    /// reproduces it.
    pub snap_fraction: f64,
    /// Period of the source along each axis in metres, if it repeats.
    pub periodic: [Option<f64>; 3],
    /// Reference state for a source that covers only part of the target. Without it,
    /// uncovered cells keep the weighted mean of their nearest source points.
    pub blend: Option<Blend>,
}

impl Default for InterpOptions {
    fn default() -> Self {
        InterpOptions {
            neighbors: 32,
            degree: 2,
            average_min_points: 8,
            cover_factor: 2.0,
            cover_distance: None,
            snap_fraction: 1e-6,
            periodic: [None; 3],
            blend: None,
        }
    }
}

/// How the value of a target cell was obtained.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum How {
    /// Not a fluid cell: nothing was interpolated.
    NotFluid = 0,
    /// Value of a coincident source point.
    Copied = 1,
    /// Polynomial fit to the nearest source points.
    Fitted = 2,
    /// Average over the source points inside the cell.
    Averaged = 3,
    /// No source point near enough: weighted mean of the nearest points.
    Filled = 4,
    /// No source point near enough: mixture of that mean and the reference state.
    Blended = 5,
    /// Beyond the blend width: the reference state.
    Reference = 6,
}

/// Counts of [`How`] over the target, plus the cells whose fit lost basis functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Counts {
    /// Cells that are not fluid.
    pub not_fluid: usize,
    /// Cells that took the value of a coincident source point.
    pub copied: usize,
    /// Cells from a polynomial fit.
    pub fitted: usize,
    /// Cells from an average over the points inside the cell.
    pub averaged: usize,
    /// Cells filled from the nearest points because no source point was near enough.
    pub filled: usize,
    /// Cells mixed with the reference state.
    pub blended: usize,
    /// Cells set to the reference state.
    pub reference: usize,
    /// Fitted or averaged cells whose points did not determine the full polynomial.
    pub reduced: usize,
}

/// Result of [`SourceIndex::interpolate`].
#[derive(Clone, Debug)]
pub struct Interpolated {
    /// `[drho, u_x, u_y, u_z]` per target cell in lattice units; zero for cells that are
    /// not fluid.
    pub mac: Vec<[f64; 4]>,
    /// Temperature per cell when the source has one.
    pub temperature: Option<Vec<f64>>,
    /// Eddy viscosity per cell when the source has one.
    pub nu_t: Option<Vec<f64>>,
    /// How each cell got its value.
    pub how: Vec<How>,
    /// True where the fit lost basis functions.
    pub reduced: Vec<bool>,
    /// Totals of `how` and `reduced`.
    pub counts: Counts,
}

/// The search structure over a source.
pub struct SourceIndex<'a> {
    source: &'a Source,
    tree: KdTree,
    images: Images,
    /// Local spacing of the source points around each point, in metres.
    spacing: Vec<f64>,
}

/// Scratch storage of one worker thread.
#[derive(Default)]
struct Scratch {
    near: Vec<Neighbor>,
    inside: Vec<Neighbor>,
    fit: Fit,
}

/// Value columns of one target cell: `[drho, u, temperature, nu_t]`.
type Row = [f64; 6];

impl<'a> SourceIndex<'a> {
    /// Builds the tree and measures the local spacing of the source points.
    pub fn build(source: &'a Source, periodic: [Option<f64>; 3]) -> Result<Self, InitError> {
        if source.is_empty() {
            return Err(InitError::BadSource("no points".to_string()));
        }
        let n = source.len();
        let lengths = [
            ("drho", source.drho.len()),
            ("u", source.u.len()),
            (
                "temperature",
                source.temperature.as_ref().map_or(n, Vec::len),
            ),
            ("nu_t", source.nu_t.as_ref().map_or(n, Vec::len)),
            ("volume", source.volume.as_ref().map_or(n, Vec::len)),
        ];
        for (name, len) in lengths {
            if len != n {
                return Err(InitError::BadSource(format!(
                    "{len} values of {name} for {n} points"
                )));
            }
        }
        for (a, p) in periodic.iter().enumerate() {
            if let Some(len) = p
                && !(len.is_finite() && *len > 0.0)
            {
                return Err(InitError::BadOption(format!(
                    "period {len} along axis {a} is not a positive number"
                )));
            }
        }
        let tree = KdTree::build(&source.points);
        let images = Images::new(periodic);
        // Radius of the sphere that holds SPACING_NEIGHBORS points (the point itself
        // included), turned into the edge of a cube of the volume per point.
        let to_edge = (4.0 * std::f64::consts::PI / (3.0 * SPACING_NEIGHBORS as f64)).cbrt();
        let spacing = source
            .points
            .par_iter()
            .map_init(Vec::new, |near, p| {
                tree.nearest(p, SPACING_NEIGHBORS, &images, near);
                near.last().map_or(0.0, |n| n.dist2.sqrt() * to_edge)
            })
            .collect();
        Ok(SourceIndex {
            source,
            tree,
            images,
            spacing,
        })
    }

    /// The source this index was built from.
    pub fn source(&self) -> &Source {
        self.source
    }

    /// Estimated spacing of the source points around point `i`, in metres.
    pub fn spacing(&self, i: usize) -> f64 {
        self.spacing[i]
    }

    fn columns(&self) -> usize {
        4 + usize::from(self.source.temperature.is_some()) + usize::from(self.source.nu_t.is_some())
    }

    /// Primitive values of source point `i`: `[drho, u, temperature?, nu_t?]`.
    fn values(&self, i: usize) -> Row {
        let s = self.source;
        let u = s.u[i];
        let mut row = [s.drho[i], u[0], u[1], u[2], 0.0, 0.0];
        let mut at = 4;
        if let Some(t) = &s.temperature {
            row[at] = t[i];
            at += 1;
        }
        if let Some(e) = &s.nu_t {
            row[at] = e[i];
        }
        row
    }

    /// Interpolates to the fluid cells of `target`.
    pub fn interpolate(
        &self,
        target: &Target,
        options: &InterpOptions,
    ) -> Result<Interpolated, InitError> {
        if options.neighbors < 2 || options.neighbors > 4096 {
            return Err(InitError::BadOption(format!(
                "neighbors must be between 2 and 4096 (got {})",
                options.neighbors
            )));
        }
        if options.degree > 2 {
            return Err(InitError::BadOption(format!(
                "degree must be 0, 1 or 2 (got {})",
                options.degree
            )));
        }
        let positive = |name: &str, v: f64| {
            if v.is_finite() && v > 0.0 {
                Ok(())
            } else {
                Err(InitError::BadOption(format!(
                    "{name} must be a positive number (got {v})"
                )))
            }
        };
        positive("cover_factor", options.cover_factor)?;
        if let Some(d) = options.cover_distance {
            positive("cover_distance", d)?;
        }
        if let Some(b) = &options.blend {
            positive("blend width", b.width)?;
        }
        target.validate()?;

        let cells: Vec<(Row, How, bool)> = (0..target.len())
            .into_par_iter()
            .with_min_len(256)
            .map_init(Scratch::default, |scratch, i| {
                if !target.is_fluid(i) {
                    return ([0.0; 6], How::NotFluid, false);
                }
                self.cell(&target.center(i), target.dx, options, scratch)
            })
            .collect();

        let ncol = self.columns();
        let has_t = self.source.temperature.is_some();
        let has_e = self.source.nu_t.is_some();
        let mut out = Interpolated {
            mac: Vec::with_capacity(cells.len()),
            temperature: has_t.then(|| Vec::with_capacity(cells.len())),
            nu_t: has_e.then(|| Vec::with_capacity(cells.len())),
            how: Vec::with_capacity(cells.len()),
            reduced: Vec::with_capacity(cells.len()),
            counts: Counts::default(),
        };
        debug_assert!(ncol <= 6);
        for (row, how, reduced) in cells {
            out.mac.push([row[0], row[1], row[2], row[3]]);
            if let Some(t) = &mut out.temperature {
                t.push(row[4]);
            }
            if let Some(e) = &mut out.nu_t {
                e.push(row[ncol - 1]);
            }
            out.how.push(how);
            out.reduced.push(reduced);
            let c = &mut out.counts;
            match how {
                How::NotFluid => c.not_fluid += 1,
                How::Copied => c.copied += 1,
                How::Fitted => c.fitted += 1,
                How::Averaged => c.averaged += 1,
                How::Filled => c.filled += 1,
                How::Blended => c.blended += 1,
                How::Reference => c.reference += 1,
            }
            c.reduced += usize::from(reduced);
        }
        Ok(out)
    }

    /// The value at one target cell centre `q` of a cell of edge `dx`.
    fn cell(
        &self,
        q: &[f64; 3],
        dx: f64,
        opt: &InterpOptions,
        s: &mut Scratch,
    ) -> (Row, How, bool) {
        let ncol = self.columns();
        let Scratch { near, inside, fit } = s;
        self.tree.nearest(q, opt.neighbors, &self.images, near);
        let first = near[0];
        let spacing = self.spacing[first.index as usize];
        let d1 = first.dist2.sqrt();
        let radius = near[near.len() - 1].dist2.sqrt();

        // Source points inside the cell, a point on a face belonging to the cell on its
        // upper side only. When the search sphere reaches the cell corners they are all
        // among the neighbours already found.
        let half = 0.5 * dx;
        let in_cell = |n: &Neighbor| n.rel.iter().all(|d| *d >= -half && *d < half);
        let corner = half * 3f64.sqrt();
        if near.len() < opt.neighbors || radius >= corner {
            inside.clear();
            inside.extend(near.iter().filter(|n| in_cell(n)).copied());
        } else {
            self.tree.in_box(q, half, &self.images, inside);
            inside.retain(in_cell);
        }

        // Averaging is for a source finer than the target. Eight points at the corners of
        // a cell, as a grid source read at its cell corners gives, are not that: the points
        // must also stand as close as that many points filling the cell would.
        let dense = spacing * (opt.average_min_points as f64).cbrt() <= 1.5 * dx;
        if inside.len() >= opt.average_min_points && dense {
            // Average of the conserved quantities: linear fit with equal weights over the
            // points inside the cell, evaluated at the centre.
            let degree = opt.degree.min(1);
            fit.begin(degree, ncol);
            for n in inside.iter() {
                let v = self.values(n.index as usize);
                let rho = 1.0 + v[0];
                let cons = [rho, rho * v[1], rho * v[2], rho * v[3], v[4], v[5]];
                let xi = [n.rel[0] / half, n.rel[1] / half, n.rel[2] / half];
                fit.push(&xi, 1.0, &cons[..ncol]);
            }
            let mut out = [0.0; 6];
            let rank = fit.solve(&mut out[..ncol]);
            let rho = out[0];
            let row = [
                rho - 1.0,
                out[1] / rho,
                out[2] / rho,
                out[3] / rho,
                out[4],
                out[5],
            ];
            return (row, How::Averaged, rank < basis_len(degree));
        }

        if d1 <= opt.snap_fraction * spacing {
            return (self.values(first.index as usize), How::Copied, false);
        }

        let cover = opt.cover_distance.unwrap_or(opt.cover_factor * spacing);
        let covered = d1 <= cover;
        let support = if radius > 0.0 {
            SUPPORT_FACTOR * radius
        } else {
            1.0
        };
        let mut degree = if covered { opt.degree } else { 0 };
        // A fit needs clearly more points than coefficients.
        while degree > 0 && 2 * near.len() < 3 * basis_len(degree) {
            degree -= 1;
        }
        fit.begin(degree, ncol);
        for n in near.iter() {
            let w = wendland(n.dist2.sqrt() / support);
            let v = self.values(n.index as usize);
            let xi = [n.rel[0] / support, n.rel[1] / support, n.rel[2] / support];
            fit.push(&xi, w, &v[..ncol]);
        }
        let mut row = [0.0; 6];
        let rank = fit.solve(&mut row[..ncol]);
        if covered {
            return (row, How::Fitted, rank < basis_len(opt.degree));
        }
        match &opt.blend {
            None => (row, How::Filled, false),
            Some(b) => {
                // 1 at the edge of the covered region, 0 one blend width farther out, with
                // zero slope and curvature at both ends (the curve of DESIGN 4.9).
                let t = ((d1 - cover) / b.width).clamp(0.0, 1.0);
                let s = t * t * t * (10.0 - 15.0 * t + 6.0 * t * t);
                let mut reference = [0.0; 6];
                reference[..4].copy_from_slice(&b.reference);
                if self.source.temperature.is_some() {
                    reference[4] = b.reference_temperature;
                }
                // The eddy viscosity of the reference state is zero.
                for k in 0..ncol {
                    row[k] = (1.0 - s) * row[k] + s * reference[k];
                }
                let how = if s >= 1.0 {
                    How::Reference
                } else {
                    How::Blended
                };
                (row, how, false)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lattice(n: usize, h: f64, f: impl Fn([f64; 3]) -> [f64; 4]) -> Source {
        let mut points = Vec::new();
        let mut mac = Vec::new();
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    let p = [
                        (i as f64 + 0.5) * h,
                        (j as f64 + 0.5) * h,
                        (k as f64 + 0.5) * h,
                    ];
                    points.push(p);
                    mac.push(f(p));
                }
            }
        }
        Source::from_lattice(points, &mac)
    }

    fn quadratic(p: [f64; 3]) -> [f64; 4] {
        let [x, y, z] = p;
        [
            0.01 * (x * x - y * z + 0.5 * y),
            0.1 + 0.02 * x * y,
            0.03 * z * z - 0.01 * x,
            0.02 * (x - y + z),
        ]
    }

    #[test]
    fn a_quadratic_field_is_reproduced_between_the_points() {
        let source = lattice(8, 0.125, quadratic);
        let index = SourceIndex::build(&source, [None; 3]).unwrap();
        // Spacing estimate of a lattice: sqrt(2) h (4 pi / 24)^(1/3) = 1.14 h in the interior.
        let s = index.spacing(4 + 8 * (4 + 8 * 4));
        println!("spacing estimate {s:.4} for a lattice of 0.125");
        assert!((s / 0.125 - 1.14).abs() < 0.01);
        let target = Target::dense_box([12, 12, 12], [0.1, 0.1, 0.1], 0.8 / 12.0, [false; 3]);
        let out = index
            .interpolate(&target, &InterpOptions::default())
            .unwrap();
        let mut worst = 0.0f64;
        for (i, got) in out.mac.iter().enumerate() {
            let want = quadratic(target.center(i));
            for k in 0..4 {
                worst = worst.max((got[k] - want[k]).abs());
            }
        }
        println!(
            "largest error {worst:.2e} (tolerance 1e-13); counts {:?}",
            out.counts
        );
        assert!(worst < 1e-13);
        assert_eq!(out.counts.fitted, target.len());
        assert_eq!(out.counts.reduced, 0);
    }

    /// A source on a regular grid read at the corners of its cells: the 32 nearest points
    /// are a shell of 8 and a shell of 24, each at one distance.
    #[test]
    fn a_grid_source_is_read_at_its_cell_corners() {
        let source = lattice(10, 0.1, quadratic);
        let index = SourceIndex::build(&source, [None; 3]).unwrap();
        // Cell centres of the target are the points (0.2 + 0.1 i) of the source grid corners.
        let target = Target::dense_box([6, 6, 6], [0.15, 0.15, 0.15], 0.1, [false; 3]);
        let out = index
            .interpolate(&target, &InterpOptions::default())
            .unwrap();
        let mut worst = 0.0f64;
        for (i, got) in out.mac.iter().enumerate() {
            let want = quadratic(target.center(i));
            for k in 0..4 {
                worst = worst.max((got[k] - want[k]).abs());
            }
        }
        println!(
            "largest error {worst:.2e} (tolerance 1e-12); counts {:?}",
            out.counts
        );
        assert!(worst < 1e-12);
        assert_eq!(out.counts.fitted, target.len());
        assert_eq!(out.counts.reduced, 0);
    }

    #[test]
    fn coincident_points_are_copied_bit_for_bit() {
        let f = |p: [f64; 3]| {
            [
                (7.0 * p[0]).sin() * 1e-3,
                (5.0 * p[1]).cos() * 0.1,
                p[2] * p[2],
                0.3,
            ]
        };
        let source = lattice(6, 0.25, f);
        let index = SourceIndex::build(&source, [None; 3]).unwrap();
        let target = Target::dense_box([6, 6, 6], [0.0; 3], 0.25, [false; 3]);
        let out = index
            .interpolate(&target, &InterpOptions::default())
            .unwrap();
        assert_eq!(out.counts.copied, 216);
        for (i, got) in out.mac.iter().enumerate() {
            assert_eq!(*got, f(target.center(i)));
        }
    }

    #[test]
    fn a_finer_source_is_averaged_conservatively() {
        // 16^3 source cells onto 8^3 target cells: each target cell holds 8 source points
        // and takes the mean of their mass and momentum.
        let f = |p: [f64; 3]| {
            [
                0.05 * (6.0 * p[0]).sin(),
                0.1 * (5.0 * p[1]).cos(),
                0.02 * (4.0 * p[2]).sin(),
                -0.03,
            ]
        };
        let source = lattice(16, 1.0 / 16.0, f);
        let index = SourceIndex::build(&source, [None; 3]).unwrap();
        let target = Target::dense_box([8, 8, 8], [0.0; 3], 0.125, [false; 3]);
        let out = index
            .interpolate(&target, &InterpOptions::default())
            .unwrap();
        assert_eq!(out.counts.averaged, 512);
        let (mut ms, mut mt) = (0.0, 0.0);
        let (mut js, mut jt) = ([0.0; 3], [0.0; 3]);
        for (d, u) in source.drho.iter().zip(&source.u) {
            ms += (1.0 + d) / 8.0;
            for a in 0..3 {
                js[a] += (1.0 + d) * u[a] / 8.0;
            }
        }
        for m in &out.mac {
            mt += 1.0 + m[0];
            for a in 0..3 {
                jt[a] += (1.0 + m[0]) * m[1 + a];
            }
        }
        let dj = (0..3).map(|a| (js[a] - jt[a]).abs()).fold(0.0, f64::max);
        println!(
            "mass {ms:.12} -> {mt:.12} (relative tolerance 1e-13), momentum difference {dj:.2e} \
             (tolerance 1e-12)"
        );
        assert!((ms / mt - 1.0).abs() < 1e-13 && dj < 1e-12);
    }

    #[test]
    fn uncovered_cells_are_filled_or_blended_into_the_reference() {
        // The source covers x < 0.5 of the unit box.
        let mut source = lattice(8, 0.125, |_| [0.02, 0.1, 0.0, 0.0]);
        let keep: Vec<bool> = source.points.iter().map(|p| p[0] < 0.5).collect();
        let mut k = keep.iter();
        source.points.retain(|_| *k.next().unwrap());
        let mut k = keep.iter();
        source.drho.retain(|_| *k.next().unwrap());
        let mut k = keep.iter();
        source.u.retain(|_| *k.next().unwrap());
        let index = SourceIndex::build(&source, [None; 3]).unwrap();
        let target = Target::dense_box([16, 4, 4], [0.0, 0.25, 0.25], 0.0625, [false; 3]);

        let filled = index
            .interpolate(&target, &InterpOptions::default())
            .unwrap();
        println!("fill: {:?}", filled.counts);
        assert!(filled.counts.filled > 0 && filled.counts.blended == 0);
        for m in &filled.mac {
            assert!((m[0] - 0.02).abs() < 1e-14 && (m[1] - 0.1).abs() < 1e-14);
        }

        let options = InterpOptions {
            blend: Some(Blend {
                reference: [0.0, 0.05, 0.0, 0.0],
                reference_temperature: 0.0,
                width: 0.2,
            }),
            ..InterpOptions::default()
        };
        let blended = index.interpolate(&target, &options).unwrap();
        println!("blend: {:?}", blended.counts);
        assert!(blended.counts.blended > 0 && blended.counts.reference > 0);
        assert_eq!(blended.counts.filled, 0);
        // Along x the velocity falls monotonically from the source value to the reference.
        let row: Vec<f64> = (0..16).map(|i| blended.mac[i][1]).collect();
        println!("u_x along x: {row:.4?}");
        assert!((row[0] - 0.1).abs() < 1e-14 && (row[15] - 0.05).abs() < 1e-14);
        assert!(row.windows(2).all(|w| w[1] <= w[0] + 1e-15));
    }

    #[test]
    fn planar_sources_use_the_in_plane_polynomial() {
        // All points in the plane z = 0.5 with a field that does not depend on z.
        let mut points = Vec::new();
        let mut mac = Vec::new();
        for j in 0..10 {
            for i in 0..10 {
                let p = [0.1 * i as f64 + 0.05, 0.1 * j as f64 + 0.05, 0.5];
                points.push(p);
                mac.push(quadratic([p[0], p[1], 0.0]));
            }
        }
        let source = Source::from_lattice(points, &mac);
        let index = SourceIndex::build(&source, [None; 3]).unwrap();
        let target = Target::dense_box([9, 9, 1], [0.2, 0.2, 0.47], 0.066, [false; 3]);
        let out = index
            .interpolate(&target, &InterpOptions::default())
            .unwrap();
        let mut worst = 0.0f64;
        for (i, got) in out.mac.iter().enumerate() {
            let c = target.center(i);
            let want = quadratic([c[0], c[1], 0.0]);
            for k in 0..4 {
                worst = worst.max((got[k] - want[k]).abs());
            }
        }
        println!(
            "planar source: largest error {worst:.2e} (tolerance 1e-12); {:?}",
            out.counts
        );
        assert!(worst < 1e-12);
        assert_eq!(out.counts.reduced, out.counts.fitted);
    }
}
