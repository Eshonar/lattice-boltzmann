//! The whole path from a source to the initial state of one level, and the summary that
//! `docs/DESIGN.md` section 4.10 asks for.

use lbm_core::{MACRO, PATCH_CELLS, Q, f_index, macro_index};
use rayon::prelude::*;

use crate::conditions::Source;
use crate::error::InitError;
use crate::interp::{Counts, How, InterpOptions, SourceIndex};
use crate::reconstruct::{self, Model};
use crate::target::Target;

/// Options of [`initialize`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InitOptions {
    /// Interpolation from the source points to the cell centres.
    pub interp: InterpOptions,
    /// Fluid and operator parameters of the target level, in its lattice units.
    pub model: Model,
    /// Leave the non-equilibrium part out. For comparisons only.
    pub equilibrium_only: bool,
}

/// Sums over a set of cells in lattice units, the cell volume being 1.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Totals {
    /// `sum rho`.
    pub mass: f64,
    /// `sum rho u`.
    pub momentum: [f64; 3],
    /// `sum rho |u|^2 / 2`.
    pub kinetic_energy: f64,
}

/// What [`initialize`] reports besides the state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Summary {
    /// Points of the source that were used.
    pub source_points: usize,
    /// Points of the file left out because a value was not finite.
    pub source_dropped: usize,
    /// Points of the file left out by the mask column.
    pub source_masked: usize,
    /// Source points that lie inside a fluid cell of the target.
    pub source_points_in_fluid: usize,
    /// Cells of the target.
    pub target_cells: usize,
    /// Fluid cells of the target.
    pub fluid_cells: usize,
    /// How the fluid cells got their values. `counts.filled`, `counts.blended` and
    /// `counts.reference` are the cells without a source point near enough.
    pub counts: Counts,
    /// The source over the fluid region: its volume-weighted mean density, momentum and
    /// kinetic energy over the source points inside fluid cells, times the number of fluid
    /// cells. The weight of a point is its volume column, or else the cube of the local
    /// point spacing. `None` when no source point lies in a fluid cell.
    pub source: Option<Totals>,
    /// The result over the fluid cells, from the macroscopic values.
    pub result: Totals,
    /// Largest `|div u|` of the result on the target grid (per time step), with the
    /// central differences of the collision.
    pub max_divergence: f64,
    /// Cell where it occurs.
    pub max_divergence_cell: Option<usize>,
    /// Root mean square of `div u` over the fluid cells.
    pub rms_divergence: f64,
    /// Largest speed of the result in lattice units.
    pub max_speed: f64,
    /// Smallest and largest density deviation of the result.
    pub drho_range: [f64; 2],
    /// Largest difference between the density and momentum of the populations and the
    /// macroscopic values they were built from: a self-check of the reconstruction.
    pub moment_error: f64,
}

impl Summary {
    /// Relative difference of mass, momentum and kinetic energy between result and source,
    /// when the source totals exist. The momentum difference is its largest component over
    /// the mass times the largest speed of the result, so it stays meaningful for a flow
    /// without net momentum.
    pub fn relative_differences(&self) -> Option<[f64; 3]> {
        let s = self.source?;
        let r = self.result;
        let scale = s.mass * self.max_speed;
        let dj = (0..3)
            .map(|a| (r.momentum[a] - s.momentum[a]).abs())
            .fold(0.0, f64::max);
        Some([
            r.mass / s.mass - 1.0,
            if scale > 0.0 { dj / scale } else { dj },
            if s.kinetic_energy > 0.0 {
                r.kinetic_energy / s.kinetic_energy - 1.0
            } else {
                r.kinetic_energy
            },
        ])
    }
}

/// The initial state of one level.
#[derive(Clone, Debug)]
pub struct InitialState {
    /// `[drho, u_x, u_y, u_z]` per target cell in lattice units. Solid cells hold zero and
    /// their wall velocity, as the macroscopic buffer of the solver does.
    pub mac: Vec<[f64; 4]>,
    /// The 27 pre-collision deviations `f - w` per target cell, direction index as in
    /// `lbm_core`. Zero for cells that are not fluid.
    pub df: Vec<[f64; Q]>,
    /// Temperature per cell when the source has one.
    pub temperature: Option<Vec<f64>>,
    /// Eddy viscosity per cell (m^2/s) when the source has one.
    pub nu_t: Option<Vec<f64>>,
    /// How each cell got its macroscopic values.
    pub how: Vec<How>,
    /// Totals and counts.
    pub summary: Summary,
}

impl InitialState {
    /// The populations and the macroscopic values in the patch-major layout of
    /// `docs/spec/layout.md` section 3, for a target made by [`Target::from_patches`]:
    /// `F[(p * 27 + q) * 64 + c]` and `M[(p * 4 + k) * 64 + c]`.
    pub fn to_patch_major(&self) -> Result<(Vec<f64>, Vec<f64>), InitError> {
        let n = self.df.len();
        if !n.is_multiple_of(PATCH_CELLS) {
            return Err(InitError::BadTarget(format!(
                "{n} cells are not a whole number of patches"
            )));
        }
        let patches = n / PATCH_CELLS;
        let mut f = vec![0.0; patches * Q * PATCH_CELLS];
        let mut m = vec![0.0; patches * MACRO * PATCH_CELLS];
        for p in 0..patches {
            for c in 0..PATCH_CELLS {
                let i = p * PATCH_CELLS + c;
                for q in 0..Q {
                    f[f_index(p, q, c)] = self.df[i][q];
                }
                for k in 0..MACRO {
                    m[macro_index(p, k, c)] = self.mac[i][k];
                }
            }
        }
        Ok((f, m))
    }
}

/// Interpolates `source` to the fluid cells of `target` and rebuilds the populations.
pub fn initialize(
    source: &Source,
    target: &Target,
    options: &InitOptions,
) -> Result<InitialState, InitError> {
    let index = SourceIndex::build(source, options.interp.periodic)?;
    initialize_with(&index, target, options)
}

/// [`initialize`] with a search structure built before, for several targets (levels) fed
/// from the same source.
pub fn initialize_with(
    index: &SourceIndex<'_>,
    target: &Target,
    options: &InitOptions,
) -> Result<InitialState, InitError> {
    let topology = target.topology()?;
    let mut interp = index.interpolate(target, &options.interp)?;
    target.set_solid_macros(&mut interp.mac);
    let mac = interp.mac;
    let (df, divergence) = reconstruct::field_and_divergence(
        target,
        &topology,
        &mac,
        &options.model,
        options.equilibrium_only,
    );

    // Totals of the result and its extremes, in cell order.
    let mut result = Totals::default();
    let mut fluid_cells = 0usize;
    let (mut max_div, mut max_div_cell, mut sum_div2) = (0.0f64, None, 0.0f64);
    let mut max_speed = 0.0f64;
    let mut drho_range = [f64::INFINITY, f64::NEG_INFINITY];
    for (i, m) in mac.iter().enumerate() {
        if !target.is_fluid(i) {
            continue;
        }
        fluid_cells += 1;
        let rho = 1.0 + m[0];
        let u2 = m[1] * m[1] + m[2] * m[2] + m[3] * m[3];
        result.mass += rho;
        for a in 0..3 {
            result.momentum[a] += rho * m[1 + a];
        }
        result.kinetic_energy += 0.5 * rho * u2;
        max_speed = max_speed.max(u2.sqrt());
        drho_range = [drho_range[0].min(m[0]), drho_range[1].max(m[0])];
        let d = divergence[i];
        sum_div2 += d * d;
        if d.abs() > max_div || max_div_cell.is_none() {
            max_div = d.abs();
            max_div_cell = Some(i);
        }
    }
    let kick = options.model.kick();
    let moment_error = df
        .par_iter()
        .zip(&mac)
        .enumerate()
        .map(|(i, (f, m))| {
            if !target.is_fluid(i) {
                return 0.0;
            }
            let (drho, u, _) = reconstruct::moments(f, &kick);
            let mut e = (drho - m[0]).abs();
            for a in 0..3 {
                e = e.max((u[a] - m[1 + a]).abs());
            }
            e
        })
        .reduce(|| 0.0, f64::max);

    // The source over the fluid region.
    let source = index.source();
    let cell_volume = target.dx * target.dx * target.dx;
    let (mut weight, mut inside) = (0.0f64, 0usize);
    let mut sums = Totals::default();
    for i in 0..source.len() {
        let p = source.points[i];
        let c = [0, 1, 2].map(|a| ((p[a] - target.origin[a]) / target.dx).floor());
        if c.iter().any(|v| v.abs() >= 1e6) {
            continue;
        }
        let Some(cell) = topology.find(target, c.map(|v| v as i32)) else {
            continue;
        };
        if !target.is_fluid(cell) {
            continue;
        }
        let w = match &source.volume {
            Some(v) => v[i],
            None => index.spacing(i).powi(3),
        } / cell_volume;
        let rho = 1.0 + source.drho[i];
        let u = source.u[i];
        weight += w;
        inside += 1;
        sums.mass += w * rho;
        for a in 0..3 {
            sums.momentum[a] += w * rho * u[a];
        }
        sums.kinetic_energy += 0.5 * w * rho * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    }
    let source_totals = (weight > 0.0).then(|| {
        let s = fluid_cells as f64 / weight;
        Totals {
            mass: sums.mass * s,
            momentum: sums.momentum.map(|v| v * s),
            kinetic_energy: sums.kinetic_energy * s,
        }
    });

    let summary = Summary {
        source_points: source.len(),
        source_dropped: source.dropped,
        source_masked: source.masked,
        source_points_in_fluid: inside,
        target_cells: target.len(),
        fluid_cells,
        counts: interp.counts,
        source: source_totals,
        result,
        max_divergence: max_div,
        max_divergence_cell: max_div_cell,
        rms_divergence: if fluid_cells > 0 {
            (sum_div2 / fluid_cells as f64).sqrt()
        } else {
            0.0
        },
        max_speed,
        drho_range,
        moment_error,
    };
    Ok(InitialState {
        mac,
        df,
        temperature: interp.temperature,
        nu_t: interp.nu_t,
        how: interp.how,
        summary,
    })
}

impl std::fmt::Display for Summary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let c = &self.counts;
        writeln!(
            f,
            "source points      {} used, {} left out (not finite), {} left out (mask), {} inside \
             fluid cells",
            self.source_points,
            self.source_dropped,
            self.source_masked,
            self.source_points_in_fluid
        )?;
        writeln!(
            f,
            "target cells       {} ({} fluid)",
            self.target_cells, self.fluid_cells
        )?;
        writeln!(
            f,
            "fluid cells from   fit {}, cell average {}, coincident point {}",
            c.fitted, c.averaged, c.copied
        )?;
        writeln!(
            f,
            "no source nearby   filled {}, blended {}, reference state {}",
            c.filled, c.blended, c.reference
        )?;
        writeln!(f, "fits of lower rank {}", c.reduced)?;
        let row = |f: &mut std::fmt::Formatter<'_>, name: &str, t: &Totals| {
            writeln!(
                f,
                "{name:<18} mass {:.9e}  momentum [{:+.6e}, {:+.6e}, {:+.6e}]  kinetic energy {:.6e}",
                t.mass, t.momentum[0], t.momentum[1], t.momentum[2], t.kinetic_energy
            )
        };
        match &self.source {
            Some(s) => row(f, "source (lattice)", s)?,
            None => writeln!(f, "source (lattice)   no source point inside a fluid cell")?,
        }
        row(f, "result (lattice)", &self.result)?;
        if let Some([m, j, e]) = self.relative_differences() {
            writeln!(
                f,
                "result - source    mass {m:+.3e}  momentum {j:.3e}  kinetic energy {e:+.3e}  (relative)"
            )?;
        }
        writeln!(
            f,
            "divergence         largest {:.3e} per step at cell {}, rms {:.3e}",
            self.max_divergence,
            self.max_divergence_cell
                .map_or("-".to_string(), |c| c.to_string()),
            self.rms_divergence
        )?;
        writeln!(
            f,
            "extremes           speed {:.5} (Mach {:.4}), density deviation {:+.3e} to {:+.3e}",
            self.max_speed,
            self.max_speed * 3f64.sqrt(),
            self.drho_range[0],
            self.drho_range[1]
        )?;
        write!(
            f,
            "self-check         moments of the populations differ from rho, u by at most {:.1e}",
            self.moment_error
        )
    }
}
