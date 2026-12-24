//! A compressible case that starts from a solution in a file (`[initial]`,
//! `docs/spec/compressible.md` section 20).
//!
//! The file is read and its points brought into the frame and the units of the run by
//! `lbm-init` (`DESIGN.md` 4.10: `.vtu`, legacy `.vtk`, tables; unit, scale, rotation,
//! translation, the frame of the source, the ratio of the reference velocities, pressure to
//! the dynamic pressure). The fit of `lbm-init` gives density deviation (or pressure),
//! velocity and temperature at the cell centres of level 0. From there the compressible
//! state (20.2):
//!
//! * the density and the temperature ratio: from the density or the pressure column and the
//!   temperature column (K); a missing one from the reference isentrope;
//! * `A = theta / rho^(gamma - 1)`, no total energy yet (the first macroscopic pass makes it
//!   from A, as for the free stream), and the temperature the macroscopic pass will read back
//!   from A;
//! * the stored distribution of `lbm_comp::level::rebuild_cell_at` (spec 15.1): the theta
//!   equilibrium plus the stress `N^FD` of the cell's first collision, from central
//!   differences of the fitted fields, the differences the collision takes.
//!
//! The file is read once ([`open`]) and fitted to the cells of each level at that level's
//! spacing ([`InitialSource::fit`]): a refined level gets the source's own detail, not the
//! values of level 0 interpolated (spec 20.3).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use lbm_comp::level::{CellState, LevelParams, defect_source, rebuild_cell_at};
use lbm_comp::thermo::{entropy_of, theta_of};
use lbm_comp::CompParams as RefParams;
use lbm_core::Q;
use lbm_init::{
    Blend, Conditions, Counts, CsvOptions, FieldMap, How, InterpOptions, Source, SourceIndex, Target, read_csv, read_vtk,
};
use lbm_io::Config;
use lbm_io::config::{CompUnits, SourceData};

use crate::error::SimError;

/// The state of level 0 a file gives, cell by cell in the order `x + n_x (y + n_y z)`.
#[derive(Clone, Debug)]
pub struct InitialField {
    pub n: [usize; 3],
    /// Stored distributions (deviations from the weights).
    pub df: Vec<[f64; Q]>,
    /// Entropy variables.
    pub a: Vec<f64>,
    /// Density deviation, velocity (lattice units) and temperature ratio of every cell.
    pub state: Vec<[f64; 5]>,
    /// Lines for the log: the points taken, how the cells got their values, the ranges.
    pub summary: Vec<String>,
}

impl InitialField {
    /// The index of the box cell `x`.
    pub fn index(&self, x: [usize; 3]) -> usize {
        x[0] + self.n[0] * (x[1] + self.n[1] * x[2])
    }
}

fn init_error(path: &Path) -> impl Fn(lbm_init::InitError) -> SimError + '_ {
    move |e| SimError::Invalid(format!("[initial] {}: {e}", path.display()))
}

/// The points of `config.initial`, read and brought into the frame and the units of the run,
/// ready to be fitted to the cells of any level.
pub struct InitialSource {
    path: PathBuf,
    source: Source,
    options: InterpOptions,
    lengths: [Option<f64>; 3],
    by_density: bool,
    equilibrium_only: bool,
    origin: [f64; 3],
    dx0: f64,
    n0: [usize; 3],
    periodic: [bool; 3],
    gamma: f64,
    theta_inf: f64,
    temperature: f64,
    p_inf: f64,
}

/// What a fit gave a list of cells: how the cells got their values and the ranges.
#[derive(Clone, Copy, Debug)]
pub struct FitTotals {
    pub counts: Counts,
    pub rho: (f64, f64),
    pub theta: (f64, f64),
    pub mach: f64,
}

impl Default for FitTotals {
    fn default() -> Self {
        FitTotals {
            counts: Counts::default(),
            rho: (f64::INFINITY, f64::NEG_INFINITY),
            theta: (f64::INFINITY, f64::NEG_INFINITY),
            mach: 0.0,
        }
    }
}

impl FitTotals {
    /// Adds the totals of other cells.
    pub fn merge(&mut self, o: &FitTotals) {
        let c = &mut self.counts;
        let d = &o.counts;
        c.not_fluid += d.not_fluid;
        c.copied += d.copied;
        c.fitted += d.fitted;
        c.averaged += d.averaged;
        c.filled += d.filled;
        c.blended += d.blended;
        c.reference += d.reference;
        c.reduced += d.reduced;
        self.rho = (self.rho.0.min(o.rho.0), self.rho.1.max(o.rho.1));
        self.theta = (self.theta.0.min(o.theta.0), self.theta.1.max(o.theta.1));
        self.mach = self.mach.max(o.mach);
    }
}

/// The state a fit gives a list of cells of one level, in the order of the list.
#[derive(Clone, Debug)]
pub struct CellFit {
    /// Stored distributions (deviations from the weights).
    pub df: Vec<[f64; Q]>,
    /// Entropy variables.
    pub a: Vec<f64>,
    /// Density deviation, velocity (lattice units of the level) and temperature ratio.
    pub state: Vec<[f64; 5]>,
    pub totals: FitTotals,
}

/// Reads `config.initial`; `None` without one. `config_dir` resolves a relative file.
pub fn open(config: &Config, config_dir: &Path, units: &CompUnits) -> Result<Option<InitialSource>, SimError> {
    let Some(init) = &config.initial else {
        return Ok(None);
    };
    let path = init.resolved_file(config_dir);
    let err = init_error(&path);
    if init.frame.omega != 0.0 {
        return Err(SimError::Unsupported(
            "[initial.frame]: a turning frame of the source (the compressible model has no turning frame)".into(),
        ));
    }
    let cols = &init.columns;
    let map = FieldMap {
        density: cols.density.clone(),
        pressure: if cols.density.is_some() { None } else { cols.pressure.clone() },
        velocity: cols.velocity.names().to_vec(),
        temperature: cols.temperature.clone(),
        eddy_viscosity: None,
        volume: None,
        mask: cols.mask.clone(),
        mask_value: cols.mask_value,
    };
    let cloud = if init.is_table() {
        let names = cols.coordinates.names();
        let csv = CsvOptions {
            x: names[0].clone(),
            y: names[1].clone(),
            z: names.get(2).cloned(),
            delimiter: None,
        };
        read_csv(&path, &csv).map_err(&err)?
    } else {
        let data = read_vtk(&path).map_err(&err)?;
        match init.data {
            SourceData::Auto => data.pick(&map).map_err(&err)?,
            SourceData::Cell => data.cells,
            SourceData::Point => data.points,
        }
    };
    let src = &init.source;
    let conditions = Conditions {
        length_unit: src.length_unit,
        scale: init.scale,
        rotation: init.rotation(),
        translation: init.translate,
        velocity_unit: src.velocity_unit,
        source_velocity: src.velocity.unwrap_or(config.reference.velocity),
        target_velocity: config.reference.velocity,
        frame_velocity: init.frame.origin_velocity(),
        pressure_unit: src.pressure_unit,
        source_pressure: src.pressure,
        source_density: src.density.unwrap_or(config.fluid.density),
        lattice_speed: units.velocity_scale(),
        ..Conditions::default()
    };
    let source = conditions.apply(&cloud, &map).map_err(&err)?;
    if source.is_empty() {
        return Err(SimError::Invalid(format!(
            "[initial] {}: no usable point ({} not finite, {} masked out)",
            path.display(),
            source.dropped,
            source.masked
        )));
    }
    let n0 = config.level0_cells().map(|v| v as usize);
    let dx0 = config.domain.dx0;
    let periodic = config.domain.periodic;
    let lengths: [Option<f64>; 3] = std::array::from_fn(|a| periodic[a].then(|| n0[a] as f64 * dx0));
    let free = units.velocity_to_lattice(config.frame.free_stream);
    let ip = &init.interpolation;
    let options = InterpOptions {
        neighbors: ip.neighbors as usize,
        average_min_points: ip.average_min_points as usize,
        cover_factor: ip.cover_factor,
        cover_distance: ip.cover_distance,
        periodic: lengths,
        // cells the source does not cover go over to the free stream at the reference state
        blend: ip.blend_width.map(|width| Blend {
            reference: [0.0, free[0], free[1], free[2]],
            reference_temperature: units.temperature,
            width,
        }),
        ..InterpOptions::default()
    };
    Ok(Some(InitialSource {
        path: path.clone(),
        by_density: map.density.is_some(),
        equilibrium_only: init.equilibrium_only,
        source,
        options,
        lengths,
        origin: config.domain.min,
        dx0,
        n0,
        periodic,
        gamma: units.gamma,
        theta_inf: units.theta,
        temperature: units.temperature,
        p_inf: units.reference_pressure(),
    }))
}

impl InitialSource {
    /// The log line on the file: the points taken and the columns used.
    pub fn source_line(&self) -> String {
        format!(
            "initial state from {}: {} points ({} not finite, {} masked out), {} from {}",
            self.path.display(),
            self.source.len(),
            self.source.dropped,
            self.source.masked,
            if self.by_density { "density" } else { "pressure" },
            if self.source.temperature.is_some() { "and temperature" } else { "on the reference isentrope" }
        )
    }

    /// The log line on the cells: how they got their values and the ranges.
    pub fn cells_line(&self, t: &FitTotals) -> String {
        let c = t.counts;
        format!(
            "initial cells: {} fitted, {} averaged, {} at a source point, {} filled from the nearest points, {} blended, {} at the free stream; density {:.5} .. {:.5}, temperature ratio {:.5} .. {:.5}, Mach up to {:.3}; {}",
            c.fitted,
            c.averaged,
            c.copied,
            c.filled,
            c.blended,
            c.reference,
            t.rho.0,
            t.rho.1,
            t.theta.0,
            t.theta.1,
            t.mach,
            if self.equilibrium_only { "equilibrium distributions" } else { "distributions with the stress of the first collision (spec 15.1)" }
        )
    }

    /// Fits the cells `cells` of level `level` (cell coordinates of that level, inside the
    /// domain). `reference` are the parameters of that level (the rates of its first
    /// collision). The differences take the face neighbours of each cell at the level's
    /// spacing: a neighbour outside the list is fitted too, one across a periodic face is
    /// wrapped, one outside the domain is left out (one-sided difference).
    pub fn fit(&self, level: u8, cells: &[[i32; 3]], reference: &RefParams) -> Result<CellFit, SimError> {
        let err = init_error(&self.path);
        let size: [i64; 3] = std::array::from_fn(|a| (self.n0[a] as i64) << level);
        let dx = self.dx0 / f64::from(1u32 << level);
        let wrap = |mut c: [i64; 3]| -> Option<[i32; 3]> {
            for a in 0..3 {
                if self.periodic[a] {
                    c[a] = c[a].rem_euclid(size[a]);
                } else if c[a] < 0 || c[a] >= size[a] {
                    return None;
                }
            }
            Some(c.map(|v| v as i32))
        };
        // the listed cells, then the neighbours they need
        let mut all: Vec<[i32; 3]> = cells.to_vec();
        let mut slot: HashMap<[i32; 3], usize> = HashMap::with_capacity(cells.len() * 2);
        for (i, c) in cells.iter().enumerate() {
            slot.insert(*c, i);
        }
        let mut near = vec![[[None::<usize>; 2]; 3]; cells.len()];
        for (i, c) in cells.iter().enumerate() {
            for a in 0..3 {
                for (k, step) in [-1i64, 1].into_iter().enumerate() {
                    let mut x = c.map(i64::from);
                    x[a] += step;
                    let Some(w) = wrap(x) else { continue };
                    let j = *slot.entry(w).or_insert_with(|| {
                        all.push(w);
                        all.len() - 1
                    });
                    near[i][a][k] = Some(j);
                }
            }
        }
        let target = Target {
            origin: self.origin,
            dx,
            flags: vec![lbm_core::FLAG_FLUID; all.len()],
            cells: all,
            walls: vec![[0.0; 3]],
            periodic: std::array::from_fn(|a| self.periodic[a].then_some(size[a] as i32)),
        };
        let index = SourceIndex::build(&self.source, self.lengths).map_err(&err)?;
        let fit = index.interpolate(&target, &self.options).map_err(&err)?;

        // density and temperature ratio (20.2)
        let (gamma, theta_inf, p_inf) = (self.gamma, self.theta_inf, self.p_inf);
        let mut state = vec![[0.0; 5]; target.len()];
        let mut a = vec![0.0; target.len()];
        for i in 0..target.len() {
            let m = fit.mac[i];
            let t = fit.temperature.as_ref().map(|t| theta_inf * t[i] / self.temperature);
            let (rho, theta) = if self.by_density {
                let rho: f64 = 1.0 + m[0];
                (rho, t.unwrap_or_else(|| theta_inf * rho.powf(gamma - 1.0)))
            } else {
                // the pressure column gives the deviation from the reference pressure
                let p = p_inf + m[0] / 3.0;
                let ratio = p / p_inf;
                match t {
                    Some(theta) => (3.0 * p / theta, theta),
                    None => (ratio.powf(1.0 / gamma), theta_inf * ratio.powf((gamma - 1.0) / gamma)),
                }
            };
            if !(rho > 0.0 && rho.is_finite() && theta > 0.0 && theta.is_finite() && m[1..].iter().all(|v| v.is_finite())) {
                let c = target.cells[i];
                return Err(SimError::Invalid(format!(
                    "[initial] {}: cell {c:?} of level {level} gets density {rho} and temperature ratio {theta}; the start needs both positive",
                    self.path.display()
                )));
            }
            a[i] = entropy_of(rho, theta, gamma);
            // the temperature the macroscopic pass reads back from A (spec 15.1)
            state[i] = [rho - 1.0, m[1], m[2], m[3], theta_of(rho, a[i], gamma)];
        }

        // the start holds V = w: no force has acted yet (docs/spec/force.md 2.3)
        let lv = LevelParams {
            par: *reference,
            force: lbm_comp::ForceStep::NONE,
            use_grad: true,
            sa: None,
            sst: false,
        };
        let lattice = lbm_ref::Lattice::<f64>::new();
        let n = cells.len();
        let mut df = vec![[0.0; Q]; n];
        let mut totals = FitTotals::default();
        for i in 0..n {
            let s = state[i];
            let u = [s[1], s[2], s[3]];
            let c = &mut totals.counts;
            match fit.how[i] {
                How::NotFluid => c.not_fluid += 1,
                How::Copied => c.copied += 1,
                How::Fitted => c.fitted += 1,
                How::Averaged => c.averaged += 1,
                How::Filled => c.filled += 1,
                How::Blended => c.blended += 1,
                How::Reference => c.reference += 1,
            }
            c.reduced += usize::from(fit.reduced[i]);
            totals.rho = (totals.rho.0.min(1.0 + s[0]), totals.rho.1.max(1.0 + s[0]));
            totals.theta = (totals.theta.0.min(s[4]), totals.theta.1.max(s[4]));
            totals.mach = totals.mach.max((u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt() / (gamma * s[4] / 3.0).sqrt());
            if self.equilibrium_only {
                df[i] = lbm_comp::equilibrium(&lattice, 1.0 + s[0], &u, s[4]);
                continue;
            }
            // d/dx_a of the five quantities, central, one-sided at a face of the domain
            let mut d = [[0.0; 5]; 3];
            for (ax, row) in d.iter_mut().enumerate() {
                let [l, h] = near[i][ax];
                let (vl, vh, w) = match (l, h) {
                    (Some(l), Some(h)) => (state[l], state[h], 0.5),
                    (None, Some(h)) => (s, state[h], 1.0),
                    (Some(l), None) => (state[l], s, 1.0),
                    (None, None) => (s, s, 0.0),
                };
                for k in 0..5 {
                    row[k] = (vh[k] - vl[k]) * w;
                }
            }
            let cell = CellState {
                drho: s[0],
                u,
                theta: s[4],
                grad_u: std::array::from_fn(|ax| [d[ax][1], d[ax][2], d[ax][3]]),
                grad_rho: std::array::from_fn(|ax| d[ax][0]),
                grad_theta: std::array::from_fn(|ax| d[ax][4]),
                nt: 0.0,
            };
            let src = defect_source(&lv, &cell);
            df[i] = rebuild_cell_at(&lattice, &lv, &cell, [0.0; 3], &src);
        }
        state.truncate(n);
        a.truncate(n);
        Ok(CellFit { df, a, state, totals })
    }
}

/// The reference parameters of level `level` from those of level 0: the lattice viscosity
/// doubles with each level, the rest is dimensionless and stays (the operation of
/// `lbm_pool::comp_step::comp_level_params`).
pub fn level_params(reference: &RefParams, level: u8) -> RefParams {
    let mut p = *reference;
    p.base.nu = reference.base.nu * (1u64 << level) as f64;
    p
}

/// The field of `config.initial` on the cells of level 0, `None` without one. `config_dir`
/// resolves a relative file; `reference` are the parameters of level 0 (the rates of the
/// first collision).
pub fn load(
    config: &Config,
    config_dir: &Path,
    units: &CompUnits,
    reference: &RefParams,
) -> Result<Option<InitialField>, SimError> {
    let Some(source) = open(config, config_dir, units)? else {
        return Ok(None);
    };
    let n = source.n0;
    let mut cells = Vec::with_capacity(n[0] * n[1] * n[2]);
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                cells.push([x as i32, y as i32, z as i32]);
            }
        }
    }
    let fit = source.fit(0, &cells, reference)?;
    let summary = vec![source.source_line(), source.cells_line(&fit.totals)];
    Ok(Some(InitialField {
        n,
        df: fit.df,
        a: fit.a,
        state: fit.state,
        summary,
    }))
}
