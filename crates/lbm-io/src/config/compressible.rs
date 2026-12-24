//! `[compressible]`: the compressible model with a temperature and a total energy
//! (`docs/spec/compressible.md` sections 16.3 and 16.4). With the table a case runs the
//! compressible model, without it the isothermal one.
//!
//! Only the properties of the gas and the reference temperature ratio are keys. The
//! numerical constants of the model (defect differencing, sensor, blend schedule, upwind
//! Mach numbers) are measured defaults (spec section 13) and are not exposed.

use serde::{Deserialize, Serialize};

use super::KeyIssue;
use super::schema::*;

/// `[compressible]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CompressibleConfig {
    /// Ratio of specific heats. `gamma - 1` must be a ratio `p / q` of small integers
    /// (`q <= 8`, `1 <= p <= 16`): the kernels take its powers by Newton steps (spec 2.1).
    pub gamma: f64,
    /// Prandtl number.
    pub prandtl: f64,
    /// Turbulent Prandtl number, used with the subgrid viscosity.
    pub turbulent_prandtl: f64,
    /// Temperature ratio of the reference state on the lattice. The lattice speed of
    /// sound is `sqrt(gamma * theta / 3)`. 0.55 to 0.6 for transonic flow (spec 9).
    pub theta: f64,
    /// How the viscosity depends on the temperature.
    pub viscosity_law: ViscosityLaw,
    /// Static temperature of the reference state in K. Used by Sutherland's law only.
    pub temperature: f64,
    /// Sutherland constant in K.
    pub sutherland_temperature: f64,
    /// Energy variable of the temperature (spec 6.4).
    pub energy: EnergyVariable,
    /// Arithmetic of the macroscopic, collision and flux passes (spec 17.10). Left out, it is
    /// the integer path unless the slots of `[storage]` or the energy variable cannot take it
    /// (decision A-D1, [`resolve_defaults`]).
    pub arithmetic: CompArithmetic,
    /// `[compressible.amr]`: the acoustic demand of the multi-level run (spec 18.5).
    pub amr: CompAmrConfig,
}

/// `[compressible.amr]`: the acoustic demand of the refinement indicator of the
/// multi-level run (`docs/spec/amr_pool.md` 12.2 to 12.4, `compressible.md` 18.5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CompAmrConfig {
    /// Amplitude threshold of the pressure waves the grid follows, as a fraction of the
    /// free stream's dynamic pressure (`epsilon`, 4e-4 = 0.04 %, provisional). 0 turns
    /// the acoustic demand off.
    pub acoustic_threshold: f64,
    /// Cells per wavelength the acoustic demand keeps (`N`, 16).
    pub cells_per_wave: f64,
    // ==================== light grid: begin (amr_pool.md 12.1, 14.41, C-D67)
    /// The least flow the refinement follows: the difference of velocity between neighbouring
    /// cells (the velocity gradient, vorticity and strain), as a fraction of the free stream's
    /// speed (0.02 = 2 %). The flow indicator takes the gradients of velocity, density and
    /// temperature in one number, the velocity one times √3 (amr_pool.md 12.1), so the same
    /// floor asks for a relative difference of density or temperature of `√3 f U` with U in
    /// lattice units (1.3 % for U = 0.38). It
    /// refines no patch below it, whatever the cell budget leaves; the budget only bounds it
    /// from above. 0 (the default) leaves the threshold to the budget alone (S2).
    pub flow_threshold: f64,
    // ==================== light grid: end
    // ==================== thresholds by variable: begin (amr_pool.md 14.58, C-D90)
    /// The relative change of the density between neighbouring cells that asks for refinement
    /// (0.02 = 2 %). Not set: `√3 flow_threshold U` with U in lattice units, as above. 0 leaves
    /// the density out of the flow indicator. Needs `flow_threshold` > 0: where the budget
    /// raises the thresholds, those of all variables rise by the same factor.
    pub density_threshold: Option<f64>,
    /// The same for the temperature.
    pub temperature_threshold: Option<f64>,
    /// Patches merge where every variable lies below its threshold times this, in [0, 0.5): a
    /// refined cell sees half the change, so from 0.5 on it would merge again at once. 0 merges
    /// nothing. Not set: from `amr.quality` (0.4 at 0, 0.1 at 1).
    pub merge_ratio: Option<f64>,
    // ==================== thresholds by variable: end
    // ==================== levels of the walls: begin (amr_pool.md 14.60, C-D92)
    /// The finest level the thresholds above refine to. The levels from it to `amr.max_level`
    /// are then for the cells around the bodies alone, which always have the finest level, and
    /// the steps of one level down from them. Not set: `amr.max_level`.
    pub flow_max_level: Option<u8>,
    // ==================== levels of the walls: end
    // ==================== thresholds by distance: begin (amr_pool.md 14.61, C-D93)
    /// The distance from the walls (m) beyond which the thresholds of the flow (velocity, density
    /// and temperature) grow in proportion to the distance: at twice this distance a change
    /// between cells has to be twice as large to refine or to keep its cells. What a vortex does
    /// to the flow at the body falls off so; a strong one keeps its cells far away too. For runs
    /// that look at the body; not set: the same thresholds everywhere. The waves
    /// (`acoustic_threshold`) are followed as before.
    pub threshold_distance: Option<f64>,
    // ==================== thresholds by distance: end
}

impl Default for CompAmrConfig {
    fn default() -> Self {
        Self {
            acoustic_threshold: 4e-4,
            cells_per_wave: 16.0,
            flow_threshold: 0.0,
            density_threshold: None,
            temperature_threshold: None,
            merge_ratio: None,
            flow_max_level: None,
            threshold_distance: None,
        }
    }
}

impl Default for CompressibleConfig {
    fn default() -> Self {
        Self {
            gamma: 1.4,
            prandtl: 0.71,
            turbulent_prandtl: 0.9,
            theta: 1.0,
            viscosity_law: ViscosityLaw::Sutherland,
            temperature: 288.15,
            sutherland_temperature: 110.4,
            energy: EnergyVariable::Total,
            arithmetic: CompArithmetic::Int64,
            amr: CompAmrConfig::default(),
        }
    }
}

/// `compressible.viscosity_law`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViscosityLaw {
    /// `mu = mu_ref (T / T_ref)^(3/2) (T_ref + S) / (T + S)`.
    Sutherland,
    /// Dynamic viscosity fixed at its reference value.
    ConstantDynamic,
    /// Kinematic viscosity fixed at its reference value.
    ConstantKinematic,
}

/// `compressible.energy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnergyVariable {
    /// The total energy, conserved to the bit by the face fluxes (spec 6.4).
    Total,
    /// The entropy variable alone.
    Entropy,
}

/// `compressible.arithmetic` (spec 17.10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompArithmetic {
    /// Double precision, on fp64 or fx64 slots. Has no working range to leave.
    Fp64,
    /// The integer path (spec 17): 64-bit integers with 60 fractional bits on fx64 slots
    /// with `frac_bits = 60`, the total energy only. A run stops at the first step that
    /// leaves the working range of `docs/spec/fixedpoint.md` section 9. The default
    /// (decision A-D1).
    #[default]
    Int64,
}

/// Which of the keys that decide the defaults of a compressible case the text wrote.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Written {
    /// `[storage]` has a key.
    pub storage: bool,
    /// `compressible.arithmetic` is there.
    pub arithmetic: bool,
}

impl Written {
    /// The keys of a TOML document (a configuration file before its defaults).
    pub(super) fn of(doc: &toml::Table) -> Written {
        let table = |name: &str| doc.get(name).and_then(toml::Value::as_table);
        Written {
            storage: table("storage").is_some_and(|t| !t.is_empty()),
            arithmetic: table("compressible").is_some_and(|t| t.contains_key("arithmetic")),
        }
    }
}

/// The defaults of a compressible case that depend on the keys the file wrote (spec 17.10,
/// decision A-D1, 2026-12-08: the production runs are on the integer path):
///
/// * `compressible.arithmetic` left out is `"int64"`, unless `[storage]` was written with
///   slots the integer path cannot run on (anything but fx64 with 60 fractional bits) or the
///   energy variable is the entropy alone; then `"fp64"`, the arithmetic those slots and that
///   energy were chosen for.
/// * `[storage]` left out on the integer path is fx64 with 60 fractional bits, its only slots.
pub(super) fn resolve_defaults(config: &mut Config, written: Written) {
    let Some(comp) = config.compressible.as_mut() else {
        return;
    };
    let int_slots = config.storage.format == StorageFormat::Fx64 && config.storage.frac_bits == Some(60);
    if !written.arithmetic {
        comp.arithmetic = if (!written.storage || int_slots) && comp.energy == EnergyVariable::Total {
            CompArithmetic::Int64
        } else {
            CompArithmetic::Fp64
        };
    }
    if !written.storage && comp.arithmetic == CompArithmetic::Int64 {
        config.storage = StorageConfig {
            format: StorageFormat::Fx64,
            frac_bits: Some(60),
        };
    }
}

/// `(p, q)` with `gamma - 1 = p / q`, `q <= 8`, `1 <= p <= 16`; the rule of
/// `lbm_comp::thermo::rational_exponent`, which this crate does not depend on.
pub fn rational_exponent(gamma: f64) -> Option<(u32, u32)> {
    let e = gamma - 1.0;
    for q in 1..=8u32 {
        let p = (e * f64::from(q)).round();
        if (1.0..=16.0).contains(&p) && (p / f64::from(q) - e).abs() < 1e-12 {
            return Some((p as u32, q));
        }
    }
    None
}

/// The unit system of a compressible run (spec 16.4). The time step follows from the
/// physical speed of sound of the reference state, `dt0 = dx0 sqrt(gamma theta / 3) / c`,
/// so the Mach number of the lattice is the physical one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompUnits {
    /// Cell size of level 0 in m.
    pub dx0: f64,
    /// Time step of level 0 in s.
    pub dt0: f64,
    /// Density of the reference state in kg/m^3 (lattice density 1).
    pub density: f64,
    /// Ratio of specific heats.
    pub gamma: f64,
    /// Temperature ratio of the reference state.
    pub theta: f64,
    /// Static temperature of the reference state in K.
    pub temperature: f64,
    /// Speed of sound of the reference state in lattice units.
    pub lattice_sound_speed: f64,
    /// Reference velocity in lattice units.
    pub lattice_velocity: f64,
    /// Kinematic viscosity of the reference state on level 0, in lattice units.
    pub lattice_viscosity0: f64,
    /// Reference velocity over the speed of sound of the reference state.
    pub mach: f64,
    /// Reference velocity times reference length over viscosity.
    pub reynolds: f64,
}

impl CompUnits {
    /// The unit system of `config`; NaN times when `reference.sound_speed` is missing
    /// (a validated compressible configuration has it).
    pub fn new(config: &Config, comp: &CompressibleConfig) -> Self {
        let dx0 = config.domain.dx0;
        let lattice_sound_speed = (comp.gamma * comp.theta / 3.0).sqrt();
        let dt0 = match config.reference.sound_speed {
            Some(c) => lattice_sound_speed * dx0 / c,
            None => f64::NAN,
        };
        let lattice_velocity = config.reference.velocity * dt0 / dx0;
        Self {
            dx0,
            dt0,
            density: config.fluid.density,
            gamma: comp.gamma,
            theta: comp.theta,
            temperature: comp.temperature,
            lattice_sound_speed,
            lattice_velocity,
            lattice_viscosity0: config.fluid.viscosity * dt0 / (dx0 * dx0),
            mach: lattice_velocity / lattice_sound_speed,
            reynolds: config.reference.velocity * config.reference.length
                / config.fluid.viscosity,
        }
    }

    /// Physical velocity of one lattice velocity unit, in m/s.
    pub fn velocity_scale(&self) -> f64 {
        self.dx0 / self.dt0
    }

    /// A physical velocity in lattice units.
    pub fn velocity_to_lattice(&self, v: [f64; 3]) -> [f64; 3] {
        let s = self.dt0 / self.dx0;
        v.map(|c| c * s)
    }

    /// Pressure in Pa of one lattice pressure unit (`rho theta / 3`).
    pub fn pressure_scale(&self) -> f64 {
        self.density * self.velocity_scale() * self.velocity_scale()
    }

    /// Lattice pressure of the reference state, `theta / 3`.
    pub fn reference_pressure(&self) -> f64 {
        self.theta / 3.0
    }

    /// The lattice pressure of a pressure in Pa relative to the reference state.
    pub fn pressure_to_lattice(&self, pressure: f64) -> f64 {
        self.reference_pressure() + pressure / self.pressure_scale()
    }

    /// The pressure in Pa relative to the reference state of a lattice pressure.
    pub fn pressure_to_pa(&self, p: f64) -> f64 {
        (p - self.reference_pressure()) * self.pressure_scale()
    }

    /// Temperature in K of a lattice temperature ratio.
    pub fn temperature_of(&self, theta: f64) -> f64 {
        self.temperature * theta / self.theta
    }

    /// The outward density derivative per cell (lattice units) of an outward pressure
    /// derivative in Pa/m, by the isentropic relation `d rho = d p / c^2`.
    pub fn density_gradient(&self, pressure_gradient: f64) -> f64 {
        let dp = pressure_gradient * self.dx0 / self.pressure_scale();
        dp / (self.lattice_sound_speed * self.lattice_sound_speed)
    }

    /// The outward velocity derivative per cell (lattice units) of one in 1/s.
    pub fn velocity_gradient(&self, gradient: [f64; 3]) -> [f64; 3] {
        gradient.map(|g| g * self.dt0)
    }

    /// Simulated time in s after `steps` steps of level 0.
    pub fn time(&self, steps: u64) -> f64 {
        steps as f64 * self.dt0
    }
}

impl Config {
    /// The unit system of a compressible case; `None` without `[compressible]`.
    pub fn compressible_units(&self) -> Option<CompUnits> {
        self.compressible.as_ref().map(|c| CompUnits::new(self, c))
    }

    // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
    /// Field bytes per cell of the compressible step of this case on the pool:
    /// [`POOL_BYTES_PER_CELL`], and [`POOL_SA_BYTES_PER_CELL`] with the Spalart-Allmaras
    /// model; with the k-omega SST model these and [`POOL_SST_BYTES_PER_CELL`].
    pub fn pool_bytes_per_cell(&self) -> u64 {
        match self.turbulence.model {
            TurbulenceModel::Subgrid => POOL_BYTES_PER_CELL,
            TurbulenceModel::Sa | TurbulenceModel::SaDdes => POOL_BYTES_PER_CELL + POOL_SA_BYTES_PER_CELL,
            TurbulenceModel::Sst | TurbulenceModel::SstDdes => POOL_BYTES_PER_CELL + POOL_SA_BYTES_PER_CELL + POOL_SST_BYTES_PER_CELL,
        }
    }
    // ==================== turbulence: end
}

/// The checks of a case with `[compressible]`: the table's values, and what the
/// compressible run does not take yet (spec 16.4, 16.5).
pub(super) fn issues(config: &Config) -> Vec<KeyIssue> {
    let Some(comp) = &config.compressible else {
        return Vec::new();
    };
    let mut issues = Vec::new();
    let mut add = |key: &str, reason: String| {
        issues.push(KeyIssue {
            key: key.to_string(),
            reason,
        })
    };
    let positive = |v: f64| v.is_finite() && v > 0.0;
    // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
    if config.turbulence.model.transported() {
        let model = config.turbulence.model.name();
        if config.max_level() == 0 {
            add(
                "turbulence.model",
                format!(
                    "\"{model}\" runs on the grid with refinement: the case needs amr.max_level of 1 or more (docs/spec/turbulence.md 9.8)"
                ),
            );
        }
        if let Some(g) = config.geometry.iter().find(|g| g.surface != SurfaceModel::WallModel) {
            add(
                "turbulence.model",
                format!(
                    "\"{model}\" needs surface = \"wall_model\" on every body, `{}` has another (docs/spec/turbulence.md 4)",
                    g.file
                ),
            );
        }
        if comp.energy != EnergyVariable::Total {
            add(
                "turbulence.model",
                format!("\"{model}\" needs compressible.energy = \"total\" (docs/spec/turbulence.md 8)"),
            );
        }
    }
    // ==================== turbulence: end
    // ==================== wall columns: begin (docs/spec/wall_column.md)
    if config.turbulence.wall_columns {
        if !config.turbulence.model.transported() {
            add(
                "turbulence.wall_columns",
                "the columns carry the values of a turbulence model (nu~, or k and omega): set turbulence.model (docs/spec/wall_column.md)"
                    .to_string(),
            );
        }
        if config.geometry.is_empty() {
            add("turbulence.wall_columns", "no [[geometry]]: there are no walls for the columns".to_string());
        }
    }
    // ==================== wall columns: end
    if !(comp.gamma.is_finite() && comp.gamma > 1.0) {
        add(
            "compressible.gamma",
            format!("must be a number above 1 (got {})", comp.gamma),
        );
    } else if rational_exponent(comp.gamma).is_none() {
        add(
            "compressible.gamma",
            format!(
                "gamma - 1 must be a ratio p / q of integers with q <= 8 and 1 <= p <= 16, such as 2/5 for 1.4 (got {})",
                comp.gamma
            ),
        );
    }
    for (key, value) in [
        ("compressible.prandtl", comp.prandtl),
        ("compressible.turbulent_prandtl", comp.turbulent_prandtl),
        ("compressible.theta", comp.theta),
        ("compressible.temperature", comp.temperature),
        ("compressible.sutherland_temperature", comp.sutherland_temperature),
    ] {
        if !positive(value) {
            add(key, format!("must be a positive number (got {value})"));
        }
    }
    if comp.arithmetic == CompArithmetic::Int64 {
        if config.storage.format != StorageFormat::Fx64 || config.storage.frac_bits != Some(60) {
            add(
                "compressible.arithmetic",
                "\"int64\" runs on fx64 slots with 60 fractional bits: set storage.format = \"fx64\" and storage.frac_bits = 60, or leave [storage] out".to_string(),
            );
        }
        if comp.energy != EnergyVariable::Total {
            add(
                "compressible.arithmetic",
                "\"int64\" takes the total energy only (spec 17.2): set compressible.energy = \"total\" or arithmetic = \"fp64\"".to_string(),
            );
        }
    }
    if config.reference.lattice_velocity.is_some() {
        add(
            "reference.lattice_velocity",
            "the compressible model takes its time step from reference.sound_speed only: the Mach number is a physical quantity".to_string(),
        );
    }
    if config.reference.sound_speed.is_none() {
        add(
            "reference.sound_speed",
            "required with [compressible]: the speed of sound of the reference state fixes the time step".to_string(),
        );
    }
    let free_stream = config.frame.free_stream;
    for face in Face::ALL {
        let key = format!("boundary.{}", face.key());
        let (layer, undisturbed) = match config.face(face) {
            BoundaryCondition::Wall { .. } => {
                add(
                    &format!("{key}.type"),
                    "walls are not part of the compressible model yet (wall work W4): use symmetry, an open face or periodic".to_string(),
                );
                continue;
            }
            BoundaryCondition::Periodic {} | BoundaryCondition::Symmetry {} => continue,
            BoundaryCondition::VelocityInlet {
                velocity, layer, ..
            } => (layer, velocity == [0.0; 3]),
            BoundaryCondition::PressureOutlet {
                pressure, layer, ..
            } => (layer, pressure == 0.0),
            BoundaryCondition::Outflow { layer, .. } => (layer, true),
            BoundaryCondition::FarField {
                velocity,
                pressure,
                layer,
            } => (layer, velocity == [0.0; 3] && pressure == 0.0),
        };
        let Some(layer) = layer else { continue };
        if layer.viscosity_added.is_some() || layer.viscosity_thickness.is_some() {
            add(
                &format!("{key}.layer.viscosity_added"),
                "the compressible layers do not raise the viscosity (spec 14.8)".to_string(),
            );
        }
        if !undisturbed {
            add(
                &format!("{key}.layer"),
                format!(
                    "with [compressible] every layer pulls towards the one undisturbed state (free stream {free_stream:?} m/s, pressure 0; spec 14.6): a face with a layer must prescribe velocity 0 and pressure 0"
                ),
            );
        }
    }
    // ==================== compressible wall stages: begin (docs/spec/wall_kernel.md W4)
    // Bodies take the compressible wall stages of the kernels (wall_kernel.md 8.9): no-slip
    // or wall-model surfaces and the total energy, in either arithmetic on any slots (the
    // integer path checks R5 of the wall nodes, 8.10).
    if !config.geometry.is_empty() {
        if let Some(g) = config.geometry.iter().find(|g| g.surface == SurfaceModel::FreeSlip) {
            add(
                "geometry",
                format!(
                    "`{}`: surface = \"free_slip\" is not part of the compressible wall stages (no_slip and wall_model only)",
                    g.file
                ),
            );
        }
        if comp.energy != EnergyVariable::Total {
            add(
                "geometry",
                "bodies need compressible.energy = \"total\": the compressible wall stages carry the total energy (wall_kernel.md 8)"
                    .to_string(),
            );
        }
    }
    // ==================== compressible wall stages: end
    if config.frame.omega != 0.0 {
        add(
            "frame.omega",
            "a turning frame is not part of the compressible model".to_string(),
        );
    }
    // the schedule commands the free stream and the open faces (spec 19.1)
    for (i, entry) in config.schedule.iter().enumerate() {
        let taken = entry.key == "frame.free_stream"
            || entry.key.strip_prefix("boundary.").is_some_and(|rest| {
                rest.split_once('.').is_some_and(|(_, what)| {
                    matches!(what, "velocity" | "pressure" | "pressure_gradient" | "velocity_gradient")
                })
            });
        if !taken {
            add(
                &format!("schedule[{i}].key"),
                format!(
                    "`{}`: the compressible run commands frame.free_stream and the values of the open faces (spec 19.1)",
                    entry.key
                ),
            );
        }
    }
    let not_yet = [
        ("rotating", !config.rotating.is_empty()),
        ("rotating_wall", !config.rotating_wall.is_empty()),
    ];
    // the start from a file (spec 20): the source has no turning frame
    if config.initial.as_ref().is_some_and(|i| i.frame.omega != 0.0) {
        add(
            "initial.frame.omega",
            "the compressible model has no turning frame (spec 20.1)".to_string(),
        );
    }
    for (key, given) in not_yet {
        if given {
            add(
                key,
                "not taken by the compressible run yet (spec 16.5)".to_string(),
            );
        }
    }
    // the multi-level run on the AMR pool (spec 18)
    let a = &comp.amr;
    if !(a.acoustic_threshold >= 0.0 && a.acoustic_threshold.is_finite()) {
        add(
            "compressible.amr.acoustic_threshold",
            format!("{} must be finite and not negative", a.acoustic_threshold),
        );
    }
    if !(a.cells_per_wave >= 2.0 && a.cells_per_wave.is_finite()) {
        add(
            "compressible.amr.cells_per_wave",
            format!("{} must be finite and at least 2", a.cells_per_wave),
        );
    }
    // ==================== light grid: begin (amr_pool.md 14.41, C-D67)
    if !(a.flow_threshold >= 0.0 && a.flow_threshold < 1.0) {
        add(
            "compressible.amr.flow_threshold",
            format!("{} must lie in [0, 1): a fraction of the free stream's speed", a.flow_threshold),
        );
    }
    // ==================== light grid: end
    // ==================== thresholds by variable: begin (amr_pool.md 14.58, C-D90)
    for (key, value) in [
        ("compressible.amr.density_threshold", a.density_threshold),
        ("compressible.amr.temperature_threshold", a.temperature_threshold),
    ] {
        let Some(v) = value else { continue };
        if !(0.0..1.0).contains(&v) {
            add(key, format!("{v} must lie in [0, 1): a relative change between neighbouring cells"));
        } else if v > 0.0 && !(a.flow_threshold > 0.0 && config.frame.free_stream != [0.0; 3]) {
            add(
                key,
                "needs compressible.amr.flow_threshold above 0 and a free stream: the thresholds of the variables keep their ratio to the velocity's (amr_pool.md 14.58)"
                    .to_string(),
            );
        }
    }
    if let Some(r) = a.merge_ratio
        && !(0.0..0.5).contains(&r)
    {
        add(
            "compressible.amr.merge_ratio",
            format!("{r} must lie in [0, 0.5): a refined cell sees half the change (amr_pool.md 12.1)"),
        );
    }
    // ==================== thresholds by variable: end
    // ==================== levels of the walls: begin (amr_pool.md 14.60, C-D92)
    if let Some(l) = a.flow_max_level
        && l > config.max_level()
    {
        add(
            "compressible.amr.flow_max_level",
            format!("{l} lies above the finest level of the grid, {}", config.max_level()),
        );
    }
    // ==================== levels of the walls: end
    // ==================== thresholds by distance: begin (amr_pool.md 14.61, C-D93)
    if let Some(d) = a.threshold_distance {
        if !(d > 0.0 && d.is_finite()) {
            add("compressible.amr.threshold_distance", format!("{d} must be a finite length above 0 (m)"));
        } else if config.geometry.is_empty() {
            add(
                "compressible.amr.threshold_distance",
                "needs [[geometry]]: the thresholds grow with the distance from its walls".to_string(),
            );
        }
    }
    // ==================== thresholds by distance: end
    if config.max_level() > 0 {
        if config.cell_limit(config.pool_bytes_per_cell()).is_none() {
            add(
                "amr.max_cells",
                "the compressible run with refinement needs amr.max_cells or amr.memory_gb: the flow indicator's threshold fills the cell budget (spec 18.5)"
                    .to_string(),
            );
        }
        // ==================== compressible pool walls: begin (amr_pool.md 14.26)
        // bodies take the wall stages on the finest level of the pool (amr_pool.md 14.26); the
        // checks of the single level above hold for them too
        // ==================== compressible pool walls: end
        if config.max_level() > 10 {
            add(
                "amr.max_level",
                format!("{} levels below level 0; the compressible run takes at most 10", config.max_level()),
            );
        }
    }
    issues
}

/// Field bytes per cell of the compressible step on the pool, AA (spec 18.5): F 216, M 64
/// (eight values since the Spalart-Allmaras model, `docs/spec/turbulence.md` 9.1, with the
/// model on or off), A 8, E 8, r 4, face fluxes 24, flags 1, masks 1.
pub const POOL_BYTES_PER_CELL: u64 = 326;

/// Field bytes per cell the Spalart-Allmaras model adds (`docs/spec/turbulence.md` 9.1): `nu~`
/// 8 and the wall distance 4.
pub const POOL_SA_BYTES_PER_CELL: u64 = 12;

/// Field bytes per cell the k-omega SST model adds to those of the Spalart-Allmaras model, whose
/// `nu~` is its `k` (`docs/spec/turbulence.md` 14.8): `omega` and `S F2` 16, and the copies of
/// `omega` and of the eddy viscosity of the step 16.
pub const POOL_SST_BYTES_PER_CELL: u64 = 32;

/// Advice about a compressible case: what the compressible run leaves out, and values
/// that are valid but unusual. Nothing here stops a run.
pub(super) fn lints(config: &Config) -> Vec<String> {
    let mut lints = Vec::new();
    if !config.devices.cpu_nodes.is_empty() && config.max_level() == 0 {
        lints.push(
            "devices.cpu_nodes is used by compressible runs with refinement levels only (the AMR pool); this single-level run ignores it"
                .to_string(),
        );
    }
    let Some(units) = config.compressible_units() else {
        return lints;
    };
    if units.lattice_viscosity0.is_finite() && units.lattice_viscosity0 < 1e-5 {
        lints.push(format!(
            "the lattice viscosity of the reference state is {:.3e}; the run relies on the subgrid model",
            units.lattice_viscosity0
        ));
    }
    if let Some(init) = &config.initial {
        if config.startup.ramp_time.is_some_and(|t| t > 0.0) {
            lints.push(
                "startup.ramp_time: the start from [initial] has the flow of the file, so there is no start-up ramp (spec 20.1); [[schedule]] entries without a duration still take the ramp time"
                    .to_string(),
            );
        }
        if init.columns.eddy_viscosity.is_some() {
            lints.push(
                "initial.columns.eddy_viscosity: the compressible start computes the subgrid viscosity of its first collision from the velocity gradients; the column is not read"
                    .to_string(),
            );
        }
    }
    for field in [Field::Flags, Field::FluidFraction] {
        if config.output.vtk.fields.contains(&field) {
            lints.push(format!(
                "output.vtk.fields: the compressible run does not write `{}`; it is left out",
                field.name()
            ));
        }
    }
    // the walls of the bodies on the pool (amr_pool.md 14.34)
    if config.geometry.is_empty() {
        if config.output.surface.interval > 0 {
            lints.push("output.surface: the case has no [[geometry]]; no wall files are written".to_string());
        }
        if config.output.forces.interval > 0 {
            lints.push("output.forces: the case has no [[geometry]]; no force rows are written".to_string());
        }
    } else if config.output.surface.interval > 0
        && config.output.surface.fields.contains(&crate::config::SurfaceField::HeatFlux)
    {
        lints.push(
            "output.surface.fields: the walls of the compressible run are adiabatic; `heat_flux` is left out".to_string(),
        );
    }
    if config.run.stop {
        lints.push("run.stop is true: the run will stop at the first step boundary".to_string());
    }
    if config.max_level() > 0 {
        let list = &config.amr.regrid_interval;
        match list.first() {
            None | Some(0) => lints.push(
                "amr.regrid_interval is empty or 0: the grid of the compressible run stays at level 0 (spec 18.4)"
                    .to_string(),
            ),
            Some(&i) if i % 2 == 1 => lints.push(format!(
                "amr.regrid_interval = {i}: the AA layout regrids after even steps only; the run regrids every {} steps (spec 18.4)",
                2 * i
            )),
            Some(_) => {}
        }
        if list.len() > 1 {
            lints.push(
                "amr.regrid_interval: the compressible run regrids every level at once; entries after the first are not used (spec 18.4)"
                    .to_string(),
            );
        }
        if config.frame.free_stream == [0.0; 3] && config.compressible.as_ref().is_some_and(|c| c.amr.acoustic_threshold > 0.0) {
            lints.push(
                "no free stream: the acoustic demand of the refinement is off (amr_pool.md 12.2)".to_string(),
            );
        }
        // ==================== light grid: begin (amr_pool.md 14.41, C-D67)
        if config.frame.free_stream == [0.0; 3] && config.compressible.as_ref().is_some_and(|c| c.amr.flow_threshold > 0.0) {
            lints.push(
                "no free stream: compressible.amr.flow_threshold has no speed to scale and is off (amr_pool.md 14.41)".to_string(),
            );
        }
        // ==================== light grid: end
    }
    if config.compressible.as_ref().is_some_and(|c| c.arithmetic == CompArithmetic::Int64) && units.theta > 1.0 {
        lints.push(format!(
            "compressible.theta = {}: the stored-value limits of the integer path hold the equilibrium up to theta of about 1 (spec 17.9); a hotter flow may stop at its first step",
            units.theta
        ));
    }
    lints
}

#[cfg(test)]
mod tests {
    use super::*;
    use toml::Value;

    const CASE: &str = r#"
[case]
name = "box"
[reference]
length = 1.0
velocity = 255.0
sound_speed = 340.0
[fluid]
density = 1.2
viscosity = 1.5e-5
[domain]
min = [0.0, 0.0, 0.0]
max = [0.16, 0.08, 0.08]
dx0 = 0.01
periodic = [false, true, true]
[frame]
free_stream = [255.0, 0.0, 0.0]
[boundary.xmin]
type = "far_field"
[boundary.xmax]
type = "far_field"
[boundary.xmax.layer]
kind = "pml"
thickness = 0.08
attenuation = 1.2
[compressible]
theta = 0.55
"#;

    #[test]
    fn a_compressible_case_reads_and_converts_its_units() {
        let config = Config::from_toml_str(CASE).expect("valid");
        let comp = config.compressible.as_ref().expect("table");
        assert_eq!(comp.gamma, 1.4);
        assert_eq!(comp.viscosity_law, ViscosityLaw::Sutherland);
        assert_eq!(comp.energy, EnergyVariable::Total);
        let u = config.compressible_units().expect("units");
        let cs = (1.4f64 * 0.55 / 3.0).sqrt();
        assert!((u.lattice_sound_speed - cs).abs() < 1e-15);
        assert!((u.dt0 - cs * 0.01 / 340.0).abs() < 1e-18);
        assert!((u.mach - 0.75).abs() < 1e-12, "{}", u.mach);
        assert_eq!(u.pressure_to_lattice(0.0), 0.55 / 3.0);
        let p = u.pressure_to_lattice(1000.0);
        assert!((u.pressure_to_pa(p) - 1000.0).abs() < 1e-9);
        // round trip through TOML
        let text = config.to_toml_string().expect("toml");
        assert_eq!(Config::from_toml_str(&text).expect("again"), config);
        // the isothermal advice is not given
        assert!(config.lints().iter().all(|l| !l.contains("low-Mach")));
    }

    /// The issues of `CASE` with `from` replaced by `to`.
    fn issues_of(from: &str, to: &str) -> Vec<KeyIssue> {
        assert!(CASE.contains(from), "{from}");
        match Config::from_toml_str(&CASE.replacen(from, to, 1)) {
            Ok(_) => Vec::new(),
            Err(e) => e.issues(),
        }
    }

    #[test]
    fn what_the_compressible_run_does_not_take_is_refused() {
        let refused = |from: &str, to: &str, key: &str| {
            let issues = issues_of(from, to);
            assert!(
                issues.iter().any(|i| i.key == key),
                "{to}: expected an issue with `{key}`, got {issues:?}"
            );
        };
        // gamma - 1 = 0.37 is not a small ratio
        refused("theta = 0.55", "theta = 0.55
gamma = 1.37", "compressible.gamma");
        refused("theta = 0.55", "theta = -1.0", "compressible.theta");
        refused(
            "sound_speed = 340.0",
            "lattice_velocity = 0.1",
            "reference.lattice_velocity",
        );
        refused("sound_speed = 340.0", "lattice_velocity = 0.1", "reference.sound_speed");
        // a face left out is a wall
        refused(
            "[boundary.xmin]
type = \"far_field\"
",
            "",
            "boundary.xmin.type",
        );
        refused(
            "attenuation = 1.2",
            "attenuation = 1.2
viscosity_thickness = 0.02
viscosity_added = 0.01",
            "boundary.xmax.layer.viscosity_added",
        );
        // a layer pulls towards the free stream, so its face must prescribe it
        refused(
            "[boundary.xmax]
type = \"far_field\"",
            "[boundary.xmax]
type = \"far_field\"
pressure = 100.0",
            "boundary.xmax.layer",
        );
        // the schedule commands the free stream and the open faces (spec 19.1)
        assert!(issues_of(
            "[compressible]",
            "[[schedule]]
key = \"frame.free_stream\"
start = 0.0
value = [200.0, 0.0, 0.0]
[[schedule]]
key = \"boundary.xmax.pressure\"
start = 0.001
value = 50.0
duration = 0.0
[compressible]",
        )
        .is_empty());
        refused(
            "[compressible]",
            "[[schedule]]
key = \"frame.omega\"
start = 0.0
value = 1.0
[compressible]",
            "schedule[0].key",
        );
        // gamma 1.4 = 1 + 2/5 and the defaults are accepted
        assert!(issues_of("theta = 0.55", "theta = 0.6
gamma = 1.4").is_empty());
        assert_eq!(rational_exponent(1.4), Some((2, 5)));
        assert_eq!(rational_exponent(4.0 / 3.0), Some((1, 3)));
        assert_eq!(rational_exponent(1.37), None);
    }

    #[test]
    fn the_integer_path_needs_fx64_slots_with_60_bits_and_the_total_energy() {
        let int = "[compressible]\narithmetic = \"int64\"";
        let slots = "[storage]\nformat = \"fx64\"\nfrac_bits = 60\n[compressible]\narithmetic = \"int64\"";
        let keys = |issues: Vec<KeyIssue>| issues.into_iter().map(|i| i.key).collect::<Vec<_>>();
        // without [storage] the integer path takes its own slots
        assert!(issues_of("[compressible]", int).is_empty());
        let fp64_slots = "[storage]\nformat = \"fp64\"\n[compressible]\narithmetic = \"int64\"";
        assert_eq!(keys(issues_of("[compressible]", fp64_slots)), ["compressible.arithmetic"]);
        let wrong_bits = slots.replace("frac_bits = 60", "frac_bits = 40");
        assert_eq!(keys(issues_of("[compressible]", &wrong_bits)), ["compressible.arithmetic"]);
        let entropy = format!("{slots}\nenergy = \"entropy\"");
        assert_eq!(keys(issues_of("[compressible]", &entropy)), ["compressible.arithmetic"]);
        assert!(issues_of("[compressible]", slots).is_empty());
        let config = Config::from_toml_str(&CASE.replacen("[compressible]", slots, 1)).expect("valid");
        assert_eq!(config.compressible.as_ref().unwrap().arithmetic, CompArithmetic::Int64);
        // the key survives a round trip
        assert_eq!(CompressibleConfig::default().arithmetic, CompArithmetic::Int64);
        let text = config.to_toml_string().expect("toml");
        assert_eq!(Config::from_toml_str(&text).expect("again"), config);
        // a hot reference state is valid but gets a note
        let hot = CASE.replacen("[compressible]", slots, 1).replace("theta = 0.55", "theta = 1.2");
        let lints = Config::from_toml_str(&hot).expect("valid").lints();
        assert!(lints.iter().any(|l| l.contains("integer path")), "{lints:?}");
    }

    /// Decision A-D1 (spec 17.10): the integer path is the default, with its slots when
    /// `[storage]` is left out; written slots it cannot run on, or the entropy alone, keep fp64.
    #[test]
    fn the_integer_path_is_the_default_where_the_slots_allow_it() {
        let read = |from: &str, to: &str| {
            let config = Config::from_toml_str(&CASE.replacen(from, to, 1)).expect("valid");
            let arithmetic = config.compressible.as_ref().unwrap().arithmetic;
            (arithmetic, config.storage.format, config.storage.frac_bits)
        };
        let int = (CompArithmetic::Int64, StorageFormat::Fx64, Some(60));
        // nothing written: the integer path on fx64 slots with 60 bits
        assert_eq!(read("[compressible]", "[compressible]"), int);
        let config = Config::from_toml_str(CASE).unwrap();
        assert_eq!(Config::from_toml_str(&config.to_toml_string().unwrap()).unwrap(), config);
        // fx64 slots with 60 bits written: the integer path
        assert_eq!(read("[compressible]", "[storage]\nformat = \"fx64\"\nfrac_bits = 60\n[compressible]"), int);
        // other slots written: fp64 on them
        assert_eq!(
            read("[compressible]", "[storage]\nformat = \"fp64\"\n[compressible]"),
            (CompArithmetic::Fp64, StorageFormat::Fp64, None)
        );
        assert_eq!(
            read("[compressible]", "[storage]\nformat = \"fx64\"\nfrac_bits = 50\n[compressible]"),
            (CompArithmetic::Fp64, StorageFormat::Fx64, Some(50))
        );
        // fp64 asked for: the storage default stays fp64
        assert_eq!(
            read("[compressible]", "[compressible]\narithmetic = \"fp64\""),
            (CompArithmetic::Fp64, StorageFormat::Fp64, None)
        );
        // the entropy alone: fp64
        assert_eq!(
            read("[compressible]", "[compressible]\nenergy = \"entropy\""),
            (CompArithmetic::Fp64, StorageFormat::Fp64, None)
        );
        // an isothermal case keeps its storage default
        let iso = Config::from_toml_str(&CASE.replace("[compressible]\ntheta = 0.55\n", "")).map(|c| c.storage.format);
        assert!(iso.is_err() || iso.unwrap() == StorageFormat::Fp64);
    }

    /// The refinement thresholds by variable (amr_pool.md 14.58): what is read, what is refused
    /// and that a run takes them while it goes.
    #[test]
    fn the_refinement_thresholds_are_given_by_variable() {
        let table = |keys: &str| format!("[compressible.amr]\n{keys}\n[compressible]");
        let keys = |list: &str| issues_of("[compressible]", &table(list)).into_iter().map(|i| i.key).collect::<Vec<_>>();
        let good = "flow_threshold = 0.02\ndensity_threshold = 0.01\ntemperature_threshold = 0.0\nmerge_ratio = 0.4";
        assert!(keys(good).is_empty());
        let text = CASE.replacen("[compressible]", &table(good), 1);
        let config = Config::from_toml_str(&text).expect("valid");
        let amr = &config.compressible.as_ref().unwrap().amr;
        assert_eq!(
            (amr.density_threshold, amr.temperature_threshold, amr.merge_ratio),
            (Some(0.01), Some(0.0), Some(0.4))
        );
        assert_eq!(Config::from_toml_str(&config.to_toml_string().unwrap()).unwrap(), config);
        let plain = Config::from_toml_str(CASE).unwrap();
        let amr = &plain.compressible.as_ref().unwrap().amr;
        assert_eq!((amr.density_threshold, amr.temperature_threshold, amr.merge_ratio), (None, None, None));

        // the ratio to the velocity's threshold needs that threshold; leaving a variable out does not
        assert_eq!(keys("density_threshold = 0.01"), ["compressible.amr.density_threshold"]);
        assert!(keys("density_threshold = 0.0").is_empty());
        assert_eq!(keys("flow_threshold = 0.02\ntemperature_threshold = 1.0"), ["compressible.amr.temperature_threshold"]);
        assert_eq!(keys("merge_ratio = 0.5"), ["compressible.amr.merge_ratio"]);
        assert_eq!(keys("merge_ratio = -0.1"), ["compressible.amr.merge_ratio"]);

        // while the run goes: set, refused and put back to not set
        for (key, value) in [
            ("flow_threshold", 0.05),
            ("density_threshold", 0.03),
            ("temperature_threshold", 0.02),
            ("acoustic_threshold", 5e-3),
            ("cells_per_wave", 12.0),
            ("merge_ratio", 0.3),
        ] {
            let key = format!("compressible.amr.{key}");
            let (_, diff) = config.set(&key, Some(Value::Float(value))).unwrap_or_else(|e| panic!("{key}: {e:?}"));
            assert!(diff.applied.iter().any(|c| c.key == key), "{key}: {diff:?}");
        }
        assert!(config.set("compressible.amr.merge_ratio", Some(Value::Float(0.6))).is_err());
        let (after, _) = config.set("compressible.amr.merge_ratio", None).expect("optional");
        assert_eq!(after.compressible.unwrap().amr.merge_ratio, None);
    }

    /// The finest level of the flow's own refinement (amr_pool.md 14.60): not above the grid's,
    /// and a run takes it while it goes.
    #[test]
    fn the_flow_may_stop_below_the_level_of_the_walls() {
        let table =
            |level: u8| format!("[compressible.amr]\nflow_max_level = {level}\n[amr]\nmax_level = 4\nmemory_gb = 1.0\n[compressible]");
        let keys = |level: u8| issues_of("[compressible]", &table(level)).into_iter().map(|i| i.key).collect::<Vec<_>>();
        assert!(keys(2).is_empty() && keys(4).is_empty(), "{:?} {:?}", keys(2), keys(4));
        assert_eq!(keys(5), ["compressible.amr.flow_max_level"]);
        let config = Config::from_toml_str(&CASE.replacen("[compressible]", &table(2), 1)).expect("valid");
        assert_eq!(config.compressible.as_ref().unwrap().amr.flow_max_level, Some(2));
        assert_eq!(Config::from_toml_str(&config.to_toml_string().unwrap()).unwrap(), config);
        let key = "compressible.amr.flow_max_level";
        let (_, diff) = config.set(key, Some(Value::Integer(3))).expect("a runtime key");
        assert!(diff.applied.iter().any(|c| c.key == key), "{diff:?}");
        assert!(config.set(key, Some(Value::Integer(5))).is_err());
        assert_eq!(config.set(key, None).expect("optional").0.compressible.unwrap().amr.flow_max_level, None);
    }

    /// The distance from the walls beyond which the thresholds grow (amr_pool.md 14.61): a length,
    /// and a case with bodies.
    #[test]
    fn the_thresholds_may_grow_with_the_distance_from_the_walls() {
        let table = |d: &str| format!("[compressible.amr]\nthreshold_distance = {d}\n[compressible]");
        let body = "\n[[geometry]]\nfile = \"body.stl\"\nsurface = \"wall_model\"\n";
        let keys = |d: &str, body: &str| {
            let text = CASE.replacen("[compressible]", &table(d), 1) + body;
            match Config::from_toml_str(&text) {
                Ok(_) => Vec::new(),
                Err(e) => vec![e.to_string()],
            }
        };
        assert!(keys("0.5", body).is_empty(), "{:?}", keys("0.5", body));
        for (d, b) in [("0.0", body), ("-1.0", body), ("0.5", "")] {
            let got = keys(d, b);
            assert!(got.len() == 1 && got[0].contains("compressible.amr.threshold_distance"), "{d}: {got:?}");
        }
    }

    /// The wall columns (docs/spec/wall_column.md): off without the key, kept by writing the case,
    /// and refused without walls or without nu~.
    #[test]
    fn the_wall_columns_need_walls_and_the_model() {
        let body = "\n[[geometry]]\nfile = \"body.stl\"\nsurface = \"wall_model\"\n";
        let amr = "[amr]\nmax_level = 1\nmemory_gb = 1.0\n";
        let case = |turbulence: &str, body: &str| Config::from_toml_str(&format!("{CASE}{body}\n{amr}[turbulence]\n{turbulence}\n"));
        assert!(!case("model = \"sa\"", body).expect("valid").turbulence.wall_columns);
        let on = case("model = \"sa\"\nwall_columns = true", body).expect("valid");
        assert!(on.turbulence.wall_columns);
        assert_eq!(Config::from_toml_str(&on.to_toml_string().unwrap()).unwrap(), on);
        for (t, b) in [("wall_columns = true", body), ("model = \"sa\"\nwall_columns = true", "")] {
            let e = case(t, b).expect_err("refused").to_string();
            assert!(e.contains("turbulence.wall_columns"), "{t}: {e}");
        }
    }
}
