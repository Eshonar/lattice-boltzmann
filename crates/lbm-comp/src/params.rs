//! Parameters of the compressible model (proposal `docs/spec/compressible.md`, section 2).

use lbm_ref::Params;

/// How the viscosity follows the local state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ViscLaw {
    /// Kinematic viscosity `nu` fixed, as in `docs/spec/collision.md`. The reduction to the
    /// isothermal operator is checked with this law.
    Kinematic,
    /// Dynamic viscosity fixed: `mu = nu` (the parameter is read as `mu` at density 1),
    /// kinematic viscosity `mu / rho`.
    Dynamic,
    /// Sutherland's law, `mu = nu (t)^(3/2) (1 + s) / (t + s)` with `t = theta / theta_ref`
    /// and `s` the Sutherland temperature over the reference temperature (110.4 K / T_ref
    /// for air). Only `+ - * / sqrt`, so the kernels can evaluate it bit for bit.
    Sutherland {
        /// Temperature ratio at which the dynamic viscosity is `nu`.
        theta_ref: f64,
        /// Sutherland constant over the reference temperature.
        s: f64,
    },
}

/// Discretisation of the finite-difference part of the lattice defect source (spec 4.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DefectScheme {
    /// No source: the operator of `collision.md` with the theta equilibrium only.
    Off,
    /// Central difference over the two neighbours.
    Central,
    /// First-order difference on the upwind side of the cell's own velocity component.
    Upwind,
    /// The central difference minus `beta (u_a / |u|)` times half the second difference:
    /// central where `beta = 0`, first-order upwind along the flow where `beta = 1`. `beta`
    /// follows the local Mach number as [`CompParams::upwind_mach`] sets. A central
    /// difference cannot see the two-cell mode, which grows at the rate `2 (u_a^2 - c^2)` in
    /// a supersonic direction (spec 4.2).
    Characteristic,
}

/// Shock sensor and the dissipation it adds (spec section 7).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sensor {
    /// Sensor on.
    pub on: bool,
    /// Compression strength `s = -div(u) / c` (per cell) below which the sensor is zero.
    pub s0: f64,
    /// Strength at which the ramp reaches one.
    pub s1: f64,
    /// Coefficient of the added bulk viscosity `zeta_a = c_beta * psi * max(0, -div u)`
    /// (lattice units, filter width one cell).
    pub c_beta: f64,
    /// Blend factor used in a fully flagged cell; `sigma` of the parameters elsewhere.
    pub sigma_shock: f64,
    /// Multiply by the Ducros factor `div^2 / (div^2 + |curl|^2)`.
    pub ducros: bool,
}

impl Sensor {
    /// The sensor switched off.
    pub const OFF: Sensor = Sensor {
        on: false,
        s0: 0.0,
        s1: 0.0,
        c_beta: 0.0,
        sigma_shock: 1.0,
        ducros: true,
    };

    /// Default values of the proposal (`c_beta` from the shock-tube calibration, report section 6).
    pub const DEFAULT: Sensor = Sensor {
        on: true,
        s0: 0.02,
        s1: 0.05,
        c_beta: 4.0,
        sigma_shock: 0.0,
        ducros: true,
    };
}

/// Which energy variable sets the temperature of a cell (spec section 6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnergyScheme {
    /// The entropy variable `A` everywhere (the semi-Lagrangian entropy equation). The shock's
    /// entropy rise then comes only from the dissipation the sensor adds, so the jump depends
    /// on `c_beta`.
    Entropy,
    /// Experiment: the conservative total energy `E` only in the cells where the shock sensor
    /// acts (in the cell or on one of its faces), the entropy variable elsewhere. Each picks
    /// up the other at the next macroscopic pass. Where `E` is used then depends on the
    /// sensor's thresholds.
    Dual,
    /// The default: the conservative total energy in every cell where the internal energy
    /// `E - rho |u|^2 / 2` is positive, the entropy variable only where it is not (the dual
    /// energy without a kinetic-energy threshold, which would never trigger below Mach 2).
    Total,
}

/// Blend factor as a function of the local Mach number `|u| / c` (spec 5.2): piecewise
/// linear through `(0, s0)`, `(m1, s1)`, `(m2, s1)`, `(m3, 0)` and zero beyond `m3`. The cell
/// uses the smaller of this and `sigma` of the parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SigmaSchedule {
    /// Blend factor at rest.
    pub s0: f64,
    /// Mach number where the plateau starts.
    pub m1: f64,
    /// Blend factor of the plateau.
    pub s1: f64,
    /// Mach number where the plateau ends.
    pub m2: f64,
    /// Mach number from which the blend factor is zero.
    pub m3: f64,
}

impl SigmaSchedule {
    /// Values of the proposal, from the linear stability map (report section 4).
    pub const DEFAULT: SigmaSchedule = SigmaSchedule {
        s0: 0.9,
        m1: 0.3,
        s1: 0.5,
        m2: 0.9,
        m3: 1.15,
    };

    /// Blend factor at Mach number `m`.
    pub fn at(&self, m: f64) -> f64 {
        if m <= 0.0 {
            self.s0
        } else if m < self.m1 {
            self.s0 + (self.s1 - self.s0) * m / self.m1
        } else if m <= self.m2 {
            self.s1
        } else if m < self.m3 {
            self.s1 * (self.m3 - m) / (self.m3 - self.m2)
        } else {
            0.0
        }
    }
}

/// Filter of the checkerboard mode `k = (pi, pi)` of a plane (spec 9.1). Off by default.
///
/// At every vertex where four cells of a plane `(a, b)` meet, `t = eps d / 16` with the
/// staggered difference `d = (q_LL + q_UR) - (q_LR + q_UL)` of the conserved values
/// `q = (rho, j, E)` is taken from the cells LL and UR and given to LR and UL. A uniform `eps`
/// multiplies the checkerboard of the plane by `1 - eps` per step and leaves every mode that is
/// uniform along `a` or `b` as it is; on a smooth field the change is a fourth difference.
/// `eps = min(strength * max(h), 1/2)` over the four cells, with the in-plane excess
/// `h = u_a^2 + u_b^2 - onset * theta / 3`: zero where the in-plane Mach number is below
/// `sqrt(onset / gamma)` (0.93 for the default onset in air), so a flow that stays below it is
/// not touched. Above it the filter acts whatever the direction of the flow, also along an axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Checkerboard {
    /// `K`: the strength per unit of excess.
    pub strength: f64,
    /// `V`: the filter acts where the in-plane speed squared exceeds `V theta / 3`.
    pub onset: f64,
    /// Where the filter acts. [`FilterStage::Post`] is kept for the comparison of the report.
    pub stage: FilterStage,
}

/// Where the checkerboard filter acts (report section 4.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterStage {
    /// On the state of time n, after the macroscopic pass and before the collision: the
    /// change stays in the cell. The rule of the spec.
    State,
    /// Experiment only (not in the spec): on the post-collision populations, before the
    /// streaming, as an earlier implementation did. The streaming takes the momentum change of
    /// each cell to its neighbours, so the momentum part acts with the opposite sign on a
    /// checkerboard.
    Post,
}

impl Checkerboard {
    /// The values of the measurements (report section 4.6): `K = 2`, `V = 1.2` (in-plane Mach
    /// number 0.93 for air), on the state. An earlier implementation used `V = 1.7` (in-plane
    /// Mach 1.10) in two dimensions; a flow along the body diagonal grows from an in-plane Mach
    /// number of about 1.06 and needs the lower onset.
    pub const DEFAULT: Checkerboard = Checkerboard {
        strength: 2.0,
        onset: 1.2,
        stage: FilterStage::State,
    };
}

/// All parameters of the compressible operator and stepper.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompParams {
    /// The parameters of `collision.md`: `nu`, `bulk_ratio` (or `omega2`), `sigma`, `c_wale`
    /// and the switches. `nu` is read according to [`CompParams::visc`].
    pub base: Params<f64>,
    /// Ratio of specific heats. `gamma == 1` is the isothermal model: the stored entropy
    /// variable is the temperature ratio and is not advanced.
    pub gamma: f64,
    /// Prandtl number.
    pub prandtl: f64,
    /// Turbulent Prandtl number, used with WALE.
    pub prandtl_t: f64,
    /// Viscosity law.
    pub visc: ViscLaw,
    /// Finite-difference part of the defect source.
    pub defect: DefectScheme,
    /// Local Mach numbers `[m_lo, m_hi]` of the upwind weight `beta` of
    /// [`DefectScheme::Characteristic`]: 0 up to `m_lo`, 1 from `m_hi`, linear between.
    /// `m_lo == m_hi` switches at once: `beta = 1` from `m_lo` on. The default `[0.8, 0.9]`
    /// makes the whole transonic range from Mach 0.9 upwind (spec 4.2).
    pub upwind_mach: [f64; 2],
    /// Take the cubic part `-rho u^3` of the defect into the finite-difference source too,
    /// instead of the kinetic Galilean correction of `collision.md` 4.4.
    pub cubic_fd: bool,
    /// Blend factor as a function of the local Mach number; `None` keeps `sigma` everywhere.
    pub sigma_schedule: Option<SigmaSchedule>,
    /// Shock sensor.
    pub sensor: Sensor,
    /// Advance the entropy equation.
    pub entropy: bool,
    /// Second-order departure point of the semi-Lagrangian step.
    pub second_order_departure: bool,
    /// Clip the interpolated entropy to the values of the departure cell.
    pub clip: bool,
    /// Heat conduction and viscous dissipation in the entropy equation.
    pub heat_sources: bool,
    /// Energy variable of the temperature.
    pub energy: EnergyScheme,
    /// Experiment only (not in the spec): widen the energy zone of [`EnergyScheme::Dual`] by
    /// this many cells (Chebyshev distance). 0 is the rule of the spec.
    pub zone_halo: usize,
    /// Checkerboard filter (spec 9.1), on the state before the collision unless its stage is
    /// [`FilterStage::Post`]; `None` is off.
    pub checkerboard: Option<Checkerboard>,
}

impl CompParams {
    /// Air (`gamma = 1.4`, `Pr = 0.71`) with the defaults of the proposal: constant dynamic
    /// viscosity `nu`, bulk ratio `r_zeta`, the whole defect (theta and cubic parts) by the
    /// characteristic difference, the blend schedule, the sensor and the total energy on.
    pub fn air(nu: f64, bulk_ratio: f64) -> Self {
        CompParams {
            base: Params::new(nu, bulk_ratio),
            gamma: 1.4,
            prandtl: 0.71,
            prandtl_t: 0.9,
            visc: ViscLaw::Dynamic,
            defect: DefectScheme::Characteristic,
            upwind_mach: [0.8, 0.9],
            cubic_fd: true,
            sigma_schedule: Some(SigmaSchedule::DEFAULT),
            sensor: Sensor::DEFAULT,
            entropy: true,
            second_order_departure: true,
            clip: true,
            heat_sources: true,
            energy: EnergyScheme::Total,
            zone_halo: 0,
            checkerboard: None,
        }
    }

    /// The isothermal operator of `collision.md` inside this crate: `gamma = 1`, theta = 1,
    /// kinematic viscosity, no source, no sensor. Bit for bit `lbm_ref::collide`.
    pub fn isothermal(base: Params<f64>) -> Self {
        CompParams {
            base,
            gamma: 1.0,
            prandtl: 0.71,
            prandtl_t: 0.9,
            visc: ViscLaw::Kinematic,
            defect: DefectScheme::Off,
            upwind_mach: [0.8, 0.9],
            cubic_fd: false,
            sigma_schedule: None,
            sensor: Sensor::OFF,
            entropy: false,
            second_order_departure: true,
            clip: true,
            heat_sources: false,
            energy: EnergyScheme::Entropy,
            zone_halo: 0,
            checkerboard: None,
        }
    }

    /// `g_b = 1 - (3/2)(gamma - 1)`: the factor by which an adiabatic temperature reduces the
    /// trace of the equilibrium change (spec 3.3). One for the isothermal model.
    pub fn bulk_factor(&self) -> f64 {
        1.0 - 1.5 * (self.gamma - 1.0)
    }
}
