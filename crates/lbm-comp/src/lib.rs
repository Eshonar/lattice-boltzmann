//! Reference implementation of the compressible model (proposal
//! `docs/spec/compressible.md`, awaiting the user's approval).
//!
//! The distribution carries mass and momentum only. The temperature ratio `theta` enters the
//! equilibrium second moments (`p = rho theta / 3`); it follows from the density and an
//! entropy variable `A = theta / rho^(gamma - 1)` that a semi-Lagrangian finite-difference
//! step advances. The collision is the operator of `docs/spec/collision.md` with the theta
//! equilibrium, a finite-difference source that cancels the D3Q27 defect of the third diagonal
//! moment, a blend factor that follows the local Mach number, and a shock sensor that adds bulk
//! viscosity in compression shocks only. Measurements: `docs/reports/compressible.md`.
//!
//! * [`collide_at`]: one cell (fp64). With `theta = 1`, `gamma = 1` and the sensor off it is
//!   bit for bit `lbm_ref::collide`.
//! * [`force`]: the body force of `docs/spec/force.md` at a cell ([`lbm_core::force`]): the
//!   collision runs about `u = kick(w)`, the total energy pairs with `w = j / rho`.
//! * [`CompSim`]: dense box, 1D to 3D, periodic or with open faces ([`boundary`]). With
//!   [`EnergyScheme::Dual`] the cells where the shock sensor acts take their temperature from
//!   a conservative total energy, the others from the entropy variable; with
//!   [`EnergyScheme::Total`] (the default of [`CompParams::air`]) every cell does.
//! * [`Riemann`]: exact Riemann solver for the shock-tube checks.
//! * [`level`]: coupling of refinement levels one cell at a time (spec 15), the reference of
//!   the element functions of `lbm/comp_level.h`.
//! * [`int`]: the macroscopic pass, the collision and the carried energy flux of a cell in
//!   64-bit integers (spec 17), the reference of `lbm/comp_int.h`.

pub mod boundary;
pub mod collide;
pub mod force;
pub mod int;
pub mod level;
pub mod linear;
pub mod params;
pub mod riemann;
pub mod sa;
pub mod sim;
pub mod sst;
pub mod thermo;

pub use boundary::{FaceKind, FaceTally, RefDist};
pub use collide::{CellExtras, CompCollision, collide_at, equilibrium, rates};
pub use force::{Force, ForceStep};
pub use params::{
    Checkerboard, CompParams, DefectScheme, EnergyScheme, FilterStage, Sensor, SigmaSchedule,
    ViscLaw,
};
pub use riemann::{Prim, Riemann};
pub use sim::{CellDiag, CompSim, EnergySource, M_A, M_DRHO, M_LEN, M_THETA, sensor_of};
pub use thermo::{
    ENERGY_BITS, ENERGY_NONE, energy_to_f64, energy_to_fix, entropy_of, internal_energy,
    isentropic_ratios, kinematic_viscosity, kinetic_energy, ratio_pow, rho_pow, sound_speed,
    theta_from_internal, theta_of,
};
