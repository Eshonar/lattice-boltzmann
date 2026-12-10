//! Reference implementation of the collision operator of `docs/spec/collision.md`.
//!
//! Slow, clear and CPU-only. It is the golden model for the C++ kernels, so it follows the
//! spec line by line and is generic over the number type:
//!
//! * `f32`, `f64`;
//! * [`Fx64`], 64-bit binary fixed point with a const-generic binary point;
//! * [`Dd`], double-double, about 32 significant digits: the ground truth against which the
//!   rounding error of the other types is measured.
//!
//! [`collide`] is sections 3 to 6 of the spec, [`gradient_row`] section 7, [`wale`] section 8.
//! [`Sim`] is a dense periodic box with solid cells that advances by the two-phase step of
//! `docs/DESIGN.md` section 4.3.

pub mod collide;
pub mod dd;
pub mod force;
pub mod fx;
pub mod gradient;
pub mod lattice;
pub mod real;
pub mod sim;

pub use collide::{
    Collision, CollisionFull, Params, RawMoments, backward, collide, collide_full, equilibrium,
    forward, macroscopic, macroscopic_full, macroscopic_w, mass_and_momentum, post_correction,
    raw_moments,
};
pub use force::CellForce;
pub use dd::Dd;
pub use fx::Fx64;
pub use gradient::{Gradients, Neighbor, density_slope, gradient_row, wale};
pub use lattice::{LINES, Lattice, mi};
pub use real::Real;
pub use sim::{Sim, SimError};
