//! Stability investigation of the wall-adjacent rows of the cumulant + HRR scheme.
//!
//! Nothing here is used by the solver. The crate holds
//!
//! * [`collide`]: the collision of `docs/spec/collision.md` with every ingredient switchable;
//! * [`sim`]: a box stepper with walls on its faces, whose wall term and wall gradient
//!   stencil can be replaced and whose cells can carry their own collision parameters;
//! * [`bloch`]: the linearised step of a translation-invariant state, decomposed along the
//!   periodic axes, and its amplification factors;
//! * [`linalg`]: the dense complex eigenvalue solver the above needs;
//! * [`cavity`]: the lid-driven cavity on that stepper and its comparison with the reference
//!   tables;
//!
//! and the experiments of `docs/reports/stability.md` as tests.

pub mod bloch;
pub mod cavity;
pub mod collide;
pub mod linalg;
pub mod sim;

pub use bloch::{Linearised, Mode, cell_moments, linearise};
pub use collide::Col;
pub use linalg::{C64, CMat};
pub use sim::{AxisBc, Engine, StabSim, Stepper, WallBlendRule, WallGrad, WallTerm};
