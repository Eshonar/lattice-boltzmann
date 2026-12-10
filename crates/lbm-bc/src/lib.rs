//! Open boundary conditions and the absorbing layer of `docs/spec/boundary.md`, as a Rust
//! reference on a uniform box.
//!
//! [`BoxSim`] is a box of `nx * ny * nz` fluid cells. Each of its six faces carries a
//! [`Condition`]; the collision and the gradient stencil are those of `lbm-ref`, and with
//! periodic faces and walls only the box reproduces `lbm_ref::Sim` bit for bit.
//!
//! * [`face`]: the faces of the box, the kinds of condition and the prescribed values.
//! * [`refdist`]: the reference distribution `G(rho, u, a)` the link rules are built from.
//! * [`sponge`]: the absorbing layer.
//! * [`pml`]: the matched layer, which absorbs sound at every angle.
//! * [`flow`]: the controller that holds a prescribed mass flow.
//! * [`sim`]: the stepper and the counters of mass and momentum per face.

pub mod face;
pub mod flow;
pub mod pml;
pub mod refdist;
pub mod sim;
pub mod sponge;

pub use face::{Condition, Face, Prescribed, Source};
pub use flow::{FlowControl, FlowGoal};
pub use pml::PmlOptions;
pub use refdist::RefDist;
pub use sim::{
    BcError, BoundaryMacro, BoxSim, Counters, FarFieldRule, PressureRule, Tally, VelocityRule,
};
pub use sponge::{Layer, Profile, SpongeMode};
