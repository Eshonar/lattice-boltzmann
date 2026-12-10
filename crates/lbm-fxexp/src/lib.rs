//! The 64-bit integer kernel of `docs/spec/fixedpoint.md` in Rust, as a library so that other
//! implementations of it (`lbm-fxgpu`, the integer mode of `lbm-kernels`) can be compared
//! with it bit for bit: [`intk`] is the collision of one cell with the rules around it,
//! [`intbox`] the time step of a box of cells. The fixed-point experiment is the binary of
//! this crate.

pub mod intbox;
pub mod intk;
