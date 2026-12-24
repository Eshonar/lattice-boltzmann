//! Volumetric wall on cut cells and the wall model (`docs/DESIGN.md` 4.4), as a Rust
//! reference stepper on a box with bodies from `lbm-geom`. The formulas are proposed in
//! `docs/spec/wall.md`.

// Index loops over the 27 directions and the three axes read like the formulas.
#![allow(clippy::needless_range_loop)]

pub mod column;
mod column_split;
pub mod detmath;
pub mod geom;
pub mod poly;
pub mod sa;
pub mod sim;
pub mod sst;
pub mod surfel;
pub mod wallmodel;

pub use column::{CELL_BACK, CELL_VALUES, ColumnCell, ColumnFluid, ColumnMesh, ColumnOptions, WallColumns};
pub use column_split::{ColumnSplit, Held};
pub use geom::{AxisKind, FineCell, FineGrid, Link, Node, WallGeometry, WallPiece};
pub use poly::{HalfSpace, cube_cut, plic_offset};
pub use surfel::{Surfel, SurfelEntry};
pub use sim::{
    Face, MIN_QUALITY, MassGraphStats, MenterSst, MixingLength, NO_GROUPS, NodeWall, SaOuter, SaWallNodes,
    SpalartAllmaras, SpeedBlend, WallModelVariant, WallNodeEddy,
    WallRule, WallSim,
};
pub use sim::kernel_table::{CellFrame, KernelTable};
pub use sim::comp::{CompNodeWall, CompWallSim, WholeTable};
pub use wallmodel::Spalding;
