//! Constants and index arithmetic shared by every crate. The layout is specified in
//! `docs/spec/layout.md`; the C++ kernels carry the same tables.

pub mod column_table;
pub mod force;
pub mod lattice;
pub mod patch;

pub use column_table::{ColumnCounts, ColumnTable};
pub use lattice::{C, CS2, OPP, Q, W, dir_index};
pub use patch::{
    FLAG_FLUID, FLAG_INACTIVE, MACRO, NBR, NBR_SELF, PATCH_CELLS, PATCH_N, PUSH, PushTarget,
    cell_coords, cell_index, f_index, is_solid, macro_index, nbr_index, wall_index,
};
