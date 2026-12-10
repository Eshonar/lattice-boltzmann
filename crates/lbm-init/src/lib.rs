//! Starts a computation from somebody else's solution (`docs/DESIGN.md` section 4.10).
//!
//! Macroscopic fields at arbitrary points go in; a complete, consistent lattice-Boltzmann
//! state comes out. The populations are rebuilt from density, velocity and their gradients
//! by the formula of `docs/spec/reconstruct.md`.

pub mod conditions;
pub mod csv;
pub mod error;
pub mod init;
pub mod interp;
pub mod kdtree;
pub mod mls;
pub mod points;
pub mod reconstruct;
pub mod target;
pub mod vtk;

pub use conditions::{Conditions, Source};
pub use csv::{CsvOptions, parse_csv, read_csv};
pub use error::InitError;
pub use init::{InitOptions, InitialState, Summary, Totals, initialize, initialize_with};
pub use interp::{Blend, Counts, How, InterpOptions, Interpolated, SourceIndex};
pub use points::{Column, FieldMap, PointCloud};
pub use reconstruct::{Gradients, Model, Rates};
pub use target::{Target, Topology};
pub use vtk::{CELL_VOLUME, VtkData, parse_vtk, read_vtk};
