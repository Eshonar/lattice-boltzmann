//! Input and output of the LBM solver: the run configuration, ParaView files, PNG
//! slices and the checkpoint container.
//!
//! This crate knows nothing about the mesh, the kernels or the time loop. Writers take
//! plain slices in the patch-major layout of `docs/spec/layout.md` together with a list
//! of [`PatchGeom`], so any crate that owns such buffers can call them.
//!
//! | Module | Purpose |
//! | --- | --- |
//! | [`config`] | TOML schema, validation, runtime-changeable keys |
//! | [`vtk`], [`pvd`] | `.vtu` unstructured grids and the `.pvd` time series |
//! | [`vtp`] | `.vtp` triangle surface of the wall with per-triangle arrays |
//! | [`mod@slice`] | PNG cross-sections with colour bar and patch outlines |
//! | [`slice_data`] | the values of a cross-section as a `.vti` image file, and plots from such files |
//! | [`checkpoint`] | sectioned restart file with checksums and rotation |
//! | [`layout`] | where each kind of file goes in the output directory |

// Binary files are written by copying buffers as they are in memory.
#[cfg(not(target_endian = "little"))]
compile_error!("lbm-io writes little-endian files and supports little-endian hosts only");

pub mod atomic;
pub mod checkpoint;
pub mod colormap;
pub mod config;
pub mod field;
pub mod font;
pub mod layout;
pub mod pvd;
pub mod slice;
pub mod slice_data;
pub mod vtk;
pub mod vtp;

pub use checkpoint::{
    CheckpointError, CheckpointInfo, CheckpointReader, CheckpointStore, CheckpointWriter, Dtype,
    SectionInfo,
};
pub use colormap::Colormap;
pub use config::{Config, ConfigError, RuntimeDiff};
pub use field::{Axis, CellMask, Data, FieldError, FieldView, Layout, PatchGeom, PatchSet};
pub use layout::OutputLayout;
pub use pvd::PvdIndex;
pub use slice::{
    ColorRange, Plane, SliceError, SliceImage, SliceOptions, SliceSource, render_slice,
};
pub use slice_data::{
    CellGrid, PlotOptions, SliceArray, SliceData, SliceDataInfo, SliceDataSummary, plane_section,
    read_slice_data, render_values, write_slice_data,
};
pub use vtk::{CellArray, PointPrecision, VtkError, VtuOptions, VtuSummary, write_vtu};
pub use vtp::{SurfaceArray, SurfaceLocation, SurfaceMesh, VtpOptions, VtpSummary, write_vtp};
