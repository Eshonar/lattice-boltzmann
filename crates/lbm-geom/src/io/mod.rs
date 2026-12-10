//! Geometry file input and output, and the load pipeline (units, transform, welding,
//! cleaning, orientation repair, diagnostics).

pub mod obj;
pub mod stl;

use std::path::Path;

use crate::error::{GeomError, Result};
use crate::mesh::{CleanReport, MeshDiagnostics, OrientationRepair, TriMesh};
use crate::transform::{LengthUnit, Transform};

/// File format a mesh was read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshFormat {
    StlBinary,
    StlAscii,
    Obj,
}

/// How to post-process a mesh after reading it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoadOptions {
    /// Unit of the coordinates in the file; they are converted to metres.
    pub unit: LengthUnit,
    /// Applied after the unit conversion.
    pub transform: Transform,
    /// Vertices closer than this (in metres, after the transform) are merged. Zero merges
    /// only bit-identical positions, which is what well-formed STL files need.
    pub weld_tolerance: f64,
    /// Remove degenerate and duplicate triangles and unreferenced vertices.
    pub clean: bool,
    /// Reverse the minority of inconsistently wound triangles in every connected group.
    pub repair_orientation: bool,
    /// Reverse closed components whose enclosed volume is negative. Leave this off for
    /// meshes whose inner cavities are described by inward-facing shells.
    pub orient_outward: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions {
            unit: LengthUnit::Meter,
            transform: Transform::IDENTITY,
            weld_tolerance: 0.0,
            clean: true,
            repair_orientation: true,
            orient_outward: false,
        }
    }
}

/// A mesh ready for use, with a record of what loading did to it.
#[derive(Clone, Debug)]
pub struct LoadedMesh {
    pub mesh: TriMesh,
    pub format: MeshFormat,
    /// Triangles in the file before cleaning.
    pub raw_triangles: usize,
    pub clean: CleanReport,
    pub orientation: OrientationRepair,
    /// Components reversed by `orient_outward`.
    pub outward_flips: usize,
    /// Diagnostics of the final mesh.
    pub diagnostics: MeshDiagnostics,
}

/// Applies the post-processing of `opts` to a mesh that was just parsed.
pub fn finish_load(
    mut mesh: TriMesh,
    format: MeshFormat,
    opts: &LoadOptions,
) -> Result<LoadedMesh> {
    mesh.validate()?;
    let raw_triangles = mesh.triangles.len();
    let tf = Transform::from_scale(opts.unit.to_meters()).then(&opts.transform);
    if !tf.is_identity() {
        mesh.transform(&tf);
    }
    let clean = if opts.clean {
        mesh.clean(opts.weld_tolerance)
    } else {
        CleanReport {
            welded_vertices: mesh.weld(opts.weld_tolerance),
            ..CleanReport::default()
        }
    };
    if mesh.triangles.is_empty() {
        return Err(GeomError::EmptyMesh);
    }
    let orientation = if opts.repair_orientation {
        mesh.repair_orientation()
    } else {
        OrientationRepair::default()
    };
    let outward_flips = if opts.orient_outward {
        mesh.orient_outward()
    } else {
        0
    };
    let diagnostics = mesh.diagnostics();
    Ok(LoadedMesh {
        mesh,
        format,
        raw_triangles,
        clean,
        orientation,
        outward_flips,
        diagnostics,
    })
}

/// Reads `.stl` (binary or ASCII) or `.obj` and post-processes it according to `opts`.
pub fn load_mesh(path: impl AsRef<Path>, opts: &LoadOptions) -> Result<LoadedMesh> {
    let path = path.as_ref();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase());
    let (mesh, format) = match ext.as_deref() {
        Some("stl") => {
            let (mesh, kind) = stl::read_stl(path)?;
            let format = match kind {
                stl::StlKind::Binary => MeshFormat::StlBinary,
                stl::StlKind::Ascii => MeshFormat::StlAscii,
            };
            (mesh, format)
        }
        Some("obj") => (obj::read_obj(path)?, MeshFormat::Obj),
        _ => {
            return Err(GeomError::UnsupportedFormat(format!(
                "'{}': expected a .stl or .obj file",
                path.display()
            )));
        }
    };
    finish_load(mesh, format, opts)
}
