//! Surface geometry for the LBM solver (`docs/DESIGN.md`, sections 4.4, 5 and 6).
//!
//! The crate turns STL or OBJ surfaces into what a cell-centred Cartesian grid with adaptive
//! refinement needs: the signed distance and the wall normal at cell centres, and for cells
//! the surface passes through the data of a volumetric wall treatment (fluid volume fraction,
//! wall area, open fraction of the six faces).
//!
//! It depends on neither the mesh nor the solver crate. Callers pass plain coordinates and
//! get plain structs back.

pub mod airfoil;
pub mod bvh;
pub mod clip;
pub mod cutcell;
pub mod error;
pub mod io;
pub mod mesh;
pub mod sdf;
pub mod shapes;
pub mod transform;
pub mod vec3;
pub mod winding;

pub use cutcell::{
    CellClass, CellGeom, CutModel, PatchClass, PatchGeom, PatchSide, RegionSummary, WallElement,
    WallMesh,
};
pub use error::{GeomError, Result};
pub use io::{LoadOptions, LoadedMesh, MeshFormat, load_mesh};
pub use mesh::{CleanReport, MeshDiagnostics, OrientationRepair, TriMesh};
pub use sdf::{FluidSide, GridFrame, SdfSample, SignMethod, Surface, SurfaceOptions};
pub use transform::{LengthUnit, Transform};
pub use vec3::{Aabb, Vec3, vec3};
