//! Point data from VTK unstructured-grid files: XML `.vtu` and legacy `.vtk`.
//!
//! Only what a point source needs is read: the points with their point data, and the cells
//! as far as it takes to put the cell data at the cell centres. Connectivity is not kept.
//!
//! | Format | Read |
//! | --- | --- |
//! | `.vtu` | `UnstructuredGrid`, any number of pieces; arrays ASCII, inline base64 or appended (raw or base64); uncompressed or zlib; header `UInt32` or `UInt64`; either byte order |
//! | `.vtk` | `DATASET UNSTRUCTURED_GRID`, ASCII or BINARY, versions up to 5.1 (`OFFSETS` / `CONNECTIVITY`); `SCALARS`, `VECTORS`, `NORMALS`, `TENSORS`, `FIELD` |

mod legacy;
mod xml;

use std::path::Path;

use crate::error::InitError;
use crate::points::{Column, FieldMap, PointCloud};

/// Name of the column added to the cell data with the volume of each cell (the area for
/// planar cells), when every cell is of a type whose volume is computed.
pub const CELL_VOLUME: &str = "cell_volume";

/// The content of a VTK file as two point sets.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct VtkData {
    /// The points of the grid with the point data.
    pub points: PointCloud,
    /// The cell centres (mean of the cell's points) with the cell data, and the column
    /// [`CELL_VOLUME`] when it could be computed.
    pub cells: PointCloud,
}

impl VtkData {
    /// The point set that holds the velocity named in `map`: the cell data when it is
    /// there, else the point data.
    pub fn pick(self, map: &FieldMap) -> Result<PointCloud, InitError> {
        let first = map.velocity.first().ok_or_else(|| InitError::Column {
            name: "velocity".to_string(),
            reason: "the field map names no velocity column".to_string(),
        })?;
        if self.cells.column(first).is_some() {
            Ok(self.cells)
        } else if self.points.column(first).is_some() {
            Ok(self.points)
        } else {
            let list = |c: &PointCloud| {
                c.columns
                    .iter()
                    .map(|c| format!("`{}` ({})", c.name, c.components))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            Err(InitError::Column {
                name: first.clone(),
                reason: format!(
                    "not in the file; cell data: {}; point data: {}",
                    list(&self.cells),
                    list(&self.points)
                ),
            })
        }
    }
}

/// Reads a `.vtu` or a legacy `.vtk` file. The format is recognised from the content.
pub fn read_vtk(path: &Path) -> Result<VtkData, InitError> {
    let name = path.display().to_string();
    let bytes = std::fs::read(path).map_err(|source| InitError::Io {
        path: name.clone(),
        source,
    })?;
    parse_vtk(&bytes, &name)
}

/// Reads a `.vtu` or a legacy `.vtk` file from memory; `name` is used in error messages.
pub fn parse_vtk(bytes: &[u8], name: &str) -> Result<VtkData, InitError> {
    let start = bytes
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .unwrap_or(bytes.len());
    let head = &bytes[start..];
    let mesh = if head.starts_with(b"# vtk DataFile") {
        legacy::parse(bytes, name)?
    } else if head.starts_with(b"<") {
        xml::parse(bytes, name)?
    } else {
        return Err(InitError::Format {
            path: name.to_string(),
            reason: "neither a VTK XML file nor a legacy VTK file".to_string(),
        });
    };
    mesh.finish(name)
}

/// Element type of a binary array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
}

impl Scalar {
    pub(crate) fn size(self) -> usize {
        match self {
            Scalar::I8 | Scalar::U8 => 1,
            Scalar::I16 | Scalar::U16 => 2,
            Scalar::I32 | Scalar::U32 | Scalar::F32 => 4,
            Scalar::I64 | Scalar::U64 | Scalar::F64 => 8,
        }
    }

    /// Converts `bytes` (a whole number of elements) to `f64`.
    pub(crate) fn decode(self, bytes: &[u8], big_endian: bool) -> Vec<f64> {
        macro_rules! conv {
            ($t:ty) => {
                bytes
                    .chunks_exact(std::mem::size_of::<$t>())
                    .map(|c| {
                        let a = c.try_into().expect("chunk of the element size");
                        (if big_endian {
                            <$t>::from_be_bytes(a)
                        } else {
                            <$t>::from_le_bytes(a)
                        }) as f64
                    })
                    .collect()
            };
        }
        match self {
            Scalar::I8 => conv!(i8),
            Scalar::U8 => conv!(u8),
            Scalar::I16 => conv!(i16),
            Scalar::U16 => conv!(u16),
            Scalar::I32 => conv!(i32),
            Scalar::U32 => conv!(u32),
            Scalar::I64 => conv!(i64),
            Scalar::U64 => conv!(u64),
            Scalar::F32 => conv!(f32),
            Scalar::F64 => conv!(f64),
        }
    }
}

/// An unstructured grid as read, before the cell centres are taken.
#[derive(Default)]
pub(crate) struct Mesh {
    pub(crate) points: Vec<[f64; 3]>,
    /// Point indices of all cells, cell after cell.
    pub(crate) connectivity: Vec<f64>,
    /// End of each cell in `connectivity`.
    pub(crate) offsets: Vec<f64>,
    /// VTK cell type of each cell; may be empty when the file gives none.
    pub(crate) types: Vec<f64>,
    pub(crate) point_data: Vec<Column>,
    pub(crate) cell_data: Vec<Column>,
}

impl Mesh {
    /// Appends another piece.
    pub(crate) fn append(&mut self, other: Mesh, name: &str) -> Result<(), InitError> {
        let first = self.points.is_empty() && self.offsets.is_empty();
        let point_shift = self.points.len() as f64;
        let conn_shift = self.connectivity.len() as f64;
        self.points.extend(other.points);
        self.connectivity
            .extend(other.connectivity.iter().map(|v| v + point_shift));
        self.offsets
            .extend(other.offsets.iter().map(|v| v + conn_shift));
        self.types.extend(other.types);
        for (mine, theirs) in [
            (&mut self.point_data, other.point_data),
            (&mut self.cell_data, other.cell_data),
        ] {
            if first {
                *mine = theirs;
                continue;
            }
            let same = mine.len() == theirs.len()
                && mine
                    .iter()
                    .zip(&theirs)
                    .all(|(a, b)| a.name == b.name && a.components == b.components);
            if !same {
                return Err(InitError::Format {
                    path: name.to_string(),
                    reason: "the pieces do not carry the same arrays".to_string(),
                });
            }
            for (a, b) in mine.iter_mut().zip(theirs) {
                a.data.extend(b.data);
            }
        }
        Ok(())
    }

    fn finish(self, name: &str) -> Result<VtkData, InitError> {
        let format = |reason: String| InitError::Format {
            path: name.to_string(),
            reason,
        };
        let np = self.points.len();
        let nc = self.offsets.len();
        for c in &self.point_data {
            if c.data.len() != np * c.components {
                return Err(format(format!(
                    "point array `{}` has {} values for {np} points of {} components",
                    c.name,
                    c.data.len(),
                    c.components
                )));
            }
        }
        for c in &self.cell_data {
            if c.data.len() != nc * c.components {
                return Err(format(format!(
                    "cell array `{}` has {} values for {nc} cells of {} components",
                    c.name,
                    c.data.len(),
                    c.components
                )));
            }
        }
        if !self.types.is_empty() && self.types.len() != nc {
            return Err(format(format!(
                "{} cell types for {nc} cells",
                self.types.len()
            )));
        }
        let mut centers = Vec::with_capacity(nc);
        let mut volumes = Vec::with_capacity(nc);
        let mut have_volumes = !self.types.is_empty();
        let mut corners: Vec<[f64; 3]> = Vec::new();
        let mut begin = 0usize;
        for (cell, &end) in self.offsets.iter().enumerate() {
            let end_index = end as usize;
            if end < 0.0 || end_index < begin || end_index > self.connectivity.len() {
                return Err(format(format!(
                    "cell {cell}: offset {end} does not follow {begin} within {} indices",
                    self.connectivity.len()
                )));
            }
            corners.clear();
            for &p in &self.connectivity[begin..end_index] {
                if p < 0.0 || p as usize >= np {
                    return Err(format(format!(
                        "cell {cell} refers to point {p}, the file has {np}"
                    )));
                }
                corners.push(self.points[p as usize]);
            }
            if corners.is_empty() {
                return Err(format(format!("cell {cell} has no points")));
            }
            let mut c = [0.0; 3];
            for p in &corners {
                for a in 0..3 {
                    c[a] += p[a];
                }
            }
            let inv = 1.0 / corners.len() as f64;
            let c = [c[0] * inv, c[1] * inv, c[2] * inv];
            centers.push(c);
            if have_volumes {
                match cell_volume(self.types[cell] as u8, &corners, &c) {
                    Some(v) => volumes.push(v),
                    None => have_volumes = false,
                }
            }
            begin = end_index;
        }
        let mut cells = PointCloud {
            points: centers,
            columns: self.cell_data,
        };
        if have_volumes && nc > 0 && cells.column(CELL_VOLUME).is_none() {
            cells.columns.push(Column {
                name: CELL_VOLUME.to_string(),
                components: 1,
                data: volumes,
            });
        }
        Ok(VtkData {
            points: PointCloud {
                points: self.points,
                columns: self.point_data,
            },
            cells,
        })
    }
}

fn sub(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Volume of the tetrahedron `(apex, a, b, c)`, unsigned.
fn tetra(apex: &[f64; 3], a: &[f64; 3], b: &[f64; 3], c: &[f64; 3]) -> f64 {
    (dot(&sub(a, apex), &cross(&sub(b, apex), &sub(c, apex))) / 6.0).abs()
}

/// Sum of the tetrahedra between `apex` and the fan of a polygonal face about its centroid.
fn face_cone(apex: &[f64; 3], p: &[[f64; 3]], face: &[usize]) -> f64 {
    if face.len() == 3 {
        return tetra(apex, &p[face[0]], &p[face[1]], &p[face[2]]);
    }
    let mut m = [0.0; 3];
    for &i in face {
        for a in 0..3 {
            m[a] += p[i][a] / face.len() as f64;
        }
    }
    (0..face.len())
        .map(|k| tetra(apex, &m, &p[face[k]], &p[face[(k + 1) % face.len()]]))
        .sum()
}

/// Area of a planar polygon as the fan about its centroid.
fn polygon_area(p: &[[f64; 3]], center: &[f64; 3], order: &[usize]) -> f64 {
    (0..order.len())
        .map(|k| {
            let a = sub(&p[order[k]], center);
            let b = sub(&p[order[(k + 1) % order.len()]], center);
            let n = cross(&a, &b);
            0.5 * dot(&n, &n).sqrt()
        })
        .sum()
}

/// Volume of a convex cell of the given VTK type (area for planar cells), or `None` for a
/// type that is not handled.
fn cell_volume(kind: u8, p: &[[f64; 3]], center: &[f64; 3]) -> Option<f64> {
    let faces: &[&[usize]] = match (kind, p.len()) {
        // tetrahedron
        (10, 4) => return Some(tetra(&p[0], &p[1], &p[2], &p[3])),
        // voxel: axis-aligned box
        (11, 8) => {
            let mut v = 1.0;
            for a in 0..3 {
                let lo = p.iter().map(|q| q[a]).fold(f64::INFINITY, f64::min);
                let hi = p.iter().map(|q| q[a]).fold(f64::NEG_INFINITY, f64::max);
                v *= hi - lo;
            }
            return Some(v);
        }
        // hexahedron
        (12, 8) => &[
            &[0, 1, 2, 3],
            &[4, 5, 6, 7],
            &[0, 1, 5, 4],
            &[1, 2, 6, 5],
            &[2, 3, 7, 6],
            &[3, 0, 4, 7],
        ],
        // wedge
        (13, 6) => &[
            &[0, 1, 2],
            &[3, 4, 5],
            &[0, 1, 4, 3],
            &[1, 2, 5, 4],
            &[2, 0, 3, 5],
        ],
        // pyramid
        (14, 5) => &[
            &[0, 1, 2, 3],
            &[0, 1, 4],
            &[1, 2, 4],
            &[2, 3, 4],
            &[3, 0, 4],
        ],
        // triangle, polygon, quad
        (5, 3) | (7, _) | (9, 4) => {
            let order: Vec<usize> = (0..p.len()).collect();
            return Some(polygon_area(p, center, &order));
        }
        // pixel: axis-aligned rectangle with points ordered row by row
        (8, 4) => return Some(polygon_area(p, center, &[0, 1, 3, 2])),
        _ => return None,
    };
    Some(faces.iter().map(|f| face_cone(center, p, f)).sum())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volumes_of_the_common_cell_types() {
        let cube = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 3.0],
            [2.0, 0.0, 3.0],
            [2.0, 1.0, 3.0],
            [0.0, 1.0, 3.0],
        ];
        let c = [1.0, 0.5, 1.5];
        assert!((cell_volume(12, &cube, &c).unwrap() - 6.0).abs() < 1e-14);
        let voxel = [
            cube[0], cube[1], cube[3], cube[2], cube[4], cube[5], cube[7], cube[6],
        ];
        assert!((cell_volume(11, &voxel, &c).unwrap() - 6.0).abs() < 1e-14);
        let tet = [cube[0], cube[1], cube[3], cube[4]];
        assert!((cell_volume(10, &tet, &[0.5, 0.25, 0.75]).unwrap() - 1.0).abs() < 1e-14);
        let wedge = [cube[0], cube[1], cube[3], cube[4], cube[5], cube[7]];
        let wc = [2.0 / 3.0, 1.0 / 3.0, 1.5];
        assert!((cell_volume(13, &wedge, &wc).unwrap() - 3.0).abs() < 1e-14);
        let pyramid = [cube[0], cube[1], cube[2], cube[3], [1.0, 0.5, 3.0]];
        let pc = [1.0, 0.5, 0.6];
        assert!((cell_volume(14, &pyramid, &pc).unwrap() - 2.0).abs() < 1e-14);
        let quad = [cube[0], cube[1], cube[2], cube[3]];
        assert!((cell_volume(9, &quad, &[1.0, 0.5, 0.0]).unwrap() - 2.0).abs() < 1e-14);
        let pixel = [cube[0], cube[1], cube[3], cube[2]];
        assert!((cell_volume(8, &pixel, &[1.0, 0.5, 0.0]).unwrap() - 2.0).abs() < 1e-14);
        assert!(cell_volume(42, &cube, &c).is_none());
    }
}
