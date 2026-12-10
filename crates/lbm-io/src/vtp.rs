//! ParaView output of the wall: PolyData `.vtp` files, one polygon per triangle.
//!
//! The wall written here is the surface the grid reconstructs, the one the solver
//! computes with and integrates forces over, not the geometry file it was made from. It
//! arrives as a triangle soup: three own corner points per triangle, nothing shared. A
//! triangle belongs to a wall element (a cell that carries wall), and most values exist
//! once per element, so an array is given either per triangle or per element; the
//! writer expands the latter through `element_of` while it writes.
//!
//! The encoding is that of the volume file (`vtk.rs`): appended raw data with `UInt64`
//! headers, optional zlib blocks, `TimeValue` and `Step` as field data, the file
//! written under a temporary name and renamed. Working memory is about 1 MiB whatever
//! the number of triangles.

use std::fmt;
use std::fs::File;
use std::io::{self, Seek, Write};
use std::path::Path;

use bytemuck::Pod;

use crate::atomic::AtomicFile;
use crate::field::{Data, FieldError};
use crate::vtk::{
    Appender, Header, IndexType, PointPrecision, VtkError, array_type, check_encoding, finish_file,
};

/// Triangles handled per step of the writer.
const CHUNK: usize = 4096;

/// Where the corner points come from.
#[derive(Clone, Copy)]
enum Corners<'a> {
    Slice(&'a [[f64; 3]]),
    Function(usize, &'a dyn Fn(usize, usize) -> [f64; 3]),
}

/// A triangle surface: three own corner points per triangle, counter-clockwise seen
/// from the fluid, and optionally the wall element each triangle belongs to.
#[derive(Clone, Copy)]
pub struct SurfaceMesh<'a> {
    corners: Corners<'a>,
    element_of: Option<&'a [u32]>,
    elements: usize,
}

impl fmt::Debug for SurfaceMesh<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SurfaceMesh")
            .field("triangles", &self.triangles())
            .field("elements", &self.elements)
            .finish()
    }
}

impl<'a> SurfaceMesh<'a> {
    /// `points` holds the corners of triangle `t` at `3t`, `3t + 1` and `3t + 2`.
    pub fn new(points: &'a [[f64; 3]]) -> Self {
        Self {
            corners: Corners::Slice(points),
            element_of: None,
            elements: 0,
        }
    }

    /// For triangles kept in another vector type: `corner(t, k)` is corner `k` (0, 1 or
    /// 2) of triangle `t`. Nothing is copied.
    pub fn from_fn(triangles: usize, corner: &'a dyn Fn(usize, usize) -> [f64; 3]) -> Self {
        Self {
            corners: Corners::Function(triangles, corner),
            element_of: None,
            elements: 0,
        }
    }

    /// Says which wall element each triangle belongs to: `element_of[t]` is below
    /// `elements`, the number of elements. Arrays given per element need this.
    pub fn with_elements(mut self, element_of: &'a [u32], elements: usize) -> Self {
        self.element_of = Some(element_of);
        self.elements = elements;
        self
    }

    /// Number of triangles. Corner points beyond a multiple of three are an error
    /// reported by [`SurfaceMesh::validate`].
    pub fn triangles(&self) -> usize {
        match self.corners {
            Corners::Slice(points) => points.len() / 3,
            Corners::Function(triangles, _) => triangles,
        }
    }

    /// Number of wall elements; 0 when [`SurfaceMesh::with_elements`] was not called.
    pub fn elements(&self) -> usize {
        self.elements
    }

    /// The three corners of triangle `t`.
    pub fn triangle(&self, t: usize) -> [[f64; 3]; 3] {
        match self.corners {
            Corners::Slice(points) => [points[3 * t], points[3 * t + 1], points[3 * t + 2]],
            Corners::Function(_, corner) => [corner(t, 0), corner(t, 1), corner(t, 2)],
        }
    }

    /// Checks the shape of the mesh: three corners per triangle, finite coordinates,
    /// one element index per triangle and every index below the number of elements.
    pub fn validate(&self) -> Result<(), FieldError> {
        if let Corners::Slice(points) = self.corners
            && points.len() % 3 != 0
        {
            return Err(FieldError::Length {
                what: "surface points (three per triangle)".to_string(),
                expected: points.len().div_ceil(3) * 3,
                got: points.len(),
            });
        }
        let triangles = self.triangles();
        for t in 0..triangles {
            let corners = self.triangle(t);
            if corners.iter().flatten().any(|v| !v.is_finite()) {
                return Err(FieldError::BadField {
                    name: "Points".to_string(),
                    reason: format!("a corner of triangle {t} is not finite"),
                });
            }
        }
        if let Some(element_of) = self.element_of {
            if element_of.len() != triangles {
                return Err(FieldError::Length {
                    what: "element_of (one entry per triangle)".to_string(),
                    expected: triangles,
                    got: element_of.len(),
                });
            }
            if let Some(t) = element_of.iter().position(|e| *e as usize >= self.elements) {
                return Err(FieldError::BadField {
                    name: "element_of".to_string(),
                    reason: format!(
                        "triangle {t} belongs to element {}, but there are {} elements",
                        element_of[t], self.elements
                    ),
                });
            }
        }
        Ok(())
    }
}

/// What the entries of a [`SurfaceArray`] belong to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceLocation {
    /// One tuple per triangle, in the order of the triangles.
    Triangle,
    /// One tuple per wall element; triangle `t` shows the tuple of `element_of[t]`.
    Element,
}

/// A named array of a `.vtp` file. Every array ends up as cell data, one tuple per
/// triangle.
#[derive(Debug, Clone, Copy)]
pub struct SurfaceArray<'a> {
    /// Array name shown in ParaView.
    pub name: &'a str,
    /// The values; the components of one tuple are adjacent.
    pub data: Data<'a>,
    /// 1 for a scalar, 3 for a vector.
    pub components: usize,
    pub location: SurfaceLocation,
    /// The value written is `value * scale + offset`; integers are written as they are.
    pub scale: f64,
    pub offset: f64,
    /// Write an `f64` buffer as `Float32`, which halves its size in the file.
    pub single_precision: bool,
}

impl<'a> SurfaceArray<'a> {
    fn new(name: &'a str, data: Data<'a>, components: usize, location: SurfaceLocation) -> Self {
        Self {
            name,
            data,
            components,
            location,
            scale: 1.0,
            offset: 0.0,
            single_precision: false,
        }
    }

    /// A scalar per triangle.
    pub fn per_triangle(name: &'a str, data: impl Into<Data<'a>>) -> Self {
        Self::new(name, data.into(), 1, SurfaceLocation::Triangle)
    }

    /// A scalar per wall element.
    pub fn per_element(name: &'a str, data: impl Into<Data<'a>>) -> Self {
        Self::new(name, data.into(), 1, SurfaceLocation::Element)
    }

    /// A 3-vector per triangle.
    pub fn per_triangle_vectors<T>(name: &'a str, data: &'a [[T; 3]]) -> Self
    where
        &'a [T]: Into<Data<'a>>,
    {
        Self::new(
            name,
            data.as_flattened().into(),
            3,
            SurfaceLocation::Triangle,
        )
    }

    /// A 3-vector per wall element.
    pub fn per_element_vectors<T>(name: &'a str, data: &'a [[T; 3]]) -> Self
    where
        &'a [T]: Into<Data<'a>>,
    {
        Self::new(
            name,
            data.as_flattened().into(),
            3,
            SurfaceLocation::Element,
        )
    }

    /// Writes `value * scale + offset`, for example lattice units to SI.
    pub fn scaled(mut self, scale: f64, offset: f64) -> Self {
        self.scale = scale;
        self.offset = offset;
        self
    }

    /// Writes an `f64` buffer as `Float32`.
    pub fn as_f32(mut self) -> Self {
        self.single_precision = true;
        self
    }

    fn is_identity(&self) -> bool {
        self.scale == 1.0 && self.offset == 0.0
    }

    fn check(&self, mesh: &SurfaceMesh<'_>) -> Result<(), FieldError> {
        let bad = |reason: String| FieldError::BadField {
            name: self.name.to_string(),
            reason,
        };
        if self.components != 1 && self.components != 3 {
            return Err(bad(format!(
                "{} components; a surface array is a scalar or a 3-vector",
                self.components
            )));
        }
        let tuples = match self.location {
            SurfaceLocation::Triangle => mesh.triangles(),
            SurfaceLocation::Element => {
                if mesh.element_of.is_none() {
                    return Err(bad(
                        "given per element, but the mesh does not say which element a triangle belongs to"
                            .to_string(),
                    ));
                }
                mesh.elements
            }
        };
        if self.data.len() != tuples * self.components {
            return Err(FieldError::Length {
                what: format!(
                    "surface array `{}` ({} per {})",
                    self.name,
                    self.components,
                    match self.location {
                        SurfaceLocation::Triangle => "triangle",
                        SurfaceLocation::Element => "element",
                    }
                ),
                expected: tuples * self.components,
                got: self.data.len(),
            });
        }
        if !self.is_identity() && !self.data.is_float() {
            return Err(bad(
                "scale and offset apply to floating-point data only".to_string()
            ));
        }
        if !self.scale.is_finite() || !self.offset.is_finite() {
            return Err(bad("scale and offset must be finite".to_string()));
        }
        Ok(())
    }
}

/// How a `.vtp` file is written. The first four keys mean what they mean in
/// [`crate::VtuOptions`].
#[derive(Debug, Clone, PartialEq)]
pub struct VtpOptions {
    /// zlib level 1 (fast) to 9 (small); `None` writes the arrays uncompressed.
    pub compression: Option<u32>,
    /// Uncompressed size of one compression block in bytes, a multiple of 8.
    pub block_size: usize,
    /// `Auto` writes `Float32` unless the mean edge of the triangles is too short
    /// compared with the coordinates for single precision to keep their shape.
    pub point_precision: PointPrecision,
    /// Write connectivity and offsets as `Int64` even when `Int32` is enough.
    pub wide_indices: bool,
    /// Add a `UInt32` array `element` with the wall element of each triangle.
    pub element_array: bool,
    /// Simulated time, stored as the field data array `TimeValue`.
    pub time: Option<f64>,
    /// Step number, stored as the field data array `Step`.
    pub step: Option<u64>,
}

impl Default for VtpOptions {
    fn default() -> Self {
        Self {
            compression: Some(1),
            block_size: 1 << 20,
            point_precision: PointPrecision::Auto,
            wide_indices: false,
            element_array: false,
            time: None,
            step: None,
        }
    }
}

/// What a `.vtp` file contains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VtpSummary {
    pub triangles: u64,
    /// Three per triangle.
    pub points: u64,
    /// Wall elements of the mesh, 0 when it has none.
    pub elements: u64,
    /// Size of the file in bytes.
    pub bytes: u64,
}

/// Name of the array [`VtpOptions::element_array`] adds.
pub const ELEMENT_ARRAY: &str = "element";

/// True when `Float32` places the corners well enough: single precision resolves a
/// coordinate X to X * 2^-23, which is kept below 1/64 of the mean edge length. The
/// mean, not the shortest edge: cut cells produce slivers of any size.
fn single_precision_is_enough(mesh: &SurfaceMesh<'_>) -> bool {
    let triangles = mesh.triangles();
    if triangles == 0 {
        return true;
    }
    let mut largest = 0.0f64;
    let mut edges = 0.0f64;
    for t in 0..triangles {
        let p = mesh.triangle(t);
        for k in 0..3 {
            let (a, b) = (p[k], p[(k + 1) % 3]);
            edges += ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
            largest = largest.max(a[0].abs()).max(a[1].abs()).max(a[2].abs());
        }
    }
    let mean_edge = edges / (3 * triangles) as f64;
    largest <= mean_edge * f64::from(1u32 << 17)
}

/// Pushes one tuple per triangle through `convert`.
fn emit_tuples<T: Copy, O: Pod, W: Write + Seek>(
    appender: &mut Appender<'_, W>,
    mesh: &SurfaceMesh<'_>,
    array: &SurfaceArray<'_>,
    data: &[T],
    convert: impl Fn(T) -> O,
) -> io::Result<()> {
    let components = array.components;
    let mut stage: Vec<O> = Vec::with_capacity(CHUNK * components);
    match (array.location, mesh.element_of) {
        (SurfaceLocation::Element, Some(element_of)) => {
            for chunk in element_of.chunks(CHUNK) {
                stage.clear();
                for &element in chunk {
                    let base = element as usize * components;
                    stage.extend(data[base..base + components].iter().map(|v| convert(*v)));
                }
                appender.push(bytemuck::cast_slice(&stage))?;
            }
        }
        _ => {
            for chunk in data.chunks(CHUNK * components) {
                stage.clear();
                stage.extend(chunk.iter().map(|v| convert(*v)));
                appender.push(bytemuck::cast_slice(&stage))?;
            }
        }
    }
    Ok(())
}

fn emit_array<W: Write + Seek>(
    appender: &mut Appender<'_, W>,
    mesh: &SurfaceMesh<'_>,
    array: &SurfaceArray<'_>,
) -> io::Result<()> {
    let (scale, offset) = (array.scale, array.offset);
    // The identity paths copy values bit for bit, including NaN payloads and -0.
    match (array.data, array.single_precision, array.is_identity()) {
        (Data::F64(d), false, true) => emit_tuples(appender, mesh, array, d, |v| v),
        (Data::F64(d), false, false) => {
            emit_tuples(appender, mesh, array, d, |v| v * scale + offset)
        }
        (Data::F64(d), true, _) => {
            emit_tuples(appender, mesh, array, d, |v| (v * scale + offset) as f32)
        }
        (Data::F32(d), _, true) => emit_tuples(appender, mesh, array, d, |v| v),
        (Data::F32(d), _, false) => emit_tuples(appender, mesh, array, d, |v| {
            (f64::from(v) * scale + offset) as f32
        }),
        (Data::U8(d), _, _) => emit_tuples(appender, mesh, array, d, |v| v),
        (Data::I32(d), _, _) => emit_tuples(appender, mesh, array, d, |v| v),
    }
}

fn emit_points<W: Write + Seek>(
    appender: &mut Appender<'_, W>,
    mesh: &SurfaceMesh<'_>,
    single: bool,
) -> io::Result<()> {
    let triangles = mesh.triangles();
    let mut stage32: Vec<f32> = Vec::with_capacity(CHUNK * 9);
    let mut stage64: Vec<f64> = Vec::with_capacity(CHUNK * 9);
    let mut first = 0;
    while first < triangles {
        let last = (first + CHUNK).min(triangles);
        stage32.clear();
        stage64.clear();
        for t in first..last {
            for corner in mesh.triangle(t) {
                if single {
                    stage32.extend(corner.iter().map(|v| *v as f32));
                } else {
                    stage64.extend_from_slice(&corner);
                }
            }
        }
        if single {
            appender.push(bytemuck::cast_slice(&stage32))?;
        } else {
            appender.push(bytemuck::cast_slice(&stage64))?;
        }
        first = last;
    }
    Ok(())
}

/// Pushes `first, first + step, ...`, `count` values in all.
fn emit_sequence<I: IndexType, W: Write + Seek>(
    appender: &mut Appender<'_, W>,
    first: u64,
    step: u64,
    count: u64,
) -> io::Result<()> {
    let mut stage: Vec<I> = Vec::with_capacity(CHUNK);
    let mut done = 0u64;
    while done < count {
        let n = (count - done).min(CHUNK as u64);
        stage.clear();
        stage.extend((done..done + n).map(|i| I::from_u64(first + step * i)));
        appender.push(bytemuck::cast_slice(&stage))?;
        done += n;
    }
    Ok(())
}

/// Writes a `.vtp` file to a seekable stream. See [`write_vtp`].
pub fn write_vtp_to<W: Write + Seek>(
    writer: &mut W,
    mesh: &SurfaceMesh<'_>,
    arrays: &[SurfaceArray<'_>],
    options: &VtpOptions,
) -> Result<VtpSummary, VtkError> {
    mesh.validate()?;
    for (i, array) in arrays.iter().enumerate() {
        array.check(mesh)?;
        let reserved = options.element_array && array.name == ELEMENT_ARRAY;
        if array.name.is_empty() || reserved || arrays[..i].iter().any(|a| a.name == array.name) {
            return Err(VtkError::BadName(array.name.to_string()));
        }
    }
    check_encoding(options.block_size, options.compression)?;
    if options.element_array && mesh.element_of.is_none() {
        return Err(VtkError::BadOption(
            "element_array needs a mesh with elements (SurfaceMesh::with_elements)".to_string(),
        ));
    }

    let triangles = mesh.triangles() as u64;
    let points = triangles * 3;
    let single_points = match options.point_precision {
        PointPrecision::F32 => true,
        PointPrecision::F64 => false,
        PointPrecision::Auto => single_precision_is_enough(mesh),
    };
    let wide_index = options.wide_indices || points > i32::MAX as u64;
    let index_type = if wide_index { "Int64" } else { "Int32" };
    let index_size: u64 = if wide_index { 8 } else { 4 };

    // XML header. The offsets are written as zero now and filled in at the end.
    let mut header = Header::new("PolyData", options.compression.is_some());
    header.text.push_str("  <PolyData>\n");
    header.field_data(options.time, options.step);
    header.text.push_str(&format!(
        "    <Piece NumberOfPoints=\"{points}\" NumberOfVerts=\"0\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"{triangles}\">\n"
    ));
    let scalars = arrays
        .iter()
        .find(|a| a.components == 1)
        .map(|a| a.name)
        .or(options.element_array.then_some(ELEMENT_ARRAY));
    let vectors = arrays.iter().find(|a| a.components == 3).map(|a| a.name);
    header.cell_data_open(scalars, vectors);
    for array in arrays {
        let (vtk_type, _) = array_type(&array.data, array.single_precision);
        header.data_array("        ", vtk_type, array.name, array.components);
    }
    if options.element_array {
        header.data_array("        ", "UInt32", ELEMENT_ARRAY, 1);
    }
    header.text.push_str("      </CellData>\n      <Points>\n");
    header.data_array(
        "        ",
        if single_points { "Float32" } else { "Float64" },
        "Points",
        3,
    );
    header.text.push_str("      </Points>\n      <Polys>\n");
    header.data_array("        ", index_type, "connectivity", 1);
    header.data_array("        ", index_type, "offsets", 1);
    header.text.push_str(
        "      </Polys>\n    </Piece>\n  </PolyData>\n  <AppendedData encoding=\"raw\">\n   _",
    );

    let io_error = |source: io::Error| VtkError::Io {
        path: "<stream>".to_string(),
        source,
    };
    let file_start = writer.stream_position().map_err(io_error)?;
    writer.write_all(header.text.as_bytes()).map_err(io_error)?;
    let data_start = file_start + header.text.len() as u64;

    let mut offsets = Vec::with_capacity(header.slots.len());
    let mut appender = Appender::new(writer, data_start, options.block_size, options.compression);
    let mut write_arrays = || -> io::Result<()> {
        for array in arrays {
            let (_, size) = array_type(&array.data, array.single_precision);
            offsets.push(appender.begin(triangles * array.components as u64 * size)?);
            emit_array(&mut appender, mesh, array)?;
            appender.end()?;
        }
        if let (true, Some(element_of)) = (options.element_array, mesh.element_of) {
            offsets.push(appender.begin(triangles * 4)?);
            for chunk in element_of.chunks(CHUNK) {
                appender.push(bytemuck::cast_slice(chunk))?;
            }
            appender.end()?;
        }
        let coordinate_size: u64 = if single_points { 4 } else { 8 };
        offsets.push(appender.begin(points * 3 * coordinate_size)?);
        emit_points(&mut appender, mesh, single_points)?;
        appender.end()?;

        // A soup: triangle t uses points 3t, 3t + 1 and 3t + 2.
        offsets.push(appender.begin(points * index_size)?);
        if wide_index {
            emit_sequence::<i64, W>(&mut appender, 0, 1, points)?;
        } else {
            emit_sequence::<i32, W>(&mut appender, 0, 1, points)?;
        }
        appender.end()?;

        offsets.push(appender.begin(triangles * index_size)?);
        if wide_index {
            emit_sequence::<i64, W>(&mut appender, 3, 3, triangles)?;
        } else {
            emit_sequence::<i32, W>(&mut appender, 3, 3, triangles)?;
        }
        appender.end()
    };
    write_arrays().map_err(io_error)?;
    let appended = appender.position;
    let bytes = finish_file(writer, file_start, &header, &offsets, appended).map_err(io_error)?;

    Ok(VtpSummary {
        triangles,
        points,
        elements: mesh.elements as u64,
        bytes,
    })
}

/// Writes the triangles of `mesh` with the given arrays to `path`, for ParaView.
///
/// The file is written under a temporary name and renamed when complete. A mesh without
/// triangles gives a valid file with nothing in it.
pub fn write_vtp(
    path: &Path,
    mesh: &SurfaceMesh<'_>,
    arrays: &[SurfaceArray<'_>],
    options: &VtpOptions,
) -> Result<VtpSummary, VtkError> {
    let io_error = |source: io::Error| VtkError::Io {
        path: path.display().to_string(),
        source,
    };
    let mut file = AtomicFile::create(path).map_err(io_error)?;
    let summary =
        write_vtp_to::<File>(file.file(), mesh, arrays, options).map_err(|e| match e {
            VtkError::Io { source, .. } => io_error(source),
            other => other,
        })?;
    file.commit(false).map_err(io_error)?;
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// One right triangle with legs of length `size`, its first corner at `at`.
    fn triangle(at: f64, size: f64) -> [[f64; 3]; 3] {
        [[at, 0.0, 0.0], [at + size, 0.0, 0.0], [at, size, 0.0]]
    }

    #[test]
    fn point_precision_follows_the_mean_edge() {
        // Legs of 1 mm near the origin: single precision is plenty.
        let near = triangle(0.5, 1.0e-3);
        assert!(single_precision_is_enough(&SurfaceMesh::new(&near)));
        // The same triangle 1 km away: 2^-23 km is 0.12 mm, an eighth of a leg.
        let far = triangle(1000.0, 1.0e-3);
        assert!(!single_precision_is_enough(&SurfaceMesh::new(&far)));
        // One sliver among ordinary triangles does not force double precision.
        let mut mixed = triangle(0.5, 1.0e-3).to_vec();
        mixed.extend(triangle(0.5, 1.0e-12));
        mixed.extend(triangle(0.6, 1.0e-3));
        assert!(single_precision_is_enough(&SurfaceMesh::new(&mixed)));
        assert!(single_precision_is_enough(&SurfaceMesh::new(&[])));
    }

    #[test]
    fn a_function_and_a_slice_give_the_same_file() {
        let points: Vec<[f64; 3]> = (0..4).flat_map(|i| triangle(i as f64, 0.5)).collect();
        let pressure = [1.0f64, 2.0, 3.0, 4.0];
        let arrays = [SurfaceArray::per_triangle("pressure", &pressure[..])];
        let mut from_slice = Cursor::new(Vec::new());
        write_vtp_to(
            &mut from_slice,
            &SurfaceMesh::new(&points),
            &arrays,
            &VtpOptions::default(),
        )
        .unwrap();
        let corner = |t: usize, k: usize| points[3 * t + k];
        let mut from_fn = Cursor::new(Vec::new());
        let summary = write_vtp_to(
            &mut from_fn,
            &SurfaceMesh::from_fn(4, &corner),
            &arrays,
            &VtpOptions::default(),
        )
        .unwrap();
        assert_eq!(summary.triangles, 4);
        assert_eq!(summary.points, 12);
        assert_eq!(from_slice.into_inner(), from_fn.into_inner());
    }

    #[test]
    fn sequences_are_written_in_chunks() {
        let mut out = Cursor::new(Vec::new());
        let mut appender = Appender::new(&mut out, 0, 1 << 20, None);
        let count = CHUNK as u64 * 2 + 5;
        appender.begin(count * 4).unwrap();
        emit_sequence::<i32, _>(&mut appender, 3, 3, count).unwrap();
        appender.end().unwrap();
        let bytes = out.into_inner();
        let values: Vec<i32> = bytes[8..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        assert_eq!(values.len() as u64, count);
        assert!(
            values
                .iter()
                .enumerate()
                .all(|(i, v)| *v == 3 * (i as i32 + 1))
        );
    }
}
