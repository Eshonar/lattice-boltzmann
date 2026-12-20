//! Slice data files: the values of a cross-section on the raster of a plot, written as a
//! ParaView image file (`.vti`), and plots drawn from such files later, with any colour map
//! and range (`docs/spec/compressible.md` 16.10).
//!
//! A file holds one `Float32` cell array per field (three components for a vector) and the
//! `UInt8` array [`LEVEL_ARRAY`] with the refinement level of the cell under each pixel. A
//! pixel without a fluid cell holds NaN and the level [`NO_LEVEL`]. The image is one pixel
//! thick along the normal of the plane and centred on it; the arrays run along the first
//! image axis fastest and from the bottom row upwards, which is the cell order of VTK for
//! each of the three planes. The field data arrays `TimeValue`, `Step` and `SlicePlane`
//! (the index of the normal axis and the position of the plane) say where the file belongs.

use std::fs::File;
use std::io::{self, Read, Seek, Write};
use std::path::Path;

use lbm_core::PATCH_CELLS;

use crate::atomic::AtomicFile;
use crate::colormap::Colormap;
use crate::field::{Axis, PatchSet};
use crate::font::Canvas;
use crate::slice::{
    COLOR_CANVAS, COLOR_EMPTY, COLOR_MASKED, COLOR_NON_FINITE, ColorRange, Frame, Plane, PlotRect,
    SliceError, SliceImage, SliceOptions, SliceRaster, SliceSource, color_limits, rasterize,
    validate_source,
};
use crate::vtk::{Appender, Header, finish_file};

/// Name of the array with the refinement level of the cell under each pixel.
pub const LEVEL_ARRAY: &str = "level";
/// The level of a pixel without a fluid cell.
pub const NO_LEVEL: u8 = 255;
/// Uncompressed bytes of one compression block.
const BLOCK: usize = 1 << 20;

/// An array of a slice data file. A [`SliceSource::Magnitude`] stores the three components of
/// its vector; the other sources store one value per pixel.
#[derive(Debug, Clone, Copy)]
pub struct SliceArray<'a> {
    pub name: &'a str,
    pub source: SliceSource<'a>,
}

/// What a slice data file says beside its arrays.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SliceDataInfo {
    /// Simulated time, stored as the field data array `TimeValue`.
    pub time: Option<f64>,
    /// Step number, stored as the field data array `Step`.
    pub step: Option<u64>,
    /// zlib level 1 (fast) to 9 (small); `None` writes the arrays uncompressed.
    pub compression: Option<u32>,
}

/// What a slice data file contains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SliceDataSummary {
    /// Pixels along the two image axes.
    pub width: usize,
    pub height: usize,
    /// Pixels with a fluid cell under them.
    pub cells: usize,
    /// Size of the file.
    pub bytes: u64,
}

fn components_of(source: &SliceSource<'_>) -> usize {
    match source {
        SliceSource::Magnitude(_) => 3,
        _ => 1,
    }
}

/// Writes the values of `arrays` on the raster of the plot of `options` (its window, pixel
/// size and largest side) through `set` to a seekable stream. See [`write_slice_data`].
pub fn write_slice_data_to<W: Write + Seek>(
    writer: &mut W,
    set: &PatchSet<'_>,
    plane: Plane,
    arrays: &[SliceArray<'_>],
    options: &SliceOptions,
    info: &SliceDataInfo,
) -> Result<SliceDataSummary, SliceError> {
    for (i, array) in arrays.iter().enumerate() {
        validate_source(&array.source, set.len())?;
        if array.name.is_empty() || array.name == LEVEL_ARRAY || arrays[..i].iter().any(|a| a.name == array.name) {
            return Err(SliceError::BadOption(format!(
                "array name `{}` is empty, used twice or reserved",
                array.name
            )));
        }
    }
    if let Some(level) = info.compression
        && !(1..=9).contains(&level)
    {
        return Err(SliceError::BadOption(format!("compression level {level} must be 1 to 9")));
    }
    let raster = rasterize(set, plane, options)?;
    let (width, height) = (raster.width, raster.height);
    let pixels = (width * height) as u64;
    let visible: Vec<u64> = (0..set.len()).map(|p| set.visible(p)).collect();
    // the cell of a pixel, if it is a fluid cell
    let cell_of = |id: u32| -> Option<(usize, usize)> {
        if id == SliceRaster::NONE {
            return None;
        }
        let (patch, cell) = (id as usize / PATCH_CELLS, id as usize % PATCH_CELLS);
        (visible[patch] >> cell & 1 == 1).then_some((patch, cell))
    };

    // The image is one pixel thick along the normal of the plane.
    let n = plane.axis.index();
    let (ua, va) = plane.axis.in_plane();
    let h = raster.pixel_size;
    let mut counts = [0usize; 3];
    counts[ua] = width;
    counts[va] = height;
    counts[n] = 1;
    let mut origin = [0.0f64; 3];
    origin[ua] = raster.origin[0];
    origin[va] = raster.origin[1];
    origin[n] = plane.position - 0.5 * h;
    let extent = format!("0 {} 0 {} 0 {}", counts[0], counts[1], counts[2]);

    let mut header = Header::new("ImageData", info.compression.is_some());
    header.text.push_str(&format!(
        "  <ImageData WholeExtent=\"{extent}\" Origin=\"{:?} {:?} {:?}\" Spacing=\"{h:?} {h:?} {h:?}\">\n",
        origin[0], origin[1], origin[2]
    ));
    header.text.push_str("    <FieldData>\n");
    if let Some(time) = info.time.filter(|t| t.is_finite()) {
        header.text.push_str(&format!(
            "      <DataArray type=\"Float64\" Name=\"TimeValue\" NumberOfTuples=\"1\" format=\"ascii\">{time:?}</DataArray>\n"
        ));
    }
    if let Some(step) = info.step {
        header.text.push_str(&format!(
            "      <DataArray type=\"Int64\" Name=\"Step\" NumberOfTuples=\"1\" format=\"ascii\">{step}</DataArray>\n"
        ));
    }
    header.text.push_str(&format!(
        "      <DataArray type=\"Float64\" Name=\"SlicePlane\" NumberOfTuples=\"2\" format=\"ascii\">{n} {:?}</DataArray>\n    </FieldData>\n",
        plane.position
    ));
    header.text.push_str(&format!("    <Piece Extent=\"{extent}\">\n"));
    let scalars = arrays.iter().find(|a| components_of(&a.source) == 1).map_or(LEVEL_ARRAY, |a| a.name);
    let vectors = arrays.iter().find(|a| components_of(&a.source) == 3).map(|a| a.name);
    header.cell_data_open(Some(scalars), vectors);
    for array in arrays {
        header.data_array("        ", "Float32", array.name, components_of(&array.source));
    }
    header.data_array("        ", "UInt8", LEVEL_ARRAY, 1);
    header.text.push_str("      </CellData>\n    </Piece>\n  </ImageData>\n  <AppendedData encoding=\"raw\">\n   _");

    let io_error = |source: io::Error| SliceError::Io {
        path: "<stream>".to_string(),
        source,
    };
    let file_start = writer.stream_position().map_err(io_error)?;
    writer.write_all(header.text.as_bytes()).map_err(io_error)?;
    let data_start = file_start + header.text.len() as u64;

    let mut offsets = Vec::with_capacity(header.slots.len());
    let mut appender = Appender::new(writer, data_start, BLOCK, info.compression);
    let mut cells = 0usize;
    let mut write_arrays = || -> io::Result<()> {
        let mut row: Vec<f32> = Vec::new();
        for array in arrays {
            let components = components_of(&array.source);
            offsets.push(appender.begin(pixels * components as u64 * 4)?);
            for ids in raster.cells.chunks(width.max(1)) {
                row.clear();
                for &id in ids {
                    match (cell_of(id), &array.source) {
                        (None, _) => row.extend(std::iter::repeat_n(f32::NAN, components)),
                        (Some((patch, cell)), SliceSource::Scalar(view)) => row.push(view.value(patch, 0, cell) as f32),
                        (Some((patch, cell)), SliceSource::Component(view, k)) => row.push(view.value(patch, *k, cell) as f32),
                        (Some((patch, cell)), SliceSource::Magnitude(view)) => {
                            row.extend((0..3).map(|k| view.value(patch, k, cell) as f32));
                        }
                        (Some((patch, _)), SliceSource::Level) => row.push(f32::from(set.patches[patch].level)),
                    }
                }
                appender.push(bytemuck::cast_slice(&row))?;
            }
            appender.end()?;
        }
        offsets.push(appender.begin(pixels)?);
        let mut levels: Vec<u8> = Vec::new();
        for ids in raster.cells.chunks(width.max(1)) {
            levels.clear();
            for &id in ids {
                levels.push(match cell_of(id) {
                    Some((patch, _)) => {
                        cells += 1;
                        set.patches[patch].level.min(NO_LEVEL - 1)
                    }
                    None => NO_LEVEL,
                });
            }
            appender.push(&levels)?;
        }
        appender.end()
    };
    write_arrays().map_err(io_error)?;
    let appended = appender.position;
    let bytes = finish_file(writer, file_start, &header, &offsets, appended).map_err(io_error)?;
    Ok(SliceDataSummary {
        width,
        height,
        cells,
        bytes,
    })
}

/// Writes the values of `arrays` on the raster of the plot of `options` through `set` to the
/// `.vti` file `path`, for ParaView and for [`read_slice_data`].
///
/// The raster is the one [`crate::render_slice`] draws with the same options: every pixel
/// holds the value of the cell that covers its centre, the finest one where levels overlap.
/// The file is written under a temporary name and renamed when complete.
pub fn write_slice_data(
    path: &Path,
    set: &PatchSet<'_>,
    plane: Plane,
    arrays: &[SliceArray<'_>],
    options: &SliceOptions,
    info: &SliceDataInfo,
) -> Result<SliceDataSummary, SliceError> {
    let io_error = |source: io::Error| SliceError::Io {
        path: path.display().to_string(),
        source,
    };
    let mut file = AtomicFile::create(path).map_err(io_error)?;
    let summary = write_slice_data_to::<File>(file.file(), set, plane, arrays, options, info).map_err(|e| match e {
        SliceError::Io { source, .. } => io_error(source),
        other => other,
    })?;
    file.commit(false).map_err(io_error)?;
    Ok(summary)
}

/// One array of a slice data file in memory.
#[derive(Debug, Clone, PartialEq)]
pub struct SliceDataArray {
    pub name: String,
    /// 1 for a scalar, 3 for a vector.
    pub components: usize,
    /// `values[(j * width + i) * components + k]` for pixel `i` from the left in row `j` from
    /// the bottom; NaN where there is no fluid cell.
    pub values: Vec<f32>,
}

/// A slice data file in memory.
#[derive(Debug, Clone, PartialEq)]
pub struct SliceData {
    pub plane: Plane,
    /// Pixels along the two image axes.
    pub width: usize,
    pub height: usize,
    /// Coordinates of the lower left corner along the two image axes.
    pub origin: [f64; 2],
    /// Edge length of a pixel.
    pub pixel_size: f64,
    pub time: Option<f64>,
    pub step: Option<u64>,
    pub arrays: Vec<SliceDataArray>,
    /// The refinement level under each pixel, [`NO_LEVEL`] without a fluid cell; empty when
    /// the file has no such array.
    pub level: Vec<u8>,
}

impl SliceData {
    /// The array called `name`.
    pub fn array(&self, name: &str) -> Option<&SliceDataArray> {
        self.arrays.iter().find(|a| a.name == name)
    }

    /// One value per pixel for `name`: a scalar array of that name, the component
    /// `<vector>_x`, `<vector>_y` or `<vector>_z` of a vector array, its length
    /// `<vector>_magnitude`, or [`LEVEL_ARRAY`].
    pub fn scalar(&self, name: &str) -> Option<Vec<f32>> {
        if let Some(a) = self.array(name) {
            return match a.components {
                1 => Some(a.values.clone()),
                _ => None,
            };
        }
        if name == LEVEL_ARRAY && !self.level.is_empty() {
            return Some(
                self.level
                    .iter()
                    .map(|&l| if l == NO_LEVEL { f32::NAN } else { f32::from(l) })
                    .collect(),
            );
        }
        let (base, part) = name.rsplit_once('_')?;
        let vector = self.array(base).filter(|a| a.components == 3)?;
        let k = match part {
            "x" => 0,
            "y" => 1,
            "z" => 2,
            "magnitude" => {
                return Some(
                    vector
                        .values
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
                        .collect(),
                );
            }
            _ => return None,
        };
        Some(vector.values.as_chunks::<3>().0.iter().map(|v| v[k]).collect())
    }

    /// The names [`Self::scalar`] knows.
    pub fn scalar_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        for a in &self.arrays {
            if a.components == 3 {
                for part in ["x", "y", "z", "magnitude"] {
                    names.push(format!("{}_{part}", a.name));
                }
            } else {
                names.push(a.name.clone());
            }
        }
        if !self.level.is_empty() {
            names.push(LEVEL_ARRAY.to_string());
        }
        names
    }
}

/// The value of the attribute `name` in the text of one XML tag.
fn attribute<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let key = format!(" {name}=\"");
    let start = tag.find(&key)? + key.len();
    let end = tag[start..].find('"')?;
    Some(&tag[start..start + end])
}

fn numbers<T: std::str::FromStr>(text: &str) -> Option<Vec<T>> {
    text.split_whitespace().map(|v| v.parse().ok()).collect()
}

fn u64_at(bytes: &[u8], at: usize) -> Option<u64> {
    let b = bytes.get(at..at.checked_add(8)?)?;
    Some(u64::from_le_bytes(b.try_into().ok()?))
}

/// The bytes of the appended array at `at`.
fn appended_array(bytes: &[u8], at: usize, compressed: bool) -> Option<Vec<u8>> {
    if !compressed {
        let n = usize::try_from(u64_at(bytes, at)?).ok()?;
        return Some(bytes.get(at + 8..(at + 8).checked_add(n)?)?.to_vec());
    }
    let blocks = usize::try_from(u64_at(bytes, at)?).ok()?;
    let mut pos = at.checked_add(blocks.checked_add(3)?.checked_mul(8)?)?;
    let mut out = Vec::new();
    for b in 0..blocks {
        let size = usize::try_from(u64_at(bytes, at + (3 + b) * 8)?).ok()?;
        let block = bytes.get(pos..pos.checked_add(size)?)?;
        flate2::read::ZlibDecoder::new(block).read_to_end(&mut out).ok()?;
        pos += size;
    }
    Some(out)
}

/// Reads a slice data file written by [`write_slice_data`].
pub fn read_slice_data(path: &Path) -> Result<SliceData, SliceError> {
    let bytes = std::fs::read(path).map_err(|source| SliceError::Io {
        path: path.display().to_string(),
        source,
    })?;
    read_slice_data_from(&bytes).map_err(|reason| SliceError::Format {
        path: path.display().to_string(),
        reason,
    })
}

/// [`read_slice_data`] of the bytes of a file; the error says what is wrong with them.
pub fn read_slice_data_from(bytes: &[u8]) -> Result<SliceData, String> {
    let marker = b"<AppendedData";
    let appended = bytes
        .windows(marker.len())
        .position(|w| w == marker)
        .ok_or("no appended data block: not a slice data file of this solver")?;
    let header = std::str::from_utf8(&bytes[..appended]).map_err(|_| "the header is not text")?;
    let file_tag = header.find("<VTKFile").map(|i| &header[i..]).and_then(|t| t.split_once('>')).ok_or("no VTKFile element")?.0;
    if attribute(file_tag, "type") != Some("ImageData")
        || attribute(file_tag, "byte_order") != Some("LittleEndian")
        || attribute(file_tag, "header_type") != Some("UInt64")
    {
        return Err("not a little-endian ImageData file with UInt64 block headers".into());
    }
    let compressed = match attribute(file_tag, "compressor") {
        None => false,
        Some("vtkZLibDataCompressor") => true,
        Some(other) => return Err(format!("compressor `{other}` is not handled")),
    };
    let data_start = appended
        + bytes[appended..].iter().position(|&b| b == b'>').ok_or("the appended data block has no start")?
        + 1;
    let data_start = data_start
        + bytes[data_start..].iter().position(|&b| b == b'_').ok_or("the appended data block has no `_` marker")?
        + 1;

    let image_tag = header.find("<ImageData").map(|i| &header[i..]).and_then(|t| t.split_once('>')).ok_or("no ImageData element")?.0;
    let whole = attribute(image_tag, "WholeExtent").and_then(numbers::<usize>).filter(|v| v.len() == 6);
    let whole = whole.ok_or("the image has no extent of six numbers")?;
    if whole[0] != 0 || whole[2] != 0 || whole[4] != 0 {
        return Err("the extent of the image does not start at 0".into());
    }
    let counts = [whole[1], whole[3], whole[5]];
    let origin = attribute(image_tag, "Origin").and_then(numbers::<f64>).filter(|v| v.len() == 3);
    let origin = origin.ok_or("the image has no origin of three numbers")?;
    let spacing = attribute(image_tag, "Spacing").and_then(numbers::<f64>).filter(|v| v.len() == 3);
    let spacing = spacing.ok_or("the image has no spacing of three numbers")?;

    let (mut time, mut step, mut plane) = (None, None, None);
    let mut arrays = Vec::new();
    let mut level = Vec::new();
    let mut rest = header;
    // the arrays in the order of the file; their sizes are checked once the plane is known
    let mut found: Vec<(String, usize, Vec<u8>, bool)> = Vec::new();
    while let Some(i) = rest.find("<DataArray") {
        rest = &rest[i..];
        let (tag, after) = rest.split_once('>').ok_or("a DataArray element is not closed")?;
        rest = after;
        let name = attribute(tag, "Name").ok_or("a DataArray element has no name")?.to_string();
        let kind = attribute(tag, "type").ok_or("a DataArray element has no type")?;
        match attribute(tag, "format") {
            Some("ascii") => {
                let text = after.split_once("</DataArray>").ok_or("an ascii array is not closed")?.0;
                let values = numbers::<f64>(text).ok_or_else(|| format!("the array `{name}` does not hold numbers"))?;
                match (name.as_str(), values.as_slice()) {
                    ("TimeValue", [t]) => time = Some(*t),
                    ("Step", [s]) => step = Some(*s as u64),
                    ("SlicePlane", [axis, position]) => plane = Some((*axis as usize, *position)),
                    _ => {}
                }
            }
            Some("appended") => {
                let offset = attribute(tag, "offset").and_then(|v| v.trim().parse::<usize>().ok());
                let offset = offset.ok_or_else(|| format!("the array `{name}` has no offset"))?;
                let components = match attribute(tag, "NumberOfComponents") {
                    None => 1,
                    Some(v) => v.parse::<usize>().map_err(|_| format!("the array `{name}` has a bad number of components"))?,
                };
                let float = match kind {
                    "Float32" => true,
                    "UInt8" => false,
                    other => return Err(format!("the array `{name}` has the type {other}: only Float32 and UInt8 are handled")),
                };
                let data = appended_array(bytes, data_start + offset, compressed)
                    .ok_or_else(|| format!("the array `{name}` is cut short or damaged"))?;
                found.push((name, components, data, float));
            }
            other => return Err(format!("the array `{name}` has the format {other:?}")),
        }
    }

    // The normal of the plane: the one axis with a single cell, or what `SlicePlane` says.
    let axis = match plane {
        Some((n, _)) if n < 3 => n,
        Some((n, _)) => return Err(format!("SlicePlane names the axis {n}")),
        None => {
            let thin: Vec<usize> = (0..3).filter(|&a| counts[a] == 1).collect();
            match thin.as_slice() {
                [n] => *n,
                _ => return Err("the file does not say which plane it is (no SlicePlane array)".into()),
            }
        }
    };
    if counts[axis] != 1 {
        return Err("the image is not one cell thick along the normal of its plane".into());
    }
    let axis_of = [Axis::X, Axis::Y, Axis::Z][axis];
    let (ua, va) = axis_of.in_plane();
    let (width, height) = (counts[ua], counts[va]);
    let position = plane.map_or(origin[axis] + 0.5 * spacing[axis], |p| p.1);
    for (name, components, data, float) in found {
        let size = if float { 4 } else { 1 };
        if data.len() != width * height * components * size {
            return Err(format!(
                "the array `{name}` holds {} bytes, the image needs {}",
                data.len(),
                width * height * components * size
            ));
        }
        if float {
            let values = data.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
            arrays.push(SliceDataArray {
                name,
                components,
                values,
            });
        } else if name == LEVEL_ARRAY && components == 1 {
            level = data;
        }
    }
    Ok(SliceData {
        plane: Plane {
            axis: axis_of,
            position,
        },
        width,
        height,
        origin: [origin[ua], origin[va]],
        pixel_size: spacing[ua],
        time,
        step,
        arrays,
        level,
    })
}

/// How a plot of slice data is drawn.
#[derive(Debug, Clone, PartialEq)]
pub struct PlotOptions {
    pub colormap: Colormap,
    pub range: ColorRange,
    /// Each pixel of the data is drawn as `scale` by `scale` pixels, which gives the outline
    /// of the bodies that many steps per cell.
    pub scale: u32,
    /// The drawing is then averaged over `shrink` by `shrink` pixels: with `shrink` equal to
    /// `scale` the image has the size of the data and smooth edges.
    pub shrink: u32,
    /// With `scale` above 1: colour each drawn pixel by the value interpolated linearly along
    /// both image axes between the centres of the four nearest pixels of the data, instead of
    /// the value of the pixel it lies in. A neighbour along an axis without a value (a body,
    /// the edge of the data) counts with the value of the pixel itself, a missing diagonal
    /// one with the plane through the other three: no value leaves the range of the four, and
    /// nothing is drawn where the data have no value. The data minimum and maximum of the
    /// image stay those of the data.
    pub smooth: bool,
    /// Part of the data to draw, `[u_min, u_max, v_min, v_max]`; `None` draws all of it.
    pub window: Option<[f64; 4]>,
    /// Add the colour bar with tick labels and a line with the data minimum and maximum.
    pub colorbar: bool,
    /// Line of text above the plot.
    pub title: Option<String>,
    /// Size of a font pixel in image pixels; `None` follows the size of the plot.
    pub text_scale: Option<u32>,
    /// The outlines of the bodies in the plane as line segments `[u0, v0, u1, v1]`
    /// ([`plane_section`]): what they enclose is filled with `body_color` over the cells, so
    /// the wall is the surface of the geometry file and not the steps of the cells.
    pub bodies: Vec<[f64; 4]>,
    pub body_color: [u8; 3],
    /// Draw the edges of the cells, found from the level under each pixel of the data
    /// ([`SliceData::level`]) and the grid of the run (see [`CellGrid`]).
    pub grid: Option<CellGrid>,
}

/// Where the cells of a run lie in the plane of a slice: a cell of level `l` is a square of
/// `dx0 / 2^l` whose corners are at whole multiples of that size from `origin`, the corner of
/// the domain along the two image axes.
///
/// Each cell is drawn with its left and bottom edge, one pixel wide, in its own colour
/// darkened to 3/5 where it is at least two drawn pixels across them: a cell
/// always shows its colour, and a region of cells only two pixels across keeps its hue. The
/// neighbours supply the other two edges. Two pixels of the data lie in one cell when they
/// have the same level and the same cell of that level, so the edges are exact where the
/// pixels are no larger than the finest cells and lie on their grid. Pixels without a fluid
/// cell get no edges.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellGrid {
    pub origin: [f64; 2],
    pub dx0: f64,
}

impl Default for PlotOptions {
    fn default() -> Self {
        Self {
            colormap: Colormap::Viridis,
            range: ColorRange::Auto,
            scale: 1,
            shrink: 1,
            smooth: false,
            window: None,
            colorbar: true,
            title: None,
            text_scale: None,
            bodies: Vec::new(),
            body_color: COLOR_MASKED,
            grid: None,
        }
    }
}

/// Draws the left and the bottom edges of the cells into `draw`, the drawing of the pixels
/// `i0..i1` by `j0..j1` of `data` at `scale` drawn pixels per pixel, its row 0 at the top
/// (see [`CellGrid`]).
fn draw_cell_edges(
    draw: &mut [u8],
    draw_w: usize,
    data: &SliceData,
    (i0, i1, j0, j1): (usize, usize, usize, usize),
    scale: usize,
    grid: CellGrid,
) -> Result<(), SliceError> {
    if data.level.len() != data.width * data.height {
        return Err(SliceError::BadOption("cell edges need the levels of the pixels: the file has none".into()));
    }
    if !(grid.dx0.is_finite() && grid.dx0 > 0.0 && grid.origin.iter().all(|v| v.is_finite())) {
        return Err(SliceError::BadOption(format!("cell grid {grid:?} needs a finite corner and dx0 > 0")));
    }
    let px = data.pixel_size;
    // the drawn pixels on an edge, marked first so that a corner is darkened once
    let mut edge = vec![false; draw.len() / 3];
    // the cell of `level` along an axis that holds the point `at` (m) of that axis
    let cell = |level: u8, at: f64, axis: usize| ((at - grid.origin[axis]) / (grid.dx0 / f64::from(1u32 << level))).floor() as i64;
    let centre = |n: usize, axis: usize| data.origin[axis] + (n as f64 + 0.5) * px;
    let level = |i: usize, j: usize| data.level[j * data.width + i];
    // the level and the cell along `axis` of the neighbour before pixel (i, j) along that
    // axis; where it has none, the cell of the pixel's level that holds the point one pixel
    // before its centre: so an edge is drawn there only where a face of that level lies
    let before = |i: usize, j: usize, axis: usize| -> (u8, i64) {
        let own = level(i, j);
        let (n, back) = if axis == 0 { (i, i.checked_sub(1).map(|b| level(b, j))) } else { (j, j.checked_sub(1).map(|b| level(i, b))) };
        match back {
            Some(l) if l != NO_LEVEL => (l, cell(l, centre(n - 1, axis), axis)),
            _ => (own, cell(own, centre(n, axis) - px, axis)),
        }
    };
    for (row, j) in (j0..j1).rev().enumerate() {
        for (k, i) in (i0..i1).enumerate() {
            let l = level(i, j);
            if l == NO_LEVEL || l >= 31 {
                continue;
            }
            // the edges are drawn only where the cell is at least two drawn pixels across
            if grid.dx0 / f64::from(1u32 << l) / px * (scale as f64) < 2.0 - 1e-9 {
                continue;
            }
            if before(i, j, 0) != (l, cell(l, centre(i, 0), 0)) {
                for y in row * scale..(row + 1) * scale {
                    edge[y * draw_w + k * scale] = true;
                }
            }
            if before(i, j, 1) != (l, cell(l, centre(j, 1), 1)) {
                let y = (row + 1) * scale - 1;
                edge[y * draw_w + k * scale..y * draw_w + (k + 1) * scale].fill(true);
            }
        }
    }
    for (pixel, _) in draw.as_chunks_mut::<3>().0.iter_mut().zip(&edge).filter(|(_, e)| **e) {
        let dark = edge_color([pixel[0], pixel[1], pixel[2]]);
        pixel.copy_from_slice(&dark);
    }
    Ok(())
}

/// The colour of the edge of a cell of colour `c` ([`CellGrid`]).
fn edge_color(c: [u8; 3]) -> [u8; 3] {
    c.map(|v| ((u16::from(v) * 3 + 2) / 5) as u8)
}

/// The segments in which `plane` cuts `triangles`, as `[u0, v0, u1, v1]` in the image axes of
/// the plane. A closed surface gives closed outlines. A corner on the plane counts as above
/// it, and a crossing is computed from the lower end of its edge, so the two triangles of an
/// edge get the same point bit for bit.
pub fn plane_section(triangles: impl IntoIterator<Item = [[f64; 3]; 3]>, plane: Plane) -> Vec<[f64; 4]> {
    let n = plane.axis.index();
    let (ua, va) = plane.axis.in_plane();
    let p = plane.position;
    let mut segments = Vec::new();
    for t in triangles {
        let above = [t[0][n] >= p, t[1][n] >= p, t[2][n] >= p];
        if above[0] == above[1] && above[1] == above[2] {
            continue;
        }
        let mut ends = [[0.0f64; 2]; 2];
        let mut k = 0;
        for e in 0..3 {
            let f = (e + 1) % 3;
            if above[e] == above[f] {
                continue;
            }
            let (a, b) = if above[f] { (t[e], t[f]) } else { (t[f], t[e]) };
            let s = (p - a[n]) / (b[n] - a[n]);
            ends[k.min(1)] = [a[ua] + s * (b[ua] - a[ua]), a[va] + s * (b[va] - a[va])];
            k += 1;
        }
        segments.push([ends[0][0], ends[0][1], ends[1][0], ends[1][1]]);
    }
    segments
}

/// Fills what `segments` enclose (even-odd) on an image of `width` by `height` pixels with
/// row 0 at the top, whose lower left corner is at (`u_left`, `v_bottom`) and whose pixels
/// are `step` wide: every pixel whose centre is inside.
fn fill_bodies(rgb: &mut [u8], width: usize, height: usize, (u_left, v_bottom): (f64, f64), step: f64, segments: &[[f64; 4]], color: [u8; 3]) {
    if segments.is_empty() {
        return;
    }
    let mut crossings: Vec<f64> = Vec::new();
    for y in 0..height {
        let v = v_bottom + ((height - 1 - y) as f64 + 0.5) * step;
        crossings.clear();
        for s in segments {
            // half-open along v: a corner on the line belongs to one of its two segments
            if (s[1] <= v) != (s[3] <= v) {
                crossings.push(s[0] + (v - s[1]) / (s[3] - s[1]) * (s[2] - s[0]));
            }
        }
        crossings.sort_by(f64::total_cmp);
        for pair in crossings.as_chunks::<2>().0 {
            // the pixels whose centres `u_left + (x + 0.5) * step` lie in `pair[0]..pair[1]`
            let span = |u: f64| ((u - u_left) / step - 0.5).ceil().clamp(0.0, width as f64) as usize;
            for x in span(pair[0])..span(pair[1]) {
                rgb[(y * width + x) * 3..(y * width + x) * 3 + 3].copy_from_slice(&color);
            }
        }
    }
}

/// Draws `values` (one per pixel of `data`, as [`SliceData::scalar`] gives them) with a colour
/// map: the plot of [`crate::render_slice`] from stored numbers.
///
/// A pixel without a fluid cell is [`COLOR_EMPTY`], an infinite value and a NaN under a fluid
/// cell [`COLOR_NON_FINITE`]. The bodies of `options.bodies` are filled over the cells, then
/// the drawing is averaged down by `options.shrink`.
pub fn render_values(data: &SliceData, values: &[f32], options: &PlotOptions) -> Result<SliceImage, SliceError> {
    let bad = |text: String| Err(SliceError::BadOption(text));
    let (width, height) = (data.width, data.height);
    if values.len() != width * height {
        return bad(format!("{} values for an image of {width} by {height} pixels", values.len()));
    }
    if options.scale == 0 || options.shrink == 0 {
        return bad("scale and shrink must be at least 1".into());
    }
    if let ColorRange::Fixed { min, max } = options.range
        && !(min.is_finite() && max.is_finite() && min < max)
    {
        return bad(format!("range [{min}, {max}] must have finite ends with min < max"));
    }
    let px = data.pixel_size;
    // the pixels of the data the window shows: those whose centres lie in it
    let (i0, i1, j0, j1) = match options.window {
        None => (0, width, 0, height),
        Some(w) => {
            if !(w.iter().all(|v| v.is_finite()) && w[0] < w[1] && w[2] < w[3]) {
                return bad(format!(
                    "window {w:?} must be [u_min, u_max, v_min, v_max] with u_min < u_max and v_min < v_max"
                ));
            }
            let span = |x: f64, origin: f64, n: usize| ((x - origin) / px - 0.5).ceil().clamp(0.0, n as f64) as usize;
            (
                span(w[0], data.origin[0], width),
                span(w[1], data.origin[0], width),
                span(w[2], data.origin[1], height),
                span(w[3], data.origin[1], height),
            )
        }
    };
    let (scale, shrink) = (options.scale as usize, options.shrink as usize);
    let (draw_w, draw_h) = ((i1 - i0) * scale, (j1 - j0) * scale);
    let (plot_w, plot_h) = (draw_w / shrink, draw_h / shrink);
    if i0 >= i1 || j0 >= j1 || plot_w == 0 || plot_h == 0 {
        return bad("the window shows no pixel of the data".into());
    }
    let fluid = |i: usize| data.level.get(i).is_none_or(|&l| l != NO_LEVEL);

    let (mut data_min, mut data_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut cells, mut non_finite) = (0usize, 0usize);
    for j in j0..j1 {
        for i in i0..i1 {
            let v = f64::from(values[j * width + i]);
            if v.is_finite() {
                data_min = data_min.min(v);
                data_max = data_max.max(v);
                cells += 1;
            } else if v.is_infinite() || (!data.level.is_empty() && fluid(j * width + i)) {
                non_finite += 1;
            }
        }
    }
    let data_range = (cells > 0).then_some((data_min, data_max));
    let (lo, hi) = color_limits(options.range, options.colormap, data_range);
    let inv = 1.0 / (hi - lo);

    // The drawing at `scale` pixels per pixel of the data, row 0 at the top.
    let mut draw = vec![0u8; draw_w * draw_h * 3];
    let mut line = vec![0u8; draw_w * 3];
    let smooth = options.smooth && scale > 1;
    // where the centre of sub-pixel `s` lies from the centre of its pixel of the data: the
    // side of the neighbour (false: lower index) and the weight of that neighbour, below 1/2
    let part: Vec<(bool, f64)> = (0..scale)
        .map(|s| {
            let f = (s as f64 + 0.5) / scale as f64 - 0.5;
            (f > 0.0, f.abs())
        })
        .collect();
    // the value of a neighbour, or `other` where the data have none there
    let at = |i: Option<usize>, j: Option<usize>, other: f64| -> f64 {
        match (i, j) {
            (Some(i), Some(j)) if i < width && j < height => {
                let v = f64::from(values[j * width + i]);
                if v.is_finite() { v } else { other }
            }
            _ => other,
        }
    };
    let beside = |i: usize, up: bool| if up { Some(i + 1) } else { i.checked_sub(1) };
    for (row, j) in (j0..j1).rev().enumerate() {
        for (k, i) in (i0..i1).enumerate() {
            let v = f64::from(values[j * width + i]);
            let color = if v.is_finite() {
                options.colormap.color((v - lo) * inv)
            } else if v.is_infinite() || (!data.level.is_empty() && fluid(j * width + i)) {
                COLOR_NON_FINITE
            } else {
                COLOR_EMPTY
            };
            for x in k * scale..(k + 1) * scale {
                line[x * 3..x * 3 + 3].copy_from_slice(&color);
            }
        }
        if !smooth {
            for y in row * scale..(row + 1) * scale {
                draw[y * draw_w * 3..(y + 1) * draw_w * 3].copy_from_slice(&line);
            }
            continue;
        }
        for sy in 0..scale {
            // the rows of the image run downwards, those of the data upwards
            let (up, wv) = part[scale - 1 - sy];
            let jn = beside(j, up);
            let to = (row * scale + sy) * draw_w * 3;
            draw[to..to + draw_w * 3].copy_from_slice(&line);
            for (k, i) in (i0..i1).enumerate() {
                let own = f64::from(values[j * width + i]);
                if !own.is_finite() {
                    continue;
                }
                let above = at(Some(i), jn, own);
                for (sx, &(right, wu)) in part.iter().enumerate() {
                    let inb = beside(i, right);
                    let side = at(inb, Some(j), own);
                    // without the diagonal neighbour: the plane through the other three
                    let low = own + wu * (side - own);
                    let high = above + wu * (at(inb, jn, side + above - own) - above);
                    let color = options.colormap.color((low + wv * (high - low) - lo) * inv);
                    let x = to + (k * scale + sx) * 3;
                    draw[x..x + 3].copy_from_slice(&color);
                }
            }
        }
    }
    if let Some(grid) = options.grid {
        draw_cell_edges(&mut draw, draw_w, data, (i0, i1, j0, j1), scale, grid)?;
    }
    let corner = (data.origin[0] + i0 as f64 * px, data.origin[1] + j0 as f64 * px);
    fill_bodies(&mut draw, draw_w, draw_h, corner, px / scale as f64, &options.bodies, options.body_color);

    let frame = Frame::new(
        plot_w,
        plot_h,
        (lo, hi),
        options.colorbar,
        options.title.as_deref(),
        data_range,
        non_finite,
        options.text_scale.map(|s| s as usize),
    );
    let mut canvas = Canvas::new(frame.width, frame.height, COLOR_CANVAS);
    // The drawing averaged over `shrink` by `shrink` pixels; what is left over at the right
    // and at the bottom when the sizes do not divide is not shown.
    let area = (shrink * shrink) as u32;
    let mut sums = vec![0u32; plot_w * 3];
    for y in 0..plot_h {
        let to = ((frame.plot_y + y) * canvas.width + frame.plot_x) * 3;
        if shrink == 1 {
            canvas.rgb[to..to + plot_w * 3].copy_from_slice(&draw[y * draw_w * 3..y * draw_w * 3 + plot_w * 3]);
            continue;
        }
        sums.fill(0);
        for sy in y * shrink..(y + 1) * shrink {
            let from = &draw[sy * draw_w * 3..(sy * draw_w + plot_w * shrink) * 3];
            for (x, block) in from.chunks_exact(shrink * 3).enumerate() {
                for sub in block.as_chunks::<3>().0 {
                    sums[x * 3] += u32::from(sub[0]);
                    sums[x * 3 + 1] += u32::from(sub[1]);
                    sums[x * 3 + 2] += u32::from(sub[2]);
                }
            }
        }
        for (out, sum) in canvas.rgb[to..to + plot_w * 3].iter_mut().zip(&sums) {
            *out = ((sum + area / 2) / area) as u8;
        }
    }
    frame.decorate(&mut canvas, (lo, hi), options.colormap, options.title.as_deref());

    let shown = px * shrink as f64 / scale as f64;
    Ok(SliceImage {
        width: canvas.width as u32,
        height: canvas.height as u32,
        rgb: canvas.rgb,
        plot: PlotRect {
            x: frame.plot_x as u32,
            y: frame.plot_y as u32,
            width: plot_w as u32,
            height: plot_h as u32,
        },
        colorbar: frame.colorbar_rect(),
        extent: [
            corner.0,
            corner.0 + plot_w as f64 * shown,
            corner.1 + (draw_h - plot_h * shrink) as f64 * px / scale as f64,
            corner.1 + draw_h as f64 * px / scale as f64,
        ],
        pixel_size: shown,
        range: (lo, hi),
        data_range,
        cells,
        non_finite,
    })
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::field::{CellMask, FieldView, PatchGeom};

    /// Two patches of level 0 side by side along x and a patch of level 1 above the first:
    /// the plane z = 0.3 cuts all three.
    fn patches() -> Vec<PatchGeom> {
        vec![
            PatchGeom {
                origin: [0.0, 0.0, 0.0],
                dx: 1.0,
                level: 0,
            },
            PatchGeom {
                origin: [4.0, 0.0, 0.0],
                dx: 1.0,
                level: 0,
            },
            PatchGeom {
                origin: [0.0, 4.0, 0.0],
                dx: 0.5,
                level: 1,
            },
        ]
    }

    #[test]
    fn a_file_gives_back_the_values_the_levels_and_the_plane() {
        let patches = patches();
        let n = patches.len() * PATCH_CELLS;
        // the value of a cell is its index; cell 5 of patch 0 is solid
        let scalar: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let vector: Vec<f64> = (0..3 * n).map(|i| 0.5 * i as f64).collect();
        let mut flags = vec![lbm_core::FLAG_FLUID; n];
        flags[5] = 1;
        let set = PatchSet::new(&patches).with_mask(CellMask::fluid_only(&flags));
        let plane = Plane {
            axis: Axis::Z,
            position: 0.3,
        };
        let arrays = [
            SliceArray {
                name: "pressure",
                source: SliceSource::Scalar(FieldView::scalar(&scalar[..])),
            },
            SliceArray {
                name: "velocity",
                source: SliceSource::Magnitude(FieldView::vector(&vector[..])),
            },
        ];
        for compression in [None, Some(1)] {
            let info = SliceDataInfo {
                time: Some(0.125),
                step: Some(42),
                compression,
            };
            let mut file = Cursor::new(Vec::new());
            let summary = write_slice_data_to(&mut file, &set, plane, &arrays, &SliceOptions::default(), &info).unwrap();
            // the finest cell is 0.5: 16 by 12 pixels over x 0..8, y 0..6
            assert_eq!((summary.width, summary.height), (16, 12));
            let bytes = file.into_inner();
            assert_eq!(summary.bytes, bytes.len() as u64);
            let data = read_slice_data_from(&bytes).unwrap();
            assert_eq!(data.plane, plane);
            assert_eq!((data.width, data.height), (16, 12));
            assert_eq!(data.origin, [0.0, 0.0]);
            assert_eq!(data.pixel_size, 0.5);
            assert_eq!((data.time, data.step), (Some(0.125), Some(42)));
            assert_eq!(data.scalar_names(), ["pressure", "velocity_x", "velocity_y", "velocity_z", "velocity_magnitude", "level"]);
            let pressure = data.scalar("pressure").unwrap();
            let at = |i: usize, j: usize| j * 16 + i;
            // patch 0, cell (2, 1, 0) = index 6: the pixels 4..6 by 2..4
            assert_eq!(pressure[at(4, 2)], 6.0);
            assert_eq!(pressure[at(5, 3)], 6.0);
            // the solid cell (1, 1, 0) of patch 0
            assert!(pressure[at(2, 2)].is_nan());
            assert_eq!(data.level[at(2, 2)], NO_LEVEL);
            // patch 1, cell (0, 0, 0)
            assert_eq!(pressure[at(8, 0)], 64.0);
            assert_eq!(data.level[at(8, 0)], 0);
            // patch 2 (level 1), cell (3, 2, 0) = index 11: the pixel 3 by 8 + 2
            assert_eq!(pressure[at(3, 10)], 128.0 + 11.0);
            assert_eq!(data.level[at(3, 10)], 1);
            // nothing above patch 1
            assert!(pressure[at(12, 10)].is_nan());
            assert_eq!(data.level[at(12, 10)], NO_LEVEL);
            assert_eq!(summary.cells, 16 * 8 - 4 + 4 * 4);
            // the vector of patch 1, cell 0: the blocks of its three components
            let velocity = data.array("velocity").unwrap();
            assert_eq!(velocity.components, 3);
            let v = &velocity.values[at(8, 0) * 3..at(8, 0) * 3 + 3];
            let expect: Vec<f32> = (0..3).map(|k| 0.5 * ((3 + k) * PATCH_CELLS) as f32).collect();
            assert_eq!(v, &expect[..]);
            assert_eq!(data.scalar("velocity_y").unwrap()[at(8, 0)], expect[1]);
            let length = (expect[0] * expect[0] + expect[1] * expect[1] + expect[2] * expect[2]).sqrt();
            assert_eq!(data.scalar("velocity_magnitude").unwrap()[at(8, 0)], length);
            assert!(data.scalar("velocity").is_none() && data.scalar("density").is_none());
        }
    }

    #[test]
    fn the_planes_normal_to_x_and_y_keep_their_axes() {
        let patches = patches();
        let n = patches.len() * PATCH_CELLS;
        let scalar: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let set = PatchSet::new(&patches);
        let arrays = [SliceArray {
            name: "s",
            source: SliceSource::Scalar(FieldView::scalar(&scalar[..])),
        }];
        // x = 1.5 cuts the first patch and the finer one (y 0..6, z 0..4), y = 0.5 the two coarse
        // ones (x 0..8, z 0..4)
        for (axis, position, size) in [(Axis::X, 1.5, (12, 8)), (Axis::Y, 0.5, (16, 8))] {
            let plane = Plane { axis, position };
            let mut file = Cursor::new(Vec::new());
            let options = SliceOptions {
                pixel_size: Some(0.5),
                ..SliceOptions::default()
            };
            write_slice_data_to(&mut file, &set, plane, &arrays, &options, &SliceDataInfo::default()).unwrap();
            let bytes = file.into_inner();
            let text = String::from_utf8_lossy(&bytes[..600]).into_owned();
            let data = read_slice_data_from(&bytes).unwrap();
            assert_eq!(data.plane, plane, "{text}");
            assert_eq!((data.width, data.height), size, "{text}");
            assert_eq!((data.time, data.step), (None, None));
        }
    }

    #[test]
    fn a_damaged_file_is_refused_with_a_reason() {
        assert!(read_slice_data_from(b"<VTKFile type=\"PolyData\">").unwrap_err().contains("appended"));
        let patches = patches();
        let scalar = vec![1.0f64; patches.len() * PATCH_CELLS];
        let set = PatchSet::new(&patches);
        let arrays = [SliceArray {
            name: "s",
            source: SliceSource::Scalar(FieldView::scalar(&scalar[..])),
        }];
        let plane = Plane {
            axis: Axis::Z,
            position: 0.3,
        };
        let mut file = Cursor::new(Vec::new());
        write_slice_data_to(&mut file, &set, plane, &arrays, &SliceOptions::default(), &SliceDataInfo::default()).unwrap();
        let bytes = file.into_inner();
        let cut = &bytes[..bytes.len() - 200];
        assert!(read_slice_data_from(cut).unwrap_err().contains("cut short"));
        // a name used twice and the reserved name
        for name in ["s", LEVEL_ARRAY, ""] {
            let twice = [arrays[0], SliceArray { name, source: arrays[0].source }];
            let mut file = Cursor::new(Vec::new());
            let error = write_slice_data_to(&mut file, &set, plane, &twice, &SliceOptions::default(), &SliceDataInfo::default());
            assert!(matches!(error, Err(SliceError::BadOption(_))));
        }
    }

    /// A slice of 8 by 4 pixels of size 1 with the value of each pixel equal to its column.
    fn ramp() -> (SliceData, Vec<f32>) {
        let values: Vec<f32> = (0..32).map(|i| (i % 8) as f32).collect();
        let data = SliceData {
            plane: Plane {
                axis: Axis::Z,
                position: 0.0,
            },
            width: 8,
            height: 4,
            origin: [10.0, 20.0],
            pixel_size: 1.0,
            time: None,
            step: None,
            arrays: Vec::new(),
            level: vec![0; 32],
        };
        (data, values)
    }

    #[test]
    fn a_plot_of_values_has_the_colours_of_the_map() {
        let (mut data, mut values) = ramp();
        values[3 * 8 + 1] = f32::NAN;
        data.level[3 * 8 + 1] = NO_LEVEL;
        values[3 * 8 + 2] = f32::NAN;
        values[3 * 8 + 3] = f32::INFINITY;
        let options = PlotOptions {
            colormap: Colormap::Grey,
            scale: 2,
            colorbar: false,
            ..PlotOptions::default()
        };
        let image = render_values(&data, &values, &options).unwrap();
        assert_eq!((image.width, image.height), (16, 8));
        assert_eq!(image.range, (0.0, 7.0));
        assert_eq!(image.data_range, Some((0.0, 7.0)));
        assert_eq!((image.cells, image.non_finite), (29, 2));
        assert_eq!(image.extent, [10.0, 18.0, 20.0, 24.0]);
        assert_eq!(image.pixel_size, 0.5);
        // the top row of the image is the last row of the data
        assert_eq!(image.pixel(0, 0), Colormap::Grey.color(0.0));
        assert_eq!(image.pixel(2, 1), COLOR_EMPTY);
        assert_eq!(image.pixel(5, 0), COLOR_NON_FINITE);
        assert_eq!(image.pixel(7, 1), COLOR_NON_FINITE);
        assert_eq!(image.pixel(15, 7), Colormap::Grey.color(1.0));
        assert_eq!(image.pixel(6, 7), Colormap::Grey.color(3.0 / 7.0));

        // a window: the columns 2..5 of the rows 1..3
        let options = PlotOptions {
            window: Some([12.0, 15.0, 21.0, 23.0]),
            range: ColorRange::Fixed { min: 0.0, max: 10.0 },
            colormap: Colormap::Grey,
            colorbar: false,
            ..PlotOptions::default()
        };
        let image = render_values(&data, &values, &options).unwrap();
        assert_eq!((image.width, image.height), (3, 2));
        assert_eq!(image.extent, [12.0, 15.0, 21.0, 23.0]);
        assert_eq!(image.data_range, Some((2.0, 4.0)));
        assert_eq!(image.pixel(1, 1), Colormap::Grey.color(0.3));
    }

    #[test]
    fn cell_edges_follow_the_levels_of_the_pixels() {
        // the left half in cells of level 1 (2 pixels), the right half of level 0 (4 pixels)
        let (mut data, _) = ramp();
        for j in 0..4 {
            for i in 0..4 {
                data.level[j * 8 + i] = 1;
            }
        }
        data.level[3 * 8 + 6] = NO_LEVEL;
        let mut values = vec![0.0f32; 32];
        values[3 * 8 + 6] = f32::NAN;
        let grid = CellGrid { origin: [10.0, 20.0], dx0: 4.0 };
        let options = PlotOptions {
            colormap: Colormap::Viridis,
            range: ColorRange::Fixed { min: 0.0, max: 1.0 },
            scale: 2,
            colorbar: false,
            grid: Some(grid),
            ..PlotOptions::default()
        };
        let image = render_values(&data, &values, &options).unwrap();
        let line = edge_color(Colormap::Viridis.color(0.0));
        assert_ne!(line, Colormap::Viridis.color(0.0));
        let is_edge = |x: u32, y: u32| image.pixel(x, y) == line;
        // left edges of the columns 0 and 2 (level 1) and 4 (level 0), over all rows
        for y in 0..8 {
            assert!(is_edge(0, y) && is_edge(4, y) && is_edge(8, y), "row {y}");
            // inside the cells of level 0, above the bottom edge of the data (row 7)
            assert!(y == 7 || (!is_edge(12, y) && !is_edge(14, y)), "row {y}");
        }
        // bottom edges: of the rows 0 and 2 for level 1, of the row 0 only for level 0
        assert!(is_edge(5, 7) && is_edge(5, 3) && !is_edge(5, 1) && !is_edge(5, 5));
        assert!(is_edge(10, 7) && !is_edge(10, 3) && !is_edge(10, 1));
        // a pixel without a fluid cell has no edges
        assert_eq!(image.pixel(12, 1), COLOR_EMPTY);

        // a cell below two drawn pixels across gets none
        let one = render_values(&data, &values, &PlotOptions { scale: 1, ..options.clone() }).unwrap();
        assert!(one.pixel(2, 0) == line && one.pixel(4, 0) == line && one.pixel(5, 0) != line);
        let coarse = CellGrid { dx0: 2.0, ..grid };
        let one = render_values(&data, &values, &PlotOptions { scale: 1, grid: Some(coarse), ..options.clone() }).unwrap();
        assert!(one.pixel(1, 0) != line && one.pixel(4, 0) == line);
        // a corner is darkened once
        assert_eq!(image.pixel(8, 7), line);

        // the levels are needed
        data.level.clear();
        assert!(matches!(render_values(&data, &values, &options), Err(SliceError::BadOption(_))));
    }

    #[test]
    fn a_smooth_plot_is_linear_between_the_centres_of_the_pixels() {
        // the value is the column: linear along u, so the interpolation is u itself between
        // the centres of the first and the last column, and the end values outside them
        let (mut data, mut values) = ramp();
        let options = PlotOptions {
            colormap: Colormap::Grey,
            range: ColorRange::Fixed { min: 0.0, max: 7.0 },
            scale: 4,
            smooth: true,
            colorbar: false,
            ..PlotOptions::default()
        };
        let image = render_values(&data, &values, &options).unwrap();
        assert_eq!((image.width, image.height), (32, 16));
        for y in 0..16u32 {
            for x in 0..32u32 {
                let u = ((f64::from(x) + 0.5) / 4.0 - 0.5).clamp(0.0, 7.0);
                assert_eq!(image.pixel(x, y), Colormap::Grey.color(u / 7.0), "pixel {x}, {y}");
            }
        }
        // at scale 1 the centres of the drawn pixels are those of the data: nothing changes
        let plain = PlotOptions { scale: 1, smooth: false, ..options.clone() };
        let one = PlotOptions { scale: 1, ..options.clone() };
        assert!(render_values(&data, &values, &one).unwrap().rgb == render_values(&data, &values, &plain).unwrap().rgb);

        // a pixel without a value stays empty, and its neighbours do not take anything from it
        values[2 * 8 + 3] = f32::NAN;
        data.level[2 * 8 + 3] = NO_LEVEL;
        let image = render_values(&data, &values, &options).unwrap();
        // row 2 of the data is the second from the top: image rows 4..8, columns 12..16
        for (sy, y) in (4..8u32).enumerate() {
            for x in 12..16u32 {
                assert_eq!(image.pixel(x, y), COLOR_EMPTY, "pixel {x}, {y}");
            }
            // the pixels beside the gap have no value to lean on along u in their own row;
            // the rows above and below still give theirs, by the weight towards those rows
            let wv = [0.375, 0.125, 0.125, 0.375][sy];
            assert_eq!(image.pixel(11, y), Colormap::Grey.color((2.0 + 0.375 * wv) / 7.0), "row {y}");
            assert_eq!(image.pixel(16, y), Colormap::Grey.color((4.0 - 0.375 * wv) / 7.0), "row {y}");
        }
        // the row above does not change along u, and blends with its own value towards the gap
        assert_eq!(image.pixel(13, 3), Colormap::Grey.color((3.0 + (13.5 / 4.0 - 3.5)) / 7.0));
    }

    #[test]
    fn a_body_is_filled_over_the_cells_and_shrinking_smooths_its_edge() {
        let (data, values) = ramp();
        // a triangle of base 6 and height 3 from a prism along z; no edge passes through the
        // centre of a pixel
        let corners = [[11.03, 20.56], [17.03, 20.56], [14.03, 23.56]];
        let mut triangles = Vec::new();
        for e in 0..3 {
            let (a, b) = (corners[e], corners[(e + 1) % 3]);
            triangles.push([[a[0], a[1], -1.0], [b[0], b[1], -1.0], [b[0], b[1], 1.0]]);
            triangles.push([[a[0], a[1], -1.0], [b[0], b[1], 1.0], [a[0], a[1], 1.0]]);
        }
        let bodies = plane_section(triangles, data.plane);
        assert_eq!(bodies.len(), 6);
        let black = [0, 0, 0];
        let options = PlotOptions {
            colormap: Colormap::Grey,
            range: ColorRange::Fixed { min: -1.0, max: 0.0 },
            scale: 4,
            colorbar: false,
            bodies: bodies.clone(),
            body_color: black,
            ..PlotOptions::default()
        };
        // every value is at or above the upper end: the cells are white
        let white = Colormap::Grey.color(1.0);
        let image = render_values(&data, &values, &options).unwrap();
        assert_eq!((image.width, image.height), (32, 16));
        let inside = |u: f64, v: f64| v > 20.56 && v - 20.56 < (u - 11.03).min(17.03 - u);
        let mut filled = 0;
        for y in 0..16u32 {
            for x in 0..32u32 {
                let (u, v) = (10.0 + (f64::from(x) + 0.5) * 0.25, 24.0 - (f64::from(y) + 0.5) * 0.25);
                let expect = if inside(u, v) { black } else { white };
                assert_eq!(image.pixel(x, y), expect, "pixel {x}, {y} at {u}, {v}");
                filled += usize::from(inside(u, v));
            }
        }
        // row k from the base has the centres 4 + k ..= 27 - k of the 32: 24 - 2 k of them
        assert_eq!(filled, (0..12).map(|k| 24 - 2 * k).sum::<usize>());

        // averaged back to the size of the data: grey where the edge cuts a pixel
        let image = render_values(&data, &values, &PlotOptions { shrink: 4, ..options }).unwrap();
        assert_eq!((image.width, image.height), (8, 4));
        assert_eq!(image.pixel_size, 1.0);
        assert_eq!(image.pixel(0, 0), white);
        assert_eq!(image.pixel(4, 2), black);
        let edge = image.pixel(2, 2);
        assert!(edge[0] > 0 && edge[0] < white[0], "{edge:?}");
        let sum: u32 = (0..4).flat_map(|y| (0..8).map(move |x| (x, y))).map(|(x, y)| u32::from(white[0] - image.pixel(x, y)[0])).sum();
        // the darkness of all pixels is that of the filled sixteenths, to the rounding of each
        let expect = filled as i64 * i64::from(white[0]) / 16;
        assert!((i64::from(sum) - expect).abs() <= 16, "{sum} for {expect}");
    }

    #[test]
    fn a_corner_on_the_plane_gives_closed_outlines() {
        // a tetrahedron with one corner on the plane z = 0 and one edge through it
        let (a, b, c, d) = ([0.0, 0.0, 0.0], [2.0, 0.0, -1.0], [0.0, 2.0, 1.0], [2.0, 2.0, 1.0]);
        let triangles = vec![[a, b, c], [a, c, d], [a, d, b], [b, d, c]];
        let segments = plane_section(triangles, Plane { axis: Axis::Z, position: 0.0 });
        // every end point is the end of exactly two segments
        let mut ends: Vec<[u64; 2]> = segments.iter().flat_map(|s| [[s[0].to_bits(), s[1].to_bits()], [s[2].to_bits(), s[3].to_bits()]]).collect();
        ends.sort_unstable();
        assert!(!ends.is_empty() && ends.len().is_multiple_of(2));
        for pair in ends.as_chunks::<2>().0 {
            assert_eq!(pair[0], pair[1], "{segments:?}");
        }
        assert!(ends.as_chunks::<2>().0.iter().collect::<std::collections::BTreeSet<_>>().len() == ends.len() / 2);
    }
}
