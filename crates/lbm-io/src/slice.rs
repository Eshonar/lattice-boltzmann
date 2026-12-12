//! PNG cross-sections: an axis-aligned plane through a multi-level patch set, rasterised
//! with a colour map, a colour bar and optional patch outlines.
//!
//! Image axes: a plane normal to x shows y to the right and z upwards, a plane normal to
//! y shows x and z, a plane normal to z shows x and y.

use std::fmt;
use std::io::Write;
use std::path::Path;

use lbm_core::{PATCH_CELLS, PATCH_N, cell_index};
use serde::de::{self, SeqAccess, Unexpected, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

use crate::atomic::AtomicFile;
use crate::colormap::Colormap;
use crate::field::{Axis, FieldError, FieldView, PatchSet};
use crate::font::{Canvas, text_height, text_width};

/// Canvas colour around the plot.
pub const COLOR_CANVAS: [u8; 3] = [255, 255, 255];
/// Text, tick and frame colour.
pub const COLOR_INK: [u8; 3] = [40, 40, 40];
/// Plot pixels not covered by any visible patch.
pub const COLOR_EMPTY: [u8; 3] = [235, 235, 235];
/// Cells left out by the cell mask (solid or inactive cells).
pub const COLOR_MASKED: [u8; 3] = [120, 120, 120];
/// Cells whose value is NaN or infinite.
pub const COLOR_NON_FINITE: [u8; 3] = [255, 0, 255];
/// Inside of the cells of a wireframe plot.
pub const COLOR_WIRE_BACKGROUND: [u8; 3] = [0, 0, 0];
/// Edges of the cells left out by the cell mask in a wireframe plot; their inside is
/// [`COLOR_MASKED`].
pub const COLOR_MASKED_EDGE: [u8; 3] = [185, 185, 185];
/// Cell edges of a plot with grid lines ([`SliceOptions::grid`]).
pub const COLOR_GRID: [u8; 3] = [128, 128, 128];

/// An axis-aligned cutting plane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plane {
    /// Normal of the plane.
    pub axis: Axis,
    /// Coordinate of the plane along its normal.
    pub position: f64,
}

/// Value range mapped onto the colour map. In configuration files: `"auto"` or
/// `[min, max]`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ColorRange {
    /// The smallest and largest value drawn. With the diverging map the range is made
    /// symmetric about zero so that white means zero.
    #[default]
    Auto,
    Fixed {
        min: f64,
        max: f64,
    },
}

impl Serialize for ColorRange {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            ColorRange::Auto => serializer.serialize_str("auto"),
            ColorRange::Fixed { min, max } => [*min, *max].serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for ColorRange {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RangeVisitor;

        impl<'de> Visitor<'de> for RangeVisitor {
            type Value = ColorRange;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("\"auto\" or [min, max]")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<ColorRange, E> {
                if v == "auto" {
                    Ok(ColorRange::Auto)
                } else {
                    Err(E::invalid_value(Unexpected::Str(v), &self))
                }
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<ColorRange, A::Error> {
                let min: f64 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                let max: f64 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(1, &self))?;
                if seq.next_element::<de::IgnoredAny>()?.is_some() {
                    return Err(de::Error::invalid_length(3, &self));
                }
                Ok(ColorRange::Fixed { min, max })
            }
        }

        deserializer.deserialize_any(RangeVisitor)
    }
}

/// What is drawn.
#[derive(Debug, Clone, Copy)]
pub enum SliceSource<'a> {
    /// A scalar field.
    Scalar(FieldView<'a>),
    /// One component (0, 1 or 2) of a vector field.
    Component(FieldView<'a>, usize),
    /// Euclidean norm of a vector field.
    Magnitude(FieldView<'a>),
    /// Refinement level of the patch.
    Level,
}

/// How a slice is drawn.
#[derive(Debug, Clone, PartialEq)]
pub struct SliceOptions {
    pub colormap: Colormap,
    pub range: ColorRange,
    /// Edge length of a pixel in the units of the patch coordinates. `None`: the
    /// smallest cell the plane cuts inside the window.
    pub pixel_size: Option<f64>,
    /// Each pixel of size `pixel_size` becomes `scale` by `scale` pixels.
    pub scale: u32,
    /// Part of the plane to draw: `[u_min, u_max, v_min, v_max]` in the image axes.
    /// `None`: the bounding box of the visible patches the plane cuts.
    pub window: Option<[f64; 4]>,
    /// Draw the outline of every patch, which shows the refinement levels.
    pub outlines: bool,
    /// Draw every cell as its outline in the colour of its value, with
    /// [`COLOR_WIRE_BACKGROUND`] inside, instead of filling it; a cell left out by the
    /// mask as an outline in [`COLOR_MASKED_EDGE`] with [`COLOR_MASKED`] inside. A cell
    /// needs at least two pixels along its edge for its inside to show.
    pub wireframe: bool,
    /// Fill every cell with the colour of its value and draw its left and bottom edges, one
    /// pixel wide, in [`COLOR_GRID`]; a cell left out by the mask is [`COLOR_MASKED`] with
    /// edges in [`COLOR_MASKED_EDGE`]. An edge is drawn only where the cell is at least two
    /// pixels across it, so a cell always shows its colour. Not with `wireframe`.
    pub grid: bool,
    /// Add the colour bar with tick labels and a line with the data minimum and maximum.
    pub colorbar: bool,
    /// Line of text above the plot.
    pub title: Option<String>,
    /// Upper limit for the longer side of the plot in pixels; the pixel size is doubled
    /// until the plot fits.
    pub max_side: u32,
}

impl Default for SliceOptions {
    fn default() -> Self {
        Self {
            colormap: Colormap::Viridis,
            range: ColorRange::Auto,
            pixel_size: None,
            scale: 1,
            window: None,
            outlines: false,
            wireframe: false,
            grid: false,
            colorbar: true,
            title: None,
            max_side: 4096,
        }
    }
}

/// Errors from [`render_slice`] and from writing the image.
#[derive(Debug, Error)]
pub enum SliceError {
    #[error(transparent)]
    Field(#[from] FieldError),
    #[error("the patch set has no visible patches")]
    Empty,
    #[error(
        "the plane {axis} = {position} does not cut the patches, which span {min} to {max} along {axis}"
    )]
    PlaneOutside {
        axis: &'static str,
        position: f64,
        min: f64,
        max: f64,
    },
    #[error("slice option: {0}")]
    BadOption(String),
    #[error("writing {path}: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("encoding PNG: {0}")]
    Png(#[from] png::EncodingError),
    #[error("{path}: {reason}")]
    Format { path: String, reason: String },
}

/// Position of the data pixels inside a [`SliceImage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlotRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// A rendered slice.
#[derive(Debug, Clone, PartialEq)]
pub struct SliceImage {
    pub width: u32,
    pub height: u32,
    /// `rgb[(y * width + x) * 3 + channel]`, row 0 at the top.
    pub rgb: Vec<u8>,
    /// Where the data pixels are; the rest is title, colour bar and margins.
    pub plot: PlotRect,
    /// Where the colour bar is, if it was drawn: the top row is the upper end of
    /// `range`, the bottom row the lower end.
    pub colorbar: Option<PlotRect>,
    /// `[u_min, u_max, v_min, v_max]` covered by the plot.
    pub extent: [f64; 4],
    /// Edge length of one plot pixel.
    pub pixel_size: f64,
    /// Values at the two ends of the colour map.
    pub range: (f64, f64),
    /// Smallest and largest finite value drawn, if any cell was drawn.
    pub data_range: Option<(f64, f64)>,
    /// Number of cells drawn with a colour from the map.
    pub cells: usize,
    /// Number of cells drawn whose value was NaN or infinite.
    pub non_finite: usize,
}

impl SliceImage {
    /// Colour of pixel `(x, y)` of the whole image.
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 3] {
        let i = (y as usize * self.width as usize + x as usize) * 3;
        [self.rgb[i], self.rgb[i + 1], self.rgb[i + 2]]
    }

    /// Image pixel showing the in-plane point `(u, v)`, or `None` outside the plot.
    pub fn locate(&self, u: f64, v: f64) -> Option<(u32, u32)> {
        let i = ((u - self.extent[0]) / self.pixel_size).floor();
        let j = ((v - self.extent[2]) / self.pixel_size).floor();
        if i < 0.0 || j < 0.0 || i >= f64::from(self.plot.width) || j >= f64::from(self.plot.height)
        {
            return None;
        }
        Some((
            self.plot.x + i as u32,
            self.plot.y + self.plot.height - 1 - j as u32,
        ))
    }

    /// Encodes the image as an 8-bit RGB PNG.
    pub fn encode_png<W: Write>(&self, writer: W) -> Result<(), SliceError> {
        let mut encoder = png::Encoder::new(writer, self.width, self.height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut png_writer = encoder.write_header()?;
        png_writer.write_image_data(&self.rgb)?;
        png_writer.finish()?;
        Ok(())
    }

    /// Writes the PNG through a temporary file, so a viewer watching `path` never reads
    /// half an image.
    pub fn write_png(&self, path: &Path) -> Result<(), SliceError> {
        let io_error = |source| SliceError::Io {
            path: path.display().to_string(),
            source,
        };
        let mut file = AtomicFile::create(path).map_err(io_error)?;
        {
            let mut buffered = std::io::BufWriter::new(file.file());
            self.encode_png(&mut buffered)?;
            buffered.flush().map_err(io_error)?;
        }
        file.commit(false).map_err(io_error)
    }
}

/// A patch the plane cuts, and which of its four cell layers.
#[derive(Debug, Clone, Copy)]
struct Cut {
    patch: usize,
    layer: usize,
}

/// Coordinate actually used for the cut: a plane lying exactly on the upper face of the
/// patch set is moved just inside, so `position = max` shows the last layer of cells.
fn effective_position(set: &PatchSet<'_>, plane: Plane) -> Result<f64, SliceError> {
    let (lo, hi) = set.bounds().ok_or(SliceError::Empty)?;
    let n = plane.axis.index();
    if !(plane.position >= lo[n] && plane.position <= hi[n]) {
        return Err(SliceError::PlaneOutside {
            axis: plane.axis.name(),
            position: plane.position,
            min: lo[n],
            max: hi[n],
        });
    }
    let finest = set
        .patches
        .iter()
        .enumerate()
        .filter(|(p, _)| !set.is_hidden(*p))
        .map(|(_, g)| g.dx)
        .fold(f64::INFINITY, f64::min);
    Ok(plane.position.min(hi[n] - 0.25 * finest))
}

fn cuts(set: &PatchSet<'_>, axis: Axis, position: f64) -> Vec<Cut> {
    let n = axis.index();
    let mut cuts = Vec::new();
    for (patch, geom) in set.patches.iter().enumerate() {
        if set.is_hidden(patch) {
            continue;
        }
        let rel = (position - geom.origin[n]) / geom.dx;
        if rel >= 0.0 && rel < PATCH_N as f64 {
            cuts.push(Cut {
                patch,
                layer: (rel.floor() as usize).min(PATCH_N - 1),
            });
        }
    }
    // Finer patches are drawn last, so they win wherever levels overlap.
    cuts.sort_by_key(|c| set.patches[c.patch].level);
    cuts
}

/// Indices of the visible patches the plane cuts. A solver can use this to evaluate a
/// derived field only where the slice needs it.
pub fn patches_on_plane(set: &PatchSet<'_>, plane: Plane) -> Result<Vec<usize>, SliceError> {
    set.validate()?;
    let position = effective_position(set, plane)?;
    let mut patches: Vec<usize> = cuts(set, plane.axis, position)
        .into_iter()
        .map(|c| c.patch)
        .collect();
    patches.sort_unstable();
    Ok(patches)
}

/// Half-open pixel range whose centres `origin + (i + 0.5) * h` lie in `lo..hi`.
fn pixel_span(lo: f64, hi: f64, origin: f64, h: f64, n: usize) -> (usize, usize) {
    let a = ((lo - origin) / h - 0.5).ceil().clamp(0.0, n as f64);
    let b = ((hi - origin) / h - 0.5).ceil().clamp(0.0, n as f64);
    (a as usize, b as usize)
}

fn sample(set: &PatchSet<'_>, source: &SliceSource<'_>, patch: usize, cell: usize) -> f64 {
    match source {
        SliceSource::Scalar(view) => view.value(patch, 0, cell),
        SliceSource::Component(view, k) => view.value(patch, *k, cell),
        SliceSource::Magnitude(view) => {
            let x = view.value(patch, 0, cell);
            let y = view.value(patch, 1, cell);
            let z = view.value(patch, 2, cell);
            (x * x + y * y + z * z).sqrt()
        }
        SliceSource::Level => f64::from(set.patches[patch].level),
    }
}

pub(crate) fn validate_source(source: &SliceSource<'_>, patches: usize) -> Result<(), SliceError> {
    let bad = |reason: &str| {
        SliceError::Field(FieldError::BadField {
            name: "slice".into(),
            reason: reason.into(),
        })
    };
    match source {
        SliceSource::Scalar(view) => {
            view.validate("slice", patches)?;
            if view.components != 1 {
                return Err(bad("a scalar source needs a field with one component"));
            }
        }
        SliceSource::Component(view, k) => {
            view.validate("slice", patches)?;
            if *k >= view.components {
                return Err(bad("the component index exceeds the field's components"));
            }
        }
        SliceSource::Magnitude(view) => {
            view.validate("slice", patches)?;
            if view.components != 3 {
                return Err(bad("the magnitude needs a field with three components"));
            }
        }
        SliceSource::Level => {}
    }
    Ok(())
}

/// Visits every cell of the cut that covers at least one plot pixel:
/// `visit(patch, cell, masked, (x0, x1, j0, j1), (left, bottom))` with half-open pixel
/// ranges, `j` counted upwards from the bottom row of the plot. `left` and `bottom` say
/// whether that edge of the cell lies inside the plot, so that the first column and the
/// first row of the ranges show it.
fn for_each_cell(
    set: &PatchSet<'_>,
    axis: Axis,
    cut_list: &[Cut],
    raster: &Raster,
    mut visit: impl FnMut(usize, usize, bool, (usize, usize, usize, usize), (bool, bool)),
) {
    let n = axis.index();
    let (ua, va) = axis.in_plane();
    for cut in cut_list {
        let geom = &set.patches[cut.patch];
        let visible = set.visible(cut.patch);
        for j in 0..PATCH_N {
            let v_lo = geom.origin[va] + j as f64 * geom.dx;
            let (j0, j1) = pixel_span(v_lo, v_lo + geom.dx, raster.v0, raster.h, raster.height);
            if j0 >= j1 {
                continue;
            }
            for i in 0..PATCH_N {
                let u_lo = geom.origin[ua] + i as f64 * geom.dx;
                let (x0, x1) = pixel_span(u_lo, u_lo + geom.dx, raster.u0, raster.h, raster.width);
                if x0 >= x1 {
                    continue;
                }
                let mut c = [0usize; 3];
                c[n] = cut.layer;
                c[ua] = i;
                c[va] = j;
                let cell = cell_index(c[0], c[1], c[2]);
                let masked = visible & (1u64 << cell) == 0;
                // the pixel span starts at the first pixel centre at or after the edge
                let inside = |lo: f64, origin: f64| (lo - origin) / raster.h - 0.5 > -1.0;
                let edges = (inside(u_lo, raster.u0), inside(v_lo, raster.v0));
                visit(cut.patch, cell, masked, (x0, x1, j0, j1), edges);
            }
        }
    }
}

/// Plot geometry: lower-left corner, pixel size and pixel counts.
#[derive(Debug, Clone, Copy)]
struct Raster {
    u0: f64,
    v0: f64,
    h: f64,
    width: usize,
    height: usize,
}

/// Tick values at multiples of 1, 2 or 5 times a power of ten inside `lo..=hi`, at most
/// about `target` of them, and the step between them.
fn nice_ticks(lo: f64, hi: f64, target: usize) -> (Vec<f64>, f64) {
    let span = hi - lo;
    if !(span.is_finite() && span > 0.0) {
        return (vec![lo], 1.0);
    }
    let raw = span / target.max(1) as f64;
    let magnitude = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0]
        .iter()
        .map(|m| m * magnitude)
        .find(|s| *s >= raw * (1.0 - 1e-12))
        .unwrap_or(10.0 * magnitude);
    let first = (lo / step - 1e-9).ceil() as i64;
    let last = (hi / step + 1e-9).floor() as i64;
    let ticks = (first..=last).map(|i| i as f64 * step).collect();
    (ticks, step)
}

/// Labels for ticks `step` apart, all in the same notation.
fn tick_labels(ticks: &[f64], step: f64) -> Vec<String> {
    let largest = ticks.iter().fold(0.0f64, |m, t| m.max(t.abs()));
    let step_exp = step.log10().floor();
    if largest != 0.0 && !(1e-3..1e5).contains(&largest) {
        let digits = (largest.log10().floor() - step_exp).clamp(0.0, 6.0) as usize;
        ticks
            .iter()
            .map(|t| {
                if *t == 0.0 {
                    "0".to_string()
                } else {
                    format!("{t:.digits$e}")
                }
            })
            .collect()
    } else {
        let decimals = (-step_exp).clamp(0.0, 8.0) as usize;
        ticks
            .iter()
            .map(|t| {
                // Avoid "-0" for a tick that is zero up to rounding.
                let t = if t.abs() < step * 1e-9 { 0.0 } else { *t };
                format!("{t:.decimals$}")
            })
            .collect()
    }
}

/// A value with about five significant digits.
fn format_value(v: f64) -> String {
    if v == 0.0 {
        "0".to_string()
    } else if (1e-3..1e5).contains(&v.abs()) {
        let decimals = (4.0 - v.abs().log10().floor()).clamp(0.0, 8.0) as usize;
        format!("{v:.decimals$}")
    } else {
        format!("{v:.4e}")
    }
}

/// The plot of `options` over the cut `cut_list` of `set`: its raster (lower-left corner, pixel
/// size, pixel counts) and its extent `[u_min, u_max, v_min, v_max]` (the window, or every cut
/// patch without one).
fn raster_of(set: &PatchSet<'_>, axis: Axis, cut_list: &[Cut], options: &SliceOptions) -> Result<(Raster, [f64; 4]), SliceError> {
    let (ua, va) = axis.in_plane();
    // Extent of the plot.
    let extent = match options.window {
        Some(w) => {
            if !(w.iter().all(|v| v.is_finite()) && w[0] < w[1] && w[2] < w[3]) {
                return Err(SliceError::BadOption(format!(
                    "window {w:?} must be [u_min, u_max, v_min, v_max] with u_min < u_max and v_min < v_max"
                )));
            }
            w
        }
        None => {
            let mut e = [
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ];
            for cut in cut_list {
                let g = &set.patches[cut.patch];
                e[0] = e[0].min(g.origin[ua]);
                e[1] = e[1].max(g.origin[ua] + g.size());
                e[2] = e[2].min(g.origin[va]);
                e[3] = e[3].max(g.origin[va] + g.size());
            }
            e
        }
    };

    // Pixel size: the finest cell inside the window unless given.
    let base = match options.pixel_size {
        Some(size) => size,
        None => {
            let mut finest = f64::INFINITY;
            for cut in cut_list {
                let g = &set.patches[cut.patch];
                let inside = g.origin[ua] < extent[1]
                    && g.origin[ua] + g.size() > extent[0]
                    && g.origin[va] < extent[3]
                    && g.origin[va] + g.size() > extent[2];
                if inside {
                    finest = finest.min(g.dx);
                }
            }
            if !finest.is_finite() {
                // The window misses every patch: any pixel size shows the same empty plot.
                finest = (extent[1] - extent[0]).max(extent[3] - extent[2]) / 256.0;
            }
            finest
        }
    };
    let mut h = base / f64::from(options.scale);
    let max_side = f64::from(options.max_side.max(16));
    let pixels = |h: f64| {
        (
            ((extent[1] - extent[0]) / h - 1e-6).ceil().max(1.0),
            ((extent[3] - extent[2]) / h - 1e-6).ceil().max(1.0),
        )
    };
    let (plot_w, plot_h) = loop {
        let (w, t) = pixels(h);
        if w.max(t) <= max_side {
            break (w, t);
        }
        h *= 2.0;
    };
    let raster = Raster {
        u0: extent[0],
        v0: extent[2],
        h,
        width: plot_w as usize,
        height: plot_h as usize,
    };
    Ok((raster, extent))
}

// ==================== slice view: begin (amr_pool.md 14.46, C-D76)
/// Indices of the visible patches the plot of `options` needs: those the plane cuts of which a
/// cell covers a pixel centre of the plot (what [`render_slice`] draws) or that reach into the
/// plot's extent (what its pixel size is found from). [`render_slice`] of these patches alone
/// gives the image of `set`: a solver can evaluate a slice's field on them only. Without a
/// window they are the patches of [`patches_on_plane`].
pub fn patches_in_view(set: &PatchSet<'_>, plane: Plane, options: &SliceOptions) -> Result<Vec<usize>, SliceError> {
    set.validate()?;
    check_raster_options(options)?;
    let position = effective_position(set, plane)?;
    let cut_list = cuts(set, plane.axis, position);
    if cut_list.is_empty() {
        return Ok(Vec::new());
    }
    let (raster, extent) = raster_of(set, plane.axis, &cut_list, options)?;
    let (ua, va) = plane.axis.in_plane();
    let mut patches: Vec<usize> = cut_list
        .iter()
        .filter(|cut| {
            let g = &set.patches[cut.patch];
            // a cell with pixels along `a`, by the expressions of `for_each_cell`
            let drawn = |a: usize, origin: f64, n: usize| {
                (0..PATCH_N).any(|i| {
                    let lo = g.origin[a] + i as f64 * g.dx;
                    let (p0, p1) = pixel_span(lo, lo + g.dx, origin, raster.h, n);
                    p0 < p1
                })
            };
            let inside = g.origin[ua] < extent[1]
                && g.origin[ua] + g.size() > extent[0]
                && g.origin[va] < extent[3]
                && g.origin[va] + g.size() > extent[2];
            inside || (drawn(ua, raster.u0, raster.width) && drawn(va, raster.v0, raster.height))
        })
        .map(|c| c.patch)
        .collect();
    patches.sort_unstable();
    Ok(patches)
}
// ==================== slice view: end

// ==================== slice raster: begin (compressible.md 16.10)
/// Which cell each pixel of a plot shows: the plot of [`render_slice`] as indices instead of
/// colours, for a writer that stores the values themselves (`slice_data`).
#[derive(Debug, Clone, PartialEq)]
pub struct SliceRaster {
    /// Pixels along the first and along the second image axis.
    pub width: usize,
    pub height: usize,
    /// Coordinates of the lower left corner of the plot along the two image axes.
    pub origin: [f64; 2],
    /// Edge length of a pixel.
    pub pixel_size: f64,
    /// Coordinate of the cut along the normal of the plane.
    pub position: f64,
    /// `cells[j * width + i]` for pixel `i` from the left in row `j` from the bottom:
    /// `patch * 64 + cell` of the cell that covers its centre, the finest one where levels
    /// overlap, or [`SliceRaster::NONE`] where no visible patch does. A cell the mask of the
    /// set leaves out is named like any other.
    pub cells: Vec<u32>,
}

impl SliceRaster {
    /// The entry of a pixel no patch covers.
    pub const NONE: u32 = u32::MAX;
}

/// The raster of the plot of `options` (its window, pixel size, scale and largest side) through
/// `set`: the cell of every pixel that [`render_slice`] would colour.
pub fn rasterize(set: &PatchSet<'_>, plane: Plane, options: &SliceOptions) -> Result<SliceRaster, SliceError> {
    set.validate()?;
    check_raster_options(options)?;
    if set.len() >= SliceRaster::NONE as usize / PATCH_CELLS {
        return Err(SliceError::BadOption(format!(
            "{} patches are too many for a raster of cell indices",
            set.len()
        )));
    }
    let position = effective_position(set, plane)?;
    let cut_list = cuts(set, plane.axis, position);
    if cut_list.is_empty() {
        return Err(SliceError::Empty);
    }
    let (raster, _) = raster_of(set, plane.axis, &cut_list, options)?;
    let mut cells = vec![SliceRaster::NONE; raster.width * raster.height];
    for_each_cell(set, plane.axis, &cut_list, &raster, |patch, cell, _, (x0, x1, j0, j1), _| {
        let id = (patch * PATCH_CELLS + cell) as u32;
        for j in j0..j1 {
            cells[j * raster.width + x0..j * raster.width + x1].fill(id);
        }
    });
    Ok(SliceRaster {
        width: raster.width,
        height: raster.height,
        origin: [raster.u0, raster.v0],
        pixel_size: raster.h,
        position,
        cells,
    })
}
// ==================== slice raster: end

// ==================== plot frame: begin
/// The values at the two ends of the colour map: the fixed range, or the smallest and the
/// largest value drawn (symmetric about zero for the diverging map; a range of non-zero width
/// around a constant field; 0 to 1 without data).
pub(crate) fn color_limits(range: ColorRange, colormap: Colormap, data_range: Option<(f64, f64)>) -> (f64, f64) {
    match range {
        ColorRange::Fixed { min, max } => (min, max),
        ColorRange::Auto => match data_range {
            None => (0.0, 1.0),
            Some((min, max)) => {
                let (mut lo, mut hi) = if colormap == Colormap::Diverging {
                    let m = min.abs().max(max.abs());
                    (-m, m)
                } else {
                    (min, max)
                };
                if hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
                    // A constant field: centre it in a range of non-zero width.
                    let d = if lo == 0.0 { 1.0 } else { lo.abs() * 0.5 };
                    lo -= d;
                    hi += d;
                }
                (lo, hi)
            }
        },
    }
}

/// Where a plot and its decorations go on the canvas: the title above the plot, the colour
/// bar with its tick labels to the right and a line with the smallest and the largest value
/// below. [`render_slice`] and the plots of slice data files (`slice_data`) share it.
pub(crate) struct Frame {
    fs: usize,
    line_h: usize,
    margin: usize,
    plot_w: usize,
    plot_h: usize,
    bar_h: usize,
    ticks: Vec<f64>,
    labels: Vec<String>,
    bar_gap: usize,
    bar_w: usize,
    tick_len: usize,
    footer: Option<String>,
    colorbar: bool,
    decorated: bool,
    /// The upper left corner of the plot on the canvas.
    pub(crate) plot_x: usize,
    pub(crate) plot_y: usize,
    /// The size of the canvas.
    pub(crate) width: usize,
    pub(crate) height: usize,
}

impl Frame {
    /// The layout around a plot of `plot_w` by `plot_h` pixels coloured from `lo` to `hi`.
    /// `text_scale` is the size of a font pixel in image pixels; `None` follows the size of
    /// the plot (1 to 4).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        plot_w: usize,
        plot_h: usize,
        (lo, hi): (f64, f64),
        colorbar: bool,
        title: Option<&str>,
        data_range: Option<(f64, f64)>,
        non_finite: usize,
        text_scale: Option<usize>,
    ) -> Self {
        let decorated = colorbar || title.is_some();
        let fs = match text_scale {
            Some(scale) => scale.max(1),
            None => ((plot_w.max(plot_h) as f64 / 360.0).round() as usize).clamp(1, 4),
        };
        let line_h = text_height(fs);
        let margin = if decorated { 6 * fs } else { 0 };
        let title_h = if title.is_some() { line_h + 4 * fs } else { 0 };
        let bar_h = if colorbar { plot_h.max(64 * fs) } else { plot_h };
        let (ticks, step) = nice_ticks(lo, hi, (bar_h / (3 * line_h)).clamp(2, 8));
        let labels = tick_labels(&ticks, step);
        let bar_gap = 8 * fs;
        let bar_w = 12 * fs;
        let tick_len = 3 * fs;
        let label_w = labels.iter().map(|l| text_width(l, fs)).max().unwrap_or(0);
        let right_w = if colorbar {
            bar_gap + bar_w + tick_len + 3 * fs + label_w
        } else {
            0
        };
        let footer = if colorbar {
            let mut text = match data_range {
                Some((min, max)) => format!("min {}  max {}", format_value(min), format_value(max)),
                None => "no data".to_string(),
            };
            if non_finite > 0 {
                text.push_str(&format!("  non-finite cells {non_finite}"));
            }
            Some(text)
        } else {
            None
        };
        let footer_h = if footer.is_some() { line_h + 4 * fs } else { 0 };
        let plot_x = margin;
        let plot_y = margin + title_h;
        let mut width = plot_x + plot_w + right_w + margin;
        for text in [title, footer.as_deref()].into_iter().flatten() {
            width = width.max(2 * margin + text_width(text, fs));
        }
        let height = plot_y + bar_h + footer_h + margin;
        Self {
            fs,
            line_h,
            margin,
            plot_w,
            plot_h,
            bar_h,
            ticks,
            labels,
            bar_gap,
            bar_w,
            tick_len,
            footer,
            colorbar,
            decorated,
            plot_x,
            plot_y,
            width,
            height,
        }
    }

    /// Draws the frame of the plot, the title, the colour bar and the line below it.
    pub(crate) fn decorate(&self, canvas: &mut Canvas, (lo, hi): (f64, f64), colormap: Colormap, title: Option<&str>) {
        let (fs, plot_x, plot_y) = (self.fs, self.plot_x, self.plot_y);
        let inv = 1.0 / (hi - lo);
        if self.decorated {
            canvas.frame(plot_x - 1, plot_y - 1, self.plot_w + 2, self.plot_h + 2, COLOR_INK);
        }
        if let Some(title) = title {
            canvas.text(self.margin, self.margin, title, fs, COLOR_INK);
        }
        if self.colorbar {
            let (bar_h, bar_w) = (self.bar_h, self.bar_w);
            let bar_x = plot_x + self.plot_w + self.bar_gap;
            for y in 0..bar_h {
                let t = 1.0 - (y as f64 + 0.5) / bar_h as f64;
                canvas.fill_rect(bar_x, plot_y + y, bar_w, 1, colormap.color(t));
            }
            canvas.frame(bar_x - 1, plot_y - 1, bar_w + 2, bar_h + 2, COLOR_INK);
            for (tick, label) in self.ticks.iter().zip(&self.labels) {
                let t = ((tick - lo) * inv).clamp(0.0, 1.0);
                let y = plot_y + ((1.0 - t) * (bar_h - 1) as f64).round() as usize;
                canvas.fill_rect(bar_x + bar_w, y, self.tick_len, 1, COLOR_INK);
                let text_y = (y + 1).saturating_sub(self.line_h.div_ceil(2));
                canvas.text(bar_x + bar_w + self.tick_len + 3 * fs, text_y, label, fs, COLOR_INK);
            }
            if let Some(text) = &self.footer {
                canvas.text(self.margin, plot_y + bar_h + 4 * fs, text, fs, COLOR_INK);
            }
        }
    }

    /// Where the colour bar is, if there is one.
    pub(crate) fn colorbar_rect(&self) -> Option<PlotRect> {
        self.colorbar.then_some(PlotRect {
            x: (self.plot_x + self.plot_w + self.bar_gap) as u32,
            y: self.plot_y as u32,
            width: self.bar_w as u32,
            height: self.bar_h as u32,
        })
    }
}
// ==================== plot frame: end

/// The options the raster of a plot is made from.
fn check_raster_options(options: &SliceOptions) -> Result<(), SliceError> {
    if options.scale == 0 {
        return Err(SliceError::BadOption("scale must be at least 1".into()));
    }
    if let Some(size) = options.pixel_size
        && !(size.is_finite() && size > 0.0)
    {
        return Err(SliceError::BadOption(format!(
            "pixel_size {size} must be a positive number"
        )));
    }
    Ok(())
}

/// Renders the cut of `plane` through `set`.
///
/// Patches of a finer level are drawn over coarser ones. Cells left out by the set's mask
/// are drawn in [`COLOR_MASKED`], NaN and infinite values in [`COLOR_NON_FINITE`], and
/// plot pixels without a patch in [`COLOR_EMPTY`]. With `options.wireframe` a cell is its
/// left and bottom edge, one pixel wide, in the colour of its value; with `options.grid` a
/// cell is filled and its left and bottom edge are grey.
pub fn render_slice(
    set: &PatchSet<'_>,
    plane: Plane,
    source: &SliceSource<'_>,
    options: &SliceOptions,
) -> Result<SliceImage, SliceError> {
    set.validate()?;
    validate_source(source, set.len())?;
    check_raster_options(options)?;
    if options.wireframe && options.grid {
        return Err(SliceError::BadOption(
            "wireframe and grid are two ways to draw the cells: choose one".into(),
        ));
    }
    if let ColorRange::Fixed { min, max } = options.range
        && !(min.is_finite() && max.is_finite() && min < max)
    {
        return Err(SliceError::BadOption(format!(
            "range [{min}, {max}] must have finite ends with min < max"
        )));
    }

    let position = effective_position(set, plane)?;
    let cut_list = cuts(set, plane.axis, position);
    if cut_list.is_empty() {
        return Err(SliceError::Empty);
    }
    let (ua, va) = plane.axis.in_plane();
    let (raster, extent) = raster_of(set, plane.axis, &cut_list, options)?;
    let h = raster.h;

    // First pass: statistics of what will be drawn.
    let mut data_min = f64::INFINITY;
    let mut data_max = f64::NEG_INFINITY;
    let mut cells = 0usize;
    let mut non_finite = 0usize;
    for_each_cell(
        set,
        plane.axis,
        &cut_list,
        &raster,
        |patch, cell, masked, _, _| {
            if masked {
                return;
            }
            let v = sample(set, source, patch, cell);
            if v.is_finite() {
                data_min = data_min.min(v);
                data_max = data_max.max(v);
                cells += 1;
            } else {
                non_finite += 1;
            }
        },
    );
    let data_range = (cells > 0).then_some((data_min, data_max));

    let (lo, hi) = color_limits(options.range, options.colormap, data_range);

    // Layout of the decorations around the plot.
    let frame = Frame::new(
        raster.width,
        raster.height,
        (lo, hi),
        options.colorbar,
        options.title.as_deref(),
        data_range,
        non_finite,
        None,
    );
    let (plot_x, plot_y) = (frame.plot_x, frame.plot_y);

    let mut canvas = Canvas::new(frame.width, frame.height, COLOR_CANVAS);
    canvas.fill_rect(plot_x, plot_y, raster.width, raster.height, COLOR_EMPTY);

    // Second pass: the cells.
    let inv = 1.0 / (hi - lo);
    for_each_cell(
        set,
        plane.axis,
        &cut_list,
        &raster,
        |patch, cell, masked, (x0, x1, j0, j1), (left, bottom)| {
            let color = if masked {
                COLOR_MASKED
            } else {
                let v = sample(set, source, patch, cell);
                if v.is_finite() {
                    options.colormap.color((v - lo) * inv)
                } else {
                    COLOR_NON_FINITE
                }
            };
            let (x, y, w, t) = (plot_x + x0, plot_y + raster.height - j1, x1 - x0, j1 - j0);
            if options.wireframe {
                // The left and the bottom edge of the cell; the neighbours supply the
                // other two.
                let (inside, edge) = if masked {
                    (COLOR_MASKED, COLOR_MASKED_EDGE)
                } else {
                    (COLOR_WIRE_BACKGROUND, color)
                };
                canvas.fill_rect(x, y, w, t, inside);
                if bottom {
                    canvas.fill_rect(x, y + t - 1, w, 1, edge);
                }
                if left {
                    canvas.fill_rect(x, y, 1, t, edge);
                }
            } else if options.grid {
                // The cell in its colour, its left and bottom edge in grey where it has
                // room for them; the neighbours supply the other two.
                let edge = if masked { COLOR_MASKED_EDGE } else { COLOR_GRID };
                canvas.fill_rect(x, y, w, t, color);
                if bottom && t >= 2 {
                    canvas.fill_rect(x, y + t - 1, w, 1, edge);
                }
                if left && w >= 2 {
                    canvas.fill_rect(x, y, 1, t, edge);
                }
            } else {
                canvas.fill_rect(x, y, w, t, color);
            }
        },
    );

    if options.outlines {
        for cut in &cut_list {
            let g = &set.patches[cut.patch];
            let (x0, x1) = pixel_span(
                g.origin[ua],
                g.origin[ua] + g.size(),
                raster.u0,
                raster.h,
                raster.width,
            );
            let (j0, j1) = pixel_span(
                g.origin[va],
                g.origin[va] + g.size(),
                raster.v0,
                raster.h,
                raster.height,
            );
            if x0 >= x1 || j0 >= j1 {
                continue;
            }
            // Left and bottom edge of each patch; the neighbours supply the other two.
            let bottom = plot_y + raster.height - 1 - j0;
            for x in x0..x1 {
                outline_pixel(&mut canvas, plot_x + x, bottom);
            }
            for j in j0 + 1..j1 {
                outline_pixel(&mut canvas, plot_x + x0, plot_y + raster.height - 1 - j);
            }
        }
    }

    frame.decorate(&mut canvas, (lo, hi), options.colormap, options.title.as_deref());

    Ok(SliceImage {
        width: canvas.width as u32,
        height: canvas.height as u32,
        rgb: canvas.rgb,
        plot: PlotRect {
            x: plot_x as u32,
            y: plot_y as u32,
            width: raster.width as u32,
            height: raster.height as u32,
        },
        colorbar: frame.colorbar_rect(),
        extent: [
            extent[0],
            extent[0] + raster.width as f64 * h,
            extent[2],
            extent[2] + raster.height as f64 * h,
        ],
        pixel_size: h,
        range: (lo, hi),
        data_range,
        cells,
        non_finite,
    })
}

/// Weight of the outline colour mixed into a pixel.
pub const OUTLINE_ALPHA: f64 = 0.4;

/// Mixes black into light pixels and white into dark ones, so the line shows on any
/// colour of the map.
fn outline_pixel(canvas: &mut Canvas, x: usize, y: usize) {
    let [r, g, b] = canvas.get(x, y);
    let luma = 0.299 * f64::from(r) + 0.587 * f64::from(g) + 0.114 * f64::from(b);
    let ink = if luma < 110.0 { [255; 3] } else { [0; 3] };
    canvas.blend(x, y, ink, OUTLINE_ALPHA);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nice_ticks_use_round_steps() {
        let (ticks, step) = nice_ticks(0.0, 1.0, 5);
        assert_eq!(step, 0.2);
        assert_eq!(ticks.len(), 6);
        assert!((ticks[5] - 1.0).abs() < 1e-12);
        let (ticks, step) = nice_ticks(-0.013, 0.027, 4);
        assert_eq!(step, 0.01);
        assert_eq!(tick_labels(&ticks, step), ["-0.01", "0.00", "0.01", "0.02"]);
        let (ticks, _) = nice_ticks(3.0, 3.0, 4);
        assert_eq!(ticks, [3.0]);
    }

    #[test]
    fn tick_labels_switch_to_exponents_for_extreme_magnitudes() {
        let (ticks, step) = nice_ticks(0.0, 4.0e-5, 4);
        assert_eq!(
            tick_labels(&ticks, step),
            ["0", "1e-5", "2e-5", "3e-5", "4e-5"]
        );
        let (ticks, step) = nice_ticks(100000.0, 250000.0, 3);
        assert_eq!(
            tick_labels(&ticks, step),
            ["1.0e5", "1.5e5", "2.0e5", "2.5e5"]
        );
        let (ticks, step) = nice_ticks(0.0, 100.0, 4);
        assert_eq!(tick_labels(&ticks, step), ["0", "50", "100"]);
    }

    #[test]
    fn values_are_formatted_with_five_significant_digits() {
        assert_eq!(format_value(0.0), "0");
        assert_eq!(format_value(1.0), "1.0000");
        assert_eq!(format_value(-123.456), "-123.46");
        assert_eq!(format_value(0.0012345678), "0.0012346");
        assert_eq!(format_value(1.5e-7), "1.5000e-7");
        assert_eq!(format_value(123456.0), "1.2346e5");
    }

    #[test]
    fn pixel_spans_are_exact_for_aligned_cells() {
        // Cells of size 0.5 on pixels of size 0.25: two pixels per cell.
        assert_eq!(pixel_span(0.0, 0.5, 0.0, 0.25, 16), (0, 2));
        assert_eq!(pixel_span(0.5, 1.0, 0.0, 0.25, 16), (2, 4));
        // Cells of size 0.25 on pixels of size 1.0: only every fourth cell owns a pixel.
        assert_eq!(pixel_span(0.0, 0.25, 0.0, 1.0, 4), (0, 0));
        assert_eq!(pixel_span(0.5, 0.75, 0.0, 1.0, 4), (0, 1));
        // Clamped to the raster.
        assert_eq!(pixel_span(-3.0, 9.0, 0.0, 1.0, 4), (0, 4));
    }

    #[test]
    fn color_range_serde_forms() {
        assert_eq!(
            serde_json::from_str::<ColorRange>("\"auto\"").unwrap(),
            ColorRange::Auto
        );
        assert_eq!(
            serde_json::from_str::<ColorRange>("[-1, 2.5]").unwrap(),
            ColorRange::Fixed {
                min: -1.0,
                max: 2.5
            }
        );
        for bad in ["\"automatic\"", "[1]", "[1, 2, 3]", "3"] {
            let err = serde_json::from_str::<ColorRange>(bad)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("\"auto\" or [min, max]"),
                "{bad}: unexpected message {err}"
            );
        }
        assert_eq!(
            serde_json::to_string(&ColorRange::Auto).unwrap(),
            "\"auto\""
        );
        assert_eq!(
            serde_json::to_string(&ColorRange::Fixed { min: 0.0, max: 1.0 }).unwrap(),
            "[0.0,1.0]"
        );
    }
}
