//! ParaView output: unstructured-grid `.vtu` files with one voxel per cell.
//!
//! The file is the VTK XML format with all arrays in an appended raw block
//! (`header_type="UInt64"`, little endian), optionally zlib-compressed block by block.
//! Arrays are generated and written one block at a time straight from the solver
//! buffers, so the writer needs about 1 MiB of working memory per file plus 8 bytes per
//! patch, whatever the number of cells.
//!
//! Points are shared inside a patch (125 points for its 64 cells) and not between
//! patches. ParaView's "Clean to Grid" filter merges them if a filter needs connected
//! cells across patch borders.

use std::fs::File;
use std::io::{self, Seek, SeekFrom, Write};
use std::path::Path;

use bytemuck::Pod;
use flate2::{Compress, Compression, FlushCompress, Status};
use lbm_core::{PATCH_CELLS, PATCH_N, cell_coords};
use thiserror::Error;

use crate::atomic::AtomicFile;
use crate::field::{Data, FieldError, FieldView, Layout, PatchSet};

/// VTK cell type of an axis-aligned box whose points are ordered x fastest, then y, then z.
pub const VTK_VOXEL: u8 = 11;

/// Points along one edge of a patch.
const PATCH_POINTS_N: usize = PATCH_N + 1;
/// Points of a patch.
const PATCH_POINTS: usize = PATCH_POINTS_N * PATCH_POINTS_N * PATCH_POINTS_N;

/// Width reserved in the XML header for each `offset="..."` attribute, so the offsets
/// can be filled in after the arrays have been written.
const OFFSET_SLOT: usize = "offset=\"\"".len() + 20;

/// A named per-cell array of a `.vtu` file.
#[derive(Debug, Clone, Copy)]
pub struct CellArray<'a> {
    /// Array name shown in ParaView.
    pub name: &'a str,
    /// Where the values come from.
    pub view: FieldView<'a>,
    /// Write an `f64` buffer as `Float32`, which halves its size in the file.
    pub single_precision: bool,
}

impl<'a> CellArray<'a> {
    /// An array written in the element type of its buffer.
    pub fn new(name: &'a str, view: FieldView<'a>) -> Self {
        Self {
            name,
            view,
            single_precision: false,
        }
    }

    /// Writes an `f64` buffer as `Float32`.
    pub fn as_f32(mut self) -> Self {
        self.single_precision = true;
        self
    }

    fn vtk_type(&self) -> &'static str {
        array_type(&self.view.data, self.single_precision).0
    }

    fn element_size(&self) -> u64 {
        array_type(&self.view.data, self.single_precision).1
    }
}

/// VTK type name and size in bytes of the elements a buffer is written as.
pub(crate) fn array_type(data: &Data<'_>, single_precision: bool) -> (&'static str, u64) {
    match data {
        Data::F32(_) => ("Float32", 4),
        Data::F64(_) if single_precision => ("Float32", 4),
        Data::F64(_) => ("Float64", 8),
        Data::U8(_) => ("UInt8", 1),
        Data::I32(_) => ("Int32", 4),
    }
}

/// Element type of the point coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PointPrecision {
    /// `Float32` unless the smallest cell is too small compared with the coordinates
    /// for single precision to place its corners accurately.
    #[default]
    Auto,
    F32,
    F64,
}

/// How a `.vtu` file is written.
#[derive(Debug, Clone, PartialEq)]
pub struct VtuOptions {
    /// zlib level 1 (fast) to 9 (small); `None` writes the arrays uncompressed. The
    /// default is 1: level 4 gives files about a third smaller at a quarter of the speed.
    pub compression: Option<u32>,
    /// Uncompressed size of one compression block in bytes, a multiple of 8.
    pub block_size: usize,
    pub point_precision: PointPrecision,
    /// Add a `UInt8` cell array `level` with the refinement level of each cell.
    pub level_array: bool,
    /// Write connectivity and offsets as `Int64` even when `Int32` is enough. Files
    /// whose indices do not fit in `Int32` (more than 268 million cells) use `Int64`
    /// whatever this says.
    pub wide_indices: bool,
    /// Simulated time, stored as the field data array `TimeValue`.
    pub time: Option<f64>,
    /// Step number, stored as the field data array `Step`.
    pub step: Option<u64>,
}

impl Default for VtuOptions {
    fn default() -> Self {
        Self {
            compression: Some(1),
            block_size: 1 << 20,
            point_precision: PointPrecision::Auto,
            level_array: false,
            wide_indices: false,
            time: None,
            step: None,
        }
    }
}

/// What a `.vtu` file contains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VtuSummary {
    /// Patches with at least one visible cell.
    pub patches: u64,
    pub points: u64,
    pub cells: u64,
    /// Size of the file in bytes.
    pub bytes: u64,
}

/// Errors from writing VTK files.
#[derive(Debug, Error)]
pub enum VtkError {
    #[error(transparent)]
    Field(#[from] FieldError),
    #[error("array name `{0}` is empty, used twice or reserved")]
    BadName(String),
    #[error("option {0}")]
    BadOption(String),
    #[error("writing {path}: {source}")]
    Io { path: String, source: io::Error },
}

pub(crate) fn xml_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// The XML header under construction, with the positions of the offset attributes.
pub(crate) struct Header {
    pub(crate) text: String,
    pub(crate) slots: Vec<usize>,
}

impl Header {
    /// Starts a file of the given VTK data set type.
    pub(crate) fn new(data_set: &str, compressed: bool) -> Self {
        let compressor = if compressed {
            " compressor=\"vtkZLibDataCompressor\""
        } else {
            ""
        };
        Self {
            text: format!(
                "<?xml version=\"1.0\"?>\n<VTKFile type=\"{data_set}\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\"{compressor}>\n"
            ),
            slots: Vec::new(),
        }
    }

    /// The `FieldData` element with the time and the step, if either is given.
    pub(crate) fn field_data(&mut self, time: Option<f64>, step: Option<u64>) {
        let time = time.filter(|t| t.is_finite());
        if time.is_none() && step.is_none() {
            return;
        }
        self.text.push_str("    <FieldData>\n");
        if let Some(time) = time {
            self.text.push_str(&format!(
                "      <DataArray type=\"Float64\" Name=\"TimeValue\" NumberOfTuples=\"1\" format=\"ascii\">{time:?}</DataArray>\n"
            ));
        }
        if let Some(step) = step {
            self.text.push_str(&format!(
                "      <DataArray type=\"Int64\" Name=\"Step\" NumberOfTuples=\"1\" format=\"ascii\">{step}</DataArray>\n"
            ));
        }
        self.text.push_str("    </FieldData>\n");
    }

    /// The opening `CellData` tag, naming the first scalar and the first vector array
    /// as the active ones.
    pub(crate) fn cell_data_open(&mut self, scalars: Option<&str>, vectors: Option<&str>) {
        self.text.push_str("      <CellData");
        if let Some(name) = scalars {
            self.text
                .push_str(&format!(" Scalars=\"{}\"", xml_escape(name)));
        }
        if let Some(name) = vectors {
            self.text
                .push_str(&format!(" Vectors=\"{}\"", xml_escape(name)));
        }
        self.text.push_str(">\n");
    }

    pub(crate) fn data_array(
        &mut self,
        indent: &str,
        vtk_type: &str,
        name: &str,
        components: usize,
    ) {
        self.text.push_str(&format!(
            "{indent}<DataArray type=\"{vtk_type}\" Name=\"{}\"",
            xml_escape(name)
        ));
        if components != 1 {
            self.text
                .push_str(&format!(" NumberOfComponents=\"{components}\""));
        }
        self.text.push_str(" format=\"appended\" ");
        self.slots.push(self.text.len());
        self.text.push_str(&offset_attribute(0));
        self.text.push_str("/>\n");
    }
}

/// `offset="N"` padded with spaces after the closing quote to a fixed width.
pub(crate) fn offset_attribute(offset: u64) -> String {
    format!(
        "{:<width$}",
        format!("offset=\"{offset}\""),
        width = OFFSET_SLOT
    )
}

/// Writes arrays into the appended data block, one block at a time.
pub(crate) struct Appender<'w, W: Write + Seek> {
    writer: &'w mut W,
    /// Stream position of the first byte after the `_` marker.
    data_start: u64,
    /// Bytes appended so far.
    pub(crate) position: u64,
    block: Vec<u8>,
    block_size: usize,
    deflate: Option<(Compress, Vec<u8>)>,
    array_offset: u64,
    array_bytes: u64,
    array_pushed: u64,
    compressed_sizes: Vec<u64>,
}

impl<'w, W: Write + Seek> Appender<'w, W> {
    pub(crate) fn new(
        writer: &'w mut W,
        data_start: u64,
        block_size: usize,
        compression: Option<u32>,
    ) -> Self {
        Self {
            writer,
            data_start,
            position: 0,
            block: Vec::with_capacity(block_size),
            block_size,
            deflate: compression
                .map(|level| (Compress::new(Compression::new(level), true), Vec::new())),
            array_offset: 0,
            array_bytes: 0,
            array_pushed: 0,
            compressed_sizes: Vec::new(),
        }
    }

    fn block_count(&self, bytes: u64) -> u64 {
        bytes.div_ceil(self.block_size as u64)
    }

    /// Starts an array of `bytes` uncompressed bytes and returns its offset in the
    /// appended block.
    pub(crate) fn begin(&mut self, bytes: u64) -> io::Result<u64> {
        self.array_offset = self.position;
        self.array_bytes = bytes;
        self.array_pushed = 0;
        self.compressed_sizes.clear();
        let header_bytes = if self.deflate.is_some() {
            // Block count, block size, size of a partial last block, then one compressed
            // size per block; filled in by `end`.
            (3 + self.block_count(bytes)) * 8
        } else {
            self.writer.write_all(&bytes.to_le_bytes())?;
            self.position += 8;
            return Ok(self.array_offset);
        };
        let zeros = [0u8; 4096];
        let mut left = header_bytes;
        while left > 0 {
            let n = left.min(zeros.len() as u64) as usize;
            self.writer.write_all(&zeros[..n])?;
            left -= n as u64;
        }
        self.position += header_bytes;
        Ok(self.array_offset)
    }

    pub(crate) fn push(&mut self, mut bytes: &[u8]) -> io::Result<()> {
        self.array_pushed += bytes.len() as u64;
        while !bytes.is_empty() {
            let room = self.block_size - self.block.len();
            let n = room.min(bytes.len());
            self.block.extend_from_slice(&bytes[..n]);
            bytes = &bytes[n..];
            if self.block.len() == self.block_size {
                self.flush_block()?;
            }
        }
        Ok(())
    }

    fn flush_block(&mut self) -> io::Result<()> {
        if self.block.is_empty() {
            return Ok(());
        }
        match &mut self.deflate {
            None => {
                self.writer.write_all(&self.block)?;
                self.position += self.block.len() as u64;
            }
            Some((compress, out)) => {
                compress.reset();
                out.clear();
                out.reserve(self.block.len() + self.block.len() / 8 + 256);
                loop {
                    let consumed = compress.total_in() as usize;
                    let status = compress
                        .compress_vec(&self.block[consumed..], out, FlushCompress::Finish)
                        .map_err(io::Error::other)?;
                    match status {
                        Status::StreamEnd => break,
                        Status::Ok | Status::BufError => out.reserve(out.capacity().max(4096)),
                    }
                }
                self.writer.write_all(out)?;
                self.position += out.len() as u64;
                self.compressed_sizes.push(out.len() as u64);
            }
        }
        self.block.clear();
        Ok(())
    }

    /// Finishes the current array.
    pub(crate) fn end(&mut self) -> io::Result<()> {
        self.flush_block()?;
        if self.array_pushed != self.array_bytes {
            return Err(io::Error::other(format!(
                "array of {} bytes received {} bytes",
                self.array_bytes, self.array_pushed
            )));
        }
        if self.deflate.is_some() {
            let blocks = self.block_count(self.array_bytes);
            let partial = self.array_bytes % self.block_size as u64;
            let mut header = Vec::with_capacity((3 + blocks as usize) * 8);
            header.extend_from_slice(&blocks.to_le_bytes());
            header.extend_from_slice(&(self.block_size as u64).to_le_bytes());
            header.extend_from_slice(&partial.to_le_bytes());
            for size in &self.compressed_sizes {
                header.extend_from_slice(&size.to_le_bytes());
            }
            debug_assert_eq!(self.compressed_sizes.len() as u64, blocks);
            self.writer
                .seek(SeekFrom::Start(self.data_start + self.array_offset))?;
            self.writer.write_all(&header)?;
            self.writer
                .seek(SeekFrom::Start(self.data_start + self.position))?;
        }
        Ok(())
    }
}

/// Pushes the visible cells of `data` through `convert`, patch by patch.
fn emit_cells<T: Copy, O: Pod, W: Write + Seek>(
    appender: &mut Appender<'_, W>,
    visible: &[u64],
    view: &FieldView<'_>,
    data: &[T],
    convert: impl Fn(T) -> O,
) -> io::Result<()> {
    let components = view.components;
    let mut stage: Vec<O> = Vec::with_capacity(PATCH_CELLS * components);
    for (patch, &bits) in visible.iter().enumerate() {
        if bits == 0 {
            continue;
        }
        stage.clear();
        match view.layout {
            Layout::Blocks {
                blocks_per_patch,
                first_block,
            } => {
                let base = (patch * blocks_per_patch + first_block) * PATCH_CELLS;
                let runs = &data[base..base + PATCH_CELLS * components];
                if components == 1 && bits == u64::MAX {
                    stage.extend(runs.iter().map(|v| convert(*v)));
                } else {
                    let mut left = bits;
                    while left != 0 {
                        let cell = left.trailing_zeros() as usize;
                        for k in 0..components {
                            stage.push(convert(runs[k * PATCH_CELLS + cell]));
                        }
                        left &= left - 1;
                    }
                }
            }
            Layout::PerPatch => {
                let tuple = &data[patch * components..(patch + 1) * components];
                for _ in 0..bits.count_ones() {
                    stage.extend(tuple.iter().map(|v| convert(*v)));
                }
            }
        }
        appender.push(bytemuck::cast_slice(&stage))?;
    }
    Ok(())
}

fn emit_array<W: Write + Seek>(
    appender: &mut Appender<'_, W>,
    visible: &[u64],
    array: &CellArray<'_>,
) -> io::Result<()> {
    let view = &array.view;
    let (scale, offset) = (view.scale, view.offset);
    // The identity paths copy values bit for bit, including NaN payloads and -0.
    match (view.data, array.single_precision, view.is_identity()) {
        (Data::F64(d), false, true) => emit_cells(appender, visible, view, d, |v| v),
        (Data::F64(d), false, false) => {
            emit_cells(appender, visible, view, d, |v| v * scale + offset)
        }
        (Data::F64(d), true, _) => {
            emit_cells(appender, visible, view, d, |v| (v * scale + offset) as f32)
        }
        (Data::F32(d), _, true) => emit_cells(appender, visible, view, d, |v| v),
        (Data::F32(d), _, false) => emit_cells(appender, visible, view, d, |v| {
            (f64::from(v) * scale + offset) as f32
        }),
        (Data::U8(d), _, _) => emit_cells(appender, visible, view, d, |v| v),
        (Data::I32(d), _, _) => emit_cells(appender, visible, view, d, |v| v),
    }
}

/// Integer type of the connectivity and offset arrays.
pub(crate) trait IndexType: Pod {
    fn from_u64(v: u64) -> Self;
}

impl IndexType for i32 {
    fn from_u64(v: u64) -> Self {
        v as i32
    }
}

impl IndexType for i64 {
    fn from_u64(v: u64) -> Self {
        v as i64
    }
}

/// Point offsets of the eight corners of a voxel inside a patch's 5x5x5 point block.
const CORNERS: [u64; 8] = {
    let n = PATCH_POINTS_N as u64;
    [0, 1, n, n + 1, n * n, n * n + 1, n * n + n, n * n + n + 1]
};

fn emit_connectivity<I: IndexType, W: Write + Seek>(
    appender: &mut Appender<'_, W>,
    visible: &[u64],
) -> io::Result<()> {
    let mut stage: Vec<I> = Vec::with_capacity(PATCH_CELLS * 8);
    let mut first_point = 0u64;
    for &bits in visible {
        if bits == 0 {
            continue;
        }
        stage.clear();
        let mut left = bits;
        while left != 0 {
            let [x, y, z] = cell_coords(left.trailing_zeros() as usize);
            let corner = first_point + (x + PATCH_POINTS_N * (y + PATCH_POINTS_N * z)) as u64;
            stage.extend(CORNERS.iter().map(|c| I::from_u64(corner + c)));
            left &= left - 1;
        }
        appender.push(bytemuck::cast_slice(&stage))?;
        first_point += PATCH_POINTS as u64;
    }
    Ok(())
}

fn emit_offsets<I: IndexType, W: Write + Seek>(
    appender: &mut Appender<'_, W>,
    visible: &[u64],
) -> io::Result<()> {
    let mut stage: Vec<I> = Vec::with_capacity(PATCH_CELLS);
    let mut end = 0u64;
    for &bits in visible {
        if bits == 0 {
            continue;
        }
        stage.clear();
        for _ in 0..bits.count_ones() {
            end += 8;
            stage.push(I::from_u64(end));
        }
        appender.push(bytemuck::cast_slice(&stage))?;
    }
    Ok(())
}

fn emit_points<W: Write + Seek>(
    appender: &mut Appender<'_, W>,
    set: &PatchSet<'_>,
    visible: &[u64],
    single: bool,
) -> io::Result<()> {
    let mut stage32: Vec<f32> = Vec::with_capacity(PATCH_POINTS * 3);
    let mut stage64: Vec<f64> = Vec::with_capacity(PATCH_POINTS * 3);
    for (patch, &bits) in visible.iter().enumerate() {
        if bits == 0 {
            continue;
        }
        let geom = &set.patches[patch];
        stage32.clear();
        stage64.clear();
        for k in 0..PATCH_POINTS_N {
            for j in 0..PATCH_POINTS_N {
                for i in 0..PATCH_POINTS_N {
                    let p = [
                        geom.origin[0] + i as f64 * geom.dx,
                        geom.origin[1] + j as f64 * geom.dx,
                        geom.origin[2] + k as f64 * geom.dx,
                    ];
                    if single {
                        stage32.extend(p.iter().map(|v| *v as f32));
                    } else {
                        stage64.extend_from_slice(&p);
                    }
                }
            }
        }
        if single {
            appender.push(bytemuck::cast_slice(&stage32))?;
        } else {
            appender.push(bytemuck::cast_slice(&stage64))?;
        }
    }
    Ok(())
}

/// Checks the two options that describe the encoding of the appended block.
pub(crate) fn check_encoding(block_size: usize, compression: Option<u32>) -> Result<(), VtkError> {
    if block_size == 0 || !block_size.is_multiple_of(8) {
        return Err(VtkError::BadOption(format!(
            "block_size must be a positive multiple of 8 (got {block_size})"
        )));
    }
    if let Some(level) = compression
        && !(1..=9).contains(&level)
    {
        return Err(VtkError::BadOption(format!(
            "compression must be a zlib level from 1 to 9 (got {level})"
        )));
    }
    Ok(())
}

/// Closes the appended block, writes the offsets into the slots reserved for them in
/// the header and leaves the stream at the end of the file. Returns the file size.
pub(crate) fn finish_file<W: Write + Seek>(
    writer: &mut W,
    file_start: u64,
    header: &Header,
    offsets: &[u64],
    appended: u64,
) -> io::Result<u64> {
    let tail = "\n  </AppendedData>\n</VTKFile>\n";
    writer.write_all(tail.as_bytes())?;
    let end = file_start + header.text.len() as u64 + appended + tail.len() as u64;
    debug_assert_eq!(offsets.len(), header.slots.len());
    for (slot, offset) in header.slots.iter().zip(offsets) {
        writer.seek(SeekFrom::Start(file_start + *slot as u64))?;
        writer.write_all(offset_attribute(*offset).as_bytes())?;
    }
    writer.seek(SeekFrom::Start(end))?;
    writer.flush()?;
    Ok(end - file_start)
}

/// Writes a `.vtu` file to a seekable stream. See [`write_vtu`].
pub fn write_vtu_to<W: Write + Seek>(
    writer: &mut W,
    set: &PatchSet<'_>,
    arrays: &[CellArray<'_>],
    options: &VtuOptions,
) -> Result<VtuSummary, VtkError> {
    set.validate()?;
    for (i, array) in arrays.iter().enumerate() {
        array.view.validate(array.name, set.len())?;
        let reserved = options.level_array && array.name == "level";
        if array.name.is_empty() || reserved || arrays[..i].iter().any(|a| a.name == array.name) {
            return Err(VtkError::BadName(array.name.to_string()));
        }
    }
    check_encoding(options.block_size, options.compression)?;

    // Which cells are written, and how many.
    let visible: Vec<u64> = (0..set.len()).map(|p| set.visible(p)).collect();
    let patches = visible.iter().filter(|b| **b != 0).count() as u64;
    let cells: u64 = visible.iter().map(|b| u64::from(b.count_ones())).sum();
    let points = patches * PATCH_POINTS as u64;

    let single_points = match options.point_precision {
        PointPrecision::F32 => true,
        PointPrecision::F64 => false,
        PointPrecision::Auto => {
            // Single precision resolves a coordinate X to X * 2^-23; keep that below
            // 1/64 of the smallest cell.
            let mut largest = 0.0f64;
            let mut finest = f64::INFINITY;
            for (geom, bits) in set.patches.iter().zip(&visible) {
                if *bits != 0 {
                    finest = finest.min(geom.dx);
                    for a in 0..3 {
                        largest = largest
                            .max(geom.origin[a].abs())
                            .max((geom.origin[a] + geom.size()).abs());
                    }
                }
            }
            largest <= finest * f64::from(1u32 << 17)
        }
    };
    let wide_index =
        options.wide_indices || points > i32::MAX as u64 || cells * 8 > i32::MAX as u64;
    let index_type = if wide_index { "Int64" } else { "Int32" };
    let index_size: u64 = if wide_index { 8 } else { 4 };

    // XML header. The offsets are written as zero now and patched at the end.
    let mut header = Header::new("UnstructuredGrid", options.compression.is_some());
    header.text.push_str("  <UnstructuredGrid>\n");
    header.field_data(options.time, options.step);
    header.text.push_str(&format!(
        "    <Piece NumberOfPoints=\"{points}\" NumberOfCells=\"{cells}\">\n"
    ));
    let scalars = arrays
        .iter()
        .find(|a| a.view.components == 1)
        .map(|a| a.name)
        .or(options.level_array.then_some("level"));
    let vectors = arrays
        .iter()
        .find(|a| a.view.components == 3)
        .map(|a| a.name);
    header.cell_data_open(scalars, vectors);
    for array in arrays {
        header.data_array(
            "        ",
            array.vtk_type(),
            array.name,
            array.view.components,
        );
    }
    if options.level_array {
        header.data_array("        ", "UInt8", "level", 1);
    }
    header.text.push_str("      </CellData>\n      <Points>\n");
    header.data_array(
        "        ",
        if single_points { "Float32" } else { "Float64" },
        "Points",
        3,
    );
    header.text.push_str("      </Points>\n      <Cells>\n");
    header.data_array("        ", index_type, "connectivity", 1);
    header.data_array("        ", index_type, "offsets", 1);
    header.data_array("        ", "UInt8", "types", 1);
    header.text.push_str(
        "      </Cells>\n    </Piece>\n  </UnstructuredGrid>\n  <AppendedData encoding=\"raw\">\n   _",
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
            let bytes = cells * array.view.components as u64 * array.element_size();
            offsets.push(appender.begin(bytes)?);
            emit_array(&mut appender, &visible, array)?;
            appender.end()?;
        }
        if options.level_array {
            let levels: Vec<u8> = set.patches.iter().map(|g| g.level).collect();
            let view = FieldView::per_patch(&levels[..]);
            offsets.push(appender.begin(cells)?);
            emit_cells(&mut appender, &visible, &view, &levels, |v| v)?;
            appender.end()?;
        }
        let coordinate_size: u64 = if single_points { 4 } else { 8 };
        offsets.push(appender.begin(points * 3 * coordinate_size)?);
        emit_points(&mut appender, set, &visible, single_points)?;
        appender.end()?;

        offsets.push(appender.begin(cells * 8 * index_size)?);
        if wide_index {
            emit_connectivity::<i64, W>(&mut appender, &visible)?;
        } else {
            emit_connectivity::<i32, W>(&mut appender, &visible)?;
        }
        appender.end()?;

        offsets.push(appender.begin(cells * index_size)?);
        if wide_index {
            emit_offsets::<i64, W>(&mut appender, &visible)?;
        } else {
            emit_offsets::<i32, W>(&mut appender, &visible)?;
        }
        appender.end()?;

        offsets.push(appender.begin(cells)?);
        let types = [VTK_VOXEL; 4096];
        let mut left = cells;
        while left > 0 {
            let n = left.min(types.len() as u64) as usize;
            appender.push(&types[..n])?;
            left -= n as u64;
        }
        appender.end()
    };
    write_arrays().map_err(io_error)?;
    let appended = appender.position;
    let bytes = finish_file(writer, file_start, &header, &offsets, appended).map_err(io_error)?;

    Ok(VtuSummary {
        patches,
        points,
        cells,
        bytes,
    })
}

/// Writes the visible cells of `set` with the given per-cell arrays to `path`.
///
/// The file is written under a temporary name and renamed when complete. Hidden patches
/// and masked cells are left out; a coarse patch covered by finer ones must be hidden by
/// the caller or its cells appear twice.
pub fn write_vtu(
    path: &Path,
    set: &PatchSet<'_>,
    arrays: &[CellArray<'_>],
    options: &VtuOptions,
) -> Result<VtuSummary, VtkError> {
    let io_error = |source: io::Error| VtkError::Io {
        path: path.display().to_string(),
        source,
    };
    let mut file = AtomicFile::create(path).map_err(io_error)?;
    let summary = write_vtu_to::<File>(file.file(), set, arrays, options).map_err(|e| match e {
        VtkError::Io { source, .. } => io_error(source),
        other => other,
    })?;
    file.commit(false).map_err(io_error)?;
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::PatchGeom;
    use std::io::Cursor;

    #[test]
    fn offset_attribute_has_a_fixed_width() {
        assert_eq!(offset_attribute(0).len(), OFFSET_SLOT);
        assert_eq!(offset_attribute(u64::MAX).len(), OFFSET_SLOT);
        assert!(offset_attribute(1234).starts_with("offset=\"1234\" "));
        assert_eq!(
            offset_attribute(u64::MAX),
            format!("offset=\"{}\"", u64::MAX)
        );
    }

    #[test]
    fn corners_follow_the_vtk_voxel_order() {
        // x fastest, then y, then z, in a 5x5x5 point block.
        assert_eq!(CORNERS, [0, 1, 5, 6, 25, 26, 30, 31]);
    }

    #[test]
    fn appender_writes_vtk_block_headers() {
        // 20 bytes in blocks of 8: two full blocks and a partial one of 4 bytes.
        let mut out = Cursor::new(Vec::new());
        let mut appender = Appender::new(&mut out, 0, 8, Some(6));
        let offset = appender.begin(20).unwrap();
        appender.push(&[7u8; 20]).unwrap();
        appender.end().unwrap();
        assert_eq!(offset, 0);
        let end = appender.position;
        let bytes = out.into_inner();
        assert_eq!(bytes.len() as u64, end);
        let word = |i: usize| u64::from_le_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap());
        assert_eq!(word(0), 3, "block count");
        assert_eq!(word(1), 8, "block size");
        assert_eq!(word(2), 4, "partial last block");
        let sizes = [word(3), word(4), word(5)];
        assert_eq!(sizes.iter().sum::<u64>() + 48, end);
        // Each block is a complete zlib stream.
        let mut at = 48usize;
        let mut restored = Vec::new();
        for size in sizes {
            let mut inflate = flate2::Decompress::new(true);
            let mut buffer = Vec::with_capacity(64);
            inflate
                .decompress_vec(
                    &bytes[at..at + size as usize],
                    &mut buffer,
                    flate2::FlushDecompress::Finish,
                )
                .unwrap();
            restored.extend_from_slice(&buffer);
            at += size as usize;
        }
        assert_eq!(restored, [7u8; 20]);
    }

    #[test]
    fn appender_raw_arrays_are_length_prefixed() {
        let mut out = Cursor::new(Vec::new());
        let mut appender = Appender::new(&mut out, 0, 8, None);
        assert_eq!(appender.begin(3).unwrap(), 0);
        appender.push(&[1, 2, 3]).unwrap();
        appender.end().unwrap();
        assert_eq!(appender.begin(0).unwrap(), 11);
        appender.end().unwrap();
        assert_eq!(
            out.into_inner(),
            [3, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn appender_rejects_a_wrong_byte_count() {
        let mut out = Cursor::new(Vec::new());
        let mut appender = Appender::new(&mut out, 0, 8, None);
        appender.begin(4).unwrap();
        appender.push(&[1, 2, 3]).unwrap();
        assert!(appender.end().is_err());
    }

    #[test]
    fn bad_names_and_options_are_rejected() {
        let patches = [PatchGeom {
            origin: [0.0; 3],
            dx: 1.0,
            level: 0,
        }];
        let set = PatchSet::new(&patches);
        let data = vec![0.0f32; 64];
        let twice = [
            CellArray::new("a", FieldView::scalar(&data)),
            CellArray::new("a", FieldView::scalar(&data)),
        ];
        let mut out = Cursor::new(Vec::new());
        assert!(matches!(
            write_vtu_to(&mut out, &set, &twice, &VtuOptions::default()),
            Err(VtkError::BadName(_))
        ));
        let level = [CellArray::new("level", FieldView::scalar(&data))];
        let options = VtuOptions {
            level_array: true,
            ..VtuOptions::default()
        };
        assert!(matches!(
            write_vtu_to(&mut out, &set, &level, &options),
            Err(VtkError::BadName(_))
        ));
        let options = VtuOptions {
            block_size: 12,
            ..VtuOptions::default()
        };
        assert!(matches!(
            write_vtu_to(&mut out, &set, &[], &options),
            Err(VtkError::BadOption(_))
        ));
        let short = vec![0.0f32; 63];
        let wrong = [CellArray::new("a", FieldView::scalar(&short))];
        assert!(matches!(
            write_vtu_to(&mut out, &set, &wrong, &VtuOptions::default()),
            Err(VtkError::Field(_))
        ));
    }
}
