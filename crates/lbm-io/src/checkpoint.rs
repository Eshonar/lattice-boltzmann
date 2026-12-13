//! The checkpoint container: a sectioned binary file from which a run is continued.
//!
//! ```text
//! offset  size  content
//!      0     8  magic "LBMCHKPT"
//!      8     4  format version (u32)
//!     12     4  capacity of the header region in bytes (u32)
//!     16     8  length of the JSON header in bytes (u64); 0 until the file is complete
//!     24     4  CRC-32 of the JSON header (u32)
//!     28     4  reserved, 0
//!     32     8  length of the whole file in bytes (u64)
//!     40   cap  JSON header, padded with spaces
//!    ...        sections, each starting at a multiple of 4096 bytes
//! ```
//!
//! All integers are little endian. The JSON header lists the step, the time, the
//! sequence number of the file in its directory, free-form metadata and, for every
//! section, its name, element type, element count, offset, byte length and CRC-32 (IEEE,
//! as in zlib).
//!
//! A [`CheckpointStore`] numbers the files of its directory in the order they are
//! written (`sequence`). That order, not the step number, says which checkpoint is the
//! newest: a run that starts again from an earlier step in a directory that still holds
//! later steps of an earlier run writes checkpoints that are newer than those.
//!
//! A checkpoint is written under `<name>.tmp`, flushed to the device and renamed, so a
//! crash while writing leaves the previous checkpoint intact. Section data passes
//! through in chunks: writing and reading need no second copy of a buffer.
//!
//! A section is declared with its element count ([`CheckpointWriter::begin`]) or, for data
//! whose length is known only at its end (a compressed stream), without one
//! ([`CheckpointWriter::begin_stream`]); its entry is the same either way. A
//! [`SectionWriter`] is an [`io::Write`] and a [`SectionReader`] an [`io::Read`], so that an
//! encoder can write into a section and a decoder read from one.

use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use bytemuck::Pod;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::atomic::{AtomicFile, temp_path, write_atomic};

/// First eight bytes of every checkpoint.
pub const MAGIC: [u8; 8] = *b"LBMCHKPT";
/// Version of the container layout written by this crate.
pub const FORMAT_VERSION: u32 = 1;
/// Value of the `format` key in the JSON header.
pub const FORMAT_NAME: &str = "lbm-checkpoint";
/// Sections start at multiples of this many bytes.
pub const SECTION_ALIGN: u64 = 4096;
/// Extension of checkpoint files.
pub const EXTENSION: &str = "chk";
/// Name of the pointer file in a checkpoint directory.
pub const POINTER_FILE: &str = "latest.json";

const PREAMBLE_LEN: u64 = 40;
/// Data is checksummed and transferred in pieces of this size.
const CHUNK: usize = 8 << 20;
/// Longest section name.
const MAX_NAME: usize = 64;
/// Header space reserved per section entry.
const ENTRY_RESERVE: u64 = 256;
/// Default limit on the number of sections.
const DEFAULT_MAX_SECTIONS: usize = 256;

/// Element type of a section.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dtype {
    U8,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
    /// UTF-8 text; the element is a byte.
    Utf8,
}

impl Dtype {
    /// Size of one element in bytes.
    pub const fn size(self) -> u64 {
        match self {
            Dtype::U8 | Dtype::Utf8 => 1,
            Dtype::I32 | Dtype::U32 | Dtype::F32 => 4,
            Dtype::I64 | Dtype::U64 | Dtype::F64 => 8,
        }
    }

    /// Name used in the JSON header.
    pub const fn name(self) -> &'static str {
        match self {
            Dtype::U8 => "u8",
            Dtype::I32 => "i32",
            Dtype::U32 => "u32",
            Dtype::I64 => "i64",
            Dtype::U64 => "u64",
            Dtype::F32 => "f32",
            Dtype::F64 => "f64",
            Dtype::Utf8 => "utf8",
        }
    }
}

mod sealed {
    pub trait Sealed {}
}

/// A type that can be stored in a section as it is in memory.
pub trait Element: Pod + sealed::Sealed {
    const DTYPE: Dtype;
}

macro_rules! impl_element {
    ($($t:ty => $d:ident),*) => {$(
        impl sealed::Sealed for $t {}
        impl Element for $t {
            const DTYPE: Dtype = Dtype::$d;
        }
    )*};
}
impl_element!(u8 => U8, i32 => I32, u32 => U32, i64 => I64, u64 => U64, f32 => F32, f64 => F64);

/// Directory entry of one section.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectionInfo {
    pub name: String,
    pub dtype: Dtype,
    /// Number of elements.
    pub count: u64,
    /// Position of the first byte in the file.
    pub offset: u64,
    /// Length in bytes: `count` times the element size.
    pub bytes: u64,
    /// CRC-32 (IEEE) of the section's bytes.
    pub crc32: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Header {
    format: String,
    version: u32,
    step: u64,
    /// For people reading the header; `time_bits` is the value that is restored.
    time: f64,
    time_bits: u64,
    created_unix: u64,
    /// Position of the file in the order in which its store wrote its checkpoints,
    /// from 1. 0 in files written without a store or before the number existed.
    #[serde(default)]
    sequence: u64,
    meta: serde_json::Value,
    sections: Vec<SectionInfo>,
}

/// Errors from writing, reading and managing checkpoints.
#[derive(Debug, Error)]
pub enum CheckpointError {
    #[error("{}: {source}", path.display())]
    Io { path: PathBuf, source: io::Error },
    #[error("{} is not a checkpoint file (wrong magic bytes)", path.display())]
    NotACheckpoint { path: PathBuf },
    #[error("{}: container version {found} is not supported (this build reads version {FORMAT_VERSION})", path.display())]
    UnsupportedVersion { path: PathBuf, found: u32 },
    #[error("{} was never completed: its header is empty", path.display())]
    Incomplete { path: PathBuf },
    #[error("{} is truncated or damaged: its header says {expected} bytes, the file has {actual}", path.display())]
    Truncated {
        path: PathBuf,
        expected: u64,
        actual: u64,
    },
    #[error("{}: header checksum mismatch (stored {expected:#010x}, computed {actual:#010x})", path.display())]
    HeaderChecksum {
        path: PathBuf,
        expected: u32,
        actual: u32,
    },
    #[error("{}: invalid header: {reason}", path.display())]
    HeaderFormat { path: PathBuf, reason: String },
    #[error("no section named `{name}`")]
    NoSuchSection { name: String },
    #[error("section `{name}` holds {stored}, not {requested}", stored = stored.name(), requested = requested.name())]
    TypeMismatch {
        name: String,
        stored: Dtype,
        requested: Dtype,
    },
    #[error("section `{name}` holds {stored} elements, the buffer has room for {requested}")]
    LengthMismatch {
        name: String,
        stored: u64,
        requested: u64,
    },
    #[error(
        "section `{name}` is damaged: checksum mismatch (stored {expected:#010x}, computed {actual:#010x})"
    )]
    Checksum {
        name: String,
        expected: u32,
        actual: u32,
    },
    #[error("section name `{0}` is not allowed: use 1 to 64 letters, digits, `_`, `-`, `.` or `/`")]
    BadName(String),
    #[error("section `{0}` is written twice")]
    DuplicateSection(String),
    #[error("more than {0} sections; raise the limit when creating the writer")]
    TooManySections(usize),
    #[error("section `{name}` was declared with {expected} bytes but {written} were written")]
    SectionSize {
        name: String,
        expected: u64,
        written: u64,
    },
    #[error(
        "section `{name}` received {written} bytes, which is not a whole number of {size}-byte elements"
    )]
    PartialElement {
        name: String,
        written: u64,
        size: u64,
    },
    #[error("the simulated time {0} is not a finite number")]
    BadTime(f64),
    #[error("cannot encode the header: {0}")]
    Encode(String),
}

fn io_error(path: &Path) -> impl Fn(io::Error) -> CheckpointError + '_ {
    move |source| CheckpointError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn align_up(value: u64, align: u64) -> u64 {
    value.div_ceil(align) * align
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_NAME
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/'))
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// What a finished checkpoint is.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointInfo {
    pub path: PathBuf,
    pub step: u64,
    pub time: f64,
    /// Size of the file in bytes.
    pub bytes: u64,
}

/// Writes one checkpoint file.
///
/// Sections are added one after another with [`CheckpointWriter::write`] or, for data
/// that arrives in pieces, [`CheckpointWriter::begin`]. Nothing appears under the final
/// name until [`CheckpointWriter::finish`] has flushed the file; dropping the writer
/// removes the temporary file.
#[derive(Debug)]
pub struct CheckpointWriter {
    file: AtomicFile,
    path: PathBuf,
    header: Header,
    capacity: u64,
    position: u64,
    max_sections: usize,
    /// Name, declared bytes and written bytes of a section that was not completed.
    poisoned: Option<(String, u64, u64)>,
}

impl CheckpointWriter {
    /// Starts a checkpoint that will be named `path`. `step` and `time` identify the
    /// state; `meta` is any JSON the solver wants back on restart.
    pub fn create(
        path: &Path,
        step: u64,
        time: f64,
        meta: serde_json::Value,
    ) -> Result<Self, CheckpointError> {
        Self::create_with(path, step, time, meta, DEFAULT_MAX_SECTIONS)
    }

    /// Like [`CheckpointWriter::create`] with room in the header for `max_sections`
    /// sections.
    pub fn create_with(
        path: &Path,
        step: u64,
        time: f64,
        meta: serde_json::Value,
        max_sections: usize,
    ) -> Result<Self, CheckpointError> {
        Self::create_numbered(path, step, time, meta, max_sections, 0)
    }

    /// Like [`CheckpointWriter::create_with`] for the file a store writes as its
    /// `sequence`-th.
    fn create_numbered(
        path: &Path,
        step: u64,
        time: f64,
        meta: serde_json::Value,
        max_sections: usize,
        sequence: u64,
    ) -> Result<Self, CheckpointError> {
        if !time.is_finite() {
            return Err(CheckpointError::BadTime(time));
        }
        let header = Header {
            format: FORMAT_NAME.to_string(),
            version: FORMAT_VERSION,
            step,
            time,
            time_bits: time.to_bits(),
            created_unix: now_unix(),
            sequence,
            meta,
            sections: Vec::new(),
        };
        let fixed = serde_json::to_vec(&header)
            .map_err(|e| CheckpointError::Encode(e.to_string()))?
            .len() as u64;
        let need = fixed + 64 + max_sections as u64 * ENTRY_RESERVE;
        let data_start = align_up(PREAMBLE_LEN + need, SECTION_ALIGN);
        let capacity = data_start - PREAMBLE_LEN;
        if capacity > u64::from(u32::MAX) {
            return Err(CheckpointError::Encode(
                "the metadata does not fit in the header region".to_string(),
            ));
        }

        let mut file = AtomicFile::create(path).map_err(io_error(path))?;
        // A preamble with header length 0 marks the file as incomplete.
        let mut start = Vec::with_capacity(data_start as usize);
        start.extend_from_slice(&preamble(capacity as u32, 0, 0, 0));
        start.resize(data_start as usize, b' ');
        file.file().write_all(&start).map_err(io_error(path))?;

        Ok(Self {
            file,
            path: path.to_path_buf(),
            header,
            capacity,
            position: data_start,
            max_sections,
            poisoned: None,
        })
    }

    /// Final path of the checkpoint.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Fails once a section has been left incomplete: the file cannot be finished.
    fn check_poisoned(&self) -> Result<(), CheckpointError> {
        match &self.poisoned {
            Some((name, expected, written)) => Err(CheckpointError::SectionSize {
                name: name.clone(),
                expected: *expected,
                written: *written,
            }),
            None => Ok(()),
        }
    }

    /// Starts a section of `count` elements whose data is handed over in pieces. The
    /// returned writer must receive exactly `count` elements and be finished.
    pub fn begin(
        &mut self,
        name: &str,
        dtype: Dtype,
        count: u64,
    ) -> Result<SectionWriter<'_>, CheckpointError> {
        self.open_section(name, dtype, Some(count))
    }

    /// Starts a section whose length is what it receives before it is finished (a whole
    /// number of elements), for data whose length is known only at its end.
    pub fn begin_stream(
        &mut self,
        name: &str,
        dtype: Dtype,
    ) -> Result<SectionWriter<'_>, CheckpointError> {
        self.open_section(name, dtype, None)
    }

    fn open_section(
        &mut self,
        name: &str,
        dtype: Dtype,
        count: Option<u64>,
    ) -> Result<SectionWriter<'_>, CheckpointError> {
        self.check_poisoned()?;
        if !valid_name(name) {
            return Err(CheckpointError::BadName(name.to_string()));
        }
        if self.header.sections.iter().any(|s| s.name == name) {
            return Err(CheckpointError::DuplicateSection(name.to_string()));
        }
        if self.header.sections.len() >= self.max_sections {
            return Err(CheckpointError::TooManySections(self.max_sections));
        }
        let offset = align_up(self.position, SECTION_ALIGN);
        let padding = vec![0u8; (offset - self.position) as usize];
        self.file
            .file()
            .write_all(&padding)
            .map_err(io_error(&self.path))?;
        self.position = offset;
        let declared = count.map(|count| count * dtype.size());
        Ok(SectionWriter {
            info: SectionInfo {
                name: name.to_string(),
                dtype,
                count: count.unwrap_or(0),
                offset,
                bytes: declared.unwrap_or(0),
                crc32: 0,
            },
            declared,
            hasher: crc32fast::Hasher::new(),
            written: 0,
            finished: false,
            writer: self,
        })
    }

    /// Writes a whole buffer as one section.
    pub fn write<T: Element>(&mut self, name: &str, data: &[T]) -> Result<(), CheckpointError> {
        let mut section = self.begin(name, T::DTYPE, data.len() as u64)?;
        section.write_bytes(bytemuck::cast_slice(data))?;
        section.finish()
    }

    /// Writes text (for example the configuration) as one section.
    pub fn write_text(&mut self, name: &str, text: &str) -> Result<(), CheckpointError> {
        let mut section = self.begin(name, Dtype::Utf8, text.len() as u64)?;
        section.write_bytes(text.as_bytes())?;
        section.finish()
    }

    /// Completes the file: writes the header, flushes everything to the device and
    /// renames the file to its final name.
    pub fn finish(mut self) -> Result<CheckpointInfo, CheckpointError> {
        self.check_poisoned()?;
        let json =
            serde_json::to_vec(&self.header).map_err(|e| CheckpointError::Encode(e.to_string()))?;
        if json.len() as u64 > self.capacity {
            return Err(CheckpointError::Encode(format!(
                "the header needs {} bytes but {} were reserved",
                json.len(),
                self.capacity
            )));
        }
        let crc = crc32fast::hash(&json);
        let path = self.path.clone();
        let file = self.file.file();
        file.seek(SeekFrom::Start(0)).map_err(io_error(&path))?;
        file.write_all(&preamble(
            self.capacity as u32,
            json.len() as u64,
            crc,
            self.position,
        ))
        .map_err(io_error(&path))?;
        file.write_all(&json).map_err(io_error(&path))?;
        self.file.commit(true).map_err(io_error(&path))?;
        Ok(CheckpointInfo {
            path,
            step: self.header.step,
            time: self.header.time,
            bytes: self.position,
        })
    }

    /// Stops writing and leaves the unfinished file under its temporary name, which is
    /// what a crash before the rename leaves behind. For tests of crash recovery.
    #[doc(hidden)]
    pub fn simulate_crash(self) {
        self.file.abandon();
    }
}

fn preamble(capacity: u32, header_len: u64, header_crc: u32, file_len: u64) -> [u8; 40] {
    let mut bytes = [0u8; PREAMBLE_LEN as usize];
    bytes[0..8].copy_from_slice(&MAGIC);
    bytes[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    bytes[12..16].copy_from_slice(&capacity.to_le_bytes());
    bytes[16..24].copy_from_slice(&header_len.to_le_bytes());
    bytes[24..28].copy_from_slice(&header_crc.to_le_bytes());
    bytes[32..40].copy_from_slice(&file_len.to_le_bytes());
    bytes
}

/// Receives the data of one section in pieces.
///
/// A section that is dropped before [`SectionWriter::finish`] makes the whole checkpoint
/// fail when it is finished.
#[derive(Debug)]
pub struct SectionWriter<'a> {
    writer: &'a mut CheckpointWriter,
    info: SectionInfo,
    /// The byte length declared at the start; `None` for a section of open length.
    declared: Option<u64>,
    hasher: crc32fast::Hasher,
    written: u64,
    finished: bool,
}

impl SectionWriter<'_> {
    /// Appends raw bytes.
    pub fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), CheckpointError> {
        if let Some(declared) = self.declared
            && self.written + bytes.len() as u64 > declared
        {
            return Err(CheckpointError::SectionSize {
                name: self.info.name.clone(),
                expected: declared,
                written: self.written + bytes.len() as u64,
            });
        }
        for chunk in bytes.chunks(CHUNK) {
            self.hasher.update(chunk);
            self.writer
                .file
                .file()
                .write_all(chunk)
                .map_err(io_error(&self.writer.path))?;
        }
        self.written += bytes.len() as u64;
        Ok(())
    }

    /// Appends elements; their type must be the one the section was started with.
    pub fn write<T: Element>(&mut self, data: &[T]) -> Result<(), CheckpointError> {
        if T::DTYPE != self.info.dtype {
            return Err(CheckpointError::TypeMismatch {
                name: self.info.name.clone(),
                stored: self.info.dtype,
                requested: T::DTYPE,
            });
        }
        self.write_bytes(bytemuck::cast_slice(data))
    }

    /// Bytes still expected; `u64::MAX` for a section of open length.
    pub fn remaining(&self) -> u64 {
        self.declared
            .map_or(u64::MAX, |declared| declared - self.written)
    }

    /// Bytes received so far.
    pub fn written(&self) -> u64 {
        self.written
    }

    /// Closes the section after all of its data has been written.
    pub fn finish(mut self) -> Result<(), CheckpointError> {
        match self.declared {
            // Dropping `self` poisons the checkpoint with the same error.
            Some(declared) if self.written != declared => return Err(self.size_error()),
            Some(_) => {}
            None => {
                let size = self.info.dtype.size();
                if !self.written.is_multiple_of(size) {
                    return Err(CheckpointError::PartialElement {
                        name: self.info.name.clone(),
                        written: self.written,
                        size,
                    });
                }
                self.info.bytes = self.written;
                self.info.count = self.written / size;
            }
        }
        self.finished = true;
        self.info.crc32 = self.hasher.clone().finalize();
        self.writer.position += self.info.bytes;
        self.writer.header.sections.push(self.info.clone());
        Ok(())
    }

    fn size_error(&self) -> CheckpointError {
        CheckpointError::SectionSize {
            name: self.info.name.clone(),
            expected: self.declared.unwrap_or(self.written),
            written: self.written,
        }
    }
}

/// An encoder writes into a section; the errors of the container arrive as
/// [`io::ErrorKind::Other`] with the [`CheckpointError`] inside.
impl Write for SectionWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.write_bytes(bytes).map_err(io::Error::other)?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for SectionWriter<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let expected = self.declared.unwrap_or(self.written);
            self.writer.poisoned = Some((self.info.name.clone(), expected, self.written));
        }
    }
}

/// Reads one checkpoint file.
///
/// Opening checks the container (magic, version, length, header checksum, section
/// table). The data of a section is checked against its checksum when it is read.
#[derive(Debug)]
pub struct CheckpointReader {
    file: File,
    path: PathBuf,
    header: Header,
    bytes: u64,
}

impl CheckpointReader {
    /// Opens `path` and validates the container.
    pub fn open(path: &Path) -> Result<Self, CheckpointError> {
        let err = io_error(path);
        let mut file = File::open(path).map_err(&err)?;
        let actual = file.metadata().map_err(&err)?.len();
        let mut start = [0u8; PREAMBLE_LEN as usize];
        if actual < PREAMBLE_LEN {
            return Err(CheckpointError::NotACheckpoint {
                path: path.to_path_buf(),
            });
        }
        file.read_exact(&mut start).map_err(&err)?;
        if start[0..8] != MAGIC {
            return Err(CheckpointError::NotACheckpoint {
                path: path.to_path_buf(),
            });
        }
        let u32_at =
            |i: usize| u32::from_le_bytes([start[i], start[i + 1], start[i + 2], start[i + 3]]);
        let u64_at = |i: usize| {
            let mut b = [0u8; 8];
            b.copy_from_slice(&start[i..i + 8]);
            u64::from_le_bytes(b)
        };
        let version = u32_at(8);
        if version != FORMAT_VERSION {
            return Err(CheckpointError::UnsupportedVersion {
                path: path.to_path_buf(),
                found: version,
            });
        }
        let capacity = u64::from(u32_at(12));
        let header_len = u64_at(16);
        let header_crc = u32_at(24);
        let expected = u64_at(32);
        if header_len == 0 {
            return Err(CheckpointError::Incomplete {
                path: path.to_path_buf(),
            });
        }
        let bad = |reason: String| CheckpointError::HeaderFormat {
            path: path.to_path_buf(),
            reason,
        };
        if header_len > capacity || PREAMBLE_LEN + capacity > expected {
            return Err(bad(format!(
                "header length {header_len}, capacity {capacity} and file length {expected} do not fit together"
            )));
        }
        if actual != expected {
            return Err(CheckpointError::Truncated {
                path: path.to_path_buf(),
                expected,
                actual,
            });
        }
        let mut json = vec![0u8; header_len as usize];
        file.read_exact(&mut json).map_err(&err)?;
        let computed = crc32fast::hash(&json);
        if computed != header_crc {
            return Err(CheckpointError::HeaderChecksum {
                path: path.to_path_buf(),
                expected: header_crc,
                actual: computed,
            });
        }
        let header: Header = serde_json::from_slice(&json).map_err(|e| bad(e.to_string()))?;
        if header.format != FORMAT_NAME {
            return Err(bad(format!("format is `{}`", header.format)));
        }
        let data_start = PREAMBLE_LEN + capacity;
        for (i, s) in header.sections.iter().enumerate() {
            let fits = s.offset >= data_start
                && s.offset % SECTION_ALIGN == 0
                && s.count.checked_mul(s.dtype.size()) == Some(s.bytes)
                && s.offset
                    .checked_add(s.bytes)
                    .is_some_and(|end| end <= expected);
            if !fits || !valid_name(&s.name) {
                return Err(bad(format!(
                    "section {i} (`{}`) has an invalid entry",
                    s.name
                )));
            }
            if header.sections[..i].iter().any(|o| o.name == s.name) {
                return Err(bad(format!("section `{}` is listed twice", s.name)));
            }
        }
        Ok(Self {
            file,
            path: path.to_path_buf(),
            header,
            bytes: actual,
        })
    }

    /// Path of the file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Step number of the stored state.
    pub fn step(&self) -> u64 {
        self.header.step
    }

    /// Simulated time of the stored state, bit for bit as it was written.
    pub fn time(&self) -> f64 {
        f64::from_bits(self.header.time_bits)
    }

    /// Metadata given when the checkpoint was written.
    pub fn meta(&self) -> &serde_json::Value {
        &self.header.meta
    }

    /// Seconds since 1970 at which the checkpoint was started.
    pub fn created_unix(&self) -> u64 {
        self.header.created_unix
    }

    /// Position of the file in the order in which its [`CheckpointStore`] wrote its
    /// checkpoints, from 1; a larger number is a later write. 0 for a file that was
    /// written without a store.
    pub fn sequence(&self) -> u64 {
        self.header.sequence
    }

    /// Path, step, time and size.
    pub fn info(&self) -> CheckpointInfo {
        CheckpointInfo {
            path: self.path.clone(),
            step: self.step(),
            time: self.time(),
            bytes: self.bytes,
        }
    }

    /// The section table in file order.
    pub fn sections(&self) -> &[SectionInfo] {
        &self.header.sections
    }

    /// Entry of the section `name`.
    pub fn section(&self, name: &str) -> Result<&SectionInfo, CheckpointError> {
        self.header
            .sections
            .iter()
            .find(|s| s.name == name)
            .ok_or_else(|| CheckpointError::NoSuchSection {
                name: name.to_string(),
            })
    }

    /// True when a section `name` exists.
    pub fn has_section(&self, name: &str) -> bool {
        self.header.sections.iter().any(|s| s.name == name)
    }

    /// Opens a section for reading in pieces; see [`SectionReader`].
    pub fn stream(&mut self, name: &str) -> Result<SectionReader<'_>, CheckpointError> {
        let info = self.section(name)?.clone();
        self.file
            .seek(SeekFrom::Start(info.offset))
            .map_err(io_error(&self.path))?;
        Ok(SectionReader {
            remaining: info.bytes,
            info,
            hasher: crc32fast::Hasher::new(),
            file: &mut self.file,
            path: &self.path,
        })
    }

    fn read_bytes_into(&mut self, name: &str, out: &mut [u8]) -> Result<(), CheckpointError> {
        let mut section = self.stream(name)?;
        for chunk in out.chunks_mut(CHUNK) {
            section.read_chunk(chunk)?;
        }
        section.finish()
    }

    /// Reads a section straight into `out` and verifies its checksum. On a checksum
    /// error `out` holds the damaged data and must not be used.
    pub fn read_into<T: Element>(
        &mut self,
        name: &str,
        out: &mut [T],
    ) -> Result<(), CheckpointError> {
        let info = self.section(name)?;
        if info.dtype != T::DTYPE {
            return Err(CheckpointError::TypeMismatch {
                name: name.to_string(),
                stored: info.dtype,
                requested: T::DTYPE,
            });
        }
        if info.count != out.len() as u64 {
            return Err(CheckpointError::LengthMismatch {
                name: name.to_string(),
                stored: info.count,
                requested: out.len() as u64,
            });
        }
        self.read_bytes_into(name, bytemuck::cast_slice_mut(out))
    }

    /// Reads a section into a new vector.
    pub fn read_vec<T: Element>(&mut self, name: &str) -> Result<Vec<T>, CheckpointError> {
        let count = self.section(name)?.count;
        let mut out = vec![T::zeroed(); count as usize];
        self.read_into(name, &mut out)?;
        Ok(out)
    }

    /// Reads a text section.
    pub fn read_text(&mut self, name: &str) -> Result<String, CheckpointError> {
        let info = self.section(name)?.clone();
        if info.dtype != Dtype::Utf8 {
            return Err(CheckpointError::TypeMismatch {
                name: name.to_string(),
                stored: info.dtype,
                requested: Dtype::Utf8,
            });
        }
        let mut bytes = vec![0u8; info.bytes as usize];
        self.read_bytes_into(name, &mut bytes)?;
        String::from_utf8(bytes).map_err(|e| CheckpointError::HeaderFormat {
            path: self.path.clone(),
            reason: format!("section `{name}` is not valid UTF-8: {e}"),
        })
    }

    /// Reads every section once and checks all checksums, using a fixed-size buffer.
    pub fn verify(&mut self) -> Result<(), CheckpointError> {
        let names: Vec<String> = self
            .header
            .sections
            .iter()
            .map(|s| s.name.clone())
            .collect();
        let mut buffer = vec![0u8; CHUNK.min(1 << 20)];
        for name in names {
            let mut section = self.stream(&name)?;
            while section.remaining() > 0 {
                let n = (section.remaining() as usize).min(buffer.len());
                section.read_chunk(&mut buffer[..n])?;
            }
            section.finish()?;
        }
        Ok(())
    }
}

/// Reads the data of one section in pieces of the caller's choosing, for example to
/// upload a buffer to a GPU chunk by chunk.
#[derive(Debug)]
pub struct SectionReader<'a> {
    file: &'a mut File,
    path: &'a Path,
    info: SectionInfo,
    hasher: crc32fast::Hasher,
    remaining: u64,
}

impl SectionReader<'_> {
    /// Entry of the section being read.
    pub fn info(&self) -> &SectionInfo {
        &self.info
    }

    /// Bytes not read yet.
    pub fn remaining(&self) -> u64 {
        self.remaining
    }

    /// Fills `out` with the next bytes of the section.
    pub fn read_chunk(&mut self, out: &mut [u8]) -> Result<(), CheckpointError> {
        if out.len() as u64 > self.remaining {
            return Err(CheckpointError::LengthMismatch {
                name: self.info.name.clone(),
                stored: self.info.bytes,
                requested: self.info.bytes - self.remaining + out.len() as u64,
            });
        }
        self.file.read_exact(out).map_err(io_error(self.path))?;
        self.hasher.update(out);
        self.remaining -= out.len() as u64;
        Ok(())
    }

    /// Fills `out` with the next elements of the section.
    pub fn read<T: Element>(&mut self, out: &mut [T]) -> Result<(), CheckpointError> {
        if T::DTYPE != self.info.dtype {
            return Err(CheckpointError::TypeMismatch {
                name: self.info.name.clone(),
                stored: self.info.dtype,
                requested: T::DTYPE,
            });
        }
        self.read_chunk(bytemuck::cast_slice_mut(out))
    }

    /// Checks the checksum after the whole section has been read.
    pub fn finish(self) -> Result<(), CheckpointError> {
        self.check()
    }

    fn check(&self) -> Result<(), CheckpointError> {
        if self.remaining != 0 {
            return Err(CheckpointError::LengthMismatch {
                name: self.info.name.clone(),
                stored: self.info.bytes,
                requested: self.info.bytes - self.remaining,
            });
        }
        let actual = self.hasher.clone().finalize();
        if actual != self.info.crc32 {
            return Err(CheckpointError::Checksum {
                name: self.info.name.clone(),
                expected: self.info.crc32,
                actual,
            });
        }
        Ok(())
    }
}

/// A decoder reads from a section: the bytes of the section and then the end, where the
/// checksum is checked (a mismatch is an [`io::ErrorKind::InvalidData`] error with the
/// [`CheckpointError`] inside). Reading past the end gives the end again;
/// [`SectionReader::finish`] stays the way to close the section.
impl Read for SectionReader<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let n = (self.remaining.min(out.len() as u64)) as usize;
        if n == 0 {
            if !out.is_empty() {
                self.check()
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            }
            return Ok(0);
        }
        self.read_chunk(&mut out[..n]).map_err(io::Error::other)?;
        Ok(n)
    }
}

/// Content of the pointer file `latest.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pointer {
    /// File name of the newest checkpoint, relative to the checkpoint directory.
    pub file: String,
    pub step: u64,
    pub time: f64,
    pub bytes: u64,
    /// Seconds since 1970 at which the checkpoint was completed.
    pub written_unix: u64,
    /// Sequence number of the checkpoint (see [`CheckpointReader::sequence`]).
    #[serde(default)]
    pub sequence: u64,
}

/// A directory of checkpoints `chk_<step>.chk` with a pointer file and rotation.
///
/// "Newest" means written last, whatever the step numbers are: every file carries the
/// sequence number the store gave it, and [`CheckpointStore::latest`],
/// [`CheckpointStore::valid`] and the rotation go by that number. Files without one
/// (written by [`CheckpointWriter::create`], or before the number existed) count as
/// older than all numbered files and are ordered by step among themselves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointStore {
    dir: PathBuf,
}

/// A checkpoint of a store whose container is valid, with its place in the write order.
struct Written {
    sequence: u64,
    info: CheckpointInfo,
}

impl CheckpointStore {
    /// A store in `dir`. The directory is created when the first checkpoint is begun.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    /// The checkpoint directory.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// File of the checkpoint at `step`: `chk_<step, ten digits>.chk`.
    pub fn path_for(&self, step: u64) -> PathBuf {
        self.dir.join(format!("chk_{step:010}.{EXTENSION}"))
    }

    /// Path of the pointer file.
    pub fn pointer_path(&self) -> PathBuf {
        self.dir.join(POINTER_FILE)
    }

    /// Step number in a checkpoint file name.
    fn step_of(path: &Path) -> Option<u64> {
        if path.extension()?.to_str()? != EXTENSION {
            return None;
        }
        path.file_stem()?
            .to_str()?
            .strip_prefix("chk_")?
            .parse()
            .ok()
    }

    /// Starts the checkpoint for `step`. Temporary files left by a crashed run are
    /// removed first.
    pub fn begin(
        &self,
        step: u64,
        time: f64,
        meta: serde_json::Value,
    ) -> Result<CheckpointWriter, CheckpointError> {
        fs::create_dir_all(&self.dir).map_err(io_error(&self.dir))?;
        for (_, path) in self.list()? {
            let _ = fs::remove_file(temp_path(&path));
        }
        if let Ok(entries) = fs::read_dir(&self.dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path
                    .to_string_lossy()
                    .ends_with(&format!(".{EXTENSION}.tmp"))
                {
                    let _ = fs::remove_file(path);
                }
            }
        }
        // One more than every number in use, so the new file is the newest. The pointer
        // file is looked at too, in case no numbered file is left to read.
        let newest = self
            .written()?
            .last()
            .map_or(0, |written| written.sequence)
            .max(self.pointer().map_or(0, |pointer| pointer.sequence));
        CheckpointWriter::create_numbered(
            &self.path_for(step),
            step,
            time,
            meta,
            DEFAULT_MAX_SECTIONS,
            newest.saturating_add(1),
        )
    }

    /// The checkpoints whose container is valid, in the order they were written:
    /// by sequence number, and by step among files with the same number.
    fn written(&self) -> Result<Vec<Written>, CheckpointError> {
        let mut found = Vec::new();
        for (_, path) in self.list()? {
            if let Ok(reader) = CheckpointReader::open(&path) {
                found.push(Written {
                    sequence: reader.sequence(),
                    info: reader.info(),
                });
            }
        }
        found.sort_by_key(|written| (written.sequence, written.info.step));
        Ok(found)
    }

    /// Finishes `writer`, points `latest.json` at the new file and deletes all but the
    /// `keep` checkpoints written last, of which the new file is one. Older files are
    /// removed only after the new one is safely in place.
    pub fn commit(
        &self,
        writer: CheckpointWriter,
        keep: usize,
    ) -> Result<CheckpointInfo, CheckpointError> {
        let sequence = writer.header.sequence;
        let info = writer.finish()?;
        let pointer = Pointer {
            file: info
                .path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            step: info.step,
            time: info.time,
            bytes: info.bytes,
            written_unix: now_unix(),
            sequence,
        };
        let mut json = serde_json::to_vec_pretty(&pointer)
            .map_err(|e| CheckpointError::Encode(e.to_string()))?;
        json.push(b'\n');
        let pointer_path = self.pointer_path();
        write_atomic(&pointer_path, &json, true).map_err(io_error(&pointer_path))?;
        self.rotate(keep)?;
        Ok(info)
    }

    /// Checkpoint files in the directory with the step in their names, lowest step
    /// first, valid or not. A missing directory is empty. The order says nothing about
    /// which file is the newest: see [`CheckpointStore::valid`].
    pub fn list(&self) -> Result<Vec<(u64, PathBuf)>, CheckpointError> {
        let entries = match fs::read_dir(&self.dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(io_error(&self.dir)(e)),
        };
        let mut found = Vec::new();
        for entry in entries {
            let path = entry.map_err(io_error(&self.dir))?.path();
            if let Some(step) = Self::step_of(&path) {
                found.push((step, path));
            }
        }
        found.sort();
        Ok(found)
    }

    /// The pointer file's content, if there is a readable one.
    pub fn pointer(&self) -> Option<Pointer> {
        let text = fs::read(self.pointer_path()).ok()?;
        serde_json::from_slice(&text).ok()
    }

    /// The checkpoints whose container is valid, the one written last first.
    ///
    /// "Valid" means that the file is complete and its header matches its checksum; the
    /// data of a section is checked when it is read. A solver that meets a checksum
    /// error while restoring from the first entry goes on to the next.
    pub fn valid(&self) -> Result<Vec<CheckpointInfo>, CheckpointError> {
        let written = self.written()?;
        Ok(written.into_iter().rev().map(|w| w.info).collect())
    }

    /// The valid checkpoint that was written last, or `None` when there is none. Its
    /// step may be lower than that of another file in the directory: a run that was
    /// started again from an earlier step has written it since.
    ///
    /// The directory is the authority: a file that was renamed into place just before a
    /// crash is found even though `latest.json` still names its predecessor, and a
    /// damaged newest file is skipped in favour of the valid one written before it.
    pub fn latest(&self) -> Result<Option<CheckpointInfo>, CheckpointError> {
        Ok(self.written()?.pop().map(|written| written.info))
    }

    /// Deletes all but the `keep` valid checkpoints that were written last (at least
    /// one is always kept) and returns the files that were removed. A file whose
    /// container is damaged is neither counted nor removed: it stays for inspection.
    pub fn rotate(&self, keep: usize) -> Result<Vec<PathBuf>, CheckpointError> {
        let written = self.written()?;
        let surplus = written.len().saturating_sub(keep.max(1));
        let mut removed = Vec::new();
        for old in written.into_iter().take(surplus) {
            // A file another program holds open stays; the next rotation tries again.
            if fs::remove_file(&old.info.path).is_ok() {
                removed.push(old.info.path);
            }
        }
        Ok(removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preamble_layout() {
        let p = preamble(4056, 300, 0xdead_beef, 123_456);
        assert_eq!(&p[0..8], b"LBMCHKPT");
        assert_eq!(p[8..12], 1u32.to_le_bytes());
        assert_eq!(p[12..16], 4056u32.to_le_bytes());
        assert_eq!(p[16..24], 300u64.to_le_bytes());
        assert_eq!(p[24..28], 0xdead_beefu32.to_le_bytes());
        assert_eq!(p[28..32], [0; 4]);
        assert_eq!(p[32..40], 123_456u64.to_le_bytes());
    }

    #[test]
    fn names_and_alignment() {
        assert!(valid_name("level0/f"));
        assert!(valid_name("config.toml"));
        assert!(!valid_name(""));
        assert!(!valid_name("a b"));
        assert!(!valid_name(&"x".repeat(65)));
        assert_eq!(align_up(0, 4096), 0);
        assert_eq!(align_up(1, 4096), 4096);
        assert_eq!(align_up(4096, 4096), 4096);
        assert_eq!(align_up(4097, 4096), 8192);
    }

    #[test]
    fn a_full_section_entry_fits_its_reserved_space() {
        let entry = SectionInfo {
            name: "x".repeat(MAX_NAME),
            dtype: Dtype::Utf8,
            count: u64::MAX,
            offset: u64::MAX,
            bytes: u64::MAX,
            crc32: u32::MAX,
        };
        let json = serde_json::to_vec(&entry).unwrap();
        assert!(
            (json.len() as u64) < ENTRY_RESERVE,
            "entry needs {} bytes, reserve is {ENTRY_RESERVE}",
            json.len()
        );
    }

    #[test]
    fn file_names_carry_the_step() {
        let store = CheckpointStore::new("dir");
        let path = store.path_for(1200);
        assert_eq!(path, Path::new("dir").join("chk_0000001200.chk"));
        assert_eq!(CheckpointStore::step_of(&path), Some(1200));
        assert_eq!(
            CheckpointStore::step_of(Path::new("dir/chk_12.chk.tmp")),
            None
        );
        assert_eq!(CheckpointStore::step_of(Path::new("dir/other.chk")), None);
        assert_eq!(CheckpointStore::step_of(Path::new("dir/latest.json")), None);
    }

    /// Headers and pointer files written before the sequence number existed still read.
    #[test]
    fn a_header_without_a_sequence_number_reads_as_zero() {
        let old = r#"{"format":"lbm-checkpoint","version":1,"step":7,"time":0.5,
            "time_bits":4602678819172646912,"created_unix":1,"meta":null,"sections":[]}"#;
        let header: Header = serde_json::from_str(old).unwrap();
        assert_eq!((header.step, header.sequence), (7, 0));
        let old = r#"{"file":"chk_0000000007.chk","step":7,"time":0.5,"bytes":4096,
            "written_unix":1}"#;
        let pointer: Pointer = serde_json::from_str(old).unwrap();
        assert_eq!((pointer.step, pointer.sequence), (7, 0));
    }

    #[test]
    fn dtype_names_match_serde() {
        for dtype in [
            Dtype::U8,
            Dtype::I32,
            Dtype::U32,
            Dtype::I64,
            Dtype::U64,
            Dtype::F32,
            Dtype::F64,
            Dtype::Utf8,
        ] {
            assert_eq!(
                serde_json::to_string(&dtype).unwrap(),
                format!("\"{}\"", dtype.name())
            );
        }
    }
}
