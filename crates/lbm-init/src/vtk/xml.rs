//! VTK XML unstructured grids (`.vtu`).

use std::borrow::Cow;

use flate2::{Decompress, FlushDecompress, Status};
use rayon::prelude::*;

use super::{Mesh, Scalar};
use crate::error::InitError;
use crate::points::Column;

/// Inflated size accepted per compressed byte; zlib cannot exceed about 1030.
const MAX_INFLATION: usize = 1100;

fn format_error(name: &str, reason: impl Into<String>) -> InitError {
    InitError::Format {
        path: name.to_string(),
        reason: reason.into(),
    }
}

fn unsupported(name: &str, reason: impl Into<String>) -> InitError {
    InitError::Unsupported {
        path: name.to_string(),
        reason: reason.into(),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TagKind {
    Open,
    Close,
    Empty,
}

struct Tag {
    name: String,
    attributes: Vec<(String, String)>,
    kind: TagKind,
    /// Position of the `<`.
    start: usize,
    /// Position after the `>`.
    end: usize,
}

impl Tag {
    fn attribute(&self, key: &str) -> Option<&str> {
        self.attributes
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

fn find(bytes: &[u8], from: usize, pattern: &[u8]) -> Option<usize> {
    bytes
        .get(from..)?
        .windows(pattern.len())
        .position(|w| w == pattern)
        .map(|p| p + from)
}

fn unescape(value: &str) -> String {
    if !value.contains('&') {
        return value.to_string();
    }
    value
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// The next element tag at or after `pos`; declarations and comments are skipped.
fn next_tag(bytes: &[u8], mut pos: usize, name: &str) -> Result<Option<Tag>, InitError> {
    loop {
        let Some(start) = find(bytes, pos, b"<") else {
            return Ok(None);
        };
        let rest = &bytes[start..];
        if rest.starts_with(b"<?") {
            pos = find(bytes, start, b"?>")
                .ok_or_else(|| format_error(name, "unterminated `<?` declaration"))?
                + 2;
            continue;
        }
        if rest.starts_with(b"<!--") {
            pos = find(bytes, start, b"-->")
                .ok_or_else(|| format_error(name, "unterminated comment"))?
                + 3;
            continue;
        }
        if rest.starts_with(b"<!") {
            pos = find(bytes, start, b">")
                .ok_or_else(|| format_error(name, "unterminated `<!` declaration"))?
                + 1;
            continue;
        }
        // The end of the tag is the first `>` outside a quoted attribute value.
        let mut quote = 0u8;
        let mut end = None;
        for (i, &b) in rest.iter().enumerate().skip(1) {
            if quote != 0 {
                if b == quote {
                    quote = 0;
                }
            } else if b == b'"' || b == b'\'' {
                quote = b;
            } else if b == b'>' {
                end = Some(i);
                break;
            }
        }
        let end = end
            .ok_or_else(|| format_error(name, format!("the tag at byte {start} is not closed")))?;
        let text = std::str::from_utf8(&rest[1..end])
            .map_err(|_| format_error(name, format!("the tag at byte {start} is not text")))?;
        let (text, kind) = if let Some(t) = text.strip_prefix('/') {
            (t, TagKind::Close)
        } else if let Some(t) = text.strip_suffix('/') {
            (t, TagKind::Empty)
        } else {
            (text, TagKind::Open)
        };
        let text = text.trim();
        let split = text.find(char::is_whitespace).unwrap_or(text.len());
        let mut tag = Tag {
            name: text[..split].to_string(),
            attributes: Vec::new(),
            kind,
            start,
            end: start + end + 1,
        };
        let mut left = text[split..].trim_start();
        while !left.is_empty() {
            let bad = || {
                format_error(
                    name,
                    format!("malformed attribute in the tag at byte {start}"),
                )
            };
            let eq = left.find('=').ok_or_else(bad)?;
            let key = left[..eq].trim();
            let value = left[eq + 1..].trim_start();
            let q = value
                .chars()
                .next()
                .filter(|c| *c == '"' || *c == '\'')
                .ok_or_else(bad)?;
            let close = value[1..].find(q).ok_or_else(bad)?;
            tag.attributes
                .push((key.to_string(), unescape(&value[1..1 + close])));
            left = value[close + 2..].trim_start();
        }
        return Ok(Some(tag));
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Section {
    None,
    PointData,
    CellData,
    Points,
    Cells,
    Other,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Encoding {
    Ascii,
    /// Base64 between the tags of the array.
    Inline,
    /// In the appended block of the file.
    Appended,
}

struct Array {
    name: String,
    scalar: Scalar,
    components: usize,
    encoding: Encoding,
    /// Text between the tags of the array.
    content: (usize, usize),
    /// Offset in the appended block.
    offset: usize,
    section: Section,
}

struct Piece {
    points: usize,
    cells: usize,
    arrays: Vec<Array>,
}

/// How binary arrays are laid out, from the attributes of `VTKFile`.
struct Binary {
    big_endian: bool,
    wide_header: bool,
    compressed: bool,
}

/// Bytes of one array: a slice of the raw appended block, or base64 text decoded on
/// demand. Base64 text may be several streams one after the other, each ending in its own
/// padding, as VTK writes the block table of a compressed array.
enum Bytes<'a> {
    Raw(&'a [u8]),
    Base64 { text: &'a [u8], pending: Vec<u8> },
}

fn base64_value(c: u8) -> Option<u8> {
    match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    }
}

impl<'a> Bytes<'a> {
    /// Bytes that may still follow, at most.
    fn remaining(&self) -> usize {
        match self {
            Bytes::Raw(b) => b.len(),
            Bytes::Base64 { text, pending } => pending.len() + text.len() / 4 * 3 + 3,
        }
    }

    fn take(&mut self, n: usize, name: &str) -> Result<Cow<'a, [u8]>, InitError> {
        let short = || format_error(name, "a binary array ends before its declared size");
        match self {
            Bytes::Raw(b) => {
                if b.len() < n {
                    return Err(short());
                }
                let (head, tail) = b.split_at(n);
                *b = tail;
                Ok(Cow::Borrowed(head))
            }
            Bytes::Base64 { text, pending } => {
                let mut out = std::mem::take(pending);
                out.reserve(n.saturating_sub(out.len()) + 3);
                let mut group = [0u8; 4];
                let mut have = 0;
                let mut pad = 0;
                let mut at = 0;
                while out.len() < n {
                    let Some(&c) = text.get(at) else {
                        return Err(short());
                    };
                    at += 1;
                    if c.is_ascii_whitespace() {
                        continue;
                    }
                    if c == b'=' {
                        group[have] = 0;
                        pad += 1;
                    } else if let Some(v) = base64_value(c) {
                        if pad > 0 {
                            return Err(format_error(name, "base64 data continues after padding"));
                        }
                        group[have] = v;
                    } else {
                        return Err(format_error(
                            name,
                            format!("`{}` is not a base64 character", c as char),
                        ));
                    }
                    have += 1;
                    if have == 4 {
                        let v = u32::from(group[0]) << 18
                            | u32::from(group[1]) << 12
                            | u32::from(group[2]) << 6
                            | u32::from(group[3]);
                        let bytes = [(v >> 16) as u8, (v >> 8) as u8, v as u8];
                        if pad > 2 {
                            return Err(format_error(name, "malformed base64 padding"));
                        }
                        out.extend_from_slice(&bytes[..3 - pad]);
                        have = 0;
                        pad = 0;
                    }
                }
                *text = &text[at..];
                *pending = out.split_off(n);
                Ok(Cow::Owned(out))
            }
        }
    }
}

fn word(bytes: &[u8], binary: &Binary) -> u64 {
    if binary.wide_header {
        let a: [u8; 8] = bytes.try_into().expect("eight bytes");
        if binary.big_endian {
            u64::from_be_bytes(a)
        } else {
            u64::from_le_bytes(a)
        }
    } else {
        let a: [u8; 4] = bytes.try_into().expect("four bytes");
        u64::from(if binary.big_endian {
            u32::from_be_bytes(a)
        } else {
            u32::from_le_bytes(a)
        })
    }
}

/// Reads one binary array: the size header, then the data, inflated if compressed.
fn read_binary(
    mut source: Bytes<'_>,
    binary: &Binary,
    scalar: Scalar,
    array: &str,
    name: &str,
) -> Result<Vec<f64>, InitError> {
    let h = if binary.wide_header { 8 } else { 4 };
    let hint = "; a wrong header_type or byte_order gives this error";
    let too_big = |n: u64| {
        format_error(
            name,
            format!("array `{array}` declares {n} bytes in the file, more than are left{hint}"),
        )
    };
    let data: Cow<'_, [u8]> = if !binary.compressed {
        let n = word(&source.take(h, name)?, binary);
        if n > source.remaining() as u64 {
            return Err(too_big(n));
        }
        source.take(n as usize, name)?
    } else {
        let head = source.take(3 * h, name)?;
        let blocks = word(&head[..h], binary);
        let block_size = word(&head[h..2 * h], binary);
        let last_size = word(&head[2 * h..], binary);
        if blocks == 0 {
            Cow::Borrowed(&[][..])
        } else {
            if blocks > (source.remaining() / h) as u64 {
                return Err(too_big(blocks.saturating_mul(h as u64)));
            }
            let table = source.take(blocks as usize * h, name)?;
            let sizes: Vec<usize> = table
                .chunks_exact(h)
                .map(|c| word(c, binary) as usize)
                .collect();
            let packed_len = sizes.iter().fold(0usize, |a, s| a.saturating_add(*s));
            if packed_len > source.remaining() {
                return Err(too_big(packed_len as u64));
            }
            let last = if last_size == 0 {
                block_size
            } else {
                last_size
            };
            let total = (blocks - 1)
                .checked_mul(block_size)
                .and_then(|n| n.checked_add(last))
                .filter(|n| {
                    block_size > 0
                        && last <= block_size
                        && *n / MAX_INFLATION as u64 <= packed_len as u64
                })
                .ok_or_else(|| {
                    format_error(
                        name,
                        format!("array `{array}` has an inconsistent compression header{hint}"),
                    )
                })? as usize;
            let packed = source.take(packed_len, name)?;
            let mut starts = Vec::with_capacity(sizes.len());
            let mut at = 0;
            for s in &sizes {
                starts.push(at);
                at += s;
            }
            let mut out = vec![0u8; total];
            let inflated: Result<(), String> = out
                .par_chunks_mut(block_size as usize)
                .enumerate()
                .try_for_each(|(k, chunk)| {
                    let input = &packed[starts[k]..starts[k] + sizes[k]];
                    let mut z = Decompress::new(true);
                    match z.decompress(input, chunk, FlushDecompress::Finish) {
                        Ok(Status::StreamEnd) if z.total_out() as usize == chunk.len() => Ok(()),
                        Ok(_) => Err(format!(
                            "block {k} inflates to {} bytes, expected {}",
                            z.total_out(),
                            chunk.len()
                        )),
                        Err(e) => Err(format!("block {k}: {e}")),
                    }
                });
            inflated.map_err(|e| format_error(name, format!("array `{array}`: zlib data: {e}")))?;
            Cow::Owned(out)
        }
    };
    if !data.len().is_multiple_of(scalar.size()) {
        return Err(format_error(
            name,
            format!(
                "array `{array}` has {} bytes, not a whole number of {}-byte values",
                data.len(),
                scalar.size()
            ),
        ));
    }
    Ok(scalar.decode(&data, binary.big_endian))
}

/// Values of a text array. `Float32` arrays are read as single precision, so the result is
/// the value a binary file of the same array would hold.
fn parse_ascii(
    text: &[u8],
    scalar: Scalar,
    array: &str,
    name: &str,
) -> Result<Vec<f64>, InitError> {
    let text = std::str::from_utf8(text)
        .map_err(|_| format_error(name, format!("array `{array}` is not text")))?;
    text.split_ascii_whitespace()
        .map(|t| {
            if scalar == Scalar::F32 {
                t.parse::<f32>().map(f64::from).ok()
            } else {
                t.parse::<f64>().ok()
            }
            .ok_or_else(|| format_error(name, format!("array `{array}`: `{t}` is not a number")))
        })
        .collect()
}

fn scalar_of(type_name: &str) -> Option<Scalar> {
    Some(match type_name {
        "Int8" => Scalar::I8,
        "UInt8" => Scalar::U8,
        "Int16" => Scalar::I16,
        "UInt16" => Scalar::U16,
        "Int32" => Scalar::I32,
        "UInt32" => Scalar::U32,
        "Int64" => Scalar::I64,
        "UInt64" => Scalar::U64,
        "Float32" => Scalar::F32,
        "Float64" => Scalar::F64,
        _ => return None,
    })
}

fn count(tag: &Tag, key: &str, name: &str) -> Result<usize, InitError> {
    let value = tag
        .attribute(key)
        .ok_or_else(|| format_error(name, format!("<{}> has no attribute {key}", tag.name)))?;
    value.trim().parse().map_err(|_| {
        format_error(
            name,
            format!("<{}> {key}=\"{value}\" is not a count", tag.name),
        )
    })
}

pub(super) fn parse(bytes: &[u8], name: &str) -> Result<Mesh, InitError> {
    let root = next_tag(bytes, 0, name)?
        .filter(|t| t.name == "VTKFile" && t.kind == TagKind::Open)
        .ok_or_else(|| format_error(name, "the first element is not <VTKFile>"))?;
    let kind = root.attribute("type").unwrap_or("");
    if kind != "UnstructuredGrid" {
        return Err(unsupported(
            name,
            format!("VTK XML data set of type `{kind}`; only UnstructuredGrid is read"),
        ));
    }
    let binary = Binary {
        big_endian: match root.attribute("byte_order") {
            None | Some("LittleEndian") => false,
            Some("BigEndian") => true,
            Some(other) => return Err(format_error(name, format!("byte_order=\"{other}\""))),
        },
        wide_header: match root.attribute("header_type") {
            None | Some("UInt32") => false,
            Some("UInt64") => true,
            Some(other) => return Err(format_error(name, format!("header_type=\"{other}\""))),
        },
        compressed: match root.attribute("compressor") {
            None | Some("") => false,
            Some("vtkZLibDataCompressor") => true,
            Some(other) => {
                return Err(unsupported(
                    name,
                    format!("compressor `{other}`; only vtkZLibDataCompressor is read"),
                ));
            }
        },
    };

    let mut pieces: Vec<Piece> = Vec::new();
    let mut section = Section::None;
    // The appended block: encoded as base64, first byte, one past the last byte.
    let mut appended: Option<(bool, usize, usize)> = None;
    let mut pos = root.end;
    while let Some(tag) = next_tag(bytes, pos, name)? {
        pos = tag.end;
        let closes = tag.kind == TagKind::Close;
        match tag.name.as_str() {
            "Piece" if !closes => pieces.push(Piece {
                points: count(&tag, "NumberOfPoints", name)?,
                cells: count(&tag, "NumberOfCells", name)?,
                arrays: Vec::new(),
            }),
            "PointData" | "CellData" | "Points" | "Cells" | "FieldData" => {
                section = if tag.kind != TagKind::Open {
                    Section::None
                } else {
                    match tag.name.as_str() {
                        "PointData" => Section::PointData,
                        "CellData" => Section::CellData,
                        "Points" => Section::Points,
                        "Cells" => Section::Cells,
                        _ => Section::Other,
                    }
                };
            }
            "DataArray" | "Array" if !closes => {
                // The data follow any child elements (information keys).
                let mut content = (tag.end, tag.end);
                if tag.kind == TagKind::Open {
                    let mut depth = 1;
                    while depth > 0 {
                        let inner = next_tag(bytes, pos, name)?
                            .ok_or_else(|| format_error(name, "<DataArray> is not closed"))?;
                        pos = inner.end;
                        match inner.kind {
                            TagKind::Open => depth += 1,
                            TagKind::Close => depth -= 1,
                            TagKind::Empty => {}
                        }
                        if depth == 0 {
                            content.1 = inner.start;
                        } else if depth == 1 {
                            content.0 = inner.end;
                        }
                    }
                }
                let Some(piece) = pieces.last_mut() else {
                    continue;
                };
                let array_name = tag.attribute("Name").unwrap_or("").to_string();
                let wanted = match section {
                    Section::PointData | Section::CellData | Section::Points => true,
                    Section::Cells => {
                        matches!(array_name.as_str(), "connectivity" | "offsets" | "types")
                    }
                    Section::None | Section::Other => false,
                };
                // Arrays of strings carry no field values.
                let Some(scalar) = tag.attribute("type").and_then(scalar_of) else {
                    if wanted && section != Section::PointData && section != Section::CellData {
                        return Err(format_error(
                            name,
                            format!(
                                "array `{array_name}` has type `{}`",
                                tag.attribute("type").unwrap_or("")
                            ),
                        ));
                    }
                    continue;
                };
                if !wanted {
                    continue;
                }
                let components = match tag.attribute("NumberOfComponents") {
                    None => 1,
                    Some(v) => v
                        .trim()
                        .parse::<usize>()
                        .ok()
                        .filter(|c| *c > 0)
                        .ok_or_else(|| format_error(name, format!("NumberOfComponents=\"{v}\"")))?,
                };
                let encoding = match tag.attribute("format") {
                    None | Some("ascii") => Encoding::Ascii,
                    Some("binary") => Encoding::Inline,
                    Some("appended") => Encoding::Appended,
                    Some(other) => return Err(format_error(name, format!("format=\"{other}\""))),
                };
                let offset = match (encoding, tag.attribute("offset")) {
                    (Encoding::Appended, Some(v)) => v.trim().parse::<usize>().map_err(|_| {
                        format_error(name, format!("array `{array_name}`: offset=\"{v}\""))
                    })?,
                    (Encoding::Appended, None) => {
                        return Err(format_error(
                            name,
                            format!("appended array `{array_name}` has no offset"),
                        ));
                    }
                    _ => 0,
                };
                piece.arrays.push(Array {
                    name: array_name,
                    scalar,
                    components,
                    encoding,
                    content,
                    offset,
                    section,
                });
            }
            "AppendedData" if tag.kind == TagKind::Open => {
                let base64 = match tag.attribute("encoding") {
                    Some("raw") => false,
                    None | Some("base64") => true,
                    Some(other) => {
                        return Err(format_error(
                            name,
                            format!("AppendedData encoding=\"{other}\""),
                        ));
                    }
                };
                let marker = bytes[tag.end..]
                    .iter()
                    .position(|b| !b.is_ascii_whitespace())
                    .filter(|p| bytes[tag.end + p] == b'_')
                    .ok_or_else(|| format_error(name, "the appended data do not start with `_`"))?;
                let first = tag.end + marker + 1;
                // Raw data may contain `<`, so the end is searched from the back.
                let closing = b"</AppendedData>";
                let last = bytes
                    .windows(closing.len())
                    .rposition(|w| w == closing)
                    .filter(|p| *p >= first)
                    .unwrap_or(bytes.len());
                appended = Some((base64, first, last));
                break;
            }
            _ => {}
        }
    }
    if pieces.is_empty() {
        return Err(format_error(name, "no <Piece> in the file"));
    }

    let mut mesh = Mesh::default();
    for piece in pieces {
        let mut part = Mesh::default();
        let mut have_points = false;
        for array in &piece.arrays {
            let values = match array.encoding {
                Encoding::Ascii => {
                    let text = &bytes[array.content.0..array.content.1];
                    parse_ascii(text, array.scalar, &array.name, name)?
                }
                Encoding::Inline => read_binary(
                    Bytes::Base64 {
                        text: &bytes[array.content.0..array.content.1],
                        pending: Vec::new(),
                    },
                    &binary,
                    array.scalar,
                    &array.name,
                    name,
                )?,
                Encoding::Appended => {
                    let (base64, first, last) = appended.ok_or_else(|| {
                        format_error(
                            name,
                            format!(
                                "array `{}` is appended but the file has no <AppendedData>",
                                array.name
                            ),
                        )
                    })?;
                    let block = bytes[first..last].get(array.offset..).ok_or_else(|| {
                        format_error(
                            name,
                            format!(
                                "array `{}`: offset {} is past the appended data",
                                array.name, array.offset
                            ),
                        )
                    })?;
                    let source = if base64 {
                        Bytes::Base64 {
                            text: block,
                            pending: Vec::new(),
                        }
                    } else {
                        Bytes::Raw(block)
                    };
                    read_binary(source, &binary, array.scalar, &array.name, name)?
                }
            };
            match array.section {
                Section::Points => {
                    if array.components != 3 || values.len() != 3 * piece.points {
                        return Err(format_error(
                            name,
                            format!(
                                "the points array has {} values of {} components for {} points",
                                values.len(),
                                array.components,
                                piece.points
                            ),
                        ));
                    }
                    part.points = values.as_chunks::<3>().0.to_vec();
                    have_points = true;
                }
                Section::Cells => match array.name.as_str() {
                    "connectivity" => part.connectivity = values,
                    "offsets" => part.offsets = values,
                    _ => part.types = values,
                },
                Section::PointData | Section::CellData => {
                    let column = Column {
                        name: array.name.clone(),
                        components: array.components,
                        data: values,
                    };
                    if array.section == Section::PointData {
                        part.point_data.push(column);
                    } else {
                        part.cell_data.push(column);
                    }
                }
                Section::None | Section::Other => {}
            }
        }
        if !have_points && piece.points > 0 {
            return Err(format_error(name, "a piece has no <Points> array"));
        }
        if part.offsets.len() != piece.cells {
            return Err(format_error(
                name,
                format!(
                    "a piece declares {} cells and has {} offsets",
                    piece.cells,
                    part.offsets.len()
                ),
            ));
        }
        mesh.append(part, name)?;
    }
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_streams_are_read_across_padding() {
        // "Man" + "Ma" (padded) + "M" (padded), then one more group.
        let text = b"TWFu TWE=\nTQ== TWFu";
        let mut source = Bytes::Base64 {
            text,
            pending: Vec::new(),
        };
        assert_eq!(&*source.take(2, "t").unwrap(), b"Ma");
        assert_eq!(&*source.take(4, "t").unwrap(), b"nMaM");
        assert_eq!(&*source.take(3, "t").unwrap(), b"Man");
        assert!(source.take(1, "t").is_err());
        let mut bad = Bytes::Base64 {
            text: b"TW!u",
            pending: Vec::new(),
        };
        assert!(bad.take(1, "t").is_err());
    }

    #[test]
    fn tags_with_quoted_brackets_and_entities() {
        let text = br#"<?xml version="1.0"?><!-- c --><A b="x &gt; y" c='q"q'>t</A><B/>"#;
        let a = next_tag(text, 0, "t").unwrap().unwrap();
        assert_eq!((a.name.as_str(), a.kind), ("A", TagKind::Open));
        assert_eq!(a.attribute("b"), Some("x > y"));
        assert_eq!(a.attribute("c"), Some("q\"q"));
        let close = next_tag(text, a.end, "t").unwrap().unwrap();
        assert_eq!((close.name.as_str(), close.kind), ("A", TagKind::Close));
        assert_eq!(&text[a.end..close.start], b"t");
        let b = next_tag(text, close.end, "t").unwrap().unwrap();
        assert_eq!((b.name.as_str(), b.kind), ("B", TagKind::Empty));
        assert!(next_tag(text, b.end, "t").unwrap().is_none());
    }
}
