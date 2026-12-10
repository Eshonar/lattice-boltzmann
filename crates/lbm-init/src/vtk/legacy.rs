//! Legacy VTK files (`.vtk`) with `DATASET UNSTRUCTURED_GRID`.

use super::{Mesh, Scalar};
use crate::error::InitError;
use crate::points::Column;

/// VTK cell type whose legacy connectivity is a list of faces, not of points.
const VTK_POLYHEDRON: f64 = 42.0;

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

/// Element type of a legacy data type name. `long` is taken as 64 bits, which is what
/// VTK writes on every platform but 32-bit ones and Windows.
fn scalar_of(type_name: &str, name: &str) -> Result<Scalar, InitError> {
    Ok(match type_name.to_ascii_lowercase().as_str() {
        "unsigned_char" | "vtktypeuint8" => Scalar::U8,
        "char" | "signed_char" | "vtktypeint8" => Scalar::I8,
        "unsigned_short" | "vtktypeuint16" => Scalar::U16,
        "short" | "vtktypeint16" => Scalar::I16,
        "unsigned_int" | "vtktypeuint32" => Scalar::U32,
        "int" | "vtktypeint32" => Scalar::I32,
        "unsigned_long" | "unsigned_long_long" | "vtktypeuint64" => Scalar::U64,
        "long" | "long_long" | "vtktypeint64" | "vtkidtype" => Scalar::I64,
        "float" | "vtktypefloat32" => Scalar::F32,
        "double" | "vtktypefloat64" => Scalar::F64,
        other => {
            return Err(unsupported(name, format!("legacy data type `{other}`")));
        }
    })
}

/// Array names are written with `%xx` for blanks and other special characters.
fn decode_name(text: &str) -> String {
    let b = text.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = |c: u8| (c as char).to_digit(16);
        if b[i] == b'%'
            && i + 2 < b.len()
            && let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2]))
        {
            out.push((h * 16 + l) as u8);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    binary: bool,
    name: &'a str,
}

impl<'a> Reader<'a> {
    /// The rest of the current line; the position moves to the start of the next one.
    fn line(&mut self) -> Result<&'a str, InitError> {
        let rest = &self.bytes[self.pos..];
        let len = rest.iter().position(|b| *b == b'\n').unwrap_or(rest.len());
        let at = self.pos;
        self.pos += (len + 1).min(rest.len());
        std::str::from_utf8(&rest[..len])
            .map(|l| l.trim())
            .map_err(|_| format_error(self.name, format!("expected a line of text at byte {at}")))
    }

    /// The next line that is not empty, or `None` at the end of the file.
    fn keyword_line(&mut self) -> Result<Option<&'a str>, InitError> {
        while self.pos < self.bytes.len() {
            let line = self.line()?;
            if !line.is_empty() {
                return Ok(Some(line));
            }
        }
        Ok(None)
    }

    /// True when the next line starts with `keyword`; nothing is consumed. In a binary
    /// file only blanks are skipped, as what follows may be data.
    fn peek(&self, keyword: &str) -> bool {
        let rest = &self.bytes[self.pos..];
        let skip = rest
            .iter()
            .position(|b| {
                if self.binary {
                    *b != b' ' && *b != b'\t'
                } else {
                    !b.is_ascii_whitespace()
                }
            })
            .unwrap_or(rest.len());
        rest[skip..]
            .get(..keyword.len())
            .is_some_and(|w| w.eq_ignore_ascii_case(keyword.as_bytes()))
    }

    /// `n` values of the given type, from the start of a line.
    fn values(&mut self, n: usize, scalar: Scalar, what: &str) -> Result<Vec<f64>, InitError> {
        if self.binary {
            let bytes = n
                .checked_mul(scalar.size())
                .and_then(|len| self.bytes.get(self.pos..self.pos.checked_add(len)?))
                .ok_or_else(|| {
                    format_error(
                        self.name,
                        format!("the file ends inside the data of {what}"),
                    )
                })?;
            self.pos += bytes.len();
            return Ok(scalar.decode(bytes, true));
        }
        let mut out = Vec::with_capacity(n.min(self.bytes.len() / 2 + 1));
        while out.len() < n {
            let rest = &self.bytes[self.pos..];
            let Some(start) = rest.iter().position(|b| !b.is_ascii_whitespace()) else {
                return Err(format_error(
                    self.name,
                    format!("the file ends inside the data of {what}"),
                ));
            };
            let len = rest[start..]
                .iter()
                .position(|b| b.is_ascii_whitespace())
                .unwrap_or(rest.len() - start);
            let token = &rest[start..start + len];
            let at = self.pos + start;
            self.pos = at + len;
            let value = std::str::from_utf8(token)
                .ok()
                .and_then(|t| match t {
                    "-nan" | "+nan" | "-NaN" | "+NaN" => Some(f64::NAN),
                    // Single precision as a binary file of the same array would hold it.
                    t if scalar == Scalar::F32 => t.parse::<f32>().map(f64::from).ok(),
                    t => t.parse::<f64>().ok(),
                })
                .ok_or_else(|| {
                    format_error(
                        self.name,
                        format!(
                            "{what}: `{}` at byte {at} is not a number",
                            String::from_utf8_lossy(token)
                        ),
                    )
                })?;
            out.push(value);
        }
        Ok(out)
    }
}

fn number(token: Option<&str>, line: &str, name: &str) -> Result<usize, InitError> {
    token
        .and_then(|t| t.parse::<usize>().ok())
        .ok_or_else(|| format_error(name, format!("`{line}`: a count is missing")))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Section {
    Dataset,
    Points,
    Cells,
}

pub(super) fn parse(bytes: &[u8], name: &str) -> Result<Mesh, InitError> {
    let mut r = Reader {
        bytes,
        pos: 0,
        binary: false,
        name,
    };
    let version = r.keyword_line()?.unwrap_or("");
    if !version.starts_with("# vtk DataFile") {
        return Err(format_error(name, "not a legacy VTK file"));
    }
    // The title may be empty.
    r.line()?;
    let encoding = r.keyword_line()?.unwrap_or("");
    r.binary = match encoding.to_ascii_uppercase().as_str() {
        "ASCII" => false,
        "BINARY" => true,
        _ => {
            return Err(format_error(
                name,
                format!("`{encoding}` where ASCII or BINARY is expected"),
            ));
        }
    };

    let mut mesh = Mesh::default();
    let mut section = Section::Dataset;
    let mut tuples = 0usize;
    let mut seen_dataset = false;
    while let Some(line) = r.keyword_line()? {
        let mut t = line.split_whitespace();
        let keyword = t.next().unwrap_or("").to_ascii_uppercase();
        let missing = || format_error(name, format!("`{line}` is incomplete"));
        let mut attribute: Option<(String, usize, Vec<f64>)> = None;
        match keyword.as_str() {
            "DATASET" => {
                let kind = t.next().unwrap_or("");
                if !kind.eq_ignore_ascii_case("UNSTRUCTURED_GRID") {
                    return Err(unsupported(
                        name,
                        format!("legacy data set `{kind}`; only UNSTRUCTURED_GRID is read"),
                    ));
                }
                seen_dataset = true;
            }
            "POINTS" => {
                let n = number(t.next(), line, name)?;
                let scalar = scalar_of(t.next().ok_or_else(missing)?, name)?;
                let n3 = n.checked_mul(3).ok_or_else(missing)?;
                let v = r.values(n3, scalar, "POINTS")?;
                mesh.points = v.as_chunks::<3>().0.to_vec();
            }
            "CELLS" => {
                let first = number(t.next(), line, name)?;
                let second = number(t.next(), line, name)?;
                if r.peek("OFFSETS") {
                    // Version 5: `first` offsets (one more than cells), `second` indices.
                    let header = r.line()?;
                    let scalar =
                        scalar_of(header.split_whitespace().nth(1).ok_or_else(missing)?, name)?;
                    let offsets = r.values(first, scalar, "OFFSETS")?;
                    let header = r.keyword_line()?.unwrap_or("");
                    let mut h = header.split_whitespace();
                    if !h.next().unwrap_or("").eq_ignore_ascii_case("CONNECTIVITY") {
                        return Err(format_error(
                            name,
                            format!("`{header}` where CONNECTIVITY is expected"),
                        ));
                    }
                    let scalar = scalar_of(h.next().ok_or_else(missing)?, name)?;
                    mesh.connectivity = r.values(second, scalar, "CONNECTIVITY")?;
                    mesh.offsets = offsets.into_iter().skip(1).collect();
                } else {
                    // Up to version 4: for each cell its number of points, then the points.
                    let v = r.values(second, Scalar::I32, "CELLS")?;
                    let mut i = 0;
                    while i < v.len() {
                        let count = v[i];
                        let end = i + 1 + count.max(0.0) as usize;
                        if count < 0.0 || end > v.len() {
                            return Err(format_error(
                                name,
                                format!("CELLS: cell {} runs past the list", mesh.offsets.len()),
                            ));
                        }
                        mesh.connectivity.extend_from_slice(&v[i + 1..end]);
                        mesh.offsets.push(mesh.connectivity.len() as f64);
                        i = end;
                    }
                    if mesh.offsets.len() != first {
                        return Err(format_error(
                            name,
                            format!(
                                "CELLS declares {first} cells, the list holds {}",
                                mesh.offsets.len()
                            ),
                        ));
                    }
                }
            }
            "CELL_TYPES" => {
                let n = number(t.next(), line, name)?;
                mesh.types = r.values(n, Scalar::I32, "CELL_TYPES")?;
                if mesh.types.contains(&VTK_POLYHEDRON) {
                    return Err(unsupported(name, "polyhedron cells in a legacy file"));
                }
            }
            "POINT_DATA" | "CELL_DATA" => {
                tuples = number(t.next(), line, name)?;
                section = if keyword == "POINT_DATA" {
                    Section::Points
                } else {
                    Section::Cells
                };
            }
            "SCALARS" => {
                let array = decode_name(t.next().ok_or_else(missing)?);
                let scalar = scalar_of(t.next().ok_or_else(missing)?, name)?;
                let components = match t.next() {
                    None => 1,
                    Some(c) => c
                        .parse::<usize>()
                        .ok()
                        .filter(|c| *c > 0)
                        .ok_or_else(missing)?,
                };
                if r.peek("LOOKUP_TABLE") {
                    r.keyword_line()?;
                }
                let n = tuples.checked_mul(components).ok_or_else(missing)?;
                let v = r.values(n, scalar, &array)?;
                attribute = Some((array, components, v));
            }
            "VECTORS" | "NORMALS" | "TENSORS" | "TENSORS6" | "GLOBAL_IDS" | "PEDIGREE_IDS" => {
                let components = match keyword.as_str() {
                    "VECTORS" | "NORMALS" => 3,
                    "TENSORS" => 9,
                    "TENSORS6" => 6,
                    _ => 1,
                };
                let array = decode_name(t.next().ok_or_else(missing)?);
                let scalar = scalar_of(t.next().ok_or_else(missing)?, name)?;
                let n = tuples.checked_mul(components).ok_or_else(missing)?;
                let v = r.values(n, scalar, &array)?;
                attribute = Some((array, components, v));
            }
            "TEXTURE_COORDINATES" => {
                let array = decode_name(t.next().ok_or_else(missing)?);
                let components = number(t.next(), line, name)?;
                let scalar = scalar_of(t.next().ok_or_else(missing)?, name)?;
                let n = tuples.checked_mul(components).ok_or_else(missing)?;
                let v = r.values(n, scalar, &array)?;
                attribute = Some((array, components, v));
            }
            "COLOR_SCALARS" => {
                let array = decode_name(t.next().ok_or_else(missing)?);
                let components = number(t.next(), line, name)?;
                let scalar = if r.binary { Scalar::U8 } else { Scalar::F32 };
                let n = tuples.checked_mul(components).ok_or_else(missing)?;
                let v = r.values(n, scalar, &array)?;
                attribute = Some((array, components, v));
            }
            "LOOKUP_TABLE" => {
                t.next();
                let size = number(t.next(), line, name)?;
                let scalar = if r.binary { Scalar::U8 } else { Scalar::F32 };
                let n = size.checked_mul(4).ok_or_else(missing)?;
                r.values(n, scalar, "LOOKUP_TABLE")?;
            }
            "FIELD" => {
                t.next();
                let arrays = number(t.next(), line, name)?;
                for _ in 0..arrays {
                    let header = r
                        .keyword_line()?
                        .ok_or_else(|| format_error(name, "the file ends inside a FIELD"))?;
                    let mut h = header.split_whitespace();
                    let bad = || format_error(name, format!("FIELD array header `{header}`"));
                    let array = decode_name(h.next().ok_or_else(bad)?);
                    let components = number(h.next(), header, name)?;
                    let count = number(h.next(), header, name)?;
                    let scalar = scalar_of(h.next().ok_or_else(bad)?, name)?;
                    let n = count.checked_mul(components).ok_or_else(bad)?;
                    let v = r.values(n, scalar, &array)?;
                    // Field arrays of another length are not data of the points or cells.
                    if section != Section::Dataset && count == tuples && components > 0 {
                        let target = if section == Section::Points {
                            &mut mesh.point_data
                        } else {
                            &mut mesh.cell_data
                        };
                        target.push(Column {
                            name: array,
                            components,
                            data: v,
                        });
                    }
                }
            }
            "METADATA" => {
                // Information keys up to the next empty line.
                while r.pos < r.bytes.len() && !r.line()?.is_empty() {}
            }
            other => {
                return Err(unsupported(name, format!("legacy keyword `{other}`")));
            }
        }
        if let Some((array, components, data)) = attribute {
            let target = match section {
                Section::Points => &mut mesh.point_data,
                Section::Cells => &mut mesh.cell_data,
                Section::Dataset => {
                    return Err(format_error(
                        name,
                        format!("`{line}` before POINT_DATA or CELL_DATA"),
                    ));
                }
            };
            target.push(Column {
                name: array,
                components,
                data,
            });
        }
    }
    if !seen_dataset {
        return Err(format_error(name, "no DATASET line"));
    }
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_decoded() {
        assert_eq!(decode_name("mean%20velocity"), "mean velocity");
        assert_eq!(decode_name("p"), "p");
        assert_eq!(decode_name("100%"), "100%");
    }
}
