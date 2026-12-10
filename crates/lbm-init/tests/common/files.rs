//! Writers of the test files: tables, VTK XML in every encoding, and legacy VTK. They
//! share no code with the readers under test.

use std::fmt::Write as _;
use std::io::Write as _;

use lbm_init::{Column, PointCloud};

pub const VTK_VERTEX: u8 = 1;
pub const VTK_TETRA: u8 = 10;
pub const VTK_HEXAHEDRON: u8 = 12;
pub const VTK_WEDGE: u8 = 13;
pub const VTK_PYRAMID: u8 = 14;

/// A small unstructured grid with data on points and cells.
#[derive(Clone, Debug, Default)]
pub struct Grid {
    pub points: Vec<[f64; 3]>,
    /// VTK cell type and point indices of each cell.
    pub cells: Vec<(u8, Vec<usize>)>,
    pub point_data: Vec<Column>,
    pub cell_data: Vec<Column>,
}

impl Grid {
    /// A point set as a grid of vertex cells, the columns as point data.
    pub fn vertices(cloud: &PointCloud) -> Grid {
        Grid {
            points: cloud.points.clone(),
            cells: (0..cloud.points.len())
                .map(|i| (VTK_VERTEX, vec![i]))
                .collect(),
            point_data: cloud.columns.clone(),
            cell_data: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    Ascii,
    /// Base64 inside the array element.
    Inline,
    AppendedRaw,
    AppendedBase64,
}

/// How a `.vtu` test file is written.
#[derive(Clone, Copy, Debug)]
pub struct VtuStyle {
    pub encoding: Encoding,
    /// `header_type="UInt64"` instead of the default `UInt32`.
    pub wide_header: bool,
    /// zlib with this block size.
    pub compress: Option<usize>,
    pub big_endian: bool,
    /// Floating-point arrays as `Float32`.
    pub single: bool,
}

impl VtuStyle {
    pub fn appended_raw() -> Self {
        VtuStyle {
            encoding: Encoding::AppendedRaw,
            wide_header: true,
            compress: None,
            big_endian: false,
            single: false,
        }
    }
}

pub fn base64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let v = u32::from(c[0]) << 16
            | u32::from(*c.get(1).unwrap_or(&0)) << 8
            | u32::from(*c.get(2).unwrap_or(&0));
        out.push(T[(v >> 18) as usize & 63] as char);
        out.push(T[(v >> 12) as usize & 63] as char);
        out.push(if c.len() > 1 {
            T[(v >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if c.len() > 2 {
            T[v as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

fn deflate(bytes: &[u8]) -> Vec<u8> {
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(6));
    z.write_all(bytes).unwrap();
    z.finish().unwrap()
}

#[derive(Clone, Copy)]
enum Kind {
    Float,
    Index,
    Byte,
}

fn type_name(kind: Kind, style: &VtuStyle) -> &'static str {
    match kind {
        Kind::Float if style.single => "Float32",
        Kind::Float => "Float64",
        Kind::Index if style.wide_header => "Int64",
        Kind::Index => "Int32",
        Kind::Byte => "UInt8",
    }
}

fn raw_bytes(values: &[f64], kind: Kind, style: &VtuStyle) -> Vec<u8> {
    let big = style.big_endian;
    let mut out = Vec::new();
    for &v in values {
        match kind {
            Kind::Float if style.single => {
                let x = v as f32;
                out.extend_from_slice(&if big {
                    x.to_be_bytes()
                } else {
                    x.to_le_bytes()
                });
            }
            Kind::Float => out.extend_from_slice(&if big {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            }),
            Kind::Index if style.wide_header => {
                let x = v as i64;
                out.extend_from_slice(&if big {
                    x.to_be_bytes()
                } else {
                    x.to_le_bytes()
                });
            }
            Kind::Index => {
                let x = v as i32;
                out.extend_from_slice(&if big {
                    x.to_be_bytes()
                } else {
                    x.to_le_bytes()
                });
            }
            Kind::Byte => out.push(v as u8),
        }
    }
    out
}

fn header_words(words: &[usize], style: &VtuStyle) -> Vec<u8> {
    let mut out = Vec::new();
    for &w in words {
        match (style.wide_header, style.big_endian) {
            (true, false) => out.extend_from_slice(&(w as u64).to_le_bytes()),
            (true, true) => out.extend_from_slice(&(w as u64).to_be_bytes()),
            (false, false) => out.extend_from_slice(&(w as u32).to_le_bytes()),
            (false, true) => out.extend_from_slice(&(w as u32).to_be_bytes()),
        }
    }
    out
}

/// The size header and the body of one binary array, as VTK lays them out.
fn binary_parts(raw: &[u8], style: &VtuStyle) -> (Vec<u8>, Vec<u8>) {
    match style.compress {
        None => (header_words(&[raw.len()], style), raw.to_vec()),
        Some(block) => {
            let packed: Vec<Vec<u8>> = raw.chunks(block).map(deflate).collect();
            let mut words = vec![packed.len(), block, raw.len() % block];
            words.extend(packed.iter().map(Vec::len));
            (header_words(&words, style), packed.concat())
        }
    }
}

/// Base64 text of one binary array: one stream for header and data when uncompressed, the
/// block table as a stream of its own when compressed.
fn base64_array(raw: &[u8], style: &VtuStyle) -> String {
    let (head, body) = binary_parts(raw, style);
    if style.compress.is_some() {
        base64(&head) + &base64(&body)
    } else {
        base64(&[head, body].concat())
    }
}

fn ascii(values: &[f64], kind: Kind, style: &VtuStyle) -> String {
    let mut out = String::new();
    for (i, v) in values.iter().enumerate() {
        out.push(if i % 6 == 5 { '\n' } else { ' ' });
        match kind {
            Kind::Float if style.single => write!(out, "{:?}", *v as f32).unwrap(),
            Kind::Float => write!(out, "{v:?}").unwrap(),
            _ => write!(out, "{}", *v as i64).unwrap(),
        }
    }
    out
}

/// A `.vtu` file with one piece per grid.
pub fn vtu(grids: &[&Grid], style: VtuStyle) -> Vec<u8> {
    let mut xml = String::from(
        "<?xml version=\"1.0\"?>\n<!-- written by a test -->\n<VTKFile type=\"UnstructuredGrid\" version=\"1.0\"",
    );
    write!(
        xml,
        " byte_order=\"{}\"",
        if style.big_endian {
            "BigEndian"
        } else {
            "LittleEndian"
        }
    )
    .unwrap();
    if style.wide_header {
        xml.push_str(" header_type=\"UInt64\"");
    }
    if style.compress.is_some() {
        xml.push_str(" compressor=\"vtkZLibDataCompressor\"");
    }
    xml.push_str(">\n  <UnstructuredGrid>\n    <FieldData>\n      <DataArray type=\"Float64\" Name=\"TimeValue\" NumberOfTuples=\"1\" format=\"ascii\">0.5</DataArray>\n    </FieldData>\n");
    let mut appended: Vec<u8> = Vec::new();
    let mut array =
        |xml: &mut String, name: &str, components: usize, values: &[f64], kind: Kind| {
            write!(
                xml,
                "        <DataArray type=\"{}\" Name=\"{}\" NumberOfComponents=\"{components}\"",
                type_name(kind, &style),
                name.replace('&', "&amp;")
                    .replace('<', "&lt;")
                    .replace('"', "&quot;")
            )
            .unwrap();
            let raw = raw_bytes(values, kind, &style);
            match style.encoding {
                Encoding::Ascii => {
                    write!(
                        xml,
                        " format=\"ascii\">{}\n        </DataArray>\n",
                        ascii(values, kind, &style)
                    )
                    .unwrap();
                }
                Encoding::Inline => {
                    write!(
                        xml,
                        " format=\"binary\">\n          {}\n        </DataArray>\n",
                        base64_array(&raw, &style)
                    )
                    .unwrap();
                }
                Encoding::AppendedRaw => {
                    writeln!(xml, " format=\"appended\" offset=\"{}\"/>", appended.len()).unwrap();
                    let (head, body) = binary_parts(&raw, &style);
                    appended.extend(head);
                    appended.extend(body);
                }
                Encoding::AppendedBase64 => {
                    writeln!(xml, " format=\"appended\" offset=\"{}\"/>", appended.len()).unwrap();
                    appended.extend(base64_array(&raw, &style).into_bytes());
                }
            }
        };
    for grid in grids {
        writeln!(
            xml,
            "    <Piece NumberOfPoints=\"{}\" NumberOfCells=\"{}\">",
            grid.points.len(),
            grid.cells.len()
        )
        .unwrap();
        xml.push_str("      <PointData>\n");
        for c in &grid.point_data {
            array(&mut xml, &c.name, c.components, &c.data, Kind::Float);
        }
        xml.push_str("      </PointData>\n      <CellData>\n");
        for c in &grid.cell_data {
            array(&mut xml, &c.name, c.components, &c.data, Kind::Float);
        }
        xml.push_str("      </CellData>\n      <Points>\n");
        let flat: Vec<f64> = grid.points.iter().flatten().copied().collect();
        array(&mut xml, "Points", 3, &flat, Kind::Float);
        xml.push_str("      </Points>\n      <Cells>\n");
        let connectivity: Vec<f64> = grid
            .cells
            .iter()
            .flat_map(|(_, p)| p.iter().map(|i| *i as f64))
            .collect();
        let mut end = 0;
        let offsets: Vec<f64> = grid
            .cells
            .iter()
            .map(|(_, p)| {
                end += p.len();
                end as f64
            })
            .collect();
        let types: Vec<f64> = grid.cells.iter().map(|(t, _)| f64::from(*t)).collect();
        array(&mut xml, "connectivity", 1, &connectivity, Kind::Index);
        array(&mut xml, "offsets", 1, &offsets, Kind::Index);
        array(&mut xml, "types", 1, &types, Kind::Byte);
        xml.push_str("      </Cells>\n    </Piece>\n");
    }
    xml.push_str("  </UnstructuredGrid>\n");
    let mut out = xml.into_bytes();
    match style.encoding {
        Encoding::AppendedRaw => {
            out.extend_from_slice(b"  <AppendedData encoding=\"raw\">\n   _");
            out.extend(appended);
            out.extend_from_slice(b"\n  </AppendedData>\n");
        }
        Encoding::AppendedBase64 => {
            out.extend_from_slice(b"  <AppendedData encoding=\"base64\">\n   _");
            out.extend(appended);
            out.extend_from_slice(b"\n  </AppendedData>\n");
        }
        _ => {}
    }
    out.extend_from_slice(b"</VTKFile>\n");
    out
}

fn legacy_values(out: &mut Vec<u8>, values: &[f64], integer: bool, binary: bool, wide: bool) {
    if binary {
        for &v in values {
            match (integer, wide) {
                (false, _) => out.extend_from_slice(&v.to_be_bytes()),
                (true, true) => out.extend_from_slice(&(v as i64).to_be_bytes()),
                (true, false) => out.extend_from_slice(&(v as i32).to_be_bytes()),
            }
        }
        out.push(b'\n');
    } else {
        let mut text = String::new();
        for (i, v) in values.iter().enumerate() {
            if integer {
                write!(text, "{}", *v as i64).unwrap();
            } else {
                write!(text, "{v:?}").unwrap();
            }
            text.push(if i % 9 == 8 { '\n' } else { ' ' });
        }
        text.push('\n');
        out.extend_from_slice(text.as_bytes());
    }
}

fn legacy_columns(out: &mut Vec<u8>, columns: &[Column], tuples: usize, binary: bool) {
    for c in columns {
        let name = c.name.replace(' ', "%20");
        match c.components {
            1 => out.extend_from_slice(
                format!("SCALARS {name} double 1\nLOOKUP_TABLE default\n").as_bytes(),
            ),
            3 => out.extend_from_slice(format!("VECTORS {name} double\n").as_bytes()),
            n => out.extend_from_slice(
                format!("FIELD FieldData 1\n{name} {n} {tuples} double\n").as_bytes(),
            ),
        }
        legacy_values(out, &c.data, false, binary, false);
    }
}

/// A legacy `.vtk` file; `version5` writes the cells as offsets and connectivity.
pub fn legacy(grid: &Grid, binary: bool, version5: bool) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(
        format!(
            "# vtk DataFile Version {}\nwritten by a test\n{}\nDATASET UNSTRUCTURED_GRID\n",
            if version5 { "5.1" } else { "3.0" },
            if binary { "BINARY" } else { "ASCII" }
        )
        .as_bytes(),
    );
    out.extend_from_slice(b"FIELD FieldData 1\nTimeValue 1 1 double\n");
    legacy_values(&mut out, &[0.5], false, binary, false);
    out.extend_from_slice(format!("POINTS {} double\n", grid.points.len()).as_bytes());
    let flat: Vec<f64> = grid.points.iter().flatten().copied().collect();
    legacy_values(&mut out, &flat, false, binary, false);
    let indices: usize = grid.cells.iter().map(|(_, p)| p.len()).sum();
    if version5 {
        out.extend_from_slice(
            format!(
                "CELLS {} {indices}\nOFFSETS vtktypeint64\n",
                grid.cells.len() + 1
            )
            .as_bytes(),
        );
        let mut offsets = vec![0.0];
        for (_, p) in &grid.cells {
            offsets.push(offsets[offsets.len() - 1] + p.len() as f64);
        }
        legacy_values(&mut out, &offsets, true, binary, true);
        out.extend_from_slice(b"CONNECTIVITY vtktypeint64\n");
        let connectivity: Vec<f64> = grid
            .cells
            .iter()
            .flat_map(|(_, p)| p.iter().map(|i| *i as f64))
            .collect();
        legacy_values(&mut out, &connectivity, true, binary, true);
    } else {
        out.extend_from_slice(
            format!(
                "CELLS {} {}\n",
                grid.cells.len(),
                indices + grid.cells.len()
            )
            .as_bytes(),
        );
        let list: Vec<f64> = grid
            .cells
            .iter()
            .flat_map(|(_, p)| std::iter::once(p.len() as f64).chain(p.iter().map(|i| *i as f64)))
            .collect();
        legacy_values(&mut out, &list, true, binary, false);
    }
    out.extend_from_slice(format!("CELL_TYPES {}\n", grid.cells.len()).as_bytes());
    let types: Vec<f64> = grid.cells.iter().map(|(t, _)| f64::from(*t)).collect();
    legacy_values(&mut out, &types, true, binary, false);
    if !grid.point_data.is_empty() {
        out.extend_from_slice(format!("POINT_DATA {}\n", grid.points.len()).as_bytes());
        legacy_columns(&mut out, &grid.point_data, grid.points.len(), binary);
    }
    if !grid.cell_data.is_empty() {
        out.extend_from_slice(format!("CELL_DATA {}\n", grid.cells.len()).as_bytes());
        legacy_columns(&mut out, &grid.cell_data, grid.cells.len(), binary);
    }
    out
}

/// A table with the header `x,y,z` followed by the columns; a vector column `v` becomes
/// `v:0`, `v:1`, `v:2`.
pub fn csv(cloud: &PointCloud, delimiter: char) -> String {
    let mut out = format!("x{delimiter}y{delimiter}z");
    for c in &cloud.columns {
        if c.components == 1 {
            write!(out, "{delimiter}{}", c.name).unwrap();
        } else {
            for k in 0..c.components {
                write!(out, "{delimiter}\"{}:{k}\"", c.name).unwrap();
            }
        }
    }
    out.push('\n');
    for (i, p) in cloud.points.iter().enumerate() {
        write!(out, "{:?}{delimiter}{:?}{delimiter}{:?}", p[0], p[1], p[2]).unwrap();
        for c in &cloud.columns {
            for k in 0..c.components {
                write!(out, "{delimiter}{:?}", c.data[i * c.components + k]).unwrap();
            }
        }
        out.push('\n');
    }
    out
}
