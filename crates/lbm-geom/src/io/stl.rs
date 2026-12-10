//! STL reader (binary and ASCII, detected from the content) and writers.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::error::{GeomError, Result};
use crate::mesh::TriMesh;
use crate::vec3::{Vec3, vec3};

/// Which of the two STL encodings a file uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StlKind {
    Binary,
    Ascii,
}

const HEADER: usize = 80;
const RECORD: usize = 50;

fn le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn le_f32(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Triangle count of the binary layout if the length of `bytes` matches it exactly.
fn binary_count_exact(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < HEADER + 4 {
        return None;
    }
    let n = le_u32(&bytes[HEADER..]) as usize;
    (HEADER + 4 + n * RECORD == bytes.len()).then_some(n)
}

fn looks_like_ascii(bytes: &[u8]) -> bool {
    let start = bytes
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .unwrap_or(bytes.len());
    let head = &bytes[start..bytes.len().min(start + 5)];
    head.eq_ignore_ascii_case(b"solid")
}

/// Decodes STL content into a triangle soup. A file whose length matches the binary layout
/// is binary even when its header starts with `solid`; otherwise content starting with
/// `solid` is parsed as text.
pub fn parse_stl(bytes: &[u8]) -> Result<(Vec<[Vec3; 3]>, StlKind)> {
    if let Some(n) = binary_count_exact(bytes) {
        return Ok((parse_binary(bytes, n)?, StlKind::Binary));
    }
    let mut ascii_error = None;
    if looks_like_ascii(bytes) {
        match parse_ascii(bytes) {
            Ok(tris) if !tris.is_empty() => return Ok((tris, StlKind::Ascii)),
            Ok(_) => {}
            Err(e) => ascii_error = Some(e),
        }
    }
    // Binary file with trailing bytes after the last record.
    if bytes.len() >= HEADER + 4 {
        let n = le_u32(&bytes[HEADER..]) as usize;
        if n > 0 && HEADER + 4 + n * RECORD <= bytes.len() {
            return Ok((parse_binary(bytes, n)?, StlKind::Binary));
        }
    }
    Err(ascii_error.unwrap_or_else(|| {
        GeomError::Parse(
            "not an STL file: the length does not match the binary layout and no ASCII facet was found".into(),
        )
    }))
}

fn parse_binary(bytes: &[u8], n: usize) -> Result<Vec<[Vec3; 3]>> {
    let body = &bytes[HEADER + 4..HEADER + 4 + n * RECORD];
    let mut tris = Vec::with_capacity(n);
    for (i, rec) in body.as_chunks::<RECORD>().0.iter().enumerate() {
        let mut t = [Vec3::ZERO; 3];
        for (k, v) in t.iter_mut().enumerate() {
            let o = 12 + 12 * k;
            *v = vec3(
                le_f32(&rec[o..]) as f64,
                le_f32(&rec[o + 4..]) as f64,
                le_f32(&rec[o + 8..]) as f64,
            );
            if !v.is_finite() {
                return Err(GeomError::Parse(format!(
                    "binary STL facet {i} has a non-finite coordinate"
                )));
            }
        }
        tris.push(t);
    }
    Ok(tris)
}

fn parse_ascii(bytes: &[u8]) -> Result<Vec<[Vec3; 3]>> {
    let mut tokens = bytes
        .split(|b| b.is_ascii_whitespace())
        .filter(|t| !t.is_empty());
    let mut tris = Vec::new();
    let mut loop_verts: Vec<Vec3> = Vec::with_capacity(4);
    let flush = |loop_verts: &mut Vec<Vec3>, tris: &mut Vec<[Vec3; 3]>| {
        // A facet with more than three vertices is not standard; triangulate it as a fan.
        for k in 1..loop_verts.len().saturating_sub(1) {
            tris.push([loop_verts[0], loop_verts[k], loop_verts[k + 1]]);
        }
        loop_verts.clear();
    };
    while let Some(tok) = tokens.next() {
        if tok.eq_ignore_ascii_case(b"vertex") {
            let mut c = [0.0f64; 3];
            for x in &mut c {
                let t = tokens.next().ok_or_else(|| {
                    GeomError::Parse(format!(
                        "ASCII STL ends inside a vertex (facet {})",
                        tris.len()
                    ))
                })?;
                *x = std::str::from_utf8(t)
                    .ok()
                    .and_then(|s| s.parse::<f64>().ok())
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| {
                        GeomError::Parse(format!(
                            "ASCII STL facet {}: bad coordinate '{}'",
                            tris.len(),
                            String::from_utf8_lossy(t)
                        ))
                    })?;
            }
            loop_verts.push(vec3(c[0], c[1], c[2]));
        } else if tok.eq_ignore_ascii_case(b"endloop")
            || tok.eq_ignore_ascii_case(b"endfacet")
            || tok.eq_ignore_ascii_case(b"facet")
        {
            flush(&mut loop_verts, &mut tris);
        }
    }
    flush(&mut loop_verts, &mut tris);
    Ok(tris)
}

/// Reads an STL file into an unwelded mesh (three vertices per triangle).
pub fn read_stl(path: &Path) -> Result<(TriMesh, StlKind)> {
    let bytes = std::fs::read(path)?;
    let (tris, kind) = parse_stl(&bytes)?;
    Ok((TriMesh::from_soup(&tris), kind))
}

fn facet_normal(p: [Vec3; 3]) -> Vec3 {
    (p[1] - p[0]).cross(p[2] - p[0]).normalized()
}

/// Binary STL image of a mesh. Coordinates are rounded to `f32`, as the format requires.
pub fn stl_binary_bytes(mesh: &TriMesh) -> Result<Vec<u8>> {
    let n = u32::try_from(mesh.triangles.len())
        .map_err(|_| GeomError::InvalidMesh("too many triangles for binary STL".into()))?;
    let mut out = Vec::with_capacity(HEADER + 4 + mesh.triangles.len() * RECORD);
    let mut header = [b' '; HEADER];
    let tag = b"lbm-geom binary STL";
    header[..tag.len()].copy_from_slice(tag);
    out.extend_from_slice(&header);
    out.extend_from_slice(&n.to_le_bytes());
    for t in 0..mesh.triangles.len() {
        let p = mesh.triangle(t);
        let nrm = facet_normal(p);
        for v in [nrm, p[0], p[1], p[2]] {
            for c in v.to_array() {
                out.extend_from_slice(&(c as f32).to_le_bytes());
            }
        }
        out.extend_from_slice(&[0u8, 0u8]);
    }
    Ok(out)
}

/// Writes a binary STL file.
pub fn write_stl_binary(path: &Path, mesh: &TriMesh) -> Result<()> {
    let bytes = stl_binary_bytes(mesh)?;
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(&bytes)?;
    f.flush()?;
    Ok(())
}

/// ASCII STL text of a mesh. Coordinates are written with 17 significant digits, so reading
/// the text back reproduces the `f64` values exactly.
pub fn stl_ascii_string(mesh: &TriMesh, name: &str) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(mesh.triangles.len() * 280 + 64);
    let _ = writeln!(s, "solid {name}");
    for t in 0..mesh.triangles.len() {
        let p = mesh.triangle(t);
        let n = facet_normal(p);
        let _ = writeln!(s, " facet normal {:e} {:e} {:e}", n.x, n.y, n.z);
        let _ = writeln!(s, "  outer loop");
        for v in p {
            let _ = writeln!(s, "   vertex {:.16e} {:.16e} {:.16e}", v.x, v.y, v.z);
        }
        let _ = writeln!(s, "  endloop");
        let _ = writeln!(s, " endfacet");
    }
    let _ = writeln!(s, "endsolid {name}");
    s
}

/// Writes an ASCII STL file.
pub fn write_stl_ascii(path: &Path, mesh: &TriMesh, name: &str) -> Result<()> {
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(stl_ascii_string(mesh, name).as_bytes())?;
    f.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_triangle() -> TriMesh {
        TriMesh::new(
            vec![
                vec3(0.0, 0.0, 0.0),
                vec3(1.0, 0.0, 0.0),
                vec3(0.0, 1.0, 0.5),
            ],
            vec![[0, 1, 2]],
        )
    }

    #[test]
    fn binary_starting_with_solid_is_binary() {
        let m = one_triangle();
        let mut bytes = stl_binary_bytes(&m).unwrap();
        bytes[..5].copy_from_slice(b"solid");
        let (tris, kind) = parse_stl(&bytes).unwrap();
        assert_eq!(kind, StlKind::Binary);
        assert_eq!(tris.len(), 1);
    }

    #[test]
    fn ascii_is_exact_and_case_insensitive() {
        let mut m = one_triangle();
        m.vertices[2] = vec3(0.1, 1.0 / 3.0, -2.5e-7);
        let text = stl_ascii_string(&m, "t").to_uppercase();
        let (tris, kind) = parse_stl(text.as_bytes()).unwrap();
        assert_eq!(kind, StlKind::Ascii);
        assert_eq!(tris[0], m.triangle(0));
    }

    #[test]
    fn garbage_is_rejected() {
        assert!(parse_stl(b"hello world").is_err());
        assert!(parse_stl(b"solid x\nfacet normal 0 0 1\nouter loop\nvertex 0 0 oops").is_err());
        assert!(parse_stl(&[0u8; 10]).is_err());
    }
}
