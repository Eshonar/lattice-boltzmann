//! Wavefront OBJ reader (positions and faces only) and writer.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::error::{GeomError, Result};
use crate::mesh::TriMesh;
use crate::vec3::{Vec3, vec3};

/// Parses OBJ text. Polygons are split into a triangle fan around their first vertex, which
/// is exact for convex faces. Texture coordinates, normals, groups, smoothing groups and
/// materials are ignored.
pub fn parse_obj(text: &str) -> Result<TriMesh> {
    let mut vertices: Vec<Vec3> = Vec::new();
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    let mut face: Vec<u32> = Vec::with_capacity(8);
    let mut pending = String::new();

    for (line_no, raw) in text.lines().enumerate() {
        // A trailing backslash continues the statement on the next line.
        let line: &str = if let Some(stripped) = raw.trim_end().strip_suffix('\\') {
            pending.push_str(stripped);
            pending.push(' ');
            continue;
        } else if !pending.is_empty() {
            pending.push_str(raw);
            pending.as_str()
        } else {
            raw
        };
        let err = |msg: String| GeomError::Parse(format!("OBJ line {}: {msg}", line_no + 1));

        let mut it = line.split_whitespace();
        match it.next() {
            Some("v") => {
                let mut c = [0.0f64; 3];
                for x in &mut c {
                    let tok = it
                        .next()
                        .ok_or_else(|| err("vertex with fewer than three coordinates".into()))?;
                    *x = tok
                        .parse::<f64>()
                        .ok()
                        .filter(|v| v.is_finite())
                        .ok_or_else(|| err(format!("bad coordinate '{tok}'")))?;
                }
                vertices.push(vec3(c[0], c[1], c[2]));
            }
            Some("f") => {
                face.clear();
                for tok in it {
                    let idx = tok.split('/').next().unwrap_or("");
                    let i: i64 = idx
                        .parse()
                        .map_err(|_| err(format!("bad face index '{tok}'")))?;
                    let n = vertices.len() as i64;
                    // Positive indices count from 1, negative ones back from the last vertex.
                    let v = if i > 0 { i - 1 } else { n + i };
                    if i == 0 || v < 0 || v >= n {
                        return Err(err(format!(
                            "face index '{tok}' is out of range (vertices so far: {n})"
                        )));
                    }
                    face.push(v as u32);
                }
                if face.len() < 3 {
                    return Err(err("face with fewer than three vertices".into()));
                }
                for k in 1..face.len() - 1 {
                    triangles.push([face[0], face[k], face[k + 1]]);
                }
            }
            _ => {}
        }
        pending.clear();
    }
    Ok(TriMesh::new(vertices, triangles))
}

/// Reads an OBJ file.
pub fn read_obj(path: &Path) -> Result<TriMesh> {
    let bytes = std::fs::read(path)?;
    parse_obj(&String::from_utf8_lossy(&bytes))
}

/// OBJ text of a mesh with full `f64` precision.
pub fn obj_string(mesh: &TriMesh) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(mesh.vertices.len() * 72 + mesh.triangles.len() * 24);
    for v in &mesh.vertices {
        let _ = writeln!(s, "v {:.16e} {:.16e} {:.16e}", v.x, v.y, v.z);
    }
    for t in &mesh.triangles {
        let _ = writeln!(s, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1);
    }
    s
}

/// Writes an OBJ file.
pub fn write_obj(path: &Path, mesh: &TriMesh) -> Result<()> {
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(obj_string(mesh).as_bytes())?;
    f.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quads_slashes_and_negative_indices() {
        let text = "\
# unit square as one quad, then a triangle with relative indices
mtllib ignored.mtl
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
vn 0 0 1
vt 0 0
usemtl steel
f 1/1/1 2/1/1 3//1 4
v 0 0 1
f -1 -5 \\
  -4
";
        let m = parse_obj(text).unwrap();
        assert_eq!(m.vertices.len(), 5);
        assert_eq!(m.triangles, vec![[0, 1, 2], [0, 2, 3], [4, 0, 1]]);
    }

    #[test]
    fn bad_input_is_an_error() {
        assert!(parse_obj("v 0 0\n").is_err());
        assert!(parse_obj("v 0 0 0\nf 1 2 3\n").is_err());
        assert!(parse_obj("v 0 0 0\nv 1 0 0\nf 1 2\n").is_err());
        assert!(parse_obj("v 0 0 0\nf 0 1 1\n").is_err());
    }

    #[test]
    fn writer_round_trips() {
        let m = TriMesh::new(
            vec![
                vec3(0.1, 0.2, 0.3),
                vec3(1.0, 0.0, 1e-9),
                vec3(-2.5, 1.0 / 3.0, 4.0),
            ],
            vec![[0, 1, 2]],
        );
        assert_eq!(parse_obj(&obj_string(&m)).unwrap(), m);
    }
}
