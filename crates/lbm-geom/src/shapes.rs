//! Procedural test shapes as closed, outward-oriented triangle meshes.

use std::f64::consts::PI;

use crate::mesh::{IntMap, TriMesh};
use crate::transform::Transform;
use crate::vec3::{Vec3, vec3};

/// Sphere from a recursively subdivided icosahedron: `20 * 4^subdivisions` nearly uniform
/// triangles with every vertex on the sphere.
pub fn icosphere(center: Vec3, radius: f64, subdivisions: u32) -> TriMesh {
    let t = (1.0 + 5f64.sqrt()) / 2.0;
    let mut verts: Vec<Vec3> = [
        (-1.0, t, 0.0),
        (1.0, t, 0.0),
        (-1.0, -t, 0.0),
        (1.0, -t, 0.0),
        (0.0, -1.0, t),
        (0.0, 1.0, t),
        (0.0, -1.0, -t),
        (0.0, 1.0, -t),
        (t, 0.0, -1.0),
        (t, 0.0, 1.0),
        (-t, 0.0, -1.0),
        (-t, 0.0, 1.0),
    ]
    .iter()
    .map(|&(x, y, z)| vec3(x, y, z).normalized())
    .collect();
    let mut tris: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..subdivisions {
        let mut cache: IntMap<u64, u32> = IntMap::default();
        let mut midpoint = |a: u32, b: u32, verts: &mut Vec<Vec3>| -> u32 {
            let key = ((a.min(b) as u64) << 32) | a.max(b) as u64;
            *cache.entry(key).or_insert_with(|| {
                let m = ((verts[a as usize] + verts[b as usize]) * 0.5).normalized();
                verts.push(m);
                (verts.len() - 1) as u32
            })
        };
        let mut next = Vec::with_capacity(tris.len() * 4);
        for [a, b, c] in tris {
            let ab = midpoint(a, b, &mut verts);
            let bc = midpoint(b, c, &mut verts);
            let ca = midpoint(c, a, &mut verts);
            next.extend_from_slice(&[[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        tris = next;
    }
    for v in &mut verts {
        *v = center + *v * radius;
    }
    TriMesh::new(verts, tris)
}

/// Latitude-longitude sphere with `n_lon` segments around the z axis and `n_lat` bands from
/// pole to pole: `2 n_lon (n_lat - 1)` triangles, thin near the poles.
pub fn uv_sphere(center: Vec3, radius: f64, n_lon: usize, n_lat: usize) -> TriMesh {
    let n_lon = n_lon.max(3);
    let n_lat = n_lat.max(2);
    let mut verts = Vec::with_capacity(n_lon * (n_lat - 1) + 2);
    verts.push(center + Vec3::Z * radius);
    for i in 1..n_lat {
        let theta = PI * i as f64 / n_lat as f64;
        let (st, ct) = theta.sin_cos();
        for j in 0..n_lon {
            let phi = 2.0 * PI * j as f64 / n_lon as f64;
            let (sp, cp) = phi.sin_cos();
            verts.push(center + vec3(st * cp, st * sp, ct) * radius);
        }
    }
    verts.push(center - Vec3::Z * radius);
    let south = (verts.len() - 1) as u32;
    let ring = |i: usize, j: usize| (1 + (i - 1) * n_lon + j % n_lon) as u32;
    let mut tris = Vec::with_capacity(2 * n_lon * (n_lat - 1));
    for j in 0..n_lon {
        tris.push([0, ring(1, j), ring(1, j + 1)]);
    }
    for i in 1..n_lat - 1 {
        for j in 0..n_lon {
            let (a, b, c, d) = (
                ring(i, j),
                ring(i + 1, j),
                ring(i + 1, j + 1),
                ring(i, j + 1),
            );
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }
    for j in 0..n_lon {
        tris.push([south, ring(n_lat - 1, j + 1), ring(n_lat - 1, j)]);
    }
    TriMesh::new(verts, tris)
}

/// Axis-aligned box with two triangles per face.
pub fn cuboid(min: Vec3, max: Vec3) -> TriMesh {
    let verts = (0..8)
        .map(|i| {
            vec3(
                if i & 1 != 0 { max.x } else { min.x },
                if i & 2 != 0 { max.y } else { min.y },
                if i & 4 != 0 { max.z } else { min.z },
            )
        })
        .collect();
    let tris = vec![
        [0, 4, 6],
        [0, 6, 2],
        [1, 3, 7],
        [1, 7, 5],
        [0, 1, 5],
        [0, 5, 4],
        [2, 6, 7],
        [2, 7, 3],
        [0, 2, 3],
        [0, 3, 1],
        [4, 5, 7],
        [4, 7, 6],
    ];
    TriMesh::new(verts, tris)
}

/// Flat plate: a box of `length` (x), `thickness` (y) and `width` (z), rotated by `angle`
/// radians about `axis` through its centre and then moved to `center`.
pub fn tilted_plate(
    center: Vec3,
    length: f64,
    thickness: f64,
    width: f64,
    axis: Vec3,
    angle: f64,
) -> TriMesh {
    let half = vec3(0.5 * length, 0.5 * thickness, 0.5 * width);
    let mut m = cuboid(-half, half);
    m.transform(
        &Transform::from_axis_angle(axis, angle).then(&Transform::from_translation(center)),
    );
    m
}

/// Closed cylinder from `base` along `axis` with `n_seg` segments around and `n_axial`
/// along the axis. The caps are triangle fans around a centre vertex.
pub fn cylinder(
    base: Vec3,
    axis: Vec3,
    radius: f64,
    height: f64,
    n_seg: usize,
    n_axial: usize,
) -> TriMesh {
    let n_seg = n_seg.max(3);
    let n_axial = n_axial.max(1);
    let a = axis.normalized();
    let (t1, t2) = a.orthonormal_basis();
    let mut verts = Vec::with_capacity(n_seg * (n_axial + 1) + 2);
    for k in 0..=n_axial {
        let z = height * k as f64 / n_axial as f64;
        for j in 0..n_seg {
            let phi = 2.0 * PI * j as f64 / n_seg as f64;
            verts.push(base + t1 * (radius * phi.cos()) + t2 * (radius * phi.sin()) + a * z);
        }
    }
    let bottom = verts.len() as u32;
    verts.push(base);
    let top = verts.len() as u32;
    verts.push(base + a * height);
    let at = |j: usize, k: usize| (k * n_seg + j % n_seg) as u32;
    let mut tris = Vec::with_capacity(2 * n_seg * (n_axial + 1));
    for k in 0..n_axial {
        for j in 0..n_seg {
            tris.push([at(j, k), at(j + 1, k), at(j + 1, k + 1)]);
            tris.push([at(j, k), at(j + 1, k + 1), at(j, k + 1)]);
        }
    }
    for j in 0..n_seg {
        tris.push([bottom, at(j + 1, 0), at(j, 0)]);
        tris.push([top, at(j, n_axial), at(j + 1, n_axial)]);
    }
    TriMesh::new(verts, tris)
}

/// NACA 4-digit section with unit chord and a closed (sharp) trailing edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Naca4 {
    /// Maximum camber as a fraction of the chord.
    pub m: f64,
    /// Chordwise position of maximum camber.
    pub p: f64,
    /// Maximum thickness as a fraction of the chord.
    pub t: f64,
}

impl Naca4 {
    /// Parses a designation such as `"0012"` or `"2412"`.
    pub fn parse(code: &str) -> Option<Naca4> {
        let d: Vec<u32> = code
            .trim()
            .chars()
            .map(|c| c.to_digit(10))
            .collect::<Option<_>>()?;
        if d.len() != 4 {
            return None;
        }
        Some(Naca4 {
            m: d[0] as f64 / 100.0,
            p: d[1] as f64 / 10.0,
            t: (10 * d[2] + d[3]) as f64 / 100.0,
        })
    }

    /// Half thickness at chord fraction `x`. The last coefficient is -0.1036 instead of the
    /// original -0.1015 so that the thickness is exactly zero at `x = 1`.
    pub fn half_thickness(&self, x: f64) -> f64 {
        5.0 * self.t
            * (0.2969 * x.max(0.0).sqrt()
                + x * (-0.1260 + x * (-0.3516 + x * (0.2843 - 0.1036 * x))))
    }

    /// Camber line height and slope at chord fraction `x`.
    pub fn camber(&self, x: f64) -> (f64, f64) {
        let (m, p) = (self.m, self.p);
        if m == 0.0 || p <= 0.0 || p >= 1.0 {
            return (0.0, 0.0);
        }
        if x < p {
            (
                m / (p * p) * (2.0 * p * x - x * x),
                2.0 * m / (p * p) * (p - x),
            )
        } else {
            let q = (1.0 - p) * (1.0 - p);
            (
                m / q * ((1.0 - 2.0 * p) + 2.0 * p * x - x * x),
                2.0 * m / q * (p - x),
            )
        }
    }

    /// Point of the upper (`upper = true`) or lower surface for the camber-line station `x`.
    pub fn surface_point(&self, x: f64, upper: bool) -> (f64, f64) {
        let yt = self.half_thickness(x);
        let (yc, dyc) = self.camber(x);
        let theta = dyc.atan();
        let (s, c) = theta.sin_cos();
        if upper {
            (x - yt * s, yc + yt * c)
        } else {
            (x + yt * s, yc - yt * c)
        }
    }

    /// Closed section polygon with `2 n` points, counter-clockwise seen from +z: trailing
    /// edge, upper surface to the leading edge, lower surface back. Stations are cosine
    /// spaced, so points cluster at both ends.
    pub fn polygon(&self, n: usize) -> Vec<(f64, f64)> {
        let n = n.max(2);
        let station = |i: usize| 0.5 * (1.0 - (PI * i as f64 / n as f64).cos());
        let mut pts = Vec::with_capacity(2 * n);
        pts.push((1.0, 0.0));
        for i in (1..n).rev() {
            pts.push(self.surface_point(station(i), true));
        }
        pts.push((0.0, 0.0));
        for i in 1..n {
            pts.push(self.surface_point(station(i), false));
        }
        pts
    }
}

/// NACA 4-digit wing of constant section: leading edge on the z axis, chord along +x, span
/// from `z = 0` to `z = span`, `n_chord` panels per surface (cosine spacing) and `n_span`
/// panels along the span. The trailing edge is a single sharp edge and both tips are capped.
pub fn naca4_wing(section: Naca4, chord: f64, span: f64, n_chord: usize, n_span: usize) -> TriMesh {
    let n = n_chord.max(2);
    let n_span = n_span.max(1);
    let loop_pts = section.polygon(n);
    let m = loop_pts.len(); // 2 n
    let mut verts = Vec::with_capacity(m * (n_span + 1));
    for k in 0..=n_span {
        let z = span * k as f64 / n_span as f64;
        for &(x, y) in &loop_pts {
            verts.push(vec3(x * chord, y * chord, z));
        }
    }
    let at = |j: usize, k: usize| (k * m + j % m) as u32;
    let mut tris = Vec::with_capacity(2 * m * n_span + 4 * (n - 1));
    for k in 0..n_span {
        for j in 0..m {
            tris.push([at(j, k), at(j + 1, k), at(j + 1, k + 1)]);
            tris.push([at(j, k), at(j + 1, k + 1), at(j, k + 1)]);
        }
    }
    // Tip caps: strips between upper and lower points of the same station. Station i of the
    // upper surface is loop point n - i, of the lower surface n + i (both ends are shared).
    let upper = |i: usize| (n - i) % m;
    let lower = |i: usize| (n + i) % m;
    for i in 0..n {
        let (l0, l1, u1, u0) = (lower(i), lower(i + 1), upper(i + 1), upper(i));
        let mut cap = Vec::with_capacity(2);
        if l1 != u1 {
            cap.push([l0, l1, u1]);
        }
        if l0 != u0 {
            cap.push([l0, u1, u0]);
        }
        for [a, b, c] in cap {
            tris.push([at(a, n_span), at(b, n_span), at(c, n_span)]);
            tris.push([at(a, 0), at(c, 0), at(b, 0)]);
        }
    }
    TriMesh::new(verts, tris)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_closed(m: &TriMesh, what: &str) {
        let d = m.diagnostics();
        assert!(d.is_closed_oriented(), "{what}: {d}");
        assert!(d.signed_volume > 0.0, "{what}: normals point inwards");
        assert_eq!(
            (
                d.degenerate_triangles,
                d.duplicate_triangles,
                d.unreferenced_vertices
            ),
            (0, 0, 0),
            "{what}"
        );
    }

    #[test]
    fn shapes_are_closed_and_outward() {
        let ico = icosphere(Vec3::ZERO, 1.0, 3);
        assert_eq!(ico.triangles.len(), 20 * 64);
        assert_closed(&ico, "icosphere");
        let uv = uv_sphere(vec3(1.0, 2.0, 3.0), 0.5, 24, 12);
        assert_eq!(uv.triangles.len(), 2 * 24 * 11);
        assert_closed(&uv, "uv sphere");
        let b = cuboid(vec3(-1.0, -2.0, -3.0), vec3(1.0, 2.0, 3.0));
        assert_closed(&b, "cuboid");
        assert!((b.signed_volume() - 48.0).abs() < 1e-12 && (b.area() - 88.0).abs() < 1e-12);
        let c = cylinder(Vec3::ZERO, vec3(1.0, 1.0, 0.0), 0.5, 2.0, 64, 4);
        assert_closed(&c, "cylinder");
        let v = PI * 0.25 * 2.0;
        assert!(
            (c.signed_volume() - v).abs() < 4e-3 * v,
            "cylinder volume {}",
            c.signed_volume()
        );
        let p = tilted_plate(vec3(0.3, 0.0, 0.0), 1.0, 0.02, 0.5, Vec3::Z, 0.2);
        assert_closed(&p, "plate");
        assert!((p.signed_volume() - 0.01).abs() < 1e-15);
        for code in ["0012", "2412", "4415"] {
            let w = naca4_wing(Naca4::parse(code).unwrap(), 1.0, 0.5, 60, 3);
            assert_closed(&w, code);
        }
    }

    #[test]
    fn naca_section_area_and_trailing_edge() {
        let s = Naca4::parse("0012").unwrap();
        assert!(s.half_thickness(1.0).abs() < 1e-16);
        // closed-form area of the symmetric section: 2 * integral of the half thickness
        let exact = 10.0
            * s.t
            * (0.2969 * 2.0 / 3.0 - 0.1260 / 2.0 - 0.3516 / 3.0 + 0.2843 / 4.0 - 0.1036 / 5.0);
        let w = naca4_wing(s, 1.0, 1.0, 400, 1);
        let rel = (w.signed_volume() - exact).abs() / exact;
        println!(
            "NACA0012 section area: mesh {:.8} exact {:.8} rel err {:.2e}",
            w.signed_volume(),
            exact,
            rel
        );
        assert!(rel < 2e-4);
        assert_eq!(Naca4::parse("24x2"), None);
    }
}
