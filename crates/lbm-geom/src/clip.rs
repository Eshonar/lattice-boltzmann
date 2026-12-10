//! Clipping an axis-aligned box and its faces by a half-space.
//!
//! The exact fluid part of a box under one plane. The cell reconstruction in `cutcell` is
//! checked against it. The fluid part of the box is where `s(x) = n . x + offset >= 0`, with
//! `n` the unit normal pointing into the fluid.
//!
//! A face whose four corners all lie on the plane is treated as closed: the wall coincides
//! with that face. A box with the wall on one of its faces therefore comes out either full
//! with wall area equal to the face (fluid side) or empty without wall area (solid side).

use crate::vec3::{Vec3, vec3};

/// Values of `s` closer to zero than this, relative to the box size, count as zero.
const SNAP: f64 = 1e-9;

/// Corner `c` of the box: bit 0, 1, 2 select `hi` on the x, y, z axis.
#[inline]
fn corner(lo: Vec3, hi: Vec3, c: usize) -> Vec3 {
    vec3(
        if c & 1 != 0 { hi.x } else { lo.x },
        if c & 2 != 0 { hi.y } else { lo.y },
        if c & 4 != 0 { hi.z } else { lo.z },
    )
}

/// Corner indices of the six faces in the order -x, +x, -y, +y, -z, +z, each listed around
/// the face.
const FACE_CORNERS: [[usize; 4]; 6] = [
    [0, 2, 6, 4],
    [1, 3, 7, 5],
    [0, 1, 5, 4],
    [2, 3, 7, 6],
    [0, 1, 3, 2],
    [4, 5, 7, 6],
];

/// The twelve edges as corner pairs.
const EDGES: [[usize; 2]; 12] = [
    [0, 1],
    [2, 3],
    [4, 5],
    [6, 7],
    [0, 2],
    [1, 3],
    [4, 6],
    [5, 7],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
];

/// Result of [`clip_box`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxCut {
    /// Volume of the fluid part.
    pub volume: f64,
    /// Area of the plane inside the box (the wall).
    pub area: f64,
    /// Centroid of the wall polygon; the box centre when there is no wall.
    pub centroid: Vec3,
    /// Fluid area of the faces -x, +x, -y, +y, -z, +z.
    pub face_area: [f64; 6],
    /// The face the plane coincides with, if any. `area` and `centroid` then describe that
    /// face (on the fluid side) and nothing lies strictly inside the box.
    pub on_face: Option<usize>,
}

/// Area of the part of a planar convex quadrilateral where the linear function with corner
/// values `s` is non-negative. Zero when all four corners have `s == 0`.
pub fn clip_quad(p: &[Vec3; 4], s: &[f64; 4]) -> f64 {
    if s.iter().all(|&v| v == 0.0) {
        return 0.0;
    }
    let mut out = [Vec3::ZERO; 8];
    let mut n = 0;
    for i in 0..4 {
        let j = (i + 1) % 4;
        let (si, sj) = (s[i], s[j]);
        if si >= 0.0 {
            out[n] = p[i];
            n += 1;
        }
        if (si > 0.0 && sj < 0.0) || (si < 0.0 && sj > 0.0) {
            let t = si / (si - sj);
            out[n] = p[i] + (p[j] - p[i]) * t;
            n += 1;
        }
    }
    if n < 3 {
        return 0.0;
    }
    let mut a = Vec3::ZERO;
    for i in 1..n - 1 {
        a += (out[i] - out[0]).cross(out[i + 1] - out[0]);
    }
    0.5 * a.norm()
}

/// Snaps values within `tol` of zero to zero.
#[inline]
fn snap(v: f64, tol: f64) -> f64 {
    if v.abs() <= tol { 0.0 } else { v }
}

/// Values of `s(x) = n . x + offset` at the eight corners, snapped to zero near the plane.
fn corner_values(lo: Vec3, hi: Vec3, n: Vec3, offset: f64) -> [f64; 8] {
    let tol = SNAP * (hi - lo).max_component();
    let mut s = [0.0; 8];
    for (c, v) in s.iter_mut().enumerate() {
        *v = snap(n.dot(corner(lo, hi, c)) + offset, tol);
    }
    s
}

/// Corners of the polygon the plane cuts out of the box (plane crossings of the edges and
/// corners on the plane) ordered by angle around `n`, their number and their mean. Fewer
/// than three corners mean there is no polygon.
fn plane_ring(lo: Vec3, hi: Vec3, n: Vec3, s: &[f64; 8]) -> ([Vec3; 12], usize, Vec3) {
    let mut pts = [Vec3::ZERO; 12];
    let mut np = 0;
    for e in EDGES {
        let (sa, sb) = (s[e[0]], s[e[1]]);
        if (sa > 0.0 && sb < 0.0) || (sa < 0.0 && sb > 0.0) {
            let (pa, pb) = (corner(lo, hi, e[0]), corner(lo, hi, e[1]));
            pts[np] = pa + (pb - pa) * (sa / (sa - sb));
            np += 1;
        }
    }
    for (c, &v) in s.iter().enumerate() {
        if v == 0.0 && np < 12 {
            pts[np] = corner(lo, hi, c);
            np += 1;
        }
    }
    let mut mean = Vec3::ZERO;
    if np >= 3 {
        for p in &pts[..np] {
            mean += *p;
        }
        mean = mean / np as f64;
        let (t1, t2) = n.orthonormal_basis();
        let mut ring = [(0.0f64, Vec3::ZERO); 12];
        for (r, &p) in ring.iter_mut().zip(&pts[..np]) {
            *r = ((p - mean).dot(t2).atan2((p - mean).dot(t1)), p);
        }
        ring[..np].sort_by(|a, b| a.0.total_cmp(&b.0));
        for (p, r) in pts.iter_mut().zip(&ring[..np]) {
            *p = r.1;
        }
    }
    (pts, np, mean)
}

/// Fluid part of the box `[lo, hi]` under the plane `s(x) = n . x + offset`, `n` of unit
/// length. A zero `n` gives a full box for `offset >= 0` and an empty one otherwise.
pub fn clip_box(lo: Vec3, hi: Vec3, n: Vec3, offset: f64) -> BoxCut {
    let size = hi - lo;
    let full = [
        size.y * size.z,
        size.y * size.z,
        size.x * size.z,
        size.x * size.z,
        size.x * size.y,
        size.x * size.y,
    ];
    let center = (lo + hi) * 0.5;
    let s = corner_values(lo, hi, n, offset);
    let any_pos = s.iter().any(|v| *v > 0.0);
    let any_neg = s.iter().any(|v| *v < 0.0);
    if !any_pos && !any_neg && n.norm2() == 0.0 {
        // No plane at all: decide by the sign of the offset.
        let v = if offset >= 0.0 {
            size.x * size.y * size.z
        } else {
            0.0
        };
        let fa = if offset >= 0.0 { full } else { [0.0; 6] };
        return BoxCut {
            volume: v,
            area: 0.0,
            centroid: center,
            face_area: fa,
            on_face: None,
        };
    }

    let mut face_area = [0.0; 6];
    let mut on_face = None;
    let mut area_vec = Vec3::ZERO;
    let mut volume3 = 0.0;
    // A point of the plane, used as the origin of the divergence theorem so that the wall
    // polygon does not contribute to the volume.
    let on_plane = n * (-offset);
    for f in 0..6 {
        let idx = FACE_CORNERS[f];
        let p = [
            corner(lo, hi, idx[0]),
            corner(lo, hi, idx[1]),
            corner(lo, hi, idx[2]),
            corner(lo, hi, idx[3]),
        ];
        let sv = [s[idx[0]], s[idx[1]], s[idx[2]], s[idx[3]]];
        if sv == [0.0; 4] {
            on_face = Some(f);
        }
        let a = clip_quad(&p, &sv).min(full[f]);
        face_area[f] = a;
        let axis = f / 2;
        let sign = if f % 2 == 0 { -1.0 } else { 1.0 };
        let plane_coord = if f % 2 == 0 { lo[axis] } else { hi[axis] };
        area_vec[axis] += sign * a;
        volume3 += sign * (plane_coord - on_plane[axis]) * a;
    }
    let box_volume = size.x * size.y * size.z;
    let volume = (volume3 / 3.0).clamp(0.0, box_volume);
    // The fluid region is closed: the wall polygon's area vector balances the open faces.
    let area = n.dot(area_vec).max(0.0);

    let mut centroid = center;
    if area > 0.0 {
        let (ring, np, mean) = plane_ring(lo, hi, n, &s);
        if np >= 3 {
            let mut wsum = 0.0;
            let mut csum = Vec3::ZERO;
            for i in 0..np {
                let (a, b) = (ring[i], ring[(i + 1) % np]);
                let w = (a - mean).cross(b - mean).dot(n);
                wsum += w;
                csum += (mean + a + b) * (w / 3.0);
            }
            centroid = if wsum.abs() > 0.0 { csum / wsum } else { mean };
        }
    }
    BoxCut {
        volume,
        area,
        centroid,
        face_area,
        on_face,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LO: Vec3 = vec3(-0.5, -0.5, -0.5);
    const HI: Vec3 = vec3(0.5, 0.5, 0.5);

    #[test]
    fn axis_plane_through_the_middle() {
        let c = clip_box(LO, HI, Vec3::X, 0.0);
        assert!((c.volume - 0.5).abs() < 1e-14);
        assert!((c.area - 1.0).abs() < 1e-14);
        assert!(c.centroid.norm() < 1e-14);
        assert_eq!(c.on_face, None);
        assert_eq!(c.face_area[0], 0.0);
        assert!((c.face_area[1] - 1.0).abs() < 1e-14);
        for a in &c.face_area[2..] {
            assert!((a - 0.5).abs() < 1e-14);
        }
    }

    #[test]
    fn wall_on_a_face() {
        // fluid side: the plane is the -x face, fluid towards +x
        let c = clip_box(LO, HI, Vec3::X, 0.5);
        assert_eq!(c.volume, 1.0);
        assert!((c.area - 1.0).abs() < 1e-14);
        assert_eq!(c.face_area, [0.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(c.on_face, Some(0));
        assert!((c.centroid - vec3(-0.5, 0.0, 0.0)).norm() < 1e-14);
        // solid side: the plane is the +x face, fluid beyond it
        let c = clip_box(LO, HI, Vec3::X, -0.5);
        assert_eq!(c.volume, 0.0);
        assert_eq!(c.area, 0.0);
        assert_eq!(c.face_area, [0.0; 6]);
        // rounding noise in the offset does not change the outcome
        let c = clip_box(LO, HI, Vec3::X, 0.5 - 1e-13);
        assert!((c.volume - 1.0).abs() < 1e-12);
        assert_eq!(c.face_area[0], 0.0);
        assert_eq!(c.on_face, Some(0));
    }

    #[test]
    fn corner_cut_matches_the_tetrahedron() {
        // plane x + y + z = -1 + h cuts a corner tetrahedron with legs h * sqrt(3) / ... :
        // with unit normal n = (1,1,1)/sqrt(3) and s = n.x + offset, the solid part is the
        // tetrahedron at the corner (-0.5,-0.5,-0.5) with leg length L.
        let n = vec3(1.0, 1.0, 1.0).normalized();
        let leg = 0.6;
        let offset = (1.5 - leg) / 3.0f64.sqrt();
        let c = clip_box(LO, HI, n, offset);
        let tet = leg * leg * leg / 6.0;
        assert!(
            (c.volume - (1.0 - tet)).abs() < 1e-13,
            "volume {}",
            c.volume
        );
        let tri = 3.0f64.sqrt() / 2.0 * leg * leg;
        assert!((c.area - tri).abs() < 1e-13, "area {}", c.area);
        let expect = vec3(-0.5 + leg / 3.0, -0.5 + leg / 3.0, -0.5 + leg / 3.0);
        assert!((c.centroid - expect).norm() < 1e-13);
        for f in [0, 2, 4] {
            assert!((c.face_area[f] - (1.0 - leg * leg / 2.0)).abs() < 1e-13);
        }
    }

    #[test]
    fn random_planes_agree_with_sampling() {
        let mut state = 99u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / (1u64 << 53) as f64
        };
        let m = 40;
        let mut worst: f64 = 0.0;
        for _ in 0..40 {
            let n = vec3(2.0 * next() - 1.0, 2.0 * next() - 1.0, 2.0 * next() - 1.0).normalized();
            let offset = 1.2 * (next() - 0.5);
            let c = clip_box(LO, HI, n, offset);
            let mut inside = 0usize;
            for i in 0..m {
                for j in 0..m {
                    for k in 0..m {
                        let p = vec3(
                            (i as f64 + 0.5) / m as f64 - 0.5,
                            (j as f64 + 0.5) / m as f64 - 0.5,
                            (k as f64 + 0.5) / m as f64 - 0.5,
                        );
                        inside += (n.dot(p) + offset >= 0.0) as usize;
                    }
                }
            }
            let sampled = inside as f64 / (m * m * m) as f64;
            worst = worst.max((c.volume - sampled).abs());
            // closure of the fluid region
            let av = vec3(
                c.face_area[1] - c.face_area[0],
                c.face_area[3] - c.face_area[2],
                c.face_area[5] - c.face_area[4],
            );
            assert!((av - n * c.area).norm() < 1e-12);
        }
        println!("clip_box: max |volume - sampled| = {worst:.2e} (tolerance 2e-3, sampling error)");
        assert!(worst < 2e-3);
    }
}
