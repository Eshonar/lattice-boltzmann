//! Generalised winding number (Jacobson et al. 2013) with a hierarchical far-field
//! evaluation (Barill et al. 2018) on the nodes of the triangle BVH.
//!
//! The winding number of a point is the signed solid angle the surface subtends there,
//! divided by `4 pi`. It is 1 inside and 0 outside a closed, outward-oriented surface, and it
//! degrades smoothly when the surface has holes, which makes `w > 1/2` a usable inside test
//! for meshes that are not watertight.

use std::f64::consts::PI;

use crate::bvh::Bvh;
use crate::vec3::{Aabb, Vec3};

/// Far-field acceptance: a node is replaced by its expansion when the query point is farther
/// than `BETA` times the node radius from the expansion centre.
const BETA: f64 = 2.5;

/// Multipole data of one BVH node.
#[derive(Clone, Copy)]
struct Moment {
    /// Area-weighted centroid of the node's triangles (expansion centre).
    center: Vec3,
    /// Squared distance beyond which the expansion is used.
    far2: f64,
    /// Sum of the area vectors (area times unit normal).
    n: Vec3,
    /// `t[i][j] = sum over triangles of area * (centroid - center)_i * normal_j`.
    t: [[f64; 3]; 3],
    /// `q[i][j][k]`: integral over the triangles of `(x - center)_i (x - center)_j normal_k`.
    q: [[[f64; 3]; 3]; 3],
}

impl Moment {
    const ZERO: Moment = Moment {
        center: Vec3::ZERO,
        far2: 0.0,
        n: Vec3::ZERO,
        t: [[0.0; 3]; 3],
        q: [[[0.0; 3]; 3]; 3],
    };
}

/// Per-node expansions for the winding number of the triangles of a [`Bvh`].
pub(crate) struct WindingTree {
    moments: Vec<Moment>,
}

/// Signed solid angle of triangle `(a, b, c)` seen from `q` (Van Oosterom and Strackee).
/// Positive when `q` is behind the triangle, i.e. on the side its normal points away from.
#[inline]
pub(crate) fn solid_angle(q: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f64 {
    let (a, b, c) = (a - q, b - q, c - q);
    let (la, lb, lc) = (a.norm(), b.norm(), c.norm());
    let num = a.dot(b.cross(c));
    let den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
    2.0 * num.atan2(den)
}

impl WindingTree {
    pub fn build(bvh: &Bvh) -> WindingTree {
        let nn = bvh.nodes.len();
        let mut moments = vec![Moment::ZERO; nn];
        let mut area = vec![0.0f64; nn];
        // Children follow their parent in the node array, so a reverse sweep is bottom-up.
        for i in (0..nn).rev() {
            let node = &bvh.nodes[i];
            let bbox = Aabb::new(node.lo, node.hi);
            if node.is_leaf() {
                let first = node.a as usize;
                let tris = &bvh.tris[first..first + node.n as usize];
                let mut a_sum = 0.0;
                let mut c_sum = Vec3::ZERO;
                let mut n_sum = Vec3::ZERO;
                for t in tris {
                    let av = (t[1] - t[0]).cross(t[2] - t[0]) * 0.5;
                    let a = av.norm();
                    a_sum += a;
                    c_sum += (t[0] + t[1] + t[2]) * (a / 3.0);
                    n_sum += av;
                }
                let center = if a_sum > 0.0 {
                    c_sum / a_sum
                } else {
                    bbox.center()
                };
                let mut tm = [[0.0; 3]; 3];
                let mut qm = [[[0.0; 3]; 3]; 3];
                for t in tris {
                    let av = (t[1] - t[0]).cross(t[2] - t[0]) * 0.5;
                    let g = (t[0] + t[1] + t[2]) / 3.0;
                    let d = g - center;
                    let (e0, e1, e2) = (t[0] - g, t[1] - g, t[2] - g);
                    for a in 0..3 {
                        for b in 0..3 {
                            tm[a][b] += d[a] * av[b];
                            // second moment of the triangle about `center`, per unit area
                            let second = d[a] * d[b]
                                + (e0[a] * e0[b] + e1[a] * e1[b] + e2[a] * e2[b]) / 12.0;
                            for c in 0..3 {
                                qm[a][b][c] += second * av[c];
                            }
                        }
                    }
                }
                area[i] = a_sum;
                let radius = bbox.max_distance(center);
                moments[i] = Moment {
                    center,
                    far2: BETA * BETA * radius * radius,
                    n: n_sum,
                    t: tm,
                    q: qm,
                };
            } else {
                let (l, r) = (i + 1, node.a as usize);
                let a_sum = area[l] + area[r];
                let center = if a_sum > 0.0 {
                    (moments[l].center * area[l] + moments[r].center * area[r]) / a_sum
                } else {
                    bbox.center()
                };
                let mut tm = [[0.0; 3]; 3];
                let mut qm = [[[0.0; 3]; 3]; 3];
                for ch in [l, r] {
                    let m = &moments[ch];
                    let d = m.center - center;
                    for a in 0..3 {
                        for b in 0..3 {
                            tm[a][b] += m.t[a][b] + d[a] * m.n[b];
                            for c in 0..3 {
                                qm[a][b][c] += m.q[a][b][c]
                                    + d[a] * m.t[b][c]
                                    + d[b] * m.t[a][c]
                                    + d[a] * d[b] * m.n[c];
                            }
                        }
                    }
                }
                area[i] = a_sum;
                let radius = bbox.max_distance(center);
                moments[i] = Moment {
                    center,
                    far2: BETA * BETA * radius * radius,
                    n: moments[l].n + moments[r].n,
                    t: tm,
                    q: qm,
                };
            }
        }
        WindingTree { moments }
    }

    /// Winding number at `q`.
    pub fn eval(&self, bvh: &Bvh, q: Vec3) -> f64 {
        if bvh.nodes.is_empty() {
            return 0.0;
        }
        let mut sum = 0.0;
        let mut stack = [0u32; 128];
        let mut top = 1usize;
        while top > 0 {
            top -= 1;
            let i = stack[top] as usize;
            let m = &self.moments[i];
            let r = m.center - q;
            let d2 = r.norm2();
            if d2 > m.far2 {
                // Taylor expansion of the dipole kernel f_k(r) = r_k / |r|^3 about the centre,
                // up to second order.
                let inv = 1.0 / d2;
                let inv3 = inv * inv.sqrt();
                let trace = m.t[0][0] + m.t[1][1] + m.t[2][2];
                let mut rtr = 0.0;
                let mut q_a = 0.0; // q[a][b][b] r_a
                let mut q_b = 0.0; // q[a][a][b] r_b
                let mut qrrr = 0.0;
                for a in 0..3 {
                    for b in 0..3 {
                        rtr += r[a] * m.t[a][b] * r[b];
                        q_a += m.q[a][b][b] * r[a];
                        q_b += m.q[a][a][b] * r[b];
                        for c in 0..3 {
                            qrrr += m.q[a][b][c] * r[a] * r[b] * r[c];
                        }
                    }
                }
                let first = m.n.dot(r) + trace - 3.0 * rtr * inv;
                let second = 0.5 * (15.0 * qrrr * inv - 3.0 * (2.0 * q_a + q_b)) * inv;
                sum += (first + second) * inv3;
                continue;
            }
            let node = &bvh.nodes[i];
            if node.is_leaf() {
                let first = node.a as usize;
                for t in &bvh.tris[first..first + node.n as usize] {
                    sum += solid_angle(q, t[0], t[1], t[2]);
                }
            } else {
                stack[top] = node.a;
                stack[top + 1] = i as u32 + 1;
                top += 2;
            }
        }
        sum / (4.0 * PI)
    }
}

/// Winding number by direct summation over all triangles; reference for tests.
pub fn winding_number_brute(tris: &[[Vec3; 3]], q: Vec3) -> f64 {
    tris.iter()
        .map(|t| solid_angle(q, t[0], t[1], t[2]))
        .sum::<f64>()
        / (4.0 * PI)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shapes;
    use crate::vec3::vec3;

    #[test]
    fn tree_matches_direct_sum() {
        let mut mesh = shapes::icosphere(Vec3::ZERO, 1.0, 4);
        // Open the mesh so that the winding number takes fractional values.
        mesh.triangles.truncate(mesh.triangles.len() * 3 / 4);
        let tris: Vec<[Vec3; 3]> = (0..mesh.triangles.len())
            .map(|t| mesh.triangle(t))
            .collect();
        let bvh = Bvh::build(&tris);
        let tree = WindingTree::build(&bvh);
        let mut worst: f64 = 0.0;
        let mut state = 12345u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / (1u64 << 53) as f64
        };
        for _ in 0..3000 {
            let q = vec3(4.0 * next() - 2.0, 4.0 * next() - 2.0, 4.0 * next() - 2.0);
            let exact = winding_number_brute(&tris, q);
            let fast = tree.eval(&bvh, q);
            worst = worst.max((exact - fast).abs());
        }
        println!("winding number: max |tree - direct| = {worst:.2e} (tolerance 5e-3)");
        assert!(worst < 5e-3);
    }

    #[test]
    fn closed_mesh_gives_zero_or_one() {
        let mesh = shapes::icosphere(Vec3::ZERO, 1.0, 3);
        let tris: Vec<[Vec3; 3]> = (0..mesh.triangles.len())
            .map(|t| mesh.triangle(t))
            .collect();
        let bvh = Bvh::build(&tris);
        let tree = WindingTree::build(&bvh);
        for (q, expect) in [
            (vec3(0.0, 0.0, 0.0), 1.0),
            (vec3(0.5, 0.3, -0.2), 1.0),
            (vec3(0.0, 0.0, 0.98), 1.0),
            (vec3(0.0, 0.0, 1.02), 0.0),
            (vec3(3.0, 1.0, -2.0), 0.0),
        ] {
            let w = tree.eval(&bvh, q);
            assert!(
                (w - expect).abs() < 2e-3,
                "w({q:?}) = {w}, expected {expect}"
            );
        }
    }
}
