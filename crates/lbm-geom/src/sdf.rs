//! Signed distance and wall normal of a triangle surface.
//!
//! Sign convention: the distance is positive in the fluid and negative in the solid, and the
//! normal points from the wall into the fluid (it is the gradient of the signed distance).

use crate::bvh::{Bvh, ClosestHit, Feature};
use crate::mesh::{EdgeTopology, NO_TWIN, TriMesh};
use crate::vec3::{Aabb, Vec3, vec3};
use crate::winding::WindingTree;

/// How the inside of the mesh is told from the outside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignMethod {
    /// Angle-weighted pseudo-normal of the closest feature (Baerentzen and Aanaes 2005).
    /// Exact for a closed, consistently oriented mesh; cheap.
    PseudoNormal,
    /// Generalised winding number above one half. Tolerates holes, self-intersections and
    /// open edges, at the price of a second tree traversal per query.
    Winding,
}

/// Which side of the surface the fluid is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FluidSide {
    /// Flow around the body: the fluid is outside the mesh.
    Outside,
    /// Flow in a duct or cavity: the fluid is inside the mesh.
    Inside,
}

/// Options of [`Surface::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceOptions {
    /// `None` picks `PseudoNormal` for a closed, consistently oriented mesh and `Winding`
    /// otherwise.
    pub sign: Option<SignMethod>,
    pub fluid: FluidSide,
}

impl Default for SurfaceOptions {
    fn default() -> Self {
        SurfaceOptions {
            sign: None,
            fluid: FluidSide::Outside,
        }
    }
}

/// One signed-distance query.
#[derive(Clone, Copy, Debug)]
pub struct SdfSample {
    /// Signed distance, positive in the fluid.
    pub distance: f64,
    /// Unit vector from the wall into the fluid.
    pub normal: Vec3,
    /// Closest point of the surface.
    pub closest: Vec3,
    /// Triangle the closest point lies on.
    pub tri: u32,
    pub feature: Feature,
}

/// A triangle surface prepared for distance queries. Immutable and shareable across threads.
pub struct Surface {
    bvh: Bvh,
    winding: Option<WindingTree>,
    triangles: Vec<[u32; 3]>,
    face_normal: Vec<Vec3>,
    /// Pseudo-normal of edge `k` of triangle `t` at `3 t + k`.
    edge_normal: Vec<Vec3>,
    vertex_normal: Vec<Vec3>,
    sign: SignMethod,
    fluid: FluidSide,
    bounds: Aabb,
    area: f64,
    /// Distances below this count as "on the surface".
    tiny: f64,
}

impl Surface {
    /// Prepares a mesh. The triangle normals are expected to point out of the solid when the
    /// pseudo-normal sign is used; the winding number only needs a consistent orientation.
    pub fn new(mesh: &TriMesh, opts: SurfaceOptions) -> Surface {
        let nt = mesh.triangles.len();
        let tris: Vec<[Vec3; 3]> = (0..nt).map(|t| mesh.triangle(t)).collect();
        let bvh = Bvh::build(&tris);
        let diag = mesh.diagnostics();
        let sign = opts.sign.unwrap_or(if diag.is_closed_oriented() {
            SignMethod::PseudoNormal
        } else {
            SignMethod::Winding
        });

        let face_normal: Vec<Vec3> = tris
            .iter()
            .map(|t| (t[1] - t[0]).cross(t[2] - t[0]).normalized())
            .collect();
        let topo = EdgeTopology::build(&mesh.triangles);
        let mut edge_normal = vec![Vec3::ZERO; 3 * nt];
        for h in 0..3 * nt {
            let mut n = face_normal[h / 3];
            let twin = topo.twin[h];
            if twin != NO_TWIN {
                n += face_normal[twin as usize / 3];
            }
            // Two faces folded onto each other cancel: fall back to this face's normal.
            edge_normal[h] = n.try_normalized().unwrap_or(face_normal[h / 3]);
        }
        let mut vertex_normal = vec![Vec3::ZERO; mesh.vertices.len()];
        for (t, tri) in tris.iter().enumerate() {
            for k in 0..3 {
                let e1 = (tri[(k + 1) % 3] - tri[k]).normalized();
                let e2 = (tri[(k + 2) % 3] - tri[k]).normalized();
                let angle = e1.dot(e2).clamp(-1.0, 1.0).acos();
                vertex_normal[mesh.triangles[t][k] as usize] += face_normal[t] * angle;
            }
        }
        for n in &mut vertex_normal {
            *n = n.normalized();
        }

        let bounds = bvh.bounds();
        let winding = (sign == SignMethod::Winding).then(|| WindingTree::build(&bvh));
        Surface {
            bvh,
            winding,
            triangles: mesh.triangles.clone(),
            face_normal,
            edge_normal,
            vertex_normal,
            sign,
            fluid: opts.fluid,
            bounds,
            area: mesh.area(),
            tiny: 1e-12 * bounds.diagonal().max(f64::MIN_POSITIVE),
        }
    }

    pub fn sign_method(&self) -> SignMethod {
        self.sign
    }

    pub fn fluid_side(&self) -> FluidSide {
        self.fluid
    }

    /// Bounding box of the surface.
    pub fn bounds(&self) -> Aabb {
        self.bounds
    }

    /// Total area of the triangles.
    pub fn area(&self) -> f64 {
        self.area
    }

    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// True when some triangle intersects the box.
    pub fn intersects_box(&self, bx: &Aabb) -> bool {
        self.bvh.intersects_box(bx)
    }

    /// Outward pseudo-normal of the feature a closest point lies on.
    fn pseudo_normal(&self, hit: &ClosestHit) -> Vec3 {
        let t = hit.tri as usize;
        let n = match hit.feature {
            Feature::Face => self.face_normal[t],
            Feature::Edge(k) => self.edge_normal[3 * t + k as usize],
            Feature::Vertex(k) => self.vertex_normal[self.triangles[t][k as usize] as usize],
        };
        if n.norm2() > 0.0 {
            n
        } else {
            self.face_normal[t]
        }
    }

    fn finish(&self, p: Vec3, hit: ClosestHit) -> SdfSample {
        let dist = hit.dist2.sqrt();
        let delta = p - hit.point;
        let pseudo = self.pseudo_normal(&hit);
        // +1 outside the mesh, -1 inside
        let side = match self.sign {
            SignMethod::PseudoNormal => {
                if delta.dot(pseudo) >= 0.0 {
                    1.0
                } else {
                    -1.0
                }
            }
            SignMethod::Winding => {
                if dist <= self.tiny {
                    1.0
                } else {
                    let w = self
                        .winding
                        .as_ref()
                        .map_or(0.0, |tree| tree.eval(&self.bvh, p));
                    if w > 0.5 { -1.0 } else { 1.0 }
                }
            }
        };
        // gradient of the mesh's signed distance (positive outside)
        let outward = if dist > self.tiny {
            delta * (side / dist)
        } else {
            pseudo
        };
        let flip = if self.fluid == FluidSide::Outside {
            1.0
        } else {
            -1.0
        };
        SdfSample {
            distance: flip * side * dist,
            normal: outward * flip,
            closest: hit.point,
            tri: hit.tri,
            feature: hit.feature,
        }
    }

    /// Signed distance, normal and closest point at `p`. `None` only for an empty surface.
    pub fn sample(&self, p: Vec3) -> Option<SdfSample> {
        self.bvh
            .closest(p, f64::INFINITY)
            .map(|hit| self.finish(p, hit))
    }

    /// Like [`Surface::sample`], but gives up (`None`) when the surface is farther than
    /// `max_distance`. Cheaper far from the surface.
    pub fn sample_within(&self, p: Vec3, max_distance: f64) -> Option<SdfSample> {
        self.bvh
            .closest(p, max_distance * max_distance)
            .map(|hit| self.finish(p, hit))
    }

    /// Signed distance at `p`; `+inf` for an empty surface.
    pub fn distance(&self, p: Vec3) -> f64 {
        self.sample(p).map_or(f64::INFINITY, |s| s.distance)
    }

    /// Sum of the two principal curvatures of the level set through `p`, estimated as the
    /// Laplacian of the signed distance with a 7-point stencil of spacing `h`. Positive where
    /// the wall is convex towards the fluid (outside a sphere of radius `R` it is `2 / r`).
    pub fn curvature(&self, p: Vec3, h: f64) -> f64 {
        let c = self.distance(p);
        let mut sum = -6.0 * c;
        for a in 0..3 {
            let mut e = Vec3::ZERO;
            e[a] = h;
            sum += self.distance(p + e) + self.distance(p - e);
        }
        sum / (h * h)
    }
}

/// Uniform Cartesian frame of one refinement level. Cell `(i, j, k)` spans
/// `origin + (i..i+1, j..j+1, k..k+1) * dx`. Coordinates are always computed from integer
/// indices with the same expressions, so that two patches sharing a face or a cell obtain
/// bit-identical positions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridFrame {
    pub origin: Vec3,
    pub dx: f64,
}

impl GridFrame {
    pub fn new(origin: Vec3, dx: f64) -> GridFrame {
        GridFrame { origin, dx }
    }

    /// Position of the lattice point with the given half-integer index `idx2 / 2` per axis.
    /// Cell centres have odd `idx2`, cell faces and corners even ones.
    #[inline]
    pub fn point2(&self, idx2: [i64; 3]) -> Vec3 {
        vec3(
            self.origin.x + 0.5 * idx2[0] as f64 * self.dx,
            self.origin.y + 0.5 * idx2[1] as f64 * self.dx,
            self.origin.z + 0.5 * idx2[2] as f64 * self.dx,
        )
    }

    /// Position of node `idx` of the lattice refined `s` times per cell edge:
    /// `origin + idx * dx / s`. With `s = 1` these are the cell corners.
    #[inline]
    pub fn node(&self, idx: [i64; 3], s: u32) -> Vec3 {
        let h = self.dx / s as f64;
        vec3(
            self.origin.x + idx[0] as f64 * h,
            self.origin.y + idx[1] as f64 * h,
            self.origin.z + idx[2] as f64 * h,
        )
    }

    /// Centre of cell `(i, j, k)`.
    #[inline]
    pub fn cell_center(&self, cell: [i64; 3]) -> Vec3 {
        self.point2([2 * cell[0] + 1, 2 * cell[1] + 1, 2 * cell[2] + 1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shapes;

    fn rng(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / (1u64 << 53) as f64
        }
    }

    #[test]
    fn sphere_distance_and_normal() {
        let mesh = shapes::icosphere(Vec3::ZERO, 1.0, 5);
        for sign in [SignMethod::PseudoNormal, SignMethod::Winding] {
            let surf = Surface::new(
                &mesh,
                SurfaceOptions {
                    sign: Some(sign),
                    fluid: FluidSide::Outside,
                },
            );
            let mut next = rng(7);
            let (mut worst_d, mut worst_n): (f64, f64) = (0.0, 0.0);
            for _ in 0..4000 {
                let p = vec3(3.0 * next() - 1.5, 3.0 * next() - 1.5, 3.0 * next() - 1.5);
                let r = p.norm();
                if r < 0.2 {
                    continue;
                }
                let s = surf.sample(p).unwrap();
                worst_d = worst_d.max((s.distance - (r - 1.0)).abs());
                worst_n = worst_n.max((s.normal - p / r).norm());
            }
            // The icosphere is inscribed: its faces lie up to about 6e-4 inside the sphere.
            println!(
                "sphere sdf ({sign:?}): max distance error {worst_d:.2e} (tol 2e-3), max normal error {worst_n:.2e} (tol 6e-2)"
            );
            assert!(worst_d < 2e-3);
            assert!(worst_n < 6e-2);
        }
    }

    #[test]
    fn duct_flips_the_sign() {
        let mesh = shapes::cuboid(vec3(0.0, 0.0, 0.0), vec3(4.0, 1.0, 1.0));
        let surf = Surface::new(
            &mesh,
            SurfaceOptions {
                sign: None,
                fluid: FluidSide::Inside,
            },
        );
        assert_eq!(surf.sign_method(), SignMethod::PseudoNormal);
        let s = surf.sample(vec3(2.0, 0.25, 0.5)).unwrap();
        assert!((s.distance - 0.25).abs() < 1e-14);
        assert!((s.normal - Vec3::Y).norm() < 1e-14);
        let s = surf.sample(vec3(2.0, -0.1, 0.5)).unwrap();
        assert!((s.distance + 0.1).abs() < 1e-14);
        assert!((s.normal - Vec3::Y).norm() < 1e-14);
    }

    #[test]
    fn open_mesh_uses_the_winding_number() {
        // a sphere with a few triangles removed is still told apart inside from outside
        let mut mesh = shapes::icosphere(Vec3::ZERO, 1.0, 3);
        mesh.triangles.truncate(mesh.triangles.len() - 6);
        let surf = Surface::new(&mesh, SurfaceOptions::default());
        assert_eq!(surf.sign_method(), SignMethod::Winding);
        assert!(surf.distance(vec3(0.1, 0.2, -0.3)) < 0.0);
        assert!(surf.distance(vec3(1.5, 0.2, -0.3)) > 0.0);
    }

    #[test]
    fn curvature_of_a_sphere() {
        let mesh = shapes::icosphere(Vec3::ZERO, 1.0, 6);
        let surf = Surface::new(&mesh, SurfaceOptions::default());
        let p = vec3(0.7, 0.5, 0.9);
        let r = p.norm();
        let k = surf.curvature(p, 0.05);
        println!(
            "sphere curvature at r = {r:.3}: {k:.4} (exact {:.4}, tol 3%)",
            2.0 / r
        );
        assert!((k - 2.0 / r).abs() < 0.03 * (2.0 / r));
    }

    #[test]
    fn frame_positions_are_shared_between_neighbours() {
        let f = GridFrame::new(vec3(0.1, -0.3, 0.7), 0.0123);
        // the +x face centre of cell (4, 2, 1) is the -x face centre of cell (5, 2, 1)
        let (j2, k2) = (2 * 2 + 1, 3);
        let a = f.point2([2 * 4 + 2, j2, k2]);
        let b = f.point2([2 * 5, j2, k2]);
        assert_eq!(a, b);
    }
}
