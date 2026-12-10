//! Bounding-volume hierarchy over triangles with exact closest-point and box-overlap queries.

use rayon::prelude::*;

use crate::vec3::{Aabb, Vec3};

/// Largest number of triangles in a leaf.
const LEAF_MAX: usize = 4;
/// Bins of the surface-area-heuristic sweep.
const SAH_BINS: usize = 16;
/// Subtrees with at least this many triangles are built on two rayon tasks.
const PAR_BUILD_MIN: usize = 4096;
/// Triangle counts above which bounds and binning run in parallel.
const PAR_SCAN_MIN: usize = 1 << 17;
/// Below this depth the split is the surface-area heuristic; deeper nodes split at the
/// median, which bounds the tree depth and with it the traversal stack.
const SAH_DEPTH_MAX: u32 = 48;
/// Traversal stack size: `SAH_DEPTH_MAX` plus the depth of a median-split tree over `u32`
/// many triangles, plus slack.
const STACK: usize = 128;

/// Part of a triangle a closest point lies on. Edge `k` joins corners `k` and `k + 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feature {
    Face,
    Edge(u8),
    Vertex(u8),
}

/// Closest point of one triangle.
#[derive(Clone, Copy, Debug)]
pub struct TriClosest {
    pub point: Vec3,
    /// Barycentric weights of the three corners.
    pub bary: [f64; 3],
    pub feature: Feature,
}

/// Closest point of the mesh found by [`Bvh::closest`].
#[derive(Clone, Copy, Debug)]
pub struct ClosestHit {
    pub dist2: f64,
    pub point: Vec3,
    /// Index of the triangle in the order given to [`Bvh::build`].
    pub tri: u32,
    pub bary: [f64; 3],
    pub feature: Feature,
}

/// Closest point of triangle `(a, b, c)` to `p`, with the feature it lies on
/// (Ericson, Real-Time Collision Detection, 5.1.5).
#[inline]
pub fn closest_point_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> TriClosest {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return TriClosest {
            point: a,
            bary: [1.0, 0.0, 0.0],
            feature: Feature::Vertex(0),
        };
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return TriClosest {
            point: b,
            bary: [0.0, 1.0, 0.0],
            feature: Feature::Vertex(1),
        };
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return TriClosest {
            point: a + ab * v,
            bary: [1.0 - v, v, 0.0],
            feature: Feature::Edge(0),
        };
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return TriClosest {
            point: c,
            bary: [0.0, 0.0, 1.0],
            feature: Feature::Vertex(2),
        };
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return TriClosest {
            point: a + ac * w,
            bary: [1.0 - w, 0.0, w],
            feature: Feature::Edge(2),
        };
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return TriClosest {
            point: b + (c - b) * w,
            bary: [0.0, 1.0 - w, w],
            feature: Feature::Edge(1),
        };
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    TriClosest {
        point: a + ab * v + ac * w,
        bary: [1.0 - v - w, v, w],
        feature: Feature::Face,
    }
}

/// True when the triangle and the box `center +- half` share a point (separating-axis test
/// of Akenine-Moller).
pub fn triangle_overlaps_box(center: Vec3, half: Vec3, tri: &[Vec3; 3]) -> bool {
    let v = [tri[0] - center, tri[1] - center, tri[2] - center];
    // Box face normals.
    for k in 0..3 {
        let lo = v[0][k].min(v[1][k]).min(v[2][k]);
        let hi = v[0][k].max(v[1][k]).max(v[2][k]);
        if lo > half[k] || hi < -half[k] {
            return false;
        }
    }
    // Triangle plane.
    let e = [v[1] - v[0], v[2] - v[1], v[0] - v[2]];
    let n = e[0].cross(e[1]);
    let r = half.x * n.x.abs() + half.y * n.y.abs() + half.z * n.z.abs();
    if n.dot(v[0]).abs() > r {
        return false;
    }
    // Cross products of box axes and triangle edges.
    for ed in e {
        let axes = [
            Vec3::new(0.0, -ed.z, ed.y),
            Vec3::new(ed.z, 0.0, -ed.x),
            Vec3::new(-ed.y, ed.x, 0.0),
        ];
        for ax in axes {
            let p0 = ax.dot(v[0]);
            let p1 = ax.dot(v[1]);
            let p2 = ax.dot(v[2]);
            let r = half.x * ax.x.abs() + half.y * ax.y.abs() + half.z * ax.z.abs();
            if p0.min(p1).min(p2) > r || p0.max(p1).max(p2) < -r {
                return false;
            }
        }
    }
    true
}

/// Tree node. Nodes are stored in depth-first order: the left child of an inner node is the
/// next node.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Node {
    pub lo: Vec3,
    pub hi: Vec3,
    /// Inner node: index of the right child. Leaf: first triangle slot.
    pub a: u32,
    /// Leaf: number of triangles. Zero marks an inner node.
    pub n: u32,
}

impl Node {
    const EMPTY: Node = Node {
        lo: Vec3::ZERO,
        hi: Vec3::ZERO,
        a: 0,
        n: 0,
    };

    #[inline]
    pub fn is_leaf(&self) -> bool {
        self.n > 0
    }

    #[inline]
    fn dist2(&self, p: Vec3) -> f64 {
        let dx = (self.lo.x - p.x).max(0.0).max(p.x - self.hi.x);
        let dy = (self.lo.y - p.y).max(0.0).max(p.y - self.hi.y);
        let dz = (self.lo.z - p.z).max(0.0).max(p.z - self.hi.z);
        dx * dx + dy * dy + dz * dz
    }

    #[inline]
    fn overlaps(&self, b: &Aabb) -> bool {
        self.lo.x <= b.max.x
            && self.hi.x >= b.min.x
            && self.lo.y <= b.max.y
            && self.hi.y >= b.min.y
            && self.lo.z <= b.max.z
            && self.hi.z >= b.min.z
    }
}

#[derive(Clone, Copy)]
struct Prim {
    lo: Vec3,
    hi: Vec3,
    id: u32,
}

impl Prim {
    /// Twice the box centre; only used to order primitives.
    #[inline]
    fn key(&self, axis: usize) -> f64 {
        self.lo[axis] + self.hi[axis]
    }
}

#[derive(Clone, Copy)]
struct Bounds {
    /// Box of the primitives.
    lo: Vec3,
    hi: Vec3,
    /// Box of the primitive keys (twice the centres).
    clo: Vec3,
    chi: Vec3,
}

impl Bounds {
    const EMPTY: Bounds = Bounds {
        lo: Vec3::splat(f64::INFINITY),
        hi: Vec3::splat(f64::NEG_INFINITY),
        clo: Vec3::splat(f64::INFINITY),
        chi: Vec3::splat(f64::NEG_INFINITY),
    };

    #[inline]
    fn add(mut self, p: &Prim) -> Bounds {
        self.lo = self.lo.min(p.lo);
        self.hi = self.hi.max(p.hi);
        let c = p.lo + p.hi;
        self.clo = self.clo.min(c);
        self.chi = self.chi.max(c);
        self
    }

    #[inline]
    fn merge(self, o: Bounds) -> Bounds {
        Bounds {
            lo: self.lo.min(o.lo),
            hi: self.hi.max(o.hi),
            clo: self.clo.min(o.clo),
            chi: self.chi.max(o.chi),
        }
    }
}

#[derive(Clone, Copy)]
struct Bin {
    lo: Vec3,
    hi: Vec3,
    count: usize,
}

impl Bin {
    const EMPTY: Bin = Bin {
        lo: Vec3::splat(f64::INFINITY),
        hi: Vec3::splat(f64::NEG_INFINITY),
        count: 0,
    };

    #[inline]
    fn add(&mut self, p: &Prim) {
        self.lo = self.lo.min(p.lo);
        self.hi = self.hi.max(p.hi);
        self.count += 1;
    }

    #[inline]
    fn merge(&mut self, o: &Bin) {
        self.lo = self.lo.min(o.lo);
        self.hi = self.hi.max(o.hi);
        self.count += o.count;
    }

    #[inline]
    fn half_area(&self) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        let e = self.hi - self.lo;
        e.x * e.y + e.y * e.z + e.z * e.x
    }
}

fn bounds_of(prims: &[Prim]) -> Bounds {
    if prims.len() >= PAR_SCAN_MIN {
        prims
            .par_chunks(1 << 14)
            .map(|c| c.iter().fold(Bounds::EMPTY, Bounds::add))
            .reduce(|| Bounds::EMPTY, Bounds::merge)
    } else {
        prims.iter().fold(Bounds::EMPTY, Bounds::add)
    }
}

fn bin_prims(prims: &[Prim], axis: usize, origin: f64, scale: f64) -> [Bin; SAH_BINS] {
    let fill = |chunk: &[Prim]| {
        let mut bins = [Bin::EMPTY; SAH_BINS];
        for p in chunk {
            let b = (((p.key(axis) - origin) * scale) as usize).min(SAH_BINS - 1);
            bins[b].add(p);
        }
        bins
    };
    if prims.len() >= PAR_SCAN_MIN {
        prims.par_chunks(1 << 14).map(fill).reduce(
            || [Bin::EMPTY; SAH_BINS],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(&b) {
                    x.merge(y);
                }
                a
            },
        )
    } else {
        fill(prims)
    }
}

/// Reorders `prims` and returns the size of the left part (never 0 or `prims.len()`).
fn split(prims: &mut [Prim], b: &Bounds, depth: u32) -> usize {
    let n = prims.len();
    let ext = b.chi - b.clo;
    let axis = if ext.x >= ext.y && ext.x >= ext.z {
        0
    } else if ext.y >= ext.z {
        1
    } else {
        2
    };
    // written as a negation so that a NaN extent also takes this branch
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(ext[axis] > 0.0) {
        // All centres coincide: any halving will do.
        return n / 2;
    }
    if depth < SAH_DEPTH_MAX {
        let origin = b.clo[axis];
        let scale = SAH_BINS as f64 / ext[axis];
        let bins = bin_prims(prims, axis, origin, scale);
        // Cost of splitting after bin i: area(left) * count(left) + area(right) * count(right).
        let mut right_area = [0.0f64; SAH_BINS];
        let mut right_count = [0usize; SAH_BINS];
        let mut acc = Bin::EMPTY;
        for i in (1..SAH_BINS).rev() {
            acc.merge(&bins[i]);
            right_area[i] = acc.half_area();
            right_count[i] = acc.count;
        }
        let mut best = (f64::INFINITY, usize::MAX);
        let mut acc = Bin::EMPTY;
        for i in 0..SAH_BINS - 1 {
            acc.merge(&bins[i]);
            if acc.count == 0 || right_count[i + 1] == 0 {
                continue;
            }
            let cost =
                acc.half_area() * acc.count as f64 + right_area[i + 1] * right_count[i + 1] as f64;
            if cost < best.0 {
                best = (cost, i);
            }
        }
        if best.1 != usize::MAX {
            let bin_of = |p: &Prim| (((p.key(axis) - origin) * scale) as usize).min(SAH_BINS - 1);
            let mut i = 0;
            let mut j = n;
            while i < j {
                if bin_of(&prims[i]) <= best.1 {
                    i += 1;
                } else {
                    j -= 1;
                    prims.swap(i, j);
                }
            }
            if i > 0 && i < n {
                return i;
            }
        }
    }
    let mid = n / 2;
    prims.select_nth_unstable_by(mid, |x, y| x.key(axis).total_cmp(&y.key(axis)));
    mid
}

/// Builds the subtree of `prims` into `nodes`, which has room for `2 * prims.len() - 1`
/// nodes and starts at absolute index `base`. Triangle slots start at `first`.
fn build_rec(prims: &mut [Prim], nodes: &mut [Node], base: u32, first: u32, depth: u32) {
    let n = prims.len();
    let b = bounds_of(prims);
    if n <= LEAF_MAX {
        nodes[0] = Node {
            lo: b.lo,
            hi: b.hi,
            a: first,
            n: n as u32,
        };
        return;
    }
    let mid = split(prims, &b, depth);
    let right = base + 2 * mid as u32;
    let (head, rest) = nodes.split_at_mut(1);
    head[0] = Node {
        lo: b.lo,
        hi: b.hi,
        a: right,
        n: 0,
    };
    let (ln, rn) = rest.split_at_mut(2 * mid - 1);
    let (lp, rp) = prims.split_at_mut(mid);
    if n >= PAR_BUILD_MIN {
        rayon::join(
            || build_rec(lp, ln, base + 1, first, depth + 1),
            || build_rec(rp, rn, right, first + mid as u32, depth + 1),
        );
    } else {
        build_rec(lp, ln, base + 1, first, depth + 1);
        build_rec(rp, rn, right, first + mid as u32, depth + 1);
    }
}

/// Bounding-volume hierarchy over a fixed set of triangles.
pub struct Bvh {
    pub(crate) nodes: Vec<Node>,
    /// Triangle corners in leaf order.
    pub(crate) tris: Vec<[Vec3; 3]>,
    /// Original triangle index of every leaf-order slot.
    pub(crate) ids: Vec<u32>,
}

impl Bvh {
    /// Builds the tree. Triangle `i` of `tris` is reported as `tri == i` by the queries.
    /// Zero-area triangles are allowed: they behave as segments or points.
    pub fn build(tris: &[[Vec3; 3]]) -> Bvh {
        let n = tris.len();
        assert!(
            n <= (u32::MAX / 2) as usize,
            "too many triangles for 32-bit indices"
        );
        if n == 0 {
            return Bvh {
                nodes: Vec::new(),
                tris: Vec::new(),
                ids: Vec::new(),
            };
        }
        let mut prims: Vec<Prim> = tris
            .par_iter()
            .enumerate()
            .with_min_len(1 << 12)
            .map(|(i, t)| Prim {
                lo: t[0].min(t[1]).min(t[2]),
                hi: t[0].max(t[1]).max(t[2]),
                id: i as u32,
            })
            .collect();
        let mut slab = vec![Node::EMPTY; 2 * n - 1];
        build_rec(&mut prims, &mut slab, 0, 0, 0);

        // Compact the sparse slab into depth-first order.
        let mut nodes: Vec<Node> = Vec::with_capacity(n);
        let mut stack: Vec<(u32, u32)> = vec![(0, u32::MAX)];
        while let Some((old, parent)) = stack.pop() {
            let new = nodes.len() as u32;
            if parent != u32::MAX {
                nodes[parent as usize].a = new;
            }
            let node = slab[old as usize];
            nodes.push(node);
            if !node.is_leaf() {
                stack.push((node.a, new));
                stack.push((old + 1, u32::MAX));
            }
        }
        nodes.shrink_to_fit();
        drop(slab);

        let ids: Vec<u32> = prims.iter().map(|p| p.id).collect();
        let ordered: Vec<[Vec3; 3]> = ids
            .par_iter()
            .with_min_len(1 << 12)
            .map(|&i| tris[i as usize])
            .collect();
        Bvh {
            nodes,
            tris: ordered,
            ids,
        }
    }

    pub fn len(&self) -> usize {
        self.tris.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Bounding box of all triangles.
    pub fn bounds(&self) -> Aabb {
        match self.nodes.first() {
            Some(n) => Aabb::new(n.lo, n.hi),
            None => Aabb::EMPTY,
        }
    }

    /// Closest point of the mesh to `p` among the points with squared distance at most
    /// `max_dist2`; `None` when there is none. Pass `f64::INFINITY` for an unbounded search.
    pub fn closest(&self, p: Vec3, max_dist2: f64) -> Option<ClosestHit> {
        if self.nodes.is_empty() {
            return None;
        }
        // `best` is an exclusive bound, so widen it by a few ulps to include `max_dist2`.
        let mut best = max_dist2 * (1.0 + 4.0 * f64::EPSILON) + f64::MIN_POSITIVE;
        let mut hit: Option<ClosestHit> = None;
        let mut stack = [(0u32, 0.0f64); STACK];
        let mut top = 0usize;
        let d0 = self.nodes[0].dist2(p);
        if d0 < best {
            stack[0] = (0, d0);
            top = 1;
        }
        while top > 0 {
            top -= 1;
            let (i, lower) = stack[top];
            if lower >= best {
                continue;
            }
            let node = &self.nodes[i as usize];
            if node.is_leaf() {
                let first = node.a as usize;
                for s in first..first + node.n as usize {
                    let t = &self.tris[s];
                    let c = closest_point_triangle(p, t[0], t[1], t[2]);
                    let d2 = (p - c.point).norm2();
                    if d2 < best {
                        best = d2;
                        hit = Some(ClosestHit {
                            dist2: d2,
                            point: c.point,
                            tri: self.ids[s],
                            bary: c.bary,
                            feature: c.feature,
                        });
                    }
                }
            } else {
                let (l, r) = (i + 1, node.a);
                let dl = self.nodes[l as usize].dist2(p);
                let dr = self.nodes[r as usize].dist2(p);
                // Push the farther child first so the nearer one is visited next.
                let (near, dn, far, df) = if dl <= dr {
                    (l, dl, r, dr)
                } else {
                    (r, dr, l, dl)
                };
                if df < best {
                    stack[top] = (far, df);
                    top += 1;
                }
                if dn < best {
                    stack[top] = (near, dn);
                    top += 1;
                }
            }
        }
        hit
    }

    /// Calls `visit(triangle index, corners)` for every triangle that intersects the box.
    /// Stops and returns `true` as soon as `visit` returns `true`.
    pub fn visit_box<F: FnMut(u32, &[Vec3; 3]) -> bool>(&self, bx: &Aabb, mut visit: F) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let center = bx.center();
        let half = bx.extent() * 0.5;
        let mut stack = [0u32; STACK];
        let mut top = 1usize;
        while top > 0 {
            top -= 1;
            let i = stack[top];
            let node = &self.nodes[i as usize];
            if !node.overlaps(bx) {
                continue;
            }
            if node.is_leaf() {
                let first = node.a as usize;
                for s in first..first + node.n as usize {
                    let t = &self.tris[s];
                    if triangle_overlaps_box(center, half, t) && visit(self.ids[s], t) {
                        return true;
                    }
                }
            } else {
                stack[top] = node.a;
                stack[top + 1] = i + 1;
                top += 2;
            }
        }
        false
    }

    /// True when some triangle intersects the box.
    pub fn intersects_box(&self, bx: &Aabb) -> bool {
        self.visit_box(bx, |_, _| true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shapes;
    use crate::vec3::vec3;

    /// Small deterministic generator for test points.
    pub(crate) struct Lcg(pub u64);
    impl Lcg {
        pub fn next_f64(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / (1u64 << 53) as f64
        }
        pub fn point(&mut self, lo: f64, hi: f64) -> Vec3 {
            vec3(
                lo + (hi - lo) * self.next_f64(),
                lo + (hi - lo) * self.next_f64(),
                lo + (hi - lo) * self.next_f64(),
            )
        }
    }

    #[test]
    fn triangle_closest_point_matches_sampling() {
        let mut rng = Lcg(7);
        for _ in 0..200 {
            let (a, b, c) = (
                rng.point(-1.0, 1.0),
                rng.point(-1.0, 1.0),
                rng.point(-1.0, 1.0),
            );
            let p = rng.point(-2.0, 2.0);
            let r = closest_point_triangle(p, a, b, c);
            // The weights reproduce the point and are a convex combination.
            let q = a * r.bary[0] + b * r.bary[1] + c * r.bary[2];
            assert!((q - r.point).norm() < 1e-13);
            assert!(r.bary.iter().all(|&w| (-1e-15..=1.0 + 1e-15).contains(&w)));
            // No sampled point of the triangle is closer.
            let d = (p - r.point).norm();
            let n = 60;
            for i in 0..=n {
                for j in 0..=(n - i) {
                    let (u, v) = (i as f64 / n as f64, j as f64 / n as f64);
                    let s = a * (1.0 - u - v) + b * u + c * v;
                    assert!((p - s).norm() >= d - 1e-12);
                }
            }
            // The feature agrees with the weights.
            let zeros = r.bary.iter().filter(|&&w| w == 0.0).count();
            match r.feature {
                Feature::Face => {}
                Feature::Edge(k) => assert!(r.bary[(k as usize + 2) % 3] == 0.0),
                Feature::Vertex(k) => assert!(r.bary[k as usize] == 1.0 && zeros == 2),
            }
        }
    }

    #[test]
    fn bvh_matches_brute_force() {
        let mesh = shapes::icosphere(vec3(0.1, -0.2, 0.3), 1.0, 4);
        let tris: Vec<[Vec3; 3]> = (0..mesh.triangles.len())
            .map(|t| mesh.triangle(t))
            .collect();
        let bvh = Bvh::build(&tris);
        assert_eq!(bvh.len(), tris.len());
        let mut rng = Lcg(99);
        let mut worst: f64 = 0.0;
        for _ in 0..2000 {
            let p = rng.point(-2.0, 2.0);
            let brute = tris
                .iter()
                .map(|t| (p - closest_point_triangle(p, t[0], t[1], t[2]).point).norm2())
                .fold(f64::INFINITY, f64::min);
            let hit = bvh.closest(p, f64::INFINITY).unwrap();
            worst = worst.max((hit.dist2 - brute).abs());
            assert_eq!(hit.dist2, brute);
            let t = &tris[hit.tri as usize];
            let q = t[0] * hit.bary[0] + t[1] * hit.bary[1] + t[2] * hit.bary[2];
            assert!((q - hit.point).norm() < 1e-13);
            // A bounded search finds the same point exactly when it is within the bound.
            assert!(bvh.closest(p, brute).is_some());
            assert!(bvh.closest(p, brute * 0.999 - 1e-300).is_none() || brute == 0.0);
        }
        println!("bvh vs brute force: max |d2 difference| = {worst:.1e} over 2000 points");
    }

    #[test]
    fn box_query_matches_brute_force() {
        let mesh = shapes::uv_sphere(Vec3::ZERO, 1.0, 40, 20);
        let tris: Vec<[Vec3; 3]> = (0..mesh.triangles.len())
            .map(|t| mesh.triangle(t))
            .collect();
        let bvh = Bvh::build(&tris);
        let mut rng = Lcg(5);
        let mut total = 0;
        for _ in 0..300 {
            let c = rng.point(-1.2, 1.2);
            let half = vec3(
                0.02 + 0.2 * rng.next_f64(),
                0.02 + 0.2 * rng.next_f64(),
                0.02 + 0.2 * rng.next_f64(),
            );
            let bx = Aabb::new(c - half, c + half);
            let mut found: Vec<u32> = Vec::new();
            bvh.visit_box(&bx, |id, _| {
                found.push(id);
                false
            });
            found.sort_unstable();
            let brute: Vec<u32> = (0..tris.len() as u32)
                .filter(|&i| triangle_overlaps_box(c, half, &tris[i as usize]))
                .collect();
            assert_eq!(found, brute);
            assert_eq!(bvh.intersects_box(&bx), !brute.is_empty());
            total += brute.len();
        }
        assert!(total > 0);
    }

    #[test]
    fn triangle_box_overlap_cases() {
        let half = Vec3::splat(0.5);
        let o = Vec3::ZERO;
        // inside, piercing, touching a face, separated by an edge-edge axis only
        assert!(triangle_overlaps_box(
            o,
            half,
            &[
                vec3(0.0, 0.0, 0.0),
                vec3(0.1, 0.0, 0.0),
                vec3(0.0, 0.1, 0.0)
            ]
        ));
        assert!(triangle_overlaps_box(
            o,
            half,
            &[
                vec3(-2.0, -2.0, 0.1),
                vec3(2.0, -2.0, 0.1),
                vec3(0.0, 3.0, 0.1)
            ]
        ));
        assert!(triangle_overlaps_box(
            o,
            half,
            &[
                vec3(0.5, 0.0, 0.0),
                vec3(1.0, 0.0, 0.0),
                vec3(1.0, 0.2, 0.0)
            ]
        ));
        assert!(!triangle_overlaps_box(
            o,
            half,
            &[
                vec3(0.51, 0.0, 0.0),
                vec3(1.0, 0.0, 0.0),
                vec3(1.0, 0.2, 0.0)
            ]
        ));
        // triangle whose box overlaps the cube but which passes outside a cube edge
        let t = [
            vec3(1.2, -0.1, 0.0),
            vec3(-0.1, 1.2, 0.0),
            vec3(1.2, 1.2, 0.3),
        ];
        assert!(!triangle_overlaps_box(o, half, &t));
    }
}
