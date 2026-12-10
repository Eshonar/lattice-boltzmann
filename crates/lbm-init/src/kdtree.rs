//! A k-d tree over the source points: nearest neighbours and points in a box, with optional
//! periodic images.
//!
//! The tree is built once and then only read, so any number of threads can search it. Every
//! result is a function of the points and the query alone: ties in distance are broken by
//! the point index and the image number, never by the order of the search.

/// Points per leaf at which splitting stops.
const LEAF: usize = 12;

/// One neighbour of a query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Neighbor {
    /// Squared distance to the query.
    pub dist2: f64,
    /// Index of the point in the array the tree was built from.
    pub index: u32,
    /// Periodic image the point was found in; 0 is the point itself.
    pub image: u8,
    /// Position of the (image of the) point relative to the query.
    pub rel: [f64; 3],
}

impl Neighbor {
    fn before(&self, other: &Neighbor) -> bool {
        (self.dist2, self.index, self.image) < (other.dist2, other.index, other.image)
    }
}

#[derive(Clone, Copy, Debug)]
struct Node {
    /// Range of points below this node.
    lo: u32,
    hi: u32,
    /// Split axis, or 3 for a leaf.
    axis: u8,
    /// Split coordinate: points of the left child are at or below it.
    split: f64,
    /// Index of the right child; the left child is the next node.
    right: u32,
}

/// Periodic images of the source: for each image the vector added to the source points.
#[derive(Clone, Debug)]
pub struct Images {
    shifts: Vec<[f64; 3]>,
}

impl Images {
    /// The images `-1, 0, +1` along every axis that has a period. Image 0 is the unshifted
    /// source.
    pub fn new(period: [Option<f64>; 3]) -> Self {
        let range = |a: usize| -> &'static [i32] {
            if period[a].is_some() {
                &[0, -1, 1]
            } else {
                &[0]
            }
        };
        let mut shifts = Vec::new();
        for &k in range(2) {
            for &j in range(1) {
                for &i in range(0) {
                    shifts.push([
                        f64::from(i) * period[0].unwrap_or(0.0),
                        f64::from(j) * period[1].unwrap_or(0.0),
                        f64::from(k) * period[2].unwrap_or(0.0),
                    ]);
                }
            }
        }
        // Image 0 must be the identity; the loops above start each axis at 0.
        debug_assert_eq!(shifts[0], [0.0; 3]);
        Images { shifts }
    }

    /// Number of images, at least 1.
    pub fn len(&self) -> usize {
        self.shifts.len()
    }

    /// Never true: image 0 always exists.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The vector added to the source points in image `i`.
    pub fn shift(&self, i: usize) -> [f64; 3] {
        self.shifts[i]
    }
}

/// A k-d tree over a set of points.
#[derive(Clone, Debug)]
pub struct KdTree {
    /// Points in tree order.
    pts: Vec<[f64; 3]>,
    /// Original index of each point in tree order.
    idx: Vec<u32>,
    nodes: Vec<Node>,
    lo: [f64; 3],
    hi: [f64; 3],
}

impl KdTree {
    /// Builds the tree. Points with a coordinate that is not finite must be removed by the
    /// caller.
    pub fn build(points: &[[f64; 3]]) -> Self {
        assert!(points.len() < u32::MAX as usize, "too many points");
        let mut order: Vec<u32> = (0..points.len() as u32).collect();
        let mut nodes = Vec::with_capacity(2 * points.len() / LEAF + 2);
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in points {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        if !points.is_empty() {
            split(points, &mut order, 0, &mut nodes);
        }
        let pts = order.iter().map(|&i| points[i as usize]).collect();
        KdTree {
            pts,
            idx: order,
            nodes,
            lo,
            hi,
        }
    }

    /// Number of points.
    pub fn len(&self) -> usize {
        self.pts.len()
    }

    /// True when the tree holds no points.
    pub fn is_empty(&self) -> bool {
        self.pts.is_empty()
    }

    /// Corners of the bounding box of the points.
    pub fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        (self.lo, self.hi)
    }

    fn box_dist2(&self, q: &[f64; 3]) -> f64 {
        let mut d2 = 0.0;
        for a in 0..3 {
            let d = (self.lo[a] - q[a]).max(q[a] - self.hi[a]).max(0.0);
            d2 += d * d;
        }
        d2
    }

    /// The `k` nearest points to `q` over all images, nearest first, into `out` (cleared
    /// first). Fewer are returned when the tree holds fewer points than `k` per image.
    pub fn nearest(&self, q: &[f64; 3], k: usize, images: &Images, out: &mut Vec<Neighbor>) {
        out.clear();
        if self.is_empty() || k == 0 {
            return;
        }
        for image in 0..images.len() {
            let s = images.shift(image);
            // A point p of image `image` sits at p + s, so search for q - s.
            let qs = [q[0] - s[0], q[1] - s[1], q[2] - s[2]];
            if out.len() == k && self.box_dist2(&qs) > out[k - 1].dist2 {
                continue;
            }
            self.search_nearest(0, &qs, k, image as u8, out);
        }
    }

    fn search_nearest(
        &self,
        node: usize,
        q: &[f64; 3],
        k: usize,
        image: u8,
        out: &mut Vec<Neighbor>,
    ) {
        let n = self.nodes[node];
        if n.axis == 3 {
            for i in n.lo as usize..n.hi as usize {
                let p = self.pts[i];
                let rel = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
                let cand = Neighbor {
                    dist2: rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2],
                    index: self.idx[i],
                    image,
                    rel,
                };
                if out.len() == k {
                    if !cand.before(&out[k - 1]) {
                        continue;
                    }
                    out.pop();
                }
                let at = out.partition_point(|e| e.before(&cand));
                out.insert(at, cand);
            }
            return;
        }
        let diff = q[n.axis as usize] - n.split;
        let (near, far) = if diff <= 0.0 {
            (node + 1, n.right as usize)
        } else {
            (n.right as usize, node + 1)
        };
        self.search_nearest(near, q, k, image, out);
        if out.len() < k || diff * diff <= out[k - 1].dist2 {
            self.search_nearest(far, q, k, image, out);
        }
    }

    /// Every point, over all images, inside the box `center +- half` (borders included),
    /// appended to `out` (cleared first) in the order image, then tree position.
    pub fn in_box(&self, center: &[f64; 3], half: f64, images: &Images, out: &mut Vec<Neighbor>) {
        out.clear();
        if self.is_empty() {
            return;
        }
        for image in 0..images.len() {
            let s = images.shift(image);
            let q = [center[0] - s[0], center[1] - s[1], center[2] - s[2]];
            let outside = (0..3).any(|a| q[a] + half < self.lo[a] || q[a] - half > self.hi[a]);
            if !outside {
                self.search_box(0, &q, half, image as u8, out);
            }
        }
    }

    fn search_box(&self, node: usize, q: &[f64; 3], half: f64, image: u8, out: &mut Vec<Neighbor>) {
        let n = self.nodes[node];
        if n.axis == 3 {
            for i in n.lo as usize..n.hi as usize {
                let p = self.pts[i];
                let rel = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
                if rel.iter().all(|d| d.abs() <= half) {
                    out.push(Neighbor {
                        dist2: rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2],
                        index: self.idx[i],
                        image,
                        rel,
                    });
                }
            }
            return;
        }
        let diff = q[n.axis as usize] - n.split;
        if diff - half <= 0.0 {
            self.search_box(node + 1, q, half, image, out);
        }
        if diff + half >= 0.0 {
            self.search_box(n.right as usize, q, half, image, out);
        }
    }
}

/// Splits `order[..]` (indices into `points`) at the median of its widest axis and recurses.
/// `offset` is the position of `order[0]` in the full array.
fn split(points: &[[f64; 3]], order: &mut [u32], offset: u32, nodes: &mut Vec<Node>) {
    let me = nodes.len();
    let (lo, hi) = (offset, offset + order.len() as u32);
    nodes.push(Node {
        lo,
        hi,
        axis: 3,
        split: 0.0,
        right: 0,
    });
    if order.len() <= LEAF {
        return;
    }
    let (mut min, mut max) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for &i in order.iter() {
        let p = points[i as usize];
        for a in 0..3 {
            min[a] = min[a].min(p[a]);
            max[a] = max[a].max(p[a]);
        }
    }
    let mut axis = 0;
    for a in 1..3 {
        if max[a] - min[a] > max[axis] - min[axis] {
            axis = a;
        }
    }
    if max[axis] <= min[axis] {
        // All points coincide: keep them in one leaf.
        return;
    }
    let mid = order.len() / 2;
    // Ties are ordered by index so the tree does not depend on the selection algorithm.
    order.select_nth_unstable_by(mid, |&a, &b| {
        points[a as usize][axis]
            .total_cmp(&points[b as usize][axis])
            .then(a.cmp(&b))
    });
    // The left child holds the points before `mid`; its largest coordinate is the split.
    let split_at = order[..mid]
        .iter()
        .map(|&i| points[i as usize][axis])
        .fold(f64::NEG_INFINITY, f64::max);
    let (left, right) = order.split_at_mut(mid);
    split(points, left, offset, nodes);
    let right_node = nodes.len() as u32;
    split(points, right, offset + mid as u32, nodes);
    nodes[me].axis = axis as u8;
    nodes[me].split = split_at;
    nodes[me].right = right_node;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn unit(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn brute(points: &[[f64; 3]], q: &[f64; 3], k: usize, images: &Images) -> Vec<Neighbor> {
        let mut all = Vec::new();
        for image in 0..images.len() {
            let s = images.shift(image);
            for (i, p) in points.iter().enumerate() {
                let rel = [p[0] + s[0] - q[0], p[1] + s[1] - q[1], p[2] + s[2] - q[2]];
                all.push(Neighbor {
                    dist2: rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2],
                    index: i as u32,
                    image: image as u8,
                    rel,
                });
            }
        }
        all.sort_by(|a, b| {
            (a.dist2, a.index, a.image)
                .partial_cmp(&(b.dist2, b.index, b.image))
                .unwrap()
        });
        all.truncate(k);
        all
    }

    #[test]
    fn nearest_matches_brute_force_with_and_without_periods() {
        let mut rng = Rng(7);
        // Half of the points on a lattice, so equal distances occur.
        let mut points: Vec<[f64; 3]> = (0..600)
            .map(|_| [rng.unit(), rng.unit(), rng.unit()])
            .collect();
        for i in 0..5 {
            for j in 0..5 {
                for k in 0..5 {
                    points.push([
                        0.1 + 0.2 * i as f64,
                        0.1 + 0.2 * j as f64,
                        0.1 + 0.2 * k as f64,
                    ]);
                }
            }
        }
        let tree = KdTree::build(&points);
        let mut out = Vec::new();
        for images in [
            Images::new([None; 3]),
            Images::new([Some(1.0), None, Some(1.0)]),
            Images::new([Some(1.0); 3]),
        ] {
            for trial in 0..300 {
                let q = if trial % 3 == 0 {
                    [0.2 * (trial % 5) as f64, 0.2, 0.4]
                } else {
                    [
                        1.2 * rng.unit() - 0.1,
                        1.2 * rng.unit() - 0.1,
                        1.2 * rng.unit() - 0.1,
                    ]
                };
                for k in [1, 7, 32] {
                    tree.nearest(&q, k, &images, &mut out);
                    let want = brute(&points, &q, k, &images);
                    assert_eq!(out.len(), want.len());
                    for (a, b) in out.iter().zip(&want) {
                        assert_eq!((a.index, a.image), (b.index, b.image), "query {q:?} k {k}");
                        assert!((a.dist2 - b.dist2).abs() <= 1e-15);
                    }
                }
            }
        }
    }

    #[test]
    fn box_query_matches_brute_force() {
        let mut rng = Rng(11);
        let points: Vec<[f64; 3]> = (0..2000)
            .map(|_| [rng.unit(), rng.unit(), rng.unit()])
            .collect();
        let tree = KdTree::build(&points);
        let images = Images::new([Some(1.0), Some(1.0), None]);
        let mut out = Vec::new();
        for _ in 0..200 {
            let c = [rng.unit(), rng.unit(), rng.unit()];
            let half = 0.02 + 0.1 * rng.unit();
            tree.in_box(&c, half, &images, &mut out);
            let mut got: Vec<(u32, u8)> = out.iter().map(|n| (n.index, n.image)).collect();
            got.sort_unstable();
            let mut want = Vec::new();
            for image in 0..images.len() {
                let s = images.shift(image);
                for (i, p) in points.iter().enumerate() {
                    if (0..3).all(|a| (p[a] + s[a] - c[a]).abs() <= half) {
                        want.push((i as u32, image as u8));
                    }
                }
            }
            want.sort_unstable();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn coincident_points_and_small_sets_are_handled() {
        let points = vec![[0.5, 0.5, 0.5]; 40];
        let tree = KdTree::build(&points);
        let mut out = Vec::new();
        tree.nearest(&[0.0; 3], 5, &Images::new([None; 3]), &mut out);
        assert_eq!(
            out.iter().map(|n| n.index).collect::<Vec<_>>(),
            [0, 1, 2, 3, 4]
        );
        let tree = KdTree::build(&points[..3]);
        tree.nearest(&[0.0; 3], 5, &Images::new([None; 3]), &mut out);
        assert_eq!(out.len(), 3);
        let empty = KdTree::build(&[]);
        empty.nearest(&[0.0; 3], 5, &Images::new([None; 3]), &mut out);
        assert!(out.is_empty());
    }
}
