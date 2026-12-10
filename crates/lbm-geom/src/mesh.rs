//! Indexed triangle mesh: welding, cleaning, edge topology, diagnostics, orientation repair.

use std::collections::HashMap;
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};

use rayon::prelude::*;

use crate::transform::Transform;
use crate::vec3::{Aabb, Vec3};

/// Marker for "no twin half-edge".
pub const NO_TWIN: u32 = u32::MAX;

/// Triangle counts above which the topology passes sort in parallel.
const PAR_SORT_MIN: usize = 1 << 15;

/// Indexed triangle mesh. Triangle `t` has the corners `vertices[triangles[t][k]]`; its
/// normal follows the right-hand rule and is expected to point out of the solid.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TriMesh {
    pub vertices: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
}

/// What [`TriMesh::clean`] removed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CleanReport {
    pub welded_vertices: usize,
    pub degenerate_triangles: usize,
    pub duplicate_triangles: usize,
    pub unreferenced_vertices: usize,
}

/// Result of [`TriMesh::repair_orientation`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OrientationRepair {
    /// Triangles whose winding was reversed.
    pub flipped: usize,
    /// Groups of triangles connected through two-triangle edges.
    pub components: usize,
    /// Edges that stay inconsistent because their component is not orientable.
    pub unresolved_edges: usize,
}

/// Topology and size summary of a mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshDiagnostics {
    pub vertices: usize,
    pub triangles: usize,
    pub bbox: Aabb,
    /// Distinct undirected edges.
    pub edges: usize,
    /// Edges used by exactly one triangle.
    pub open_edges: usize,
    /// Edges used by three or more triangles.
    pub non_manifold_edges: usize,
    /// Two-triangle edges that both triangles traverse in the same direction.
    pub inconsistent_edges: usize,
    /// Triangles with a repeated vertex or zero area.
    pub degenerate_triangles: usize,
    /// Triangles that repeat the vertex set of an earlier triangle.
    pub duplicate_triangles: usize,
    pub unreferenced_vertices: usize,
    /// Groups of triangles connected through shared edges.
    pub components: usize,
    pub area: f64,
    /// Enclosed volume by the divergence theorem; meaningful for a closed, oriented mesh.
    /// Negative when the normals point into the solid.
    pub signed_volume: f64,
    pub min_edge: f64,
    pub max_edge: f64,
}

impl MeshDiagnostics {
    /// No open and no non-manifold edge.
    pub fn is_watertight(&self) -> bool {
        self.triangles > 0 && self.open_edges == 0 && self.non_manifold_edges == 0
    }

    /// Watertight with consistent winding: the mesh bounds a solid and pseudo-normal signs
    /// are exact.
    pub fn is_closed_oriented(&self) -> bool {
        self.is_watertight() && self.inconsistent_edges == 0
    }
}

impl fmt::Display for MeshDiagnostics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "vertices {}  triangles {}  edges {}",
            self.vertices, self.triangles, self.edges
        )?;
        writeln!(
            f,
            "bbox [{:.6e}, {:.6e}, {:.6e}] .. [{:.6e}, {:.6e}, {:.6e}]",
            self.bbox.min.x,
            self.bbox.min.y,
            self.bbox.min.z,
            self.bbox.max.x,
            self.bbox.max.y,
            self.bbox.max.z
        )?;
        writeln!(
            f,
            "open edges {}  non-manifold edges {}  inconsistent edges {}",
            self.open_edges, self.non_manifold_edges, self.inconsistent_edges
        )?;
        writeln!(
            f,
            "degenerate triangles {}  duplicate triangles {}  unreferenced vertices {}  components {}",
            self.degenerate_triangles,
            self.duplicate_triangles,
            self.unreferenced_vertices,
            self.components
        )?;
        write!(
            f,
            "area {:.9e}  signed volume {:.9e}  edge length {:.3e} .. {:.3e}  watertight {}  oriented {}",
            self.area,
            self.signed_volume,
            self.min_edge,
            self.max_edge,
            self.is_watertight(),
            self.inconsistent_edges == 0
        )
    }
}

/// Half-edge adjacency of a triangle list. Half-edge `3 t + k` runs from corner `k` of
/// triangle `t` to corner `k + 1`.
pub(crate) struct EdgeTopology {
    /// The half-edge of the other triangle on the same edge when exactly two triangles share
    /// it, `NO_TWIN` otherwise.
    pub twin: Vec<u32>,
    /// Number of half-edges on the undirected edge, saturating at 255; 0 for a collapsed edge.
    pub valence: Vec<u8>,
    /// Two-triangle edge whose half-edges run the same way (the triangles disagree on
    /// orientation).
    pub same_dir: Vec<bool>,
    /// True on exactly one half-edge of every undirected edge.
    pub rep: Vec<bool>,
    pub edges: usize,
    pub open_edges: usize,
    pub non_manifold_edges: usize,
    pub inconsistent_edges: usize,
    /// Component label per triangle (connected through any shared edge).
    pub component: Vec<u32>,
    pub components: usize,
}

impl EdgeTopology {
    pub fn build(triangles: &[[u32; 3]]) -> EdgeTopology {
        let nh = triangles.len() * 3;
        let mut keys: Vec<(u64, u32)> = Vec::with_capacity(nh);
        for (t, tri) in triangles.iter().enumerate() {
            for k in 0..3 {
                let a = tri[k];
                let b = tri[(k + 1) % 3];
                if a != b {
                    let key = ((a.min(b) as u64) << 32) | a.max(b) as u64;
                    keys.push((key, (3 * t + k) as u32));
                }
            }
        }
        if keys.len() >= PAR_SORT_MIN {
            keys.par_sort_unstable();
        } else {
            keys.sort_unstable();
        }

        let mut topo = EdgeTopology {
            twin: vec![NO_TWIN; nh],
            valence: vec![0; nh],
            same_dir: vec![false; nh],
            rep: vec![false; nh],
            edges: 0,
            open_edges: 0,
            non_manifold_edges: 0,
            inconsistent_edges: 0,
            component: Vec::new(),
            components: 0,
        };
        let mut uf = UnionFind::new(triangles.len());

        let mut i = 0;
        while i < keys.len() {
            let mut j = i + 1;
            while j < keys.len() && keys[j].0 == keys[i].0 {
                j += 1;
            }
            let run = &keys[i..j];
            let val = run.len().min(255) as u8;
            topo.edges += 1;
            topo.rep[run[0].1 as usize] = true;
            for &(_, h) in run {
                topo.valence[h as usize] = val;
                uf.union(run[0].1 / 3, h / 3);
            }
            match run.len() {
                1 => topo.open_edges += 1,
                2 => {
                    let (h0, h1) = (run[0].1 as usize, run[1].1 as usize);
                    topo.twin[h0] = h1 as u32;
                    topo.twin[h1] = h0 as u32;
                    let from0 = triangles[h0 / 3][h0 % 3];
                    let from1 = triangles[h1 / 3][h1 % 3];
                    if from0 == from1 {
                        topo.same_dir[h0] = true;
                        topo.same_dir[h1] = true;
                        topo.inconsistent_edges += 1;
                    }
                }
                _ => topo.non_manifold_edges += 1,
            }
            i = j;
        }

        let (labels, count) = uf.labels();
        topo.component = labels;
        topo.components = count;
        topo
    }
}

/// Union-find over `u32` ids with path halving.
pub(crate) struct UnionFind {
    parent: Vec<u32>,
}

impl UnionFind {
    pub fn new(n: usize) -> UnionFind {
        UnionFind {
            parent: (0..n as u32).collect(),
        }
    }

    pub fn find(&mut self, mut a: u32) -> u32 {
        while self.parent[a as usize] != a {
            let p = self.parent[a as usize];
            self.parent[a as usize] = self.parent[p as usize];
            a = self.parent[a as usize];
        }
        a
    }

    pub fn union(&mut self, a: u32, b: u32) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            // Smaller root wins, so labels are stable under input order.
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            self.parent[hi as usize] = lo;
        }
    }

    /// Dense label per element and the number of sets.
    pub fn labels(&mut self) -> (Vec<u32>, usize) {
        let n = self.parent.len();
        let mut label = vec![u32::MAX; n];
        let mut out = vec![0u32; n];
        let mut count = 0u32;
        for (i, o) in out.iter_mut().enumerate() {
            let r = self.find(i as u32) as usize;
            if label[r] == u32::MAX {
                label[r] = count;
                count += 1;
            }
            *o = label[r];
        }
        (out, count as usize)
    }
}

/// Multiplicative hasher for small integer keys.
#[derive(Default)]
pub(crate) struct IntHasher(u64);

impl Hasher for IntHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn write_i64(&mut self, v: i64) {
        self.write_u64(v as u64);
    }
    fn write_u32(&mut self, v: u32) {
        self.write_u64(v as u64);
    }
}

pub(crate) type IntMap<K, V> = HashMap<K, V, BuildHasherDefault<IntHasher>>;

/// True when the corner indices repeat or the area vanishes relative to the longest edge.
pub(crate) fn triangle_is_degenerate(idx: [u32; 3], p: [Vec3; 3]) -> bool {
    if idx[0] == idx[1] || idx[1] == idx[2] || idx[2] == idx[0] {
        return true;
    }
    let (e0, e1, e2) = (p[1] - p[0], p[2] - p[1], p[0] - p[2]);
    let l2 = e0.norm2().max(e1.norm2()).max(e2.norm2());
    let twice_area = e0.cross(p[2] - p[0]).norm();
    // written as a negation so that a NaN area counts as degenerate
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    let degenerate = !(twice_area > 1e-12 * l2);
    degenerate
}

impl TriMesh {
    pub fn new(vertices: Vec<Vec3>, triangles: Vec<[u32; 3]>) -> TriMesh {
        TriMesh {
            vertices,
            triangles,
        }
    }

    /// One vertex per triangle corner, no sharing. Call [`TriMesh::weld`] afterwards.
    pub fn from_soup(tris: &[[Vec3; 3]]) -> TriMesh {
        let mut vertices = Vec::with_capacity(tris.len() * 3);
        let mut triangles = Vec::with_capacity(tris.len());
        for (i, t) in tris.iter().enumerate() {
            vertices.extend_from_slice(t);
            let b = (3 * i) as u32;
            triangles.push([b, b + 1, b + 2]);
        }
        TriMesh {
            vertices,
            triangles,
        }
    }

    /// Corner positions of triangle `t`.
    #[inline]
    pub fn triangle(&self, t: usize) -> [Vec3; 3] {
        let [a, b, c] = self.triangles[t];
        [
            self.vertices[a as usize],
            self.vertices[b as usize],
            self.vertices[c as usize],
        ]
    }

    /// Checks that every index refers to a vertex and every coordinate is finite.
    pub fn validate(&self) -> crate::Result<()> {
        let n = self.vertices.len() as u32;
        if let Some(t) = self
            .triangles
            .iter()
            .position(|t| t.iter().any(|&i| i >= n))
        {
            return Err(crate::GeomError::InvalidMesh(format!(
                "triangle {t} refers to a vertex beyond the {n} stored"
            )));
        }
        if let Some(v) = self.vertices.iter().position(|v| !v.is_finite()) {
            return Err(crate::GeomError::InvalidMesh(format!(
                "vertex {v} is not finite"
            )));
        }
        Ok(())
    }

    pub fn bounding_box(&self) -> Aabb {
        Aabb::from_points(self.vertices.iter().copied())
    }

    /// Sum of the triangle areas.
    pub fn area(&self) -> f64 {
        (0..self.triangles.len())
            .map(|t| {
                let [a, b, c] = self.triangle(t);
                0.5 * (b - a).cross(c - a).norm()
            })
            .sum()
    }

    /// Enclosed volume by the divergence theorem (positive for outward normals).
    pub fn signed_volume(&self) -> f64 {
        let o = self.bounding_box().center();
        (0..self.triangles.len())
            .map(|t| {
                let [a, b, c] = self.triangle(t);
                (a - o).dot((b - o).cross(c - o)) / 6.0
            })
            .sum()
    }

    /// Applies a similarity transform to every vertex.
    pub fn transform(&mut self, tf: &Transform) {
        for v in &mut self.vertices {
            *v = tf.apply(*v);
        }
        if tf.scale < 0.0 {
            // A negative scale mirrors the mesh; restore outward winding.
            self.flip();
        }
    }

    /// Reverses the winding of every triangle.
    pub fn flip(&mut self) {
        for t in &mut self.triangles {
            t.swap(1, 2);
        }
    }

    /// Appends another mesh (no welding between the two).
    pub fn append(&mut self, other: &TriMesh) {
        let base = self.vertices.len() as u32;
        self.vertices.extend_from_slice(&other.vertices);
        self.triangles.extend(
            other
                .triangles
                .iter()
                .map(|t| [t[0] + base, t[1] + base, t[2] + base]),
        );
    }

    /// Merges vertices closer than `tol` (exactly equal when `tol == 0`). The first vertex of
    /// each cluster survives and vertex order is otherwise preserved. Returns the number of
    /// vertices removed.
    pub fn weld(&mut self, tol: f64) -> usize {
        let n = self.vertices.len();
        if n == 0 {
            return 0;
        }
        let mut map: Vec<u32> = vec![0; n];
        if tol > 0.0 {
            let inv = 1.0 / tol;
            let cell = |v: Vec3| -> [i64; 3] {
                [
                    (v.x * inv).floor() as i64,
                    (v.y * inv).floor() as i64,
                    (v.z * inv).floor() as i64,
                ]
            };
            let tol2 = tol * tol;
            let mut grid: IntMap<[i64; 3], Vec<u32>> = IntMap::default();
            for i in 0..n {
                let v = self.vertices[i];
                let c = cell(v);
                let mut found = u32::MAX;
                'search: for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let key = [c[0] + dx, c[1] + dy, c[2] + dz];
                            if let Some(list) = grid.get(&key) {
                                for &r in list {
                                    if (self.vertices[r as usize] - v).norm2() <= tol2 {
                                        found = r;
                                        break 'search;
                                    }
                                }
                            }
                        }
                    }
                }
                if found == u32::MAX {
                    grid.entry(c).or_default().push(i as u32);
                    map[i] = i as u32;
                } else {
                    map[i] = found;
                }
            }
        } else {
            // `+ 0.0` turns -0.0 into +0.0 so both zeros weld.
            let key = |i: u32| {
                let v = self.vertices[i as usize];
                [v.x + 0.0, v.y + 0.0, v.z + 0.0]
            };
            let cmp = |a: &u32, b: &u32| {
                let (ka, kb) = (key(*a), key(*b));
                ka[0]
                    .total_cmp(&kb[0])
                    .then(ka[1].total_cmp(&kb[1]))
                    .then(ka[2].total_cmp(&kb[2]))
                    .then(a.cmp(b))
            };
            let mut order: Vec<u32> = (0..n as u32).collect();
            if n >= PAR_SORT_MIN {
                order.par_sort_unstable_by(cmp);
            } else {
                order.sort_unstable_by(cmp);
            }
            let mut i = 0;
            while i < n {
                let rep = order[i];
                let k = key(rep);
                map[rep as usize] = rep;
                let mut j = i + 1;
                while j < n && key(order[j]) == k {
                    map[order[j] as usize] = rep;
                    j += 1;
                }
                i = j;
            }
        }
        self.apply_vertex_map(&map)
    }

    /// Rewrites the mesh so that vertex `i` becomes `map[i]` (a surviving vertex), then drops
    /// the vertices nothing maps to. Returns the number dropped.
    fn apply_vertex_map(&mut self, map: &[u32]) -> usize {
        let n = self.vertices.len();
        let mut new_id = vec![u32::MAX; n];
        let mut kept = Vec::with_capacity(n);
        for i in 0..n {
            if map[i] as usize == i {
                new_id[i] = kept.len() as u32;
                kept.push(self.vertices[i]);
            }
        }
        for t in &mut self.triangles {
            for i in t.iter_mut() {
                *i = new_id[map[*i as usize] as usize];
            }
        }
        let removed = n - kept.len();
        self.vertices = kept;
        removed
    }

    /// Removes triangles with a repeated corner or zero area. Returns the number removed.
    pub fn remove_degenerate_triangles(&mut self) -> usize {
        let before = self.triangles.len();
        let verts = &self.vertices;
        self.triangles.retain(|t| {
            let p = [
                verts[t[0] as usize],
                verts[t[1] as usize],
                verts[t[2] as usize],
            ];
            !triangle_is_degenerate(*t, p)
        });
        before - self.triangles.len()
    }

    /// Indices of triangles that repeat the vertex set of an earlier triangle.
    fn duplicate_flags(&self) -> Vec<bool> {
        let mut keys: Vec<([u32; 3], u32)> = self
            .triangles
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let mut s = *t;
                s.sort_unstable();
                (s, i as u32)
            })
            .collect();
        if keys.len() >= PAR_SORT_MIN {
            keys.par_sort_unstable();
        } else {
            keys.sort_unstable();
        }
        let mut dup = vec![false; self.triangles.len()];
        for w in keys.windows(2) {
            if w[0].0 == w[1].0 {
                dup[w[1].1 as usize] = true;
            }
        }
        dup
    }

    /// Removes triangles that repeat the vertex set of an earlier triangle (either winding).
    pub fn remove_duplicate_triangles(&mut self) -> usize {
        let dup = self.duplicate_flags();
        let before = self.triangles.len();
        let mut i = 0;
        self.triangles.retain(|_| {
            let keep = !dup[i];
            i += 1;
            keep
        });
        before - self.triangles.len()
    }

    /// Drops vertices no triangle uses. Returns the number dropped.
    pub fn remove_unreferenced_vertices(&mut self) -> usize {
        let n = self.vertices.len();
        let mut used = vec![false; n];
        for t in &self.triangles {
            for &i in t {
                used[i as usize] = true;
            }
        }
        // Unused vertices map to themselves but are filtered through `used` below.
        let mut new_id = vec![u32::MAX; n];
        let mut kept = Vec::with_capacity(n);
        for i in 0..n {
            if used[i] {
                new_id[i] = kept.len() as u32;
                kept.push(self.vertices[i]);
            }
        }
        for t in &mut self.triangles {
            for i in t.iter_mut() {
                *i = new_id[*i as usize];
            }
        }
        let removed = n - kept.len();
        self.vertices = kept;
        removed
    }

    /// Welds vertices within `weld_tol`, then removes degenerate triangles, duplicate
    /// triangles and unreferenced vertices.
    pub fn clean(&mut self, weld_tol: f64) -> CleanReport {
        let welded_vertices = self.weld(weld_tol);
        let degenerate_triangles = self.remove_degenerate_triangles();
        let duplicate_triangles = self.remove_duplicate_triangles();
        let unreferenced_vertices = self.remove_unreferenced_vertices();
        CleanReport {
            welded_vertices,
            degenerate_triangles,
            duplicate_triangles,
            unreferenced_vertices,
        }
    }

    /// Makes the winding consistent inside every group of triangles connected through
    /// two-triangle edges by reversing the minority (by area) of each group. The dominant
    /// orientation of a group is kept, so a deliberately inward-facing shell stays inward.
    pub fn repair_orientation(&mut self) -> OrientationRepair {
        let topo = EdgeTopology::build(&self.triangles);
        let nt = self.triangles.len();
        const UNSEEN: u8 = u8::MAX;
        let mut parity = vec![UNSEEN; nt];
        let mut report = OrientationRepair::default();
        let mut conflicts = 0usize;
        let mut queue: Vec<u32> = Vec::new();
        let mut members: Vec<u32> = Vec::new();
        for seed in 0..nt {
            if parity[seed] != UNSEEN {
                continue;
            }
            report.components += 1;
            parity[seed] = 0;
            queue.clear();
            members.clear();
            queue.push(seed as u32);
            let mut area = [0.0f64; 2];
            while let Some(t) = queue.pop() {
                let t = t as usize;
                members.push(t as u32);
                let [a, b, c] = self.triangle(t);
                area[parity[t] as usize] += 0.5 * (b - a).cross(c - a).norm();
                for k in 0..3 {
                    let h = 3 * t + k;
                    let tw = topo.twin[h];
                    if tw == NO_TWIN {
                        continue;
                    }
                    let t2 = (tw / 3) as usize;
                    let want = parity[t] ^ topo.same_dir[h] as u8;
                    if parity[t2] == UNSEEN {
                        parity[t2] = want;
                        queue.push(t2 as u32);
                    } else if parity[t2] != want {
                        conflicts += 1;
                    }
                }
            }
            let minority = if area[1] > area[0] { 0 } else { 1 };
            for &t in &members {
                if parity[t as usize] == minority {
                    self.triangles[t as usize].swap(1, 2);
                    report.flipped += 1;
                }
            }
        }
        // Each unresolved edge is seen from both of its triangles.
        report.unresolved_edges = conflicts / 2;
        report
    }

    /// Reverses every closed, consistently wound component whose enclosed volume is negative,
    /// so that all normals point out of their own shell. Do not use on meshes with internal
    /// cavities described by inward-facing shells. Returns the number of components reversed.
    pub fn orient_outward(&mut self) -> usize {
        let topo = EdgeTopology::build(&self.triangles);
        let nt = self.triangles.len();
        let o = self.bounding_box().center();
        let mut volume = vec![0.0f64; topo.components];
        let mut closed = vec![true; topo.components];
        for t in 0..nt {
            let c = topo.component[t] as usize;
            let [p0, p1, p2] = self.triangle(t);
            volume[c] += (p0 - o).dot((p1 - o).cross(p2 - o)) / 6.0;
            for k in 0..3 {
                let h = 3 * t + k;
                if topo.valence[h] != 2 || topo.same_dir[h] {
                    closed[c] = false;
                }
            }
        }
        let mut flipped = 0;
        for c in 0..topo.components {
            if closed[c] && volume[c] < 0.0 {
                flipped += 1;
            }
        }
        for t in 0..nt {
            let c = topo.component[t] as usize;
            if closed[c] && volume[c] < 0.0 {
                self.triangles[t].swap(1, 2);
            }
        }
        flipped
    }

    /// Topology and size summary. Does not modify the mesh.
    pub fn diagnostics(&self) -> MeshDiagnostics {
        let topo = EdgeTopology::build(&self.triangles);
        let mut degenerate = 0usize;
        let mut area = 0.0;
        let mut min_edge = f64::INFINITY;
        let mut max_edge = 0.0f64;
        let mut used = vec![false; self.vertices.len()];
        for (t, idx) in self.triangles.iter().enumerate() {
            let p = self.triangle(t);
            if triangle_is_degenerate(*idx, p) {
                degenerate += 1;
            }
            area += 0.5 * (p[1] - p[0]).cross(p[2] - p[0]).norm();
            for k in 0..3 {
                used[idx[k] as usize] = true;
                let l = (p[(k + 1) % 3] - p[k]).norm();
                min_edge = min_edge.min(l);
                max_edge = max_edge.max(l);
            }
        }
        if self.triangles.is_empty() {
            min_edge = 0.0;
        }
        MeshDiagnostics {
            vertices: self.vertices.len(),
            triangles: self.triangles.len(),
            bbox: self.bounding_box(),
            edges: topo.edges,
            open_edges: topo.open_edges,
            non_manifold_edges: topo.non_manifold_edges,
            inconsistent_edges: topo.inconsistent_edges,
            degenerate_triangles: degenerate,
            duplicate_triangles: self.duplicate_flags().iter().filter(|&&d| d).count(),
            unreferenced_vertices: used.iter().filter(|&&u| !u).count(),
            components: topo.components,
            area,
            signed_volume: self.signed_volume(),
            min_edge,
            max_edge,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vec3::vec3;

    fn tetra() -> TriMesh {
        let v = vec![
            vec3(0.0, 0.0, 0.0),
            vec3(1.0, 0.0, 0.0),
            vec3(0.0, 1.0, 0.0),
            vec3(0.0, 0.0, 1.0),
        ];
        // outward winding
        let t = vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];
        TriMesh::new(v, t)
    }

    #[test]
    fn tetra_is_closed_and_oriented() {
        let d = tetra().diagnostics();
        assert!(d.is_closed_oriented(), "{d}");
        assert_eq!(
            (d.edges, d.open_edges, d.non_manifold_edges, d.components),
            (6, 0, 0, 1)
        );
        assert!((d.signed_volume - 1.0 / 6.0).abs() < 1e-15);
    }

    #[test]
    fn soup_welds_back() {
        let m = tetra();
        let soup: Vec<[Vec3; 3]> = (0..4).map(|t| m.triangle(t)).collect();
        let mut s = TriMesh::from_soup(&soup);
        assert_eq!(s.diagnostics().open_edges, 12);
        assert_eq!(s.weld(0.0), 8);
        assert!(s.diagnostics().is_closed_oriented());
        // near-duplicates need a tolerance
        let mut s = TriMesh::from_soup(&soup);
        for (i, v) in s.vertices.iter_mut().enumerate() {
            v.x += 1e-9 * (i % 3) as f64;
        }
        assert!(s.clone().weld(0.0) < 8);
        assert_eq!(s.weld(1e-7), 8);
    }

    #[test]
    fn flipped_triangle_is_found_and_repaired() {
        let mut m = tetra();
        m.triangles[2].swap(1, 2);
        let d = m.diagnostics();
        assert_eq!(d.inconsistent_edges, 3);
        let r = m.repair_orientation();
        assert_eq!((r.flipped, r.components, r.unresolved_edges), (1, 1, 0));
        assert_eq!(m, tetra());
        // an entirely inverted shell is consistent; orient_outward turns it around
        m.flip();
        assert_eq!(m.repair_orientation().flipped, 0);
        assert!(m.signed_volume() < 0.0);
        assert_eq!(m.orient_outward(), 1);
        assert!(m.signed_volume() > 0.0);
    }

    #[test]
    fn cleaning_counts() {
        let mut m = tetra();
        m.vertices.push(vec3(5.0, 5.0, 5.0)); // unreferenced
        m.triangles.push([0, 1, 1]); // degenerate by index
        m.triangles.push([0, 1, 2]); // duplicate of triangle 0 with the other winding
        let d = m.diagnostics();
        assert_eq!(
            (
                d.degenerate_triangles,
                d.duplicate_triangles,
                d.unreferenced_vertices
            ),
            (1, 1, 1)
        );
        let r = m.clean(0.0);
        assert_eq!(
            r,
            CleanReport {
                welded_vertices: 0,
                degenerate_triangles: 1,
                duplicate_triangles: 1,
                unreferenced_vertices: 1
            }
        );
        assert_eq!(m, tetra());
    }
}
