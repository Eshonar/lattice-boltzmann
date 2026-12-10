//! Cell data of 4x4x4 patches for the volumetric wall treatment (`docs/DESIGN.md` 4.4).
//!
//! The wall is reconstructed from the signed distance at the corners of the cells, the
//! lattice nodes. On a cell edge whose two nodes lie on different sides the wall crosses at
//! one point (found on the surface itself, starting from the linear interpolation of the two
//! node values), and every cell and face around that edge uses the same point. From these
//! points follow
//!
//! - for a cell face, the polygon that is open to the fluid. It is computed from the four
//!   nodes of the face alone, so the two cells of the face always agree on it;
//! - for a cell, the wall pieces that together with the open polygons close the fluid part
//!   of the cell into one polyhedron.
//!
//! Fluid volume, open faces, wall area and wall triangles of a cell are all taken from that
//! one polyhedron. Therefore, up to rounding,
//!
//! - the wall area vector of a cell equals the sum of its open face area vectors (the fluid
//!   part of every cell is closed),
//! - wall triangles of neighbouring cells share their edges: the wall is a closed surface,
//! - the volume that surface encloses is the solid volume of the cells.
//!
//! `CutModel::Plane` reconstructs once per cell. `CutModel::Curved` splits a cell into
//! sub-cells and reconstructs each of them, which follows curved walls and edges more
//! closely; the cell values are the sums over the sub-cells.
//!
//! A wall that coincides with a cell face is not a cut: the fluid-side cell stays full, the
//! face is closed, and the face is that cell's wall. A cell in a concave corner of such
//! walls carries all of them.
//!
//! Distance, normal and curvature at the cell centre are sampled separately, for the wall
//! model. All lengths are in units of the cell size `dx` unless stated otherwise.

use lbm_core::{PATCH_CELLS, PATCH_N, cell_coords, cell_index};
use rayon::prelude::*;

use crate::mesh::TriMesh;
use crate::sdf::{GridFrame, Surface};
use crate::vec3::{Vec3, vec3};

/// Half the diagonal of a unit cell. A cell whose centre is farther than this from the wall
/// cannot be touched by it.
const HALF_DIAG: f64 = 0.866_025_403_784_438_6;
/// Node values closer to zero than this, in units of the sub-cell size, lie on the wall.
const SNAP: f64 = 1e-9;
/// Sums over sub-cells closer to one than this are one.
const ROUND: f64 = 1e-12;
/// Cells per patch edge including one layer of neighbours on each side.
const M: usize = PATCH_N + 2;
/// Node value used when the surface is empty.
const FAR: f64 = 1e30;

/// How finely the wall is reconstructed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutModel {
    /// One reconstruction per cell, from its eight corner nodes.
    Plane,
    /// One reconstruction per sub-cell; `subdivisions` sub-cells along each axis (at least 1).
    Curved { subdivisions: u32 },
}

impl CutModel {
    /// The model for cells `levels` refinement levels coarser than the cells that use
    /// `self`, with sub-cells of the same size. Where two levels meet on a wall, the finer
    /// one must use `self` and the coarser one this model: both then take the wall from the
    /// same nodes and edges, the open faces agree and the wall stays one closed surface.
    pub fn coarser(self, levels: u32) -> CutModel {
        let subdivisions = (self.subdivisions() as u32) << levels;
        if subdivisions == 1 {
            CutModel::Plane
        } else {
            CutModel::Curved { subdivisions }
        }
    }

    fn subdivisions(self) -> usize {
        match self {
            CutModel::Plane => 1,
            CutModel::Curved { subdivisions } => subdivisions.max(1) as usize,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellClass {
    /// Fluid fraction 1. The wall may still coincide with a face (`face_open` 0 there).
    Fluid,
    /// Fluid fraction 0.
    Solid,
    /// Fluid fraction strictly between 0 and 1.
    Cut,
}

/// Geometry of one cell, in units of `dx`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellGeom {
    pub class: CellClass,
    /// Signed distance from the cell centre to the wall, positive in the fluid.
    pub distance: f64,
    /// Unit normal at the closest wall point, pointing into the fluid.
    pub normal: [f64; 3],
    /// Sum of the principal curvatures of the distance field at the cell centre, times `dx`.
    pub curvature: f64,
    pub fluid_fraction: f64,
    /// Wall area of the cell, in `dx^2`: the wall inside it plus the faces that lie on the
    /// wall.
    pub wall_area: f64,
    /// Sum of area times normal over the wall pieces of the cell (normals into the fluid).
    pub wall_vector: [f64; 3],
    /// Direction of `wall_vector` (unit); zero without a wall.
    pub wall_normal: [f64; 3],
    /// Centroid of the wall of the cell, relative to the cell centre.
    pub wall_centroid: [f64; 3],
    /// Fluid fraction of the faces -x, +x, -y, +y, -z, +z.
    pub face_open: [f64; 6],
}

impl CellGeom {
    /// Wall area vector implied by the open faces, `A n` with `n` into the fluid. The fluid
    /// part of the cell is a closed polyhedron, so this equals `wall_vector` up to rounding.
    pub fn wall_area_vector(&self) -> [f64; 3] {
        let f = &self.face_open;
        [f[1] - f[0], f[3] - f[2], f[5] - f[4]]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchClass {
    /// Every cell is fluid and no wall touches the patch.
    Fluid,
    /// Every cell is solid.
    Solid,
    /// Anything else; `cells` is filled.
    Mixed,
}

/// Where a patch lies relative to the wall, judged from the distance at its centre alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchSide {
    /// Entirely in the fluid, farther than the margin from the wall.
    Fluid,
    /// The wall may touch the patch or come within the margin of it.
    Wall,
    /// Entirely in the solid, deeper than the margin.
    Solid,
}

/// Geometry of one patch.
#[derive(Clone, Debug)]
pub struct PatchGeom {
    pub class: PatchClass,
    /// Signed distance from the patch centre to the wall, in `dx`.
    pub center_distance: f64,
    /// The 64 cells in patch order (`x + 4 y + 16 z`) for a mixed patch, empty otherwise.
    pub cells: Vec<CellGeom>,
}

/// Totals over a block of patches, in physical units.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RegionSummary {
    pub fluid_patches: usize,
    pub solid_patches: usize,
    pub mixed_patches: usize,
    pub cut_cells: usize,
    pub solid_cells: usize,
    pub fluid_volume: f64,
    pub wall_area: f64,
    /// Largest `|wall_area_vector() - wall_vector|` over the cells, in `dx^2`: how far the
    /// fluid part of a cell is from being closed. Rounding only.
    pub max_closure_defect: f64,
}

/// The wall of one cell as a surface element, in physical units. The elements of all cells
/// together are the wall the solver computes with; surface integrals (forces, moments, heat
/// flux) are sums over them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WallElement {
    /// Cell index in the frame of the level.
    pub cell: [i64; 3],
    /// Centroid of the cell's wall.
    pub centroid: Vec3,
    /// Wall area: the sum of the areas of the cell's wall triangles.
    pub area: f64,
    /// Area times normal (into the fluid), summed over the cell's wall triangles. It equals
    /// what the open faces of the cell imply, and summed over a body inside the region it is
    /// zero, so a constant pressure exerts no force.
    pub area_vector: Vec3,
    /// Signed distance from the cell centre to the wall.
    pub distance: f64,
}

/// The reconstructed wall as triangles. This is the wall the solver computes with, so it is
/// what result files and a preprocessor show, not the mesh it was made from.
///
/// Triangles of neighbouring cells share their edges with bit-identical corners: around a
/// body that lies inside the region the triangles form a closed surface, and the volume it
/// encloses is the solid volume of the cells.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WallMesh {
    /// One element per cell that carries wall, as from [`Surface::wall_elements`].
    pub elements: Vec<WallElement>,
    /// Triangles in physical coordinates, counter-clockwise seen from the fluid.
    pub triangles: Vec<[Vec3; 3]>,
    /// For every triangle the index of its cell in `elements`. Values the wall treatment
    /// keeps per cell (pressure, shear stress, temperature) map to triangles through it.
    pub element_of: Vec<u32>,
}

impl WallMesh {
    /// The triangles as a mesh, for the STL and OBJ writers.
    pub fn to_tri_mesh(&self) -> TriMesh {
        TriMesh::from_soup(&self.triangles)
    }

    /// Total area of the triangles.
    pub fn area(&self) -> f64 {
        self.triangles
            .iter()
            .map(|t| 0.5 * (t[1] - t[0]).cross(t[2] - t[0]).norm())
            .sum()
    }
}

#[inline]
fn snap0(v: f64, tol: f64) -> f64 {
    if v.abs() <= tol { 0.0 } else { v }
}

/// Index into the arrays of cell-centre samples (patch cells plus one layer around).
#[inline]
fn at(c: [usize; 3]) -> usize {
    c[0] + M * (c[1] + M * c[2])
}

/// Patch indices of the box `lo..hi`, x fastest.
fn patch_ids(lo: [i64; 3], hi: [i64; 3]) -> Vec<[i64; 3]> {
    let mut ids = Vec::new();
    for k in lo[2]..hi[2] {
        for j in lo[1]..hi[1] {
            for i in lo[0]..hi[0] {
                ids.push([i, j, k]);
            }
        }
    }
    ids
}

// ---------------------------------------------------------------------------------------
// One unit cube: faces from node values, wall pieces from faces
// ---------------------------------------------------------------------------------------

/// Vertex keys of a unit cube: the 8 corners (bit `a` is the coordinate on axis `a`) and the
/// crossing points on the 12 edges (`8 + 4 axis + b1 + 2 b2`, with `b1`, `b2` the
/// coordinates of the edge on the axes `axis + 1`, `axis + 2`).
const KEYS: usize = 20;

/// Face coordinates `(u, v)` of the four corners of a face, counter-clockwise around its
/// `+axis` normal; `u` and `v` are the axes `axis + 1` and `axis + 2`.
const CORNER_UV: [[usize; 2]; 4] = [[0, 0], [1, 0], [1, 1], [0, 1]];
/// Side `k` of a face runs from corner `k` to corner `k + 1`. These are its corners at the
/// lower and at the higher coordinate.
const SIDE_ENDS: [(usize, usize); 4] = [(0, 1), (1, 2), (3, 2), (0, 3)];

/// Crossing point of a side from the linear interpolation of its two node values.
#[cfg(test)]
fn linear_crossing(v: &[f64; 4], k: usize) -> f64 {
    let (lo, hi) = SIDE_ENDS[k];
    v[lo] / (v[lo] - v[hi])
}

/// The part of a unit face that is open to the fluid.
///
/// A vertex of the open polygon is a corner of the face (`id < 4`) or the crossing point on
/// side `id - 4`, at the parameter `t` measured from the lower end of the side. The vertices
/// run counter-clockwise around the `+axis` normal.
#[derive(Clone, Copy, Debug, PartialEq)]
struct FaceCut {
    open: f64,
    n: usize,
    id: [u8; 8],
    t: [f64; 8],
}

impl FaceCut {
    const CLOSED: FaceCut = FaceCut {
        open: 0.0,
        n: 0,
        id: [0; 8],
        t: [0.0; 8],
    };
    const FULL: FaceCut = FaceCut {
        open: 1.0,
        n: 4,
        id: [0, 1, 2, 3, 0, 0, 0, 0],
        t: [0.0; 8],
    };
}

/// Open polygon of a face from the node values at its four corners (in the order of
/// [`CORNER_UV`]), and whether the wall lies on the whole face (all four values zero).
///
/// A face without a node strictly in the fluid is closed and one without a node strictly in
/// the solid is fully open, whatever the nodes on the wall. Otherwise the face is cut by
/// straight lines between the crossing points of its sides, a node on the wall counting as
/// fluid. `crossing(k)` gives the crossing point of side `k` as the fraction of the side
/// from its lower end; it is asked only for sides whose ends lie on different sides.
fn face_cut(v: [f64; 4], mut crossing: impl FnMut(usize) -> f64) -> (FaceCut, bool) {
    let pos = v.iter().any(|x| *x > 0.0);
    let neg = v.iter().any(|x| *x < 0.0);
    if !pos {
        return (FaceCut::CLOSED, !neg);
    }
    if !neg {
        return (FaceCut::FULL, false);
    }
    let mut cut = FaceCut::CLOSED;
    let mut uv = [[0.0f64; 2]; 8];
    for k in 0..4 {
        let inside = v[k] >= 0.0;
        if inside {
            cut.id[cut.n] = k as u8;
            uv[cut.n] = [CORNER_UV[k][0] as f64, CORNER_UV[k][1] as f64];
            cut.n += 1;
        }
        if inside != (v[(k + 1) % 4] >= 0.0) {
            let t = crossing(k);
            cut.id[cut.n] = 4 + k as u8;
            cut.t[cut.n] = t;
            uv[cut.n] = match k {
                0 => [t, 0.0],
                1 => [1.0, t],
                2 => [t, 1.0],
                _ => [0.0, t],
            };
            cut.n += 1;
        }
    }
    let mut twice = 0.0;
    for i in 0..cut.n {
        let (p, q) = (uv[i], uv[(i + 1) % cut.n]);
        twice += p[0] * q[1] - q[0] * p[1];
    }
    cut.open = (0.5 * twice).clamp(0.0, 1.0);
    (cut, false)
}

/// Key and position in the unit cube of vertex `i` of the open polygon of face
/// `2 * axis + side`.
fn face_vertex(axis: usize, side: usize, cut: &FaceCut, i: usize) -> (usize, Vec3) {
    let (ua, va) = ((axis + 1) % 3, (axis + 2) % 3);
    let id = cut.id[i] as usize;
    let mut c = [0usize; 3];
    c[axis] = side;
    if id < 4 {
        c[ua] = CORNER_UV[id][0];
        c[va] = CORNER_UV[id][1];
        let key = c[0] | c[1] << 1 | c[2] << 2;
        return (key, vec3(c[0] as f64, c[1] as f64, c[2] as f64));
    }
    // sides 0 and 2 run along u at v = 0 and 1, sides 1 and 3 along v at u = 1 and 0
    let (along, across, fixed) = match id - 4 {
        0 => (ua, va, 0),
        1 => (va, ua, 1),
        2 => (ua, va, 1),
        _ => (va, ua, 0),
    };
    c[across] = fixed;
    let key = 8 + 4 * along + c[(along + 1) % 3] + 2 * c[(along + 2) % 3];
    let mut p = vec3(c[0] as f64, c[1] as f64, c[2] as f64);
    p[along] = cut.t[i];
    (key, p)
}

/// `x . n dA` of a triangle whose corners run counter-clockwise seen from the fluid, with
/// `n` the outward normal of the fluid region.
#[inline]
fn outward_moment(t: &[Vec3; 3]) -> f64 {
    -0.5 * t[0].dot((t[1] - t[0]).cross(t[2] - t[0]))
}

/// Closes the fluid part of a unit cube.
///
/// `cuts[f]` is the open polygon of face `f = 2 * axis + side`; `owned[f]` marks a face that
/// lies on the wall and is this cube's wall. The boundary of all these polygons, as far as
/// it does not cancel along the cube edges, is the boundary of the wall inside the cube;
/// each of its loops is filled with triangles: one triangle for three corners, otherwise a
/// fan around `centre(mean of the corners)`, which lets the caller move that point onto the
/// surface. All wall triangles, those of owned faces included, go to `emit` with their
/// corners counter-clockwise seen from the fluid. Returns the fluid volume of the polyhedron.
fn close_cube(
    cuts: &[FaceCut; 6],
    owned: &[bool; 6],
    mut centre: impl FnMut(Vec3) -> Vec3,
    mut emit: impl FnMut([Vec3; 3]),
) -> f64 {
    let mut net = [[0i8; KEYS]; KEYS];
    let mut pos = [Vec3::ZERO; KEYS];
    let mut volume3 = 0.0;
    let mut any = false;
    for f in 0..6 {
        let (axis, side) = (f / 2, f % 2);
        let cut = if owned[f] { &FaceCut::FULL } else { &cuts[f] };
        if cut.n == 0 {
            continue;
        }
        any = true;
        let mut keys = [0usize; 8];
        for (i, key) in keys.iter_mut().enumerate().take(cut.n) {
            let (k, p) = face_vertex(axis, side, cut, i);
            *key = k;
            pos[k] = p;
        }
        if owned[f] {
            // the face is wall: two triangles that face the inside of the cube
            let q = [pos[keys[0]], pos[keys[1]], pos[keys[2]], pos[keys[3]]];
            let pair = if side == 1 {
                [[q[0], q[2], q[1]], [q[0], q[3], q[2]]]
            } else {
                [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
            };
            for t in pair {
                volume3 += outward_moment(&t);
                emit(t);
            }
        } else if side == 1 {
            // x . n is 1 on the high faces and 0 on the low ones
            volume3 += cut.open;
        }
        // the boundary of the polygon, seen from outside the cube
        for i in 0..cut.n {
            let (a, b) = (keys[i], keys[(i + 1) % cut.n]);
            if side == 1 {
                net[a][b] += 1;
            } else {
                net[b][a] += 1;
            }
        }
    }
    if !any {
        return 0.0;
    }
    for a in 0..KEYS {
        for b in a + 1..KEYS {
            let d = net[a][b] - net[b][a];
            net[a][b] = d.max(0);
            net[b][a] = (-d).max(0);
        }
    }
    // What is left is a set of closed loops. Followed in their own direction they run
    // counter-clockwise around the wall seen from the fluid.
    for start in 0..KEYS {
        while let Some(first) = (0..KEYS).find(|&b| net[start][b] > 0) {
            let mut ring = [Vec3::ZERO; 48];
            let mut n = 0;
            let (mut cur, mut next) = (start, first);
            loop {
                net[cur][next] -= 1;
                // two keys are at the same point when the wall passes through a node
                if n == 0 || ring[n - 1] != pos[cur] {
                    ring[n] = pos[cur];
                    n += 1;
                }
                cur = next;
                if cur == start {
                    break;
                }
                match (0..KEYS).find(|&b| net[cur][b] > 0) {
                    Some(b) => next = b,
                    None => {
                        debug_assert!(false, "open loop in the wall of a cube");
                        n = 0;
                        break;
                    }
                }
            }
            if n > 1 && ring[n - 1] == ring[0] {
                n -= 1;
            }
            if n == 3 {
                let t = [ring[0], ring[1], ring[2]];
                volume3 += outward_moment(&t);
                emit(t);
            } else if n > 3 {
                // generally not planar: a fan around a point inside the loop
                let mut c = Vec3::ZERO;
                for p in &ring[..n] {
                    c += *p;
                }
                let c = centre(c / n as f64);
                for i in 0..n {
                    let t = [c, ring[i], ring[(i + 1) % n]];
                    volume3 += outward_moment(&t);
                    emit(t);
                }
            }
        }
    }
    (volume3 / 3.0).clamp(0.0, 1.0)
}

/// Maps a point of the unit cube to the box `[lo, hi]`. Coordinates that are exactly 0 or 1
/// map to the box corners themselves, and every coordinate uses only that axis' bounds, so
/// cubes that share a corner or an edge crossing obtain the same point bit for bit.
#[inline]
fn to_box(p: Vec3, lo: Vec3, hi: Vec3) -> Vec3 {
    let f = |t: f64, a: f64, b: f64| {
        if t == 0.0 {
            a
        } else if t == 1.0 {
            b
        } else {
            a + t * (b - a)
        }
    };
    vec3(f(p.x, lo.x, hi.x), f(p.y, lo.y, hi.y), f(p.z, lo.z, hi.z))
}

// ---------------------------------------------------------------------------------------
// One patch
// ---------------------------------------------------------------------------------------

/// A face decided by the centre distances of its two cells alone: `Some(true)` fully open,
/// `Some(false)` closed, `None` when both cells may be touched by the wall.
#[inline]
fn clear_face(lo: f64, hi: f64) -> Option<bool> {
    if lo > HALF_DIAG || hi > HALF_DIAG {
        Some(true)
    } else if lo < -HALF_DIAG || hi < -HALF_DIAG {
        Some(false)
    } else {
        None
    }
}

/// Which of the two cells of a face that lies on the wall carries it as its wall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Owner {
    None,
    Low,
    High,
}

/// Fluid part of one cell: sums over its sub-cells, in cell units with the origin at the
/// cell centre.
#[derive(Clone, Copy, Default)]
struct CellCut {
    fraction: f64,
    face_open: [f64; 6],
    area: f64,
    vector: Vec3,
    /// Area-weighted sum of the triangle centroids.
    moment: Vec3,
}

/// Node values of the refined lattice of one patch, sampled on demand.
struct Nodes<'a> {
    surf: &'a Surface,
    frame: &'a GridFrame,
    /// Sub-cells per cell edge.
    s: usize,
    /// Index of the patch's first node in the refined lattice of the level.
    base: [i64; 3],
    /// Nodes per patch edge.
    n1: usize,
    /// Signed distance in `dx`; NaN where not sampled yet.
    values: Vec<f64>,
    /// Crossing point of the edge that starts at a node, for each of the three axes, as the
    /// fraction of the edge; NaN where not computed yet.
    crossings: Vec<f64>,
    /// Centre distances of the patch cells and one layer around them, in `dx`.
    sd: [f64; M * M * M],
}

impl Nodes<'_> {
    fn value(&mut self, idx: [usize; 3]) -> f64 {
        let i = idx[0] + self.n1 * (idx[1] + self.n1 * idx[2]);
        if self.values[i].is_nan() {
            let g = [
                self.base[0] + idx[0] as i64,
                self.base[1] + idx[1] as i64,
                self.base[2] + idx[2] as i64,
            ];
            let p = self.frame.node(g, self.s as u32);
            self.values[i] = match self.surf.sample(p) {
                Some(smp) => snap0(smp.distance / self.frame.dx, SNAP / self.s as f64),
                None => FAR,
            };
        }
        self.values[i]
    }

    /// Where the wall crosses the edge that starts at node `idx` and runs along `axis`, as
    /// the fraction of the edge from that node. For an edge whose ends lie on different
    /// sides. The linear interpolation of the two node values is moved onto the surface by
    /// two steps of regula falsi. The result depends on the edge only.
    fn crossing(&mut self, axis: usize, idx: [usize; 3]) -> f64 {
        let i = axis + 3 * (idx[0] + self.n1 * (idx[1] + self.n1 * idx[2]));
        if self.crossings[i].is_nan() {
            let mut up = idx;
            up[axis] += 1;
            let (a, b) = (self.value(idx), self.value(up));
            let g = [
                self.base[0] + idx[0] as i64,
                self.base[1] + idx[1] as i64,
                self.base[2] + idx[2] as i64,
            ];
            let lo = self.frame.node(g, self.s as u32);
            let mut gu = g;
            gu[axis] += 1;
            let hi = self.frame.node(gu, self.s as u32)[axis];
            let tol = SNAP / self.s as f64;
            let (mut t0, mut f0, mut t1, mut f1) = (0.0, a, 1.0, b);
            let mut t = a / (a - b);
            for _ in 0..2 {
                // an end on the wall is the crossing point
                if t <= 0.0 || t >= 1.0 {
                    break;
                }
                let mut p = lo;
                p[axis] = lo[axis] + t * (hi - lo[axis]);
                let Some(smp) = self.surf.sample(p) else {
                    break;
                };
                let f = smp.distance / self.frame.dx;
                if f.abs() <= tol {
                    break;
                }
                if (f > 0.0) == (f0 > 0.0) {
                    (t0, f0) = (t, f);
                } else {
                    (t1, f1) = (t, f);
                }
                t = t0 + (t1 - t0) * (f0 / (f0 - f1));
            }
            self.crossings[i] = t.clamp(0.0, 1.0);
        }
        self.crossings[i]
    }

    /// Whether the centre of sub-cell `cell` (index in the refined lattice of the level)
    /// lies in the fluid.
    fn sub_cell_in_fluid(&self, cell: [i64; 3]) -> bool {
        let p = self.frame.node(
            [2 * cell[0] + 1, 2 * cell[1] + 1, 2 * cell[2] + 1],
            2 * self.s as u32,
        );
        self.surf.sample(p).is_none_or(|smp| smp.distance > 0.0)
    }

    /// The sub-face normal to `axis` whose lowest node is `idx` (patch-local node index).
    /// The result depends on the face only, never on which of its two cells asks.
    fn sub_face(&mut self, axis: usize, idx: [usize; 3]) -> (FaceCut, Owner) {
        let s = self.s;
        if idx[axis].is_multiple_of(s) {
            // on a cell face: no need to look at nodes when one of the cells is clear
            let mut c = [idx[0] / s + 1, idx[1] / s + 1, idx[2] / s + 1];
            let hi = self.sd[at(c)];
            c[axis] -= 1;
            let lo = self.sd[at(c)];
            match clear_face(lo, hi) {
                Some(true) => return (FaceCut::FULL, Owner::None),
                Some(false) => return (FaceCut::CLOSED, Owner::None),
                None => {}
            }
        }
        let (ua, va) = ((axis + 1) % 3, (axis + 2) % 3);
        let mut v = [0.0; 4];
        for (k, uv) in CORNER_UV.iter().enumerate() {
            let mut node = idx;
            node[ua] += uv[0];
            node[va] += uv[1];
            v[k] = self.value(node);
        }
        // side k starts at corner SIDE_ENDS[k].0 and runs along u (k even) or v (k odd)
        let (cut, on_wall) = face_cut(v, |k| {
            let uv = CORNER_UV[SIDE_ENDS[k].0];
            let mut node = idx;
            node[ua] += uv[0];
            node[va] += uv[1];
            self.crossing(if k % 2 == 0 { ua } else { va }, node)
        });
        if !on_wall {
            return (cut, Owner::None);
        }
        // The wall lies on the face. It is the wall of the cell on its fluid side.
        let hi = [
            self.base[0] + idx[0] as i64,
            self.base[1] + idx[1] as i64,
            self.base[2] + idx[2] as i64,
        ];
        let mut lo = hi;
        lo[axis] -= 1;
        match (self.sub_cell_in_fluid(lo), self.sub_cell_in_fluid(hi)) {
            // fluid on both sides: a sheet without thickness, which is not a wall here
            (true, true) => (FaceCut::FULL, Owner::None),
            (true, false) => (FaceCut::CLOSED, Owner::Low),
            (false, true) => (FaceCut::CLOSED, Owner::High),
            (false, false) => (FaceCut::CLOSED, Owner::None),
        }
    }

    /// A cell the wall cannot touch.
    fn clear_cell(&self, cell: [usize; 3]) -> CellCut {
        let c = [cell[0] + 1, cell[1] + 1, cell[2] + 1];
        let d = self.sd[at(c)];
        let mut out = CellCut {
            fraction: if d > 0.0 { 1.0 } else { 0.0 },
            ..Default::default()
        };
        for f in 0..6 {
            let mut nb = c;
            if f % 2 == 1 {
                nb[f / 2] += 1;
            } else {
                nb[f / 2] -= 1;
            }
            let dn = self.sd[at(nb)];
            let (lo, hi) = if f % 2 == 1 { (d, dn) } else { (dn, d) };
            if clear_face(lo, hi) == Some(true) {
                out.face_open[f] = 1.0;
            }
        }
        out
    }

    /// A cell the wall may pass through. With `tris`, its wall triangles are appended in
    /// physical coordinates.
    fn cut_cell(&mut self, cell: [usize; 3], mut tris: Option<&mut Vec<[Vec3; 3]>>) -> CellCut {
        let s = self.s;
        let h = 1.0 / s as f64;
        let mut out = CellCut::default();
        for k in 0..s {
            for j in 0..s {
                for i in 0..s {
                    let sub = [i, j, k];
                    let q = [cell[0] * s + i, cell[1] * s + j, cell[2] * s + k];
                    let mut cuts = [FaceCut::CLOSED; 6];
                    let mut owned = [false; 6];
                    for axis in 0..3 {
                        let mut up = q;
                        up[axis] += 1;
                        let (c0, o0) = self.sub_face(axis, q);
                        let (c1, o1) = self.sub_face(axis, up);
                        cuts[2 * axis] = c0;
                        cuts[2 * axis + 1] = c1;
                        owned[2 * axis] = o0 == Owner::High;
                        owned[2 * axis + 1] = o1 == Owner::Low;
                        if sub[axis] == 0 {
                            out.face_open[2 * axis] += c0.open;
                        }
                        if sub[axis] == s - 1 {
                            out.face_open[2 * axis + 1] += c1.open;
                        }
                    }
                    let g = [
                        self.base[0] + q[0] as i64,
                        self.base[1] + q[1] as i64,
                        self.base[2] + q[2] as i64,
                    ];
                    let lo = self.frame.node(g, s as u32);
                    let hi = self.frame.node([g[0] + 1, g[1] + 1, g[2] + 1], s as u32);
                    let offset = vec3(i as f64, j as f64, k as f64);
                    let (mut area, mut vector, mut moment) = (0.0, Vec3::ZERO, Vec3::ZERO);
                    let surf = self.surf;
                    // The centre of a fan goes to the closest point of the surface, as far
                    // as that stays inside the sub-cell. A coordinate on the boundary of the
                    // sub-cell stays where it is.
                    let on_surface = |c: Vec3| {
                        let Some(smp) = surf.sample(to_box(c, lo, hi)) else {
                            return c;
                        };
                        let mut q = c;
                        for a in 0..3 {
                            if c[a] > 0.0 && c[a] < 1.0 {
                                q[a] = ((smp.closest[a] - lo[a]) / (hi[a] - lo[a])).clamp(0.0, 1.0);
                            }
                        }
                        q
                    };
                    let volume = close_cube(&cuts, &owned, on_surface, |t| {
                        let l = t.map(|p| (offset + p) * h - Vec3::splat(0.5));
                        let a = (l[1] - l[0]).cross(l[2] - l[0]) * 0.5;
                        let size = a.norm();
                        area += size;
                        vector += a;
                        moment += (l[0] + l[1] + l[2]) * (size / 3.0);
                        if let Some(list) = tris.as_deref_mut() {
                            list.push(t.map(|p| to_box(p, lo, hi)));
                        }
                    });
                    out.fraction += volume;
                    out.area += area;
                    out.vector += vector;
                    out.moment += moment;
                }
            }
        }
        out.fraction *= h * h * h;
        if out.fraction > 1.0 - ROUND {
            out.fraction = 1.0;
        }
        for open in &mut out.face_open {
            *open *= h * h;
            if *open > 1.0 - ROUND {
                *open = 1.0;
            }
        }
        out
    }
}

impl Surface {
    /// Geometry of patch `(I, J, K)`, which holds the cells `4 I .. 4 I + 3` and so on of the
    /// level described by `frame`.
    /// Side of the wall that patch `patch` of the level of `frame` lies on, with `margin`
    /// (a length, not negative) kept clear around it. One distance query. It is cautious:
    /// `Wall` is the answer whenever the ball around the patch reaches the wall, so a patch
    /// the wall just misses may be called `Wall`.
    ///
    /// The answer is the same for the grid builder at every level: a patch inside a `Fluid`
    /// patch of a coarser level is `Fluid` for the same margin, and likewise for `Solid`
    /// (the distance changes by at most the distance between the two centres). That holds
    /// for a closed surface; with a surface that has holes the sign comes from the winding
    /// number and can change away from the wall.
    pub fn patch_side(&self, frame: &GridFrame, patch: [i64; 3], margin: f64) -> PatchSide {
        let n = PATCH_N as i64;
        let pc = frame.point2([
            2 * patch[0] * n + n,
            2 * patch[1] * n + n,
            2 * patch[2] * n + n,
        ]);
        let Some(center) = self.sample(pc) else {
            return PatchSide::Fluid;
        };
        let reach = PATCH_N as f64 * HALF_DIAG * frame.dx * (1.0 + 1e-9) + margin.max(0.0);
        if center.distance > reach {
            PatchSide::Fluid
        } else if center.distance < -reach {
            PatchSide::Solid
        } else {
            PatchSide::Wall
        }
    }

    pub fn patch_geometry(&self, frame: &GridFrame, patch: [i64; 3], model: CutModel) -> PatchGeom {
        self.patch_geometry_with(frame, patch, model, None)
    }

    /// [`Self::patch_geometry`]. With `tris`, the wall of the patch is also appended as
    /// triangles: the index of the cell in the patch and the corners in physical
    /// coordinates, counter-clockwise seen from the fluid.
    fn patch_geometry_with(
        &self,
        frame: &GridFrame,
        patch: [i64; 3],
        model: CutModel,
        mut tris: Option<&mut Vec<(usize, [Vec3; 3])>>,
    ) -> PatchGeom {
        let n = PATCH_N as i64;
        let base = [patch[0] * n, patch[1] * n, patch[2] * n];
        let pc = frame.point2([2 * base[0] + n, 2 * base[1] + n, 2 * base[2] + n]);
        let Some(center) = self.sample(pc) else {
            return PatchGeom {
                class: PatchClass::Fluid,
                center_distance: f64::INFINITY,
                cells: Vec::new(),
            };
        };
        let dc = center.distance / frame.dx;
        // Cell centres are at most 1.5 sqrt(3) from the patch centre; beyond another half
        // diagonal no cell can be touched. A small margin covers rounding.
        let reach = (0.5 * (PATCH_N as f64 - 1.0) * 2.0 + 1.0) * HALF_DIAG + 1e-6;
        if dc.abs() > reach {
            let class = if dc > 0.0 {
                PatchClass::Fluid
            } else {
                PatchClass::Solid
            };
            return PatchGeom {
                class,
                center_distance: dc,
                cells: Vec::new(),
            };
        }

        // Distance and normal at the cell centres of the patch and one layer around it.
        let mut sd = [0.0f64; M * M * M];
        let mut nrm = [Vec3::ZERO; M * M * M];
        for c in 0..M {
            for b in 0..M {
                for a in 0..M {
                    let cell = [
                        base[0] + a as i64 - 1,
                        base[1] + b as i64 - 1,
                        base[2] + c as i64 - 1,
                    ];
                    if let Some(s) = self.sample(frame.cell_center(cell)) {
                        sd[at([a, b, c])] = s.distance / frame.dx;
                        nrm[at([a, b, c])] = s.normal;
                    } else {
                        sd[at([a, b, c])] = FAR;
                    }
                }
            }
        }

        let s = model.subdivisions();
        let n1 = PATCH_N * s + 1;
        let mut nodes = Nodes {
            surf: self,
            frame,
            s,
            base: [base[0] * s as i64, base[1] * s as i64, base[2] * s as i64],
            n1,
            values: vec![f64::NAN; n1 * n1 * n1],
            crossings: vec![f64::NAN; 3 * n1 * n1 * n1],
            sd,
        };

        let mut cells = Vec::with_capacity(PATCH_CELLS);
        let (mut all_fluid, mut all_solid) = (true, true);
        let mut local = Vec::new();
        for z in 0..PATCH_N {
            for y in 0..PATCH_N {
                for x in 0..PATCH_N {
                    debug_assert_eq!(cells.len(), cell_index(x, y, z));
                    let (a, b, c) = (x + 1, y + 1, z + 1);
                    let g = at([a, b, c]);
                    let d = sd[g];
                    let curvature = sd[at([a + 1, b, c])]
                        + sd[at([a - 1, b, c])]
                        + sd[at([a, b + 1, c])]
                        + sd[at([a, b - 1, c])]
                        + sd[at([a, b, c + 1])]
                        + sd[at([a, b, c - 1])]
                        - 6.0 * d;

                    local.clear();
                    let mut cut = if d.abs() > HALF_DIAG {
                        nodes.clear_cell([x, y, z])
                    } else {
                        nodes.cut_cell([x, y, z], tris.is_some().then_some(&mut local))
                    };
                    if cut.fraction == 0.0 {
                        // no fluid, so nothing the wall could act on
                        cut.area = 0.0;
                        cut.vector = Vec3::ZERO;
                        cut.moment = Vec3::ZERO;
                        local.clear();
                    }
                    if let Some(out) = tris.as_deref_mut() {
                        let ci = cells.len();
                        out.extend(local.drain(..).map(|t| (ci, t)));
                    }
                    let class = if cut.fraction == 0.0 {
                        CellClass::Solid
                    } else if cut.fraction == 1.0 {
                        CellClass::Fluid
                    } else {
                        CellClass::Cut
                    };
                    let centroid = if cut.area > 0.0 {
                        cut.moment / cut.area
                    } else {
                        Vec3::ZERO
                    };

                    all_fluid &=
                        class == CellClass::Fluid && cut.area == 0.0 && cut.face_open == [1.0; 6];
                    all_solid &= class == CellClass::Solid;
                    cells.push(CellGeom {
                        class,
                        distance: d,
                        normal: nrm[g].to_array(),
                        curvature,
                        fluid_fraction: cut.fraction,
                        wall_area: cut.area,
                        wall_vector: cut.vector.to_array(),
                        wall_normal: cut.vector.normalized().to_array(),
                        wall_centroid: centroid.to_array(),
                        face_open: cut.face_open,
                    });
                }
            }
        }
        if all_fluid {
            return PatchGeom {
                class: PatchClass::Fluid,
                center_distance: dc,
                cells: Vec::new(),
            };
        }
        if all_solid {
            return PatchGeom {
                class: PatchClass::Solid,
                center_distance: dc,
                cells: Vec::new(),
            };
        }
        PatchGeom {
            class: PatchClass::Mixed,
            center_distance: dc,
            cells,
        }
    }

    /// Wall elements of one patch and, if wanted, its wall triangles with the index of their
    /// element in that list.
    fn patch_wall(
        &self,
        frame: &GridFrame,
        id: [i64; 3],
        model: CutModel,
        want_triangles: bool,
    ) -> (Vec<WallElement>, Vec<(u32, [Vec3; 3])>) {
        let mut raw = Vec::new();
        let tris = if want_triangles { Some(&mut raw) } else { None };
        let g = self.patch_geometry_with(frame, id, model, tris);
        let n = PATCH_N as i64;
        let dx2 = frame.dx * frame.dx;
        let mut index = [u32::MAX; PATCH_CELLS];
        let mut elements = Vec::new();
        for (ci, c) in g.cells.iter().enumerate() {
            if c.wall_area == 0.0 {
                continue;
            }
            let [x, y, z] = cell_coords(ci);
            let cell = [
                id[0] * n + x as i64,
                id[1] * n + y as i64,
                id[2] * n + z as i64,
            ];
            index[ci] = elements.len() as u32;
            elements.push(WallElement {
                cell,
                centroid: frame.cell_center(cell) + Vec3::from(c.wall_centroid) * frame.dx,
                area: c.wall_area * dx2,
                area_vector: Vec3::from(c.wall_vector) * dx2,
                distance: c.distance * frame.dx,
            });
        }
        // a patch that turns out to be all fluid or all solid has no cells and no wall
        let triangles = if g.cells.is_empty() {
            Vec::new()
        } else {
            raw.into_iter()
                .filter(|(ci, _)| index[*ci] != u32::MAX)
                .map(|(ci, t)| (index[ci], t))
                .collect()
        };
        (elements, triangles)
    }

    /// The reconstructed wall of the patches `lo..hi` (exclusive upper bound per axis) as a
    /// list of surface elements, one per cell that carries wall.
    pub fn wall_elements(
        &self,
        frame: &GridFrame,
        lo: [i64; 3],
        hi: [i64; 3],
        model: CutModel,
    ) -> Vec<WallElement> {
        patch_ids(lo, hi)
            .par_iter()
            .flat_map_iter(|&id| self.patch_wall(frame, id, model, false).0)
            .collect()
    }

    /// The reconstructed wall of the patches `lo..hi` (exclusive upper bound per axis) as
    /// triangles, with the same elements in the same order as [`Self::wall_elements`].
    pub fn wall_mesh(
        &self,
        frame: &GridFrame,
        lo: [i64; 3],
        hi: [i64; 3],
        model: CutModel,
    ) -> WallMesh {
        let parts: Vec<_> = patch_ids(lo, hi)
            .par_iter()
            .map(|&id| self.patch_wall(frame, id, model, true))
            .collect();
        let mut wall = WallMesh::default();
        for (elements, triangles) in parts {
            let base = wall.elements.len() as u32;
            wall.elements.extend(elements);
            for (e, t) in triangles {
                wall.triangles.push(t);
                wall.element_of.push(base + e);
            }
        }
        wall
    }

    /// Totals over the patches `lo..hi` (exclusive upper bound per axis), computed in
    /// parallel. Meant for checks and reports.
    pub fn summarize_region(
        &self,
        frame: &GridFrame,
        lo: [i64; 3],
        hi: [i64; 3],
        model: CutModel,
    ) -> RegionSummary {
        let cell_volume = frame.dx * frame.dx * frame.dx;
        let cell_area = frame.dx * frame.dx;
        patch_ids(lo, hi)
            .par_iter()
            .map(|&id| {
                let g = self.patch_geometry(frame, id, model);
                let mut s = RegionSummary::default();
                match g.class {
                    PatchClass::Fluid => {
                        s.fluid_patches = 1;
                        s.fluid_volume = PATCH_CELLS as f64 * cell_volume;
                    }
                    PatchClass::Solid => {
                        s.solid_patches = 1;
                        s.solid_cells = PATCH_CELLS;
                    }
                    PatchClass::Mixed => {
                        s.mixed_patches = 1;
                        for c in &g.cells {
                            s.cut_cells += (c.class == CellClass::Cut) as usize;
                            s.solid_cells += (c.class == CellClass::Solid) as usize;
                            s.fluid_volume += c.fluid_fraction * cell_volume;
                            s.wall_area += c.wall_area * cell_area;
                            if c.class != CellClass::Solid {
                                let v = Vec3::from(c.wall_area_vector());
                                let defect = (v - Vec3::from(c.wall_vector)).norm();
                                s.max_closure_defect = s.max_closure_defect.max(defect);
                            }
                        }
                    }
                }
                s
            })
            .reduce(RegionSummary::default, |a, b| RegionSummary {
                fluid_patches: a.fluid_patches + b.fluid_patches,
                solid_patches: a.solid_patches + b.solid_patches,
                mixed_patches: a.mixed_patches + b.mixed_patches,
                cut_cells: a.cut_cells + b.cut_cells,
                solid_cells: a.solid_cells + b.solid_cells,
                fluid_volume: a.fluid_volume + b.fluid_volume,
                wall_area: a.wall_area + b.wall_area,
                max_closure_defect: a.max_closure_defect.max(b.max_closure_defect),
            })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::clip::clip_box;
    use crate::sdf::{FluidSide, SurfaceOptions};
    use crate::shapes;

    fn lcg(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / (1u64 << 53) as f64
        }
    }

    /// The six faces of a unit cube from its eight node values (bit `a` of the index is the
    /// coordinate on axis `a`).
    fn cube_faces(v: &[f64; 8]) -> [FaceCut; 6] {
        let mut cuts = [FaceCut::CLOSED; 6];
        for (f, cut) in cuts.iter_mut().enumerate() {
            let (axis, side) = (f / 2, f % 2);
            let mut fv = [0.0; 4];
            for (k, uv) in CORNER_UV.iter().enumerate() {
                let mut c = [0usize; 3];
                c[axis] = side;
                c[(axis + 1) % 3] = uv[0];
                c[(axis + 2) % 3] = uv[1];
                fv[k] = v[c[0] | c[1] << 1 | c[2] << 2];
            }
            *cut = face_cut(fv, |k| linear_crossing(&fv, k)).0;
        }
        cuts
    }

    /// Volume, wall area, wall area vector and open faces of a cube.
    fn cube(v: &[f64; 8]) -> (f64, f64, Vec3, [f64; 6]) {
        let cuts = cube_faces(v);
        let (mut area, mut vector) = (0.0, Vec3::ZERO);
        let volume = close_cube(
            &cuts,
            &[false; 6],
            |c| c,
            |t| {
                let a = (t[1] - t[0]).cross(t[2] - t[0]) * 0.5;
                area += a.norm();
                vector += a;
            },
        );
        let mut open = [0.0; 6];
        for f in 0..6 {
            open[f] = cuts[f].open;
        }
        (volume, area, vector, open)
    }

    /// Number of triangle edges that are not matched by an opposite edge with bit-identical
    /// end points. Zero for a closed, consistently oriented surface.
    fn unmatched_edges(tris: &[[Vec3; 3]]) -> usize {
        // adding zero turns -0.0 into 0.0
        let key = |p: Vec3| {
            [
                (p.x + 0.0).to_bits(),
                (p.y + 0.0).to_bits(),
                (p.z + 0.0).to_bits(),
            ]
        };
        let mut count: HashMap<([u64; 3], [u64; 3]), i32> = HashMap::new();
        for t in tris {
            for i in 0..3 {
                let (a, b) = (key(t[i]), key(t[(i + 1) % 3]));
                if a != b {
                    *count.entry((a, b)).or_default() += 1;
                    *count.entry((b, a)).or_default() -= 1;
                }
            }
        }
        count.values().filter(|c| **c > 0).count()
    }

    #[test]
    fn faces_from_node_values() {
        let cut_of = |v: [f64; 4]| face_cut(v, |k| linear_crossing(&v, k));
        assert_eq!(cut_of([1.0, 2.0, 0.5, 0.1]), (FaceCut::FULL, false));
        assert_eq!(cut_of([-1.0, -2.0, -0.5, -0.1]), (FaceCut::CLOSED, false));
        // the wall on the whole face
        assert_eq!(cut_of([0.0; 4]), (FaceCut::CLOSED, true));
        // nodes on the wall follow the nodes that are not
        assert_eq!(cut_of([0.0, 0.0, 0.0, 1.0]), (FaceCut::FULL, false));
        assert_eq!(cut_of([0.0, 0.0, 0.0, -1.0]), (FaceCut::CLOSED, false));
        assert_eq!(cut_of([0.0, 0.0, 1.0, 1.0]).0.open, 1.0);
        assert_eq!(cut_of([0.0, 0.0, -1.0, -1.0]).0.open, 0.0);
        // fluid where u > 1/4
        let (cut, _) = cut_of([-0.25, 0.75, 0.75, -0.25]);
        assert!((cut.open - 0.75).abs() < 1e-15);
        assert_eq!(cut.n, 4);
        // one corner in the solid, cut at 1/2 and 1/4 of its sides: triangle 1/2 * 1/2 * 1/4
        let (cut, _) = cut_of([-1.0, 1.0, 5.0, 3.0]);
        assert!((cut.open - (1.0 - 0.0625)).abs() < 1e-15);
        assert_eq!(cut.n, 5);
        // opposite corners in the solid
        let (cut, _) = cut_of([-1.0, 1.0, -1.0, 1.0]);
        assert!((cut.open - 0.75).abs() < 1e-15);
        assert_eq!(cut.n, 6);
    }

    #[test]
    fn cube_cut_by_a_plane_is_exact() {
        // node values of a plane are reproduced exactly by linear interpolation along the
        // edges, so the polyhedron must agree with clipping the box by the plane
        let mut next = lcg(5);
        let (lo, hi) = (Vec3::ZERO, Vec3::splat(1.0));
        let mut cuts = 0;
        for _ in 0..500 {
            let n = vec3(next() - 0.5, next() - 0.5, next() - 0.5).normalized();
            let offset = -n.dot(vec3(next(), next(), next()));
            let mut v = [0.0; 8];
            for (c, value) in v.iter_mut().enumerate() {
                let p = vec3((c & 1) as f64, (c >> 1 & 1) as f64, (c >> 2 & 1) as f64);
                *value = n.dot(p) + offset;
            }
            let (volume, area, vector, open) = cube(&v);
            let exact = clip_box(lo, hi, n, offset);
            assert!(
                (volume - exact.volume).abs() < 1e-13,
                "{volume} vs {}",
                exact.volume
            );
            assert!(
                (area - exact.area).abs() < 1e-13,
                "{area} vs {}",
                exact.area
            );
            assert!((vector - n * exact.area).norm() < 1e-13);
            for f in 0..6 {
                assert!((open[f] - exact.face_area[f]).abs() < 1e-13);
            }
            cuts += usize::from(exact.area > 0.0);
        }
        assert!(cuts > 300);
    }

    #[test]
    fn cube_with_any_node_values_is_closed() {
        let mut next = lcg(17);
        let mut worst = 0.0f64;
        let mut ambiguous = 0;
        for round in 0..4000 {
            let mut v = [0.0; 8];
            for value in &mut v {
                *value = next() - 0.5;
                // now and then put a node on the wall
                if round % 3 == 0 && next() < 0.3 {
                    *value = 0.0;
                }
            }
            let cuts = cube_faces(&v);
            ambiguous += usize::from(cuts.iter().any(|c| c.n == 6));
            let mut tris = Vec::new();
            let volume = close_cube(&cuts, &[false; 6], |c| c, |t| tris.push(t));
            // wall area vector against the open faces
            let mut vector = Vec3::ZERO;
            for t in &tris {
                vector += (t[1] - t[0]).cross(t[2] - t[0]) * 0.5;
            }
            let open = vec3(
                cuts[1].open - cuts[0].open,
                cuts[3].open - cuts[2].open,
                cuts[5].open - cuts[4].open,
            );
            worst = worst.max((vector - open).norm());
            assert!((0.0..=1.0).contains(&volume));
            // the wall pieces have no free edge inside the cube: every edge off the cube
            // surface is shared by two triangles
            let inner: Vec<[Vec3; 3]> = tris.clone();
            let on_surface = |p: Vec3| p.to_array().iter().any(|c| *c == 0.0 || *c == 1.0);
            let mut free = 0;
            let mut count: HashMap<([u64; 3], [u64; 3]), i32> = HashMap::new();
            let key = |p: Vec3| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()];
            for t in &inner {
                for i in 0..3 {
                    let (a, b) = (t[i], t[(i + 1) % 3]);
                    if a != b && !(on_surface(a) && on_surface(b)) {
                        *count.entry((key(a), key(b))).or_default() += 1;
                        *count.entry((key(b), key(a))).or_default() -= 1;
                    }
                }
            }
            free += count.values().filter(|c| **c != 0).count();
            assert_eq!(free, 0);
        }
        println!(
            "random cubes: wall vector differs from the open faces by at most {worst:.1e}, {ambiguous} with an ambiguous face"
        );
        assert!(worst < 1e-13);
        assert!(ambiguous > 100);
    }

    #[test]
    fn sphere_volume_and_area_converge() {
        let mesh = shapes::icosphere(Vec3::ZERO, 1.0, 6);
        let surf = Surface::new(&mesh, SurfaceOptions::default());
        let solid = mesh.signed_volume();
        let area = mesh.area();
        println!("sphere mesh: volume {solid:.6}, area {area:.6}");
        println!(
            "  R/dx  model      solid-volume error   wall-area error   cut cells   closure defect"
        );
        let mut errs = Vec::new();
        for res in [4usize, 8, 16] {
            let dx = 1.0 / res as f64;
            // box [-1.5, 1.5]^3
            let half = (3 * res / 2 / PATCH_N) as i64 + 1;
            let frame = GridFrame::new(Vec3::splat(-(half as f64) * PATCH_N as f64 * dx), dx);
            let total = (2.0 * half as f64 * PATCH_N as f64 * dx).powi(3);
            for (name, model) in [
                ("plane   ", CutModel::Plane),
                ("curved 2", CutModel::Curved { subdivisions: 2 }),
                ("curved 4", CutModel::Curved { subdivisions: 4 }),
            ] {
                let s = surf.summarize_region(&frame, [0; 3], [2 * half; 3], model);
                let ev = ((total - s.fluid_volume) - solid) / solid;
                let ea = (s.wall_area - area) / area;
                println!(
                    "  {res:4}  {name}   {ev:+.3e}           {ea:+.3e}        {:6}      {:.1e}",
                    s.cut_cells, s.max_closure_defect
                );
                assert!(s.max_closure_defect < 1e-12);
                errs.push((res, model, ev.abs(), ea.abs()));
            }
        }
        for (res, model, ev, ea) in errs {
            let (tv, ta) = match (model, res) {
                (CutModel::Plane, 4) => (4e-2, 5e-2),
                (CutModel::Plane, _) => (1e-2, 2e-2),
                (_, 4) => (1e-2, 2e-2),
                _ => (3e-3, 5e-3),
            };
            assert!(
                ev < tv && ea < ta,
                "R/dx {res} {model:?}: volume error {ev:.2e} (tol {tv:.0e}), area error {ea:.2e} (tol {ta:.0e})"
            );
        }
    }

    #[test]
    fn box_aligned_with_the_grid_has_no_cut_cells() {
        let mesh = shapes::cuboid(vec3(0.0, 0.0, 0.0), vec3(1.0, 1.0, 1.0));
        let surf = Surface::new(&mesh, SurfaceOptions::default());
        let frame = GridFrame::new(vec3(-1.0, -1.0, -1.0), 0.25);
        for model in [CutModel::Plane, CutModel::Curved { subdivisions: 3 }] {
            let s = surf.summarize_region(&frame, [0; 3], [3; 3], model);
            println!(
                "aligned box ({model:?}): cut cells {}, solid cells {}, fluid volume {:.12}, wall area {:.12}",
                s.cut_cells, s.solid_cells, s.fluid_volume, s.wall_area
            );
            assert_eq!(s.cut_cells, 0);
            assert_eq!(s.solid_cells, 64);
            assert!((s.fluid_volume - 26.0).abs() < 1e-12);
            assert!((s.wall_area - 6.0).abs() < 1e-12);
            assert!(s.max_closure_defect < 1e-12);
            // the reconstructed wall is the box itself, in whole (sub-)faces of cells
            let wall = surf.wall_mesh(&frame, [0; 3], [3; 3], model);
            let sub = model.subdivisions();
            assert_eq!(wall.elements.len(), 6 * 16);
            assert_eq!(wall.triangles.len(), 6 * 16 * 2 * sub * sub);
            assert!((wall.area() - 6.0).abs() < 1e-12);
            assert_eq!(unmatched_edges(&wall.triangles), 0);
            for t in &wall.triangles {
                let normal = (t[1] - t[0]).cross(t[2] - t[0]);
                let mid = (t[0] + t[1] + t[2]) / 3.0;
                assert!(
                    normal.dot(mid - Vec3::splat(0.5)) > 0.0,
                    "normal into the solid"
                );
                assert!(t.iter().all(|p| surf.distance(*p).abs() < 1e-12));
            }
        }
        // the fluid cell just outside the -x wall: closed +x face, wall area 1, normal -x
        let g = surf.patch_geometry(&frame, [0, 1, 1], CutModel::Plane);
        assert_eq!(g.class, PatchClass::Mixed);
        let c = g.cells[cell_index(3, 1, 1)];
        assert_eq!(c.class, CellClass::Fluid);
        assert_eq!(c.face_open, [1.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
        assert!((c.wall_area - 1.0).abs() < 1e-12);
        assert!((c.distance - 0.5).abs() < 1e-12);
        assert!((c.wall_normal[0] + 1.0).abs() < 1e-12);
        // the patch on the other side of that wall is the inside of the box
        let g = surf.patch_geometry(&frame, [1, 1, 1], CutModel::Plane);
        assert_eq!(g.class, PatchClass::Solid);
        assert!(g.cells.is_empty());
    }

    /// Two levels meet on the plane x = 0, which cuts through the sphere: fine cells for
    /// x < 0, coarse cells for x > 0. When the coarse cells are divided into sub-cells of
    /// the size of the fine sub-cells, both levels use the same nodes and edges on the
    /// plane, so the wall is one closed surface and the open faces agree. Without that the
    /// wall has free edges there.
    #[test]
    fn levels_share_the_wall_when_their_sub_cells_match() {
        let mesh = shapes::icosphere(vec3(0.013, -0.021, 0.007), 1.0, 6);
        let surf = Surface::new(&mesh, SurfaceOptions::default());
        let dx0 = 0.125;
        let np = 3i64; // coarse patches on each side of the plane
        let origin = Vec3::splat(-(np as f64) * 4.0 * dx0);
        let coarse = GridFrame::new(origin, dx0);
        let fine = GridFrame::new(origin, dx0 / 2.0);
        let (c_lo, c_hi) = ([np, 0, 0], [2 * np; 3]);
        let (f_lo, f_hi) = ([0; 3], [2 * np, 4 * np, 4 * np]);
        println!("wall across a level interface (fine x < 0, coarse x > 0), sphere R/dx0 = 8:");
        println!(
            "  fine model   coarse model   triangles   free edges   |sum A|    enclosed volume vs cells   face mismatch"
        );
        for (fine_sub, coarse_sub, matching) in [(1u32, 2u32, true), (2, 4, true), (1, 1, false)] {
            let model = |s: u32| {
                if s == 1 {
                    CutModel::Plane
                } else {
                    CutModel::Curved { subdivisions: s }
                }
            };
            assert_eq!(model(fine_sub).coarser(1) == model(coarse_sub), matching);
            let wf = surf.wall_mesh(&fine, f_lo, f_hi, model(fine_sub));
            let wc = surf.wall_mesh(&coarse, c_lo, c_hi, model(coarse_sub));
            let mut tris = wf.triangles.clone();
            tris.extend_from_slice(&wc.triangles);
            let free = unmatched_edges(&tris);
            let mut sum = Vec3::ZERO;
            let mut enclosed = 0.0;
            for t in &tris {
                sum += (t[1] - t[0]).cross(t[2] - t[0]) * 0.5;
                enclosed += t[0].dot(t[1].cross(t[2])) / 6.0;
            }
            let side = 2.0 * np as f64 * 4.0 * dx0;
            let fluid = surf
                .summarize_region(&fine, f_lo, f_hi, model(fine_sub))
                .fluid_volume
                + surf
                    .summarize_region(&coarse, c_lo, c_hi, model(coarse_sub))
                    .fluid_volume;
            let solid = side.powi(3) - fluid;
            let volume_diff = (enclosed - solid).abs() / solid;

            // open fraction of the coarse faces on the plane against their four fine faces
            let mut face_mismatch = 0.0f64;
            let mut cut_faces = 0usize;
            for pk in 0..2 * np {
                for pj in 0..2 * np {
                    let cp = surf.patch_geometry(&coarse, [np, pj, pk], model(coarse_sub));
                    for z in 0..PATCH_N {
                        for y in 0..PATCH_N {
                            let open_c = match cp.class {
                                PatchClass::Fluid => 1.0,
                                PatchClass::Solid => 0.0,
                                PatchClass::Mixed => cp.cells[cell_index(0, y, z)].face_open[0],
                            };
                            // the four fine cells behind the face: last cell layer of the
                            // fine patches at x index 2 np - 1
                            let mut open_f = 0.0;
                            for dz in 0..2 {
                                for dy in 0..2 {
                                    let gy = 2 * (4 * pj as usize + y) + dy;
                                    let gz = 2 * (4 * pk as usize + z) + dz;
                                    let fp = surf.patch_geometry(
                                        &fine,
                                        [2 * np - 1, (gy / 4) as i64, (gz / 4) as i64],
                                        model(fine_sub),
                                    );
                                    open_f += 0.25
                                        * match fp.class {
                                            PatchClass::Fluid => 1.0,
                                            PatchClass::Solid => 0.0,
                                            PatchClass::Mixed => {
                                                fp.cells[cell_index(3, gy % 4, gz % 4)].face_open[1]
                                            }
                                        };
                                }
                            }
                            cut_faces += (open_c > 0.0 && open_c < 1.0) as usize;
                            face_mismatch = face_mismatch.max((open_c - open_f).abs());
                        }
                    }
                }
            }
            println!(
                "  {:10}   {:12}   {:9}   {free:10}   {:.1e}    {volume_diff:.1e}                    {face_mismatch:.1e}",
                format!("{:?}", model(fine_sub))
                    .split(' ')
                    .next()
                    .unwrap()
                    .to_string()
                    + &format!(" {fine_sub}"),
                format!("{:?}", model(coarse_sub))
                    .split(' ')
                    .next()
                    .unwrap()
                    .to_string()
                    + &format!(" {coarse_sub}"),
                tris.len(),
                sum.norm(),
            );
            assert!(
                cut_faces > 20,
                "the plane does not cut the wall: {cut_faces}"
            );
            if matching {
                assert_eq!(free, 0, "free edges on the level interface");
                assert!(sum.norm() < 1e-11);
                assert!(
                    volume_diff < 1e-11,
                    "enclosed volume differs by {volume_diff:.2e}"
                );
                assert!(
                    face_mismatch < 1e-14,
                    "open faces differ by {face_mismatch:.2e}"
                );
            } else {
                // the same cell size of sub-cells is what makes it work
                assert!(free > 0);
            }
        }
    }

    /// The cheap side test agrees with the full classification where it commits, and it is
    /// inherited by the patches of the next finer level, which the grid builder relies on.
    #[test]
    fn patch_side_is_cautious_and_inherited() {
        let mesh = shapes::icosphere(vec3(0.013, -0.021, 0.007), 1.0, 5);
        let surf = Surface::new(&mesh, SurfaceOptions::default());
        let dx0 = 0.125;
        let np = 4i64;
        let origin = Vec3::splat(-(np as f64) * 4.0 * dx0);
        let coarse = GridFrame::new(origin, dx0);
        let fine = GridFrame::new(origin, dx0 / 2.0);
        for margin in [0.0, 0.05] {
            let mut count = [0usize; 3];
            for k in 0..2 * np {
                for j in 0..2 * np {
                    for i in 0..2 * np {
                        let side = surf.patch_side(&coarse, [i, j, k], margin);
                        count[side as usize] += 1;
                        if margin == 0.0 {
                            let class = surf
                                .patch_geometry(&coarse, [i, j, k], CutModel::Plane)
                                .class;
                            match side {
                                PatchSide::Fluid => assert_eq!(class, PatchClass::Fluid),
                                PatchSide::Solid => assert_eq!(class, PatchClass::Solid),
                                PatchSide::Wall => {}
                            }
                        }
                        if side != PatchSide::Wall {
                            for c in 0..8i64 {
                                let child =
                                    [2 * i + (c & 1), 2 * j + ((c >> 1) & 1), 2 * k + (c >> 2)];
                                assert_eq!(surf.patch_side(&fine, child, margin), side);
                            }
                        }
                    }
                }
            }
            println!(
                "patch side, sphere R/dx 8, margin {margin}: {} fluid, {} wall, {} solid of {}",
                count[0],
                count[1],
                count[2],
                (2 * np).pow(3)
            );
            assert!(count.iter().all(|&c| c > 0));
        }
    }

    #[test]
    fn neighbours_agree_on_their_common_face() {
        let mesh = shapes::icosphere(vec3(0.03, -0.02, 0.01), 0.9, 4);
        let surf = Surface::new(&mesh, SurfaceOptions::default());
        let frame = GridFrame::new(vec3(-1.6, -1.6, -1.6), 0.1);
        let np = 8i64;
        for model in [CutModel::Plane, CutModel::Curved { subdivisions: 2 }] {
            let mut patches = Vec::new();
            for k in 0..np {
                for j in 0..np {
                    for i in 0..np {
                        patches.push(surf.patch_geometry(&frame, [i, j, k], model));
                    }
                }
            }
            let cell = |x: i64, y: i64, z: i64| -> [f64; 6] {
                let p = &patches[((x / 4) + np * ((y / 4) + np * (z / 4))) as usize];
                match p.class {
                    PatchClass::Fluid => [1.0; 6],
                    PatchClass::Solid => [0.0; 6],
                    PatchClass::Mixed => {
                        p.cells[cell_index((x % 4) as usize, (y % 4) as usize, (z % 4) as usize)]
                            .face_open
                    }
                }
            };
            let n = 4 * np;
            let mut checked = 0usize;
            let mut partial = 0usize;
            for z in 0..n {
                for y in 0..n {
                    for x in 0..n - 1 {
                        for axis in 0..3 {
                            let (a, b) = match axis {
                                0 => ([x, y, z], [x + 1, y, z]),
                                1 => ([y, x, z], [y, x + 1, z]),
                                _ => ([y, z, x], [y, z, x + 1]),
                            };
                            let fa = cell(a[0], a[1], a[2])[2 * axis + 1];
                            let fb = cell(b[0], b[1], b[2])[2 * axis];
                            assert_eq!(fa, fb, "face between {a:?} and {b:?} along axis {axis}");
                            checked += 1;
                            partial += (fa > 0.0 && fa < 1.0) as usize;
                        }
                    }
                }
            }
            println!("{model:?}: {checked} shared faces agree, {partial} of them partly open");
            assert!(partial > 100);
        }
    }

    #[test]
    fn integrals_over_the_reconstructed_wall() {
        use std::f64::consts::PI;
        let center = vec3(0.013, -0.021, 0.007);
        let mesh = shapes::icosphere(center, 1.0, 6);
        let surf = Surface::new(&mesh, SurfaceOptions::default());
        let volume = mesh.signed_volume();
        // potential flow around a sphere, free stream along x: Cp = 1 - 9/4 sin^2(theta)
        let cp_at = |p: Vec3| {
            let r = (p - center).normalized();
            1.0 - 2.25 * (1.0 - r.x * r.x)
        };
        // the same friction-like integral over the triangles of the mesh, for comparison
        let mut fric_mesh = 0.0;
        for t in 0..mesh.triangles.len() {
            let [a, b, c] = mesh.triangle(t);
            let r = ((a + b + c) / 3.0 - center).normalized();
            fric_mesh += 1.5 * (1.0 - r.x * r.x) * 0.5 * (b - a).cross(c - a).norm();
        }
        println!("integrals over the reconstructed wall of a sphere (reference area pi R^2):");
        println!(
            "  R/dx  model      elements   |sum A|    buoyancy err   false Cd     false Cl    friction err"
        );
        for res in [8usize, 16, 32] {
            let dx = 1.0 / res as f64;
            let np = (1.5 / (4.0 * dx)).ceil() as i64 + 1;
            let frame = GridFrame::new(Vec3::splat(-(np as f64) * 4.0 * dx), dx);
            for (name, model) in [
                ("plane   ", CutModel::Plane),
                ("curved 2", CutModel::Curved { subdivisions: 2 }),
            ] {
                let elements = surf.wall_elements(&frame, [0; 3], [2 * np; 3], model);
                let mut sum = Vec3::ZERO;
                let mut buoyancy = Vec3::ZERO;
                let mut force = Vec3::ZERO;
                let mut fric = 0.0;
                for e in &elements {
                    sum += e.area_vector;
                    // pressure p = z: the force on the body is -V z
                    buoyancy += e.area_vector * (-e.centroid.z);
                    force += e.area_vector * (-cp_at(e.centroid));
                    let r = (e.centroid - center).normalized();
                    fric += 1.5 * (1.0 - r.x * r.x) * e.area;
                }
                let buoy_err = (buoyancy - vec3(0.0, 0.0, -volume)).norm() / volume;
                let cd = force.x / PI;
                let cl = force.y.hypot(force.z) / PI;
                let fric_err = (fric - fric_mesh) / fric_mesh;
                println!(
                    "  {res:4}  {name}   {:8}   {:.1e}    {buoy_err:.2e}       {cd:+.2e}    {cl:.2e}    {fric_err:+.2e}",
                    elements.len(),
                    sum.norm()
                );
                assert!(
                    sum.norm() < 1e-10,
                    "the wall is not closed: |sum A| = {:.2e}",
                    sum.norm()
                );
                assert!(buoy_err < 2e-2, "buoyancy error {buoy_err:.2e}");
                assert!(cd.abs() < 5e-3 && cl < 5e-3, "false force coefficients");
            }
        }
    }

    #[test]
    fn reconstructed_wall_is_a_closed_surface() {
        let center = vec3(0.013, -0.021, 0.007);
        let mesh = shapes::icosphere(center, 1.0, 6);
        let surf = Surface::new(&mesh, SurfaceOptions::default());
        println!("reconstructed wall of a sphere as triangles:");
        println!(
            "  R/dx  model      elements   triangles   unmatched edges   |sum A|   enclosed volume vs cells   area error   corner distance / dx"
        );
        for res in [8usize, 16, 32] {
            let dx = 1.0 / res as f64;
            let np = (1.5 / (4.0 * dx)).ceil() as i64 + 1;
            let frame = GridFrame::new(Vec3::splat(-(np as f64) * 4.0 * dx), dx);
            let total = (2.0 * np as f64 * 4.0 * dx).powi(3);
            for (name, model) in [
                ("plane   ", CutModel::Plane),
                ("curved 2", CutModel::Curved { subdivisions: 2 }),
            ] {
                let wall = surf.wall_mesh(&frame, [0; 3], [2 * np; 3], model);
                assert_eq!(
                    wall.elements,
                    surf.wall_elements(&frame, [0; 3], [2 * np; 3], model)
                );
                assert_eq!(wall.triangles.len(), wall.element_of.len());
                let mut area = vec![0.0; wall.elements.len()];
                let mut vector = vec![Vec3::ZERO; wall.elements.len()];
                let mut sum = Vec3::ZERO;
                let mut far = 0.0f64;
                for (t, &e) in wall.triangles.iter().zip(&wall.element_of) {
                    let a = (t[1] - t[0]).cross(t[2] - t[0]) * 0.5;
                    area[e as usize] += a.norm();
                    vector[e as usize] += a;
                    sum += a;
                    for p in t {
                        far = far.max(surf.distance(*p).abs());
                    }
                }
                // the triangles of a cell are its element
                let mut mismatch = 0.0f64;
                for (e, el) in wall.elements.iter().enumerate() {
                    mismatch = mismatch.max((area[e] - el.area).abs());
                    mismatch = mismatch.max((vector[e] - el.area_vector).norm());
                }
                mismatch /= dx * dx;
                assert!(
                    mismatch < 1e-12,
                    "triangles and elements differ by {mismatch:.2e}"
                );

                // every edge is shared by exactly two triangles, in opposite directions
                let unmatched = unmatched_edges(&wall.triangles);
                // the surface encloses exactly the solid volume of the cells (the normals
                // point into the fluid, which is outside the body here)
                let cells = surf.summarize_region(&frame, [0; 3], [2 * np; 3], model);
                let solid = total - cells.fluid_volume;
                let enclosed = wall.to_tri_mesh().signed_volume();
                let volume_diff = (enclosed - solid).abs() / solid;
                let area_err = wall.area() / mesh.area() - 1.0;
                println!(
                    "  {res:4}  {name}   {:8}   {:9}   {unmatched:15}   {:.1e}   {volume_diff:.1e}                    {area_err:+.2e}    {:.4}",
                    wall.elements.len(),
                    wall.triangles.len(),
                    sum.norm(),
                    far / dx
                );
                assert_eq!(unmatched, 0, "the wall has free edges");
                assert!(
                    sum.norm() < 1e-11,
                    "the wall is not closed: |sum A| = {:.2e}",
                    sum.norm()
                );
                assert!(
                    volume_diff < 1e-11,
                    "enclosed volume differs by {volume_diff:.2e}"
                );
                assert!(
                    far < 0.1 * dx,
                    "a corner is {:.3} dx from the surface",
                    far / dx
                );
            }
        }
    }

    #[test]
    fn duct_interior_is_fluid() {
        let mesh = shapes::cuboid(vec3(0.0, 0.0, 0.0), vec3(2.0, 1.0, 1.0));
        let surf = Surface::new(
            &mesh,
            SurfaceOptions {
                sign: None,
                fluid: FluidSide::Inside,
            },
        );
        let frame = GridFrame::new(vec3(-0.5, -0.5, -0.5), 0.125);
        // patches cover [-0.5, 2.5] x [-0.5, 1.5]^2
        for model in [CutModel::Plane, CutModel::Curved { subdivisions: 2 }] {
            let s = surf.summarize_region(&frame, [0; 3], [6, 4, 4], model);
            println!(
                "duct ({model:?}): fluid volume {:.12} (exact 2), wall area {:.12} (exact 10)",
                s.fluid_volume, s.wall_area
            );
            assert!((s.fluid_volume - 2.0).abs() < 1e-12);
            assert!((s.wall_area - 10.0).abs() < 1e-12);
            assert_eq!(s.cut_cells, 0);
            assert!(s.max_closure_defect < 1e-12);
            // the reconstructed wall: the six sides of the duct, normals towards the inside
            let wall = surf.wall_mesh(&frame, [0; 3], [6, 4, 4], model);
            assert!((wall.area() - 10.0).abs() < 1e-12);
            assert_eq!(unmatched_edges(&wall.triangles), 0);
            // the fluid is inside, so the surface is turned inside out: volume -2
            assert!((wall.to_tri_mesh().signed_volume() + 2.0).abs() < 1e-12);
            for t in &wall.triangles {
                let normal = (t[1] - t[0]).cross(t[2] - t[0]);
                let mid = (t[0] + t[1] + t[2]) / 3.0;
                assert!(normal.dot(vec3(1.0, 0.5, 0.5) - mid) > 0.0);
            }
        }
        // the cell in the corner x = y = z = 0 touches three walls
        let g = surf.patch_geometry(&frame, [1, 1, 1], CutModel::Plane);
        let c = g.cells[cell_index(0, 0, 0)];
        assert_eq!(c.class, CellClass::Fluid);
        assert_eq!(c.face_open, [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
        assert!((c.wall_area - 3.0).abs() < 1e-12);
        assert_eq!(c.wall_vector, [1.0, 1.0, 1.0]);
    }
}
