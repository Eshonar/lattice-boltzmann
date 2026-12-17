//! Nodes and link volumes of a box with bodies.
//!
//! The geometry comes from `lbm-geom` on a grid `s` times finer than the lattice (the
//! `Plane` model on the fine grid is the `Curved { s }` model of the lattice). Every fine
//! cell gets a plane that holds its fluid fraction (PLIC). A lattice cell holds one node per
//! connected group of fluid fine cells, so a cell that a thin body splits holds two nodes.
//!
//! The link volume of node `a` towards node `b` along `c_q` is the volume of fluid in `a`
//! whose image moved by `c_q` is fluid of `b`:
//!
//! ```text
//! O_q(a, b) = sum over fine cells k of a:  | k  ∩  H_k  ∩  (H_k' - c_q) |,  k' = k + c_q in b
//! ```
//!
//! It is symmetric, `O_q(a, b) = O_opp(q)(b, a)`, which is what makes the wall treatment
//! conserve mass exactly. What stays of `V_a` is the volume collected by the wall,
//! `C_q(a) = V_a - sum_b O_q(a, b)`.

use crate::poly::{HalfSpace, cube_cut, plic_offset};
use crate::surfel::{Surfel, SurfelEntry, fine_pieces, polygon_area, prism, prism_cells, prism_in_cube};
use lbm_core::{C, Q};
use lbm_geom::{CellClass, CutModel, GridFrame, PatchClass, Surface};
use std::collections::HashMap;

/// Geometry of one fine cell, in fine-cell units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FineCell {
    /// Fluid fraction.
    pub phi: f64,
    /// Interface plane in the local coordinates `[0, 1]^3` of the cell; `None` for a cell
    /// without a wall inside (full or empty).
    pub plane: Option<HalfSpace>,
    /// Wall area, including faces that lie on the wall.
    pub wall_area: f64,
    /// Area times normal into the fluid.
    pub wall_vector: [f64; 3],
    /// Wall centroid relative to the cell centre.
    pub wall_centroid: [f64; 3],
    /// Fluid fraction of the faces -x, +x, -y, +y, -z, +z.
    pub face_open: [f64; 6],
}

impl FineCell {
    /// A cell with only fluid.
    pub const FLUID: FineCell = FineCell {
        phi: 1.0,
        plane: None,
        wall_area: 0.0,
        wall_vector: [0.0; 3],
        wall_centroid: [0.0; 3],
        face_open: [1.0; 6],
    };
    /// A cell with only solid.
    pub const SOLID: FineCell = FineCell {
        phi: 0.0,
        plane: None,
        wall_area: 0.0,
        wall_vector: [0.0; 3],
        wall_centroid: [0.0; 3],
        face_open: [0.0; 6],
    };

    fn is_solid(&self) -> bool {
        self.phi <= 0.0
    }
}

/// Boundary of the box along one axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxisKind {
    /// The axis wraps around.
    Periodic,
    /// One layer of boundary cells on each side, `-1` and `n`.
    Open,
}

/// A lattice node: the fluid of one cell, or one connected part of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node {
    /// Cell index; `-1` and `n` are boundary cells on open axes.
    pub cell: [i64; 3],
    /// True for a node in a boundary cell.
    pub ghost: bool,
    /// Fluid volume in cell volumes.
    pub volume: f64,
    /// Centroid of the fluid, lattice coordinates (cell `i` spans `[i, i + 1]`).
    pub centroid: [f64; 3],
    /// Wall area in the node.
    pub wall_area: f64,
    /// Wall area vector, normal into the fluid.
    pub wall_vector: [f64; 3],
    /// Wall centroid, lattice coordinates (cell centre when there is no wall).
    pub wall_centroid: [f64; 3],
    /// Wall velocity at the wall centroid.
    pub u_wall: [f64; 3],
    /// True when the node is not a full cell or some link is partly open: the volumetric
    /// rule is used there instead of the plain half-way bounce-back.
    pub cut: bool,
}

/// One link: the other node and the open volume.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Link {
    /// Node at the other end.
    pub node: u32,
    /// Open volume `O`, in cell volumes.
    pub volume: f64,
}

/// A flat piece of wall: its corners in order (lattice coordinates) and its unit normal into
/// the fluid ([`crate::surfel`]).
pub type WallPiece = (Vec<[f64; 3]>, [f64; 3]);

/// Nodes, links and collected volumes of a box.
#[derive(Clone, Debug)]
pub struct WallGeometry {
    /// Box size in cells (boundary layers not counted).
    pub n: [usize; 3],
    /// Boundary kind per axis.
    pub axes: [AxisKind; 3],
    /// Fine cells per cell edge.
    pub s: u32,
    /// All nodes.
    pub nodes: Vec<Node>,
    /// The cells of a band ([`WallGeometry::from_surface_band`]): their slots in the extended
    /// box, sorted; `None` for the whole extended box.
    band: Option<Vec<u64>>,
    /// First node of each cell of the geometry and the number of nodes, by
    /// [`WallGeometry::cell_slot`].
    pub cell_nodes: Vec<(u32, u32)>,
    /// Wall velocity of each cell centre (used for solid neighbours).
    pub cell_u_wall: Vec<[f64; 3]>,
    /// Links per node and direction (`a * Q + q`): offsets into `out_links`, and the links.
    out_start: Vec<u32>,
    out_links: Vec<Link>,
    /// Links arriving per node and direction, as `out_start` and `out_links`.
    in_start: Vec<u32>,
    in_links: Vec<Link>,
    /// Collected volume `C_q` per node and direction.
    pub collected: Vec<[f64; Q]>,
    /// Number of cells holding more than one node.
    pub split_cells: usize,
    /// Wall elements of the wall model, one per non-ghost node with wall pieces
    /// ([`crate::surfel`]).
    pub surfels: Vec<Surfel>,
    /// Surfel of each node (`u32::MAX` for none).
    pub surfel_of: Vec<u32>,
    /// Prism overlaps as computed, sorted by surfel, direction and node.
    surfel_raw: Vec<SurfelEntry>,
    /// Overlaps scaled to the collected volumes (they add up to `C_p(b)` over the surfels),
    /// with the node's own surfel taking what no prism reaches; sorted by surfel, direction and
    /// node.
    surfel_entries: Vec<SurfelEntry>,
    /// Range of each surfel in `surfel_entries`.
    surfel_range: Vec<u32>,
    /// Entries of each node, by direction and surfel: indices into `surfel_entries`, and the
    /// range of each node.
    scatter_index: Vec<u32>,
    scatter_range: Vec<u32>,
    /// Collected volume that no prism reached, taken by the node's own surfel, summed.
    pub surfel_uncovered: f64,
    /// Collected volume that no prism reached on nodes without a surfel of their own, summed:
    /// those directions are reflected by 5.1 (`docs/spec/wall.md` 5.2).
    pub surfel_bounced: f64,
}

fn div_floor(a: i64, b: i64) -> i64 {
    a.div_euclid(b)
}

fn div_ceil(a: i64, b: i64) -> i64 {
    -((-a).div_euclid(b))
}

/// Fine cells of a block, in fine index space.
#[derive(Clone, Debug)]
pub struct FineGrid {
    /// First fine index per axis.
    pub lo: [i64; 3],
    /// Size per axis.
    pub dims: [usize; 3],
    /// Cells, x fastest.
    pub cells: Vec<FineCell>,
}

impl FineGrid {
    /// The fine cells `lo..hi` of the surface on the frame refined `s` times, with the
    /// `Plane` model (that is the `Curved { s }` model of the coarse frame).
    pub fn from_surface(
        surface: &Surface,
        frame: &GridFrame,
        s: u32,
        lo: [i64; 3],
        hi: [i64; 3],
    ) -> Self {
        let fine = GridFrame::new(frame.origin, frame.dx / f64::from(s));
        let dims = [0, 1, 2].map(|a| (hi[a] - lo[a]) as usize);
        let mut cells = vec![FineCell::FLUID; dims[0] * dims[1] * dims[2]];
        let pn = lbm_core::PATCH_N as i64;
        let plo = [0, 1, 2].map(|a| div_floor(lo[a], pn));
        let phi = [0, 1, 2].map(|a| div_ceil(hi[a], pn));
        let mut patches = Vec::new();
        for pz in plo[2]..phi[2] {
            for py in plo[1]..phi[1] {
                for px in plo[0]..phi[0] {
                    patches.push([px, py, pz]);
                }
            }
        }
        use rayon::prelude::*;
        let geoms: Vec<_> = patches
            .par_iter()
            .map(|&p| (p, surface.patch_geometry(&fine, p, CutModel::Plane)))
            .collect();
        for (p, g) in geoms {
            for c in 0..lbm_core::PATCH_CELLS {
                let [x, y, z] = lbm_core::cell_coords(c);
                let gi = [
                    p[0] * pn + x as i64,
                    p[1] * pn + y as i64,
                    p[2] * pn + z as i64,
                ];
                if (0..3).any(|a| gi[a] < lo[a] || gi[a] >= hi[a]) {
                    continue;
                }
                let li = [0, 1, 2].map(|a| (gi[a] - lo[a]) as usize);
                let idx = li[0] + dims[0] * (li[1] + dims[1] * li[2]);
                cells[idx] = match g.class {
                    PatchClass::Fluid => FineCell::FLUID,
                    PatchClass::Solid => FineCell::SOLID,
                    PatchClass::Mixed => fine_cell(&g.cells[c]),
                };
            }
        }
        FineGrid { lo, dims, cells }
    }

    fn get(&self, k: [i64; 3]) -> Option<&FineCell> {
        let mut li = [0usize; 3];
        for a in 0..3 {
            let v = k[a] - self.lo[a];
            if v < 0 || v >= self.dims[a] as i64 {
                return None;
            }
            li[a] = v as usize;
        }
        Some(&self.cells[li[0] + self.dims[0] * (li[1] + self.dims[1] * li[2])])
    }
}

fn fine_cell(g: &lbm_geom::CellGeom) -> FineCell {
    let plane = match g.class {
        CellClass::Cut => {
            let mut n = g.wall_normal;
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if l < 1e-12 {
                n = g.normal;
            }
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-300);
            let m = n.map(|v| -v / l);
            Some(HalfSpace {
                m,
                d: plic_offset(m, g.fluid_fraction),
            })
        }
        _ => None,
    };
    FineCell {
        phi: match g.class {
            CellClass::Fluid => 1.0,
            CellClass::Solid => 0.0,
            CellClass::Cut => g.fluid_fraction,
        },
        plane,
        wall_area: g.wall_area,
        wall_vector: g.wall_vector,
        wall_centroid: g.wall_centroid,
        face_open: g.face_open,
    }
}

/// Open volume between two fine cells whose planes are `a` and `b` (the second already in
/// the local coordinates of the first), in fine-cell volumes.
fn pair_overlap(a: &FineCell, b: &FineCell) -> f64 {
    if a.is_solid() || b.is_solid() {
        return 0.0;
    }
    match (a.plane, b.plane) {
        (None, None) => 1.0,
        (Some(h), None) | (None, Some(h)) => cube_cut(&[h]).0,
        (Some(h), Some(g)) => cube_cut(&[h, g]).0,
    }
}

struct UnionFind(Vec<usize>);

impl UnionFind {
    fn find(&mut self, mut a: usize) -> usize {
        while self.0[a] != a {
            self.0[a] = self.0[self.0[a]];
            a = self.0[a];
        }
        a
    }
    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.0[ra.max(rb)] = ra.min(rb);
        }
    }
}

impl WallGeometry {
    /// Extended range of cells per axis (boundary layers on open axes).
    pub fn cell_range(n: [usize; 3], axes: [AxisKind; 3]) -> ([i64; 3], [i64; 3]) {
        let lo = [0, 1, 2].map(|a| if axes[a] == AxisKind::Open { -1 } else { 0 });
        let hi = [0, 1, 2].map(|a| n[a] as i64 + if axes[a] == AxisKind::Open { 1 } else { 0 });
        (lo, hi)
    }

    /// Geometry of the box `n` with the bodies of `surface` on the lattice `frame` (cell `i`
    /// spans `origin + [i, i + 1] dx`), `s` fine cells per cell edge (a power of two), and
    /// the wall velocity as a function of lattice coordinates.
    pub fn from_surface(
        surface: &Surface,
        frame: &GridFrame,
        s: u32,
        n: [usize; 3],
        axes: [AxisKind; 3],
        u_wall: impl Fn([f64; 3]) -> [f64; 3],
    ) -> Self {
        assert!(s.is_power_of_two(), "s must be a power of two");
        let (lo, hi) = Self::cell_range(n, axes);
        let si = i64::from(s);
        let fine =
            FineGrid::from_surface(surface, frame, s, lo.map(|v| v * si), hi.map(|v| v * si));
        Self::from_fine(&fine, s, n, axes, u_wall)
    }

    /// Slot of a cell of the geometry, after wrapping periodic axes: its index in the extended
    /// box, or in the band; `None` outside.
    pub fn cell_slot(&self, cell: [i64; 3]) -> Option<usize> {
        let idx = Self::box_slot(self.n, self.axes, cell)?;
        match &self.band {
            None => Some(idx as usize),
            Some(b) => b.binary_search(&idx).ok(),
        }
    }

    /// Geometry from fine cells covering the extended box.
    pub fn from_fine(
        fine: &FineGrid,
        s: u32,
        n: [usize; 3],
        axes: [AxisKind; 3],
        u_wall: impl Fn([f64; 3]) -> [f64; 3],
    ) -> Self {
        Self::build(&DenseFine(fine), s, n, axes, None, u_wall).0
    }

    /// Geometry of the cells `band` of the box `n` (a band around the bodies): the slots of
    /// the extended box ([`WallGeometry::box_slot`]) of the cells it holds, sorted and
    /// without repeats. A cell of the band some of whose 26 neighbours are not in the band is
    /// a ghost, as the boundary layer of a box: the band has no node and no link beyond it.
    /// The fine cells are cut from the surface one layer of cells (one `z`) at a time, so the
    /// memory follows the band, not the box. With every cell of the extended box the result
    /// is that of [`WallGeometry::from_surface`], bit for bit.
    #[allow(clippy::too_many_arguments)]
    pub fn from_surface_band(
        surface: &Surface,
        frame: &GridFrame,
        s: u32,
        n: [usize; 3],
        axes: [AxisKind; 3],
        band: Vec<u64>,
        u_wall: impl Fn([f64; 3]) -> [f64; 3],
    ) -> Self {
        Self::from_surface_band_pieces(surface, frame, s, n, axes, band, u_wall).0
    }

    /// [`WallGeometry::from_surface_band`] with the pieces of wall of every node, those its
    /// surfel is made of: for pictures of the wall elements, the stepper needs only the
    /// geometry.
    #[allow(clippy::too_many_arguments)]
    pub fn from_surface_band_pieces(
        surface: &Surface,
        frame: &GridFrame,
        s: u32,
        n: [usize; 3],
        axes: [AxisKind; 3],
        band: Vec<u64>,
        u_wall: impl Fn([f64; 3]) -> [f64; 3],
    ) -> (Self, Vec<Vec<WallPiece>>) {
        assert!(s.is_power_of_two(), "s must be a power of two");
        assert!(band.windows(2).all(|w| w[0] < w[1]), "the band must be sorted, without repeats");
        let (lo, hi) = Self::cell_range(n, axes);
        let ncell: u64 = (0..3).map(|a| (hi[a] - lo[a]) as u64).product();
        assert!(band.last().is_none_or(|&k| k < ncell), "a band slot is outside the box");
        let fine = SurfaceFine {
            surface,
            fine: GridFrame::new(frame.origin, frame.dx / f64::from(s)),
        };
        Self::build(&fine, s, n, axes, Some(band), u_wall)
    }

    /// A band around the bodies for [`WallGeometry::from_surface_band`]: the cells within
    /// Chebyshev distance `reach + 1` of a wall cell (a cell of the extended box whose box a
    /// triangle of `surface` meets), on the lattice `frame` (box cell 0 at its origin). The
    /// cells within `reach` have every neighbour in the band; the outer ring are its ghosts.
    /// The slots come sorted.
    pub fn band_around(surface: &Surface, frame: &GridFrame, n: [usize; 3], axes: [AxisKind; 3], reach: u32) -> Vec<u64> {
        use rayon::prelude::*;
        let (lo, hi) = Self::cell_range(n, axes);
        let ext = [0, 1, 2].map(|a| (hi[a] - lo[a]) as usize);
        let plane = ext[0] * ext[1];
        let pn = lbm_core::PATCH_N as i64;
        let plo = lo.map(|v| div_floor(v, pn));
        let phi = hi.map(|v| div_ceil(v, pn));
        let mut patches = Vec::new();
        for pz in plo[2]..phi[2] {
            for py in plo[1]..phi[1] {
                for px in plo[0]..phi[0] {
                    patches.push([px, py, pz]);
                }
            }
        }
        // patches the wall may touch, then their cells a triangle meets
        let near: Vec<[i64; 3]> = patches
            .into_par_iter()
            .filter(|&p| surface.patch_side(frame, p, 0.0) == lbm_geom::PatchSide::Wall)
            .collect();
        let dx = frame.dx;
        let pad = 1e-9 * dx;
        let o = frame.origin;
        let wall: Vec<u64> = near
            .par_iter()
            .flat_map_iter(|p| {
                let mut v = Vec::new();
                for z in 0..pn {
                    for y in 0..pn {
                        for x in 0..pn {
                            let c = [p[0] * pn + x, p[1] * pn + y, p[2] * pn + z];
                            if (0..3).any(|a| c[a] < lo[a] || c[a] >= hi[a]) {
                                continue;
                            }
                            let min = lbm_geom::vec3(o.x + c[0] as f64 * dx - pad, o.y + c[1] as f64 * dx - pad, o.z + c[2] as f64 * dx - pad);
                            let max = lbm_geom::vec3(min.x + dx + 2.0 * pad, min.y + dx + 2.0 * pad, min.z + dx + 2.0 * pad);
                            if surface.intersects_box(&lbm_geom::Aabb { min, max }) {
                                v.push(Self::box_slot(n, axes, c).expect("a cell of the box"));
                            }
                        }
                    }
                }
                v
            })
            .collect();
        let mut mark = vec![0u8; plane * ext[2]];
        for k in wall {
            mark[k as usize] = 1;
        }
        // separable dilation by reach + 1, wrapping periodic axes
        let r = i64::from(reach) + 1;
        let dilate_line = |line: &[u8], out: &mut [u8], periodic: bool| {
            let m = line.len() as i64;
            for (i, o) in out.iter_mut().enumerate() {
                let i = i as i64;
                let mut hit = 0u8;
                for j in i - r..=i + r {
                    let j = if periodic { j.rem_euclid(m) } else { j };
                    if (0..m).contains(&j) && line[j as usize] != 0 {
                        hit = 1;
                        break;
                    }
                }
                *o = hit;
            }
        };
        let mut tmp = vec![0u8; mark.len()];
        // x
        tmp.par_chunks_mut(ext[0]).zip(mark.par_chunks(ext[0])).for_each(|(o, l)| dilate_line(l, o, axes[0] == AxisKind::Periodic));
        // y, per plane of constant z
        mark.par_chunks_mut(plane).zip(tmp.par_chunks(plane)).for_each(|(o, pl)| {
            let mut line = vec![0u8; ext[1]];
            let mut out = vec![0u8; ext[1]];
            for x in 0..ext[0] {
                for y in 0..ext[1] {
                    line[y] = pl[x + ext[0] * y];
                }
                dilate_line(&line, &mut out, axes[1] == AxisKind::Periodic);
                for y in 0..ext[1] {
                    o[x + ext[0] * y] = out[y];
                }
            }
        });
        // z
        let nz = ext[2] as i64;
        tmp.par_chunks_mut(plane).enumerate().for_each(|(z, o)| {
            o.fill(0);
            for j in z as i64 - r..=z as i64 + r {
                let j = if axes[2] == AxisKind::Periodic { j.rem_euclid(nz) } else { j };
                if !(0..nz).contains(&j) {
                    continue;
                }
                let src = &mark[j as usize * plane..(j as usize + 1) * plane];
                for (a, b) in o.iter_mut().zip(src) {
                    *a |= *b;
                }
            }
        });
        tmp.iter().enumerate().filter(|(_, v)| **v != 0).map(|(k, _)| k as u64).collect()
    }

    /// Slot of a cell in the extended box of `n` (x fastest), after wrapping periodic axes;
    /// `None` outside. The slots of a band ([`WallGeometry::from_surface_band`]).
    pub fn box_slot(n: [usize; 3], axes: [AxisKind; 3], cell: [i64; 3]) -> Option<u64> {
        let (lo, hi) = Self::cell_range(n, axes);
        let mut idx = 0u64;
        let mut stride = 1u64;
        for a in 0..3 {
            let mut v = cell[a];
            if axes[a] == AxisKind::Periodic {
                v = v.rem_euclid(n[a] as i64);
            }
            if v < lo[a] || v >= hi[a] {
                return None;
            }
            idx += (v - lo[a]) as u64 * stride;
            stride *= (hi[a] - lo[a]) as u64;
        }
        Some(idx)
    }

    /// The cells of the geometry in slot order: the band, or the whole extended box.
    pub fn band(&self) -> Option<&[u64]> {
        self.band.as_deref()
    }

    /// Number of cell slots ([`WallGeometry::cell_slot`]).
    pub fn n_slots(&self) -> usize {
        self.cell_nodes.len()
    }

    /// The cell of a slot ([`WallGeometry::cell_slot`]), in box coordinates (boundary layers
    /// at `-1` and `n`).
    pub fn slot_cell(&self, slot: usize) -> [i64; 3] {
        let (lo, hi) = Self::cell_range(self.n, self.axes);
        let key = match &self.band {
            Some(b) => b[slot],
            None => slot as u64,
        };
        let e = [0, 1, 2].map(|a| (hi[a] - lo[a]) as u64);
        [
            lo[0] + (key % e[0]) as i64,
            lo[1] + ((key / e[0]) % e[1]) as i64,
            lo[2] + (key / (e[0] * e[1])) as i64,
        ]
    }

    /// The geometry, one layer of cells (one `z`) after the other: the fine cells of three
    /// layers at a time, the nodes of a layer before the links of the layer below need them.
    /// The nodes are numbered in slot order and every link list is filled in the order of the
    /// box built at once, so a band with every cell gives the box's bits.
    fn build(
        src: &impl FineLayers,
        s: u32,
        n: [usize; 3],
        axes: [AxisKind; 3],
        band: Option<Vec<u64>>,
        u_wall: impl Fn([f64; 3]) -> [f64; 3],
    ) -> (Self, Vec<Vec<WallPiece>>) {
        use rayon::prelude::*;
        let (lo, hi) = Self::cell_range(n, axes);
        let ext = [0, 1, 2].map(|a| (hi[a] - lo[a]) as usize);
        let plane = (ext[0] * ext[1]) as u64;
        let nslot = band.as_ref().map_or(ext[0] * ext[1] * ext[2], Vec::len);
        let su = s as usize;
        let s3 = su * su * su;
        let mut geo = WallGeometry {
            n,
            axes,
            s,
            band,
            nodes: Vec::new(),
            cell_nodes: vec![(0, 0); nslot],
            cell_u_wall: vec![[0.0; 3]; nslot],
            out_start: Vec::new(),
            out_links: Vec::new(),
            in_start: Vec::new(),
            in_links: Vec::new(),
            collected: Vec::new(),
            split_cells: 0,
            surfels: Vec::new(),
            surfel_of: Vec::new(),
            surfel_raw: Vec::new(),
            surfel_entries: Vec::new(),
            surfel_range: Vec::new(),
            scatter_index: Vec::new(),
            scatter_range: Vec::new(),
            surfel_uncovered: 0.0,
            surfel_bounced: 0.0,
        };
        // layers: runs of slots with the same z
        let key = |geo: &WallGeometry, slot: usize| -> u64 {
            geo.band.as_ref().map_or(slot as u64, |b| b[slot])
        };
        let mut layers: Vec<(usize, usize)> = Vec::new();
        let mut layer_of_z = vec![u32::MAX; ext[2]];
        let mut slot = 0;
        while slot < nslot {
            let z = key(&geo, slot) / plane;
            let mut end = slot + 1;
            while end < nslot && key(&geo, end) / plane == z {
                end += 1;
            }
            layer_of_z[z as usize] = layers.len() as u32;
            layers.push((slot, end));
            slot = end;
        }
        let nl = layers.len();
        let mut window: Vec<Option<LayerData>> = (0..nl).map(|_| None).collect();
        let mut made = 0usize; // layers whose nodes exist
        let mut split: HashMap<usize, Vec<u32>> = HashMap::new();
        let mut pieces: Vec<Vec<WallPiece>> = Vec::new();
        // links of each layer along the upper half of the directions, in node order
        let mut upper: Vec<Vec<(u32, u8, Link)>> = (0..nl).map(|_| Vec::new()).collect();
        // the layers next to a layer (z - 1, z, z + 1, wrapped on a periodic z axis) in the band
        let neighbours = |li: usize, geo: &WallGeometry| -> Vec<usize> {
            let z = (key(geo, layers[li].0) / plane) as i64 + lo[2];
            let mut v = Vec::new();
            for dz in -1..=1 {
                let Some(k) = Self::box_slot(n, axes, [lo[0], lo[1], z + dz]) else {
                    continue;
                };
                let l = layer_of_z[(k / plane) as usize];
                if l != u32::MAX && !v.contains(&(l as usize)) {
                    v.push(l as usize);
                }
            }
            v
        };
        // the fine cells and fine-cell groups of a layer
        let load = |l: usize, geo: &WallGeometry| -> (Vec<[i64; 3]>, Vec<FineCell>, Vec<(Vec<usize>, Vec<u32>)>) {
            let (a, b) = layers[l];
            let cells: Vec<[i64; 3]> = (a..b).map(|x| geo.slot_cell(x)).collect();
            let fine = src.fine_of(&cells, s);
            let comps: Vec<(Vec<usize>, Vec<u32>)> = (0..b - a)
                .into_par_iter()
                .map(|i| cell_components(&fine[i * s3..(i + 1) * s3], su))
                .collect();
            (cells, fine, comps)
        };
        let node_of = |geo: &WallGeometry, a: usize, comps: &[(Vec<usize>, Vec<u32>)]| -> Vec<u32> {
            let mut v = Vec::with_capacity(comps.len() * s3);
            for (i, c) in comps.iter().enumerate() {
                let first = geo.cell_nodes[a + i].0;
                v.extend(c.1.iter().map(|&x| if x == u32::MAX { u32::MAX } else { first + x }));
            }
            v
        };
        // the layers in order; one whose neighbour below wraps to a layer not made yet (the
        // first layers of a periodic z axis) waits until every node exists
        let mut queue: std::collections::VecDeque<usize> = (0..nl).collect();
        let mut deferred: Vec<usize> = Vec::new();
        let mut late = false;
        loop {
            let Some(li) = queue.pop_front() else {
                if late || deferred.is_empty() {
                    break;
                }
                late = true;
                queue.extend(deferred.drain(..));
                continue;
            };
            // nodes of every layer up to li + 1, in order
            while made < nl && made <= li + 1 {
                let l = made;
                let (cells, fine, comps) = load(l, &geo);
                let a = layers[l].0;
                let built: Vec<Vec<Node>> = (0..cells.len())
                    .into_par_iter()
                    .map(|i| {
                        let cell = cells[i];
                        let ghost = (0..3).any(|x| cell[x] < 0 || cell[x] >= n[x] as i64)
                            || (geo.band.is_some() && !all_neighbours_in(&geo, cell));
                        cell_node_values(&fine[i * s3..(i + 1) * s3], &comps[i], cell, s, ghost)
                    })
                    .collect();
                for (i, nodes) in built.into_iter().enumerate() {
                    let slot = a + i;
                    let center = cells[i].map(|v| v as f64 + 0.5);
                    geo.cell_u_wall[slot] = u_wall(center);
                    let first = geo.nodes.len() as u32;
                    geo.cell_nodes[slot] = (first, nodes.len() as u32);
                    if nodes.len() > 1 {
                        geo.split_cells += 1;
                        split.insert(slot, comps[i].1.iter().map(|&c| if c == u32::MAX { u32::MAX } else { first + c }).collect());
                    }
                    for mut nd in nodes {
                        nd.u_wall = u_wall(nd.wall_centroid);
                        geo.nodes.push(nd);
                    }
                }
                let node = node_of(&geo, a, &comps);
                window[l] = Some(LayerData { start: a, fine, node });
                made += 1;
            }
            let need = neighbours(li, &geo);
            if need.iter().any(|&l| l >= made) {
                deferred.push(li);
                continue;
            }
            for &l in &need {
                if window[l].is_none() {
                    let (_, fine, comps) = load(l, &geo);
                    let node = node_of(&geo, layers[l].0, &comps);
                    window[l] = Some(LayerData { start: layers[l].0, fine, node });
                }
            }
            // links along the upper half of the directions, and the pieces of wall
            let (a, b) = layers[li];
            let first = geo.cell_nodes[a].0 as usize;
            let (lf, lk) = geo.cell_nodes[b - 1];
            let last = (lf + lk) as usize;
            let view = Window { geo: &geo, layer_of_z: &layer_of_z, plane, window: &window, s };
            let per_node: Vec<(Vec<(u8, Vec<Link>)>, Vec<WallPiece>)> =
                (first..last).into_par_iter().map(|x| (view.node_links(x), view.node_pieces(x))).collect();
            if pieces.len() < geo.nodes.len() {
                pieces.resize(geo.nodes.len(), Vec::new());
            }
            for (i, (lks, pc)) in per_node.into_iter().enumerate() {
                let x = first + i;
                pieces[x] = pc;
                for (q, acc) in lks {
                    for l in acc {
                        upper[li].push((x as u32, q, l));
                    }
                }
            }
            // drop the layers the next one does not need (the next ones are made as they come)
            let keep = queue.front().map(|&nx| neighbours(nx, &geo)).unwrap_or_default();
            for (l, w) in window.iter_mut().enumerate() {
                if w.is_some() && !keep.contains(&l) && l + 1 != made {
                    *w = None;
                }
            }
        }
        drop(window);
        // the link lists: each upper link both ways in node order (as the box built at once
        // fills them), then the rest direction
        let nn = geo.nodes.len();
        let nodes = &geo.nodes;
        let entries = || {
            upper
                .iter()
                .flatten()
                .flat_map(|&(x, q, l)| {
                    [
                        (x, q, l),
                        (l.node, lbm_core::OPP[q as usize] as u8, Link { node: x, volume: l.volume }),
                    ]
                })
                .chain(nodes.iter().enumerate().map(|(a, nd)| {
                    (a as u32, (Q / 2) as u8, Link { node: a as u32, volume: nd.volume })
                }))
        };
        let len = 2 * upper.iter().map(Vec::len).sum::<usize>() + nn;
        let (start, list) = csr(nn, entries(), len);
        drop(upper);
        geo.out_start = start;
        geo.out_links = list;
        geo.collected = vec![[0.0; Q]; nn];
        pieces.resize(nn, Vec::new());
        geo.make_surfels(&pieces, &split);
        geo.finish();
        (geo, pieces)
    }

    /// Wall elements and their prism overlaps (`crate::surfel`) from the pieces of wall of
    /// every node; `split` holds the node of every fine cell of the cells with more than one.
    fn make_surfels(
        &mut self,
        pieces: &[Vec<WallPiece>],
        split: &HashMap<usize, Vec<u32>>,
    ) {
        use rayon::prelude::*;
        let su = self.s as usize;
        let sf = f64::from(self.s);
        let sub = |k: [usize; 3]| k[0] + su * (k[1] + su * k[2]);
        let nn = self.nodes.len();
        self.surfel_of = vec![u32::MAX; nn];
        self.surfels.clear();
        for (a, ps) in pieces.iter().enumerate() {
            if ps.is_empty() {
                continue;
            }
            let mut area = 0.0;
            let mut av = [0.0f64; 3];
            let mut cen = [0.0; 3];
            for (verts, nrm) in ps {
                let (v, c) = polygon_area(verts);
                let ar = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                area += ar;
                for d in 0..3 {
                    av[d] += ar * nrm[d];
                    cen[d] += ar * c[d];
                }
            }
            if area <= 0.0 {
                continue;
            }
            let node = &self.nodes[a];
            let wv = node.wall_vector;
            let lw = (wv[0] * wv[0] + wv[1] * wv[1] + wv[2] * wv[2]).sqrt();
            let l = (av[0] * av[0] + av[1] * av[1] + av[2] * av[2]).sqrt();
            let normal = if node.wall_area > 0.0 && lw > 1e-12 {
                wv.map(|v| v / lw)
            } else if l > 0.0 {
                av.map(|v| v / l)
            } else {
                [0.0; 3]
            };
            self.surfel_of[a] = self.surfels.len() as u32;
            self.surfels.push(Surfel {
                node: a as u32,
                area: node.wall_area,
                piece_area: area,
                normal,
                centroid: cen.map(|v| v / area),
            });
        }
        // overlaps of the prisms with the nodes
        let geo = &*self;
        let raw: Vec<Vec<SurfelEntry>> = geo
            .surfels
            .par_iter()
            .enumerate()
            .map(|(si_, sfl)| {
                let mut acc: Vec<SurfelEntry> = Vec::new();
                let mut add = |p: usize, b: u32, v: f64| {
                    if v <= 0.0 || geo.nodes[b as usize].ghost {
                        return;
                    }
                    match acc.iter_mut().find(|e| e.p as usize == p && e.node == b) {
                        Some(e) => e.volume += v,
                        None => acc.push(SurfelEntry {
                            surfel: si_ as u32,
                            p: p as u8,
                            node: b,
                            volume: v,
                        }),
                    }
                };
                for (verts, nrm) in &pieces[sfl.node as usize] {
                    for p in 0..Q {
                        let c = C[p].map(f64::from);
                        let Some(hs) = prism(verts, nrm, &c) else {
                            continue;
                        };
                        let (lo, hi) = prism_cells(verts, &c);
                        for z in lo[2]..hi[2] {
                            for y in lo[1]..hi[1] {
                                for x in lo[0]..hi[0] {
                                    let cell = [x, y, z];
                                    let Some(slot) = geo.cell_slot(cell) else {
                                        continue;
                                    };
                                    let (first, count) = geo.cell_nodes[slot];
                                    let zf = cell.map(|v| v as f64);
                                    if count == 1 {
                                        add(p, first, prism_in_cube(&hs, &zf, 1.0));
                                    } else if count > 1 {
                                        let fine_node = &split[&slot];
                                        for kz in 0..su {
                                            for ky in 0..su {
                                                for kx in 0..su {
                                                    let b = fine_node[sub([kx, ky, kz])];
                                                    if b == u32::MAX {
                                                        continue;
                                                    }
                                                    let corner = [
                                                        zf[0] + kx as f64 / sf,
                                                        zf[1] + ky as f64 / sf,
                                                        zf[2] + kz as f64 / sf,
                                                    ];
                                                    add(p, b, prism_in_cube(&hs, &corner, 1.0 / sf));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                acc.sort_by_key(|e| (e.p, e.node));
                acc
            })
            .collect();
        self.surfel_raw = raw.into_iter().flatten().collect();
    }

    /// Scales the prism overlaps to the collected volumes; the node's own surfel takes the
    /// collected volume that no prism reaches (`docs/spec/wall.md` 5.2, rule B, 2026-12-08). A
    /// node without a surfel keeps it: that direction has no overlap and is reflected by 5.1.
    fn scale_surfels(&mut self) {
        let nn = self.nodes.len();
        let mut sum = vec![[0.0; Q]; nn];
        for e in &self.surfel_raw {
            sum[e.node as usize][e.p as usize] += e.volume;
        }
        let mut entries: Vec<SurfelEntry> = self
            .surfel_raw
            .iter()
            .filter_map(|e| {
                let (b, p) = (e.node as usize, e.p as usize);
                let c = self.collected[b][p];
                (c > 0.0 && sum[b][p] > 0.0).then(|| SurfelEntry {
                    volume: e.volume * c / sum[b][p],
                    ..*e
                })
            })
            .collect();
        let mut uncovered = 0.0;
        let mut bounced = 0.0;
        if !self.surfels.is_empty() {
            for b in 0..nn {
                if self.nodes[b].ghost {
                    continue;
                }
                for p in 0..Q {
                    let c = self.collected[b][p];
                    if c <= 0.0 || sum[b][p] > 0.0 {
                        continue;
                    }
                    let s = self.surfel_of[b];
                    if s == u32::MAX {
                        bounced += c;
                        continue;
                    }
                    entries.push(SurfelEntry {
                        surfel: s,
                        p: p as u8,
                        node: b as u32,
                        volume: c,
                    });
                    uncovered += c;
                }
            }
        }
        entries.sort_by_key(|e| (e.surfel, e.p, e.node));
        let ns = self.surfels.len();
        let mut range = vec![0u32; ns + 1];
        for e in &entries {
            range[e.surfel as usize + 1] += 1;
        }
        for s in 0..ns {
            range[s + 1] += range[s];
        }
        let mut idx: Vec<u32> = (0..entries.len() as u32).collect();
        idx.sort_by_key(|&i| {
            let e = &entries[i as usize];
            (e.node, e.p, e.surfel)
        });
        let mut srange = vec![0u32; nn + 1];
        for e in &entries {
            srange[e.node as usize + 1] += 1;
        }
        for b in 0..nn {
            srange[b + 1] += srange[b];
        }
        self.surfel_entries = entries;
        self.surfel_range = range;
        self.scatter_index = idx;
        self.scatter_range = srange;
        self.surfel_uncovered = uncovered;
        self.surfel_bounced = bounced;
    }

    /// Prism overlaps of all surfels before scaling (sorted by surfel, direction and node).
    pub fn surfel_raw(&self) -> &[SurfelEntry] {
        &self.surfel_raw
    }

    /// Scaled overlaps of surfel `s`, by direction and node.
    pub fn surfel_entries(&self, s: usize) -> &[SurfelEntry] {
        &self.surfel_entries[self.surfel_range[s] as usize..self.surfel_range[s + 1] as usize]
    }

    /// Scaled overlaps of all surfels.
    pub fn all_surfel_entries(&self) -> &[SurfelEntry] {
        &self.surfel_entries
    }

    /// Scaled overlaps that node `b` gives to surfels, by direction and surfel.
    pub fn node_surfel_entries(&self, b: usize) -> impl Iterator<Item = &SurfelEntry> {
        self.scatter_index[self.scatter_range[b] as usize..self.scatter_range[b + 1] as usize]
            .iter()
            .map(|&i| &self.surfel_entries[i as usize])
    }

    /// Collected volumes, cut flags and in-links from the out-links.
    fn finish(&mut self) {
        let nn = self.nodes.len();
        for a in 0..nn {
            let v = self.nodes[a].volume;
            let mut cut = v != 1.0;
            for q in 0..Q {
                let links = self.out_links(a, q);
                let open: f64 = links.iter().map(|l| l.volume).sum();
                let c = (v - open).max(0.0);
                self.collected[a][q] = if links.is_empty() { v } else { c };
                if self.collected[a][q] > 0.0 && self.collected[a][q] < v {
                    cut = true;
                }
            }
            self.nodes[a].cut = cut;
        }
        // node b receives along q from a when a's out-link along q points at b
        let me: &WallGeometry = self;
        let entries = (0..nn).flat_map(move |a| {
            (0..Q).flat_map(move |q| {
                me.out_links(a, q)
                    .iter()
                    .map(move |l| (l.node, q as u8, Link { node: a as u32, volume: l.volume }))
            })
        });
        let (start, list) = csr(nn, entries, me.out_links.len());
        self.in_start = start;
        self.in_links = list;
        self.scale_surfels();
    }

    /// Removes the links between node `a` (direction `q`) and node `b`, in both directions;
    /// both nodes then collect what they sent along it. Used where a symmetry plane meets
    /// a wall, so that no population is both reflected and mirrored.
    pub fn drop_links(&mut self, links: &[(usize, usize, usize)]) {
        let mut gone: std::collections::HashSet<(usize, usize, usize)> = std::collections::HashSet::new();
        for &(a, q, b) in links {
            gone.insert((a, q, b));
            gone.insert((b, lbm_core::OPP[q], a));
        }
        let nn = self.nodes.len();
        let mut kept: Vec<(u32, u8, Link)> = Vec::new();
        for a in 0..nn {
            for q in 0..Q {
                for l in self.out_links(a, q) {
                    if !gone.contains(&(a, q, l.node as usize)) {
                        kept.push((a as u32, q as u8, *l));
                    }
                }
            }
        }
        let (start, list) = csr(nn, kept.iter().copied(), kept.len());
        self.out_start = start;
        self.out_links = list;
        self.finish();
    }

    /// Links leaving node `a` along `q`.
    pub fn out_links(&self, a: usize, q: usize) -> &[Link] {
        let k = a * Q + q;
        &self.out_links[self.out_start[k] as usize..self.out_start[k + 1] as usize]
    }

    /// Links arriving at node `b` along `q` (from nodes at `b - c_q`).
    pub fn in_links(&self, b: usize, q: usize) -> &[Link] {
        let k = b * Q + q;
        &self.in_links[self.in_start[k] as usize..self.in_start[k + 1] as usize]
    }

    /// Nodes of a cell (after wrapping).
    pub fn nodes_of(&self, cell: [i64; 3]) -> std::ops::Range<usize> {
        match self.cell_slot(cell) {
            Some(slot) => {
                let (f, k) = self.cell_nodes[slot];
                f as usize..(f + k) as usize
            }
            None => 0..0,
        }
    }

    /// Total fluid volume of the nodes inside the box.
    pub fn fluid_volume(&self) -> f64 {
        self.nodes
            .iter()
            .filter(|n| !n.ghost)
            .map(|n| n.volume)
            .sum()
    }
}

/// Where the fine cells of a geometry come from: those of a list of lattice cells at a time.
trait FineLayers {
    /// The `s^3` fine cells of each of `cells` (box coordinates, already wrapped), x fastest,
    /// in the order of `cells`.
    fn fine_of(&self, cells: &[[i64; 3]], s: u32) -> Vec<FineCell>;
}

/// The fine cells of a [`FineGrid`] that covers the box (`SOLID` outside it).
struct DenseFine<'a>(&'a FineGrid);

impl FineLayers for DenseFine<'_> {
    fn fine_of(&self, cells: &[[i64; 3]], s: u32) -> Vec<FineCell> {
        let si = i64::from(s);
        let su = s as usize;
        let mut out = Vec::with_capacity(cells.len() * su * su * su);
        for cell in cells {
            for kz in 0..si {
                for ky in 0..si {
                    for kx in 0..si {
                        let g = [cell[0] * si + kx, cell[1] * si + ky, cell[2] * si + kz];
                        out.push(*self.0.get(g).unwrap_or(&FineCell::SOLID));
                    }
                }
            }
        }
        out
    }
}

/// The fine cells cut from a surface on the lattice `fine` (`s` times the lattice), as
/// [`FineGrid::from_surface`] cuts them.
struct SurfaceFine<'a> {
    surface: &'a Surface,
    fine: GridFrame,
}

impl FineLayers for SurfaceFine<'_> {
    fn fine_of(&self, cells: &[[i64; 3]], s: u32) -> Vec<FineCell> {
        use rayon::prelude::*;
        let si = i64::from(s);
        let su = s as usize;
        let s3 = su * su * su;
        let pn = lbm_core::PATCH_N as i64;
        let mut patches: Vec<[i64; 3]> = Vec::new();
        for c in cells {
            let plo = [0, 1, 2].map(|a| div_floor(c[a] * si, pn));
            let phi = [0, 1, 2].map(|a| div_ceil(c[a] * si + si, pn));
            for pz in plo[2]..phi[2] {
                for py in plo[1]..phi[1] {
                    for px in plo[0]..phi[0] {
                        patches.push([px, py, pz]);
                    }
                }
            }
        }
        patches.sort_unstable();
        patches.dedup();
        let geoms: Vec<_> = patches
            .par_iter()
            .map(|&p| self.surface.patch_geometry(&self.fine, p, CutModel::Plane))
            .collect();
        let mut out = vec![FineCell::SOLID; cells.len() * s3];
        out.par_chunks_mut(s3.max(1)).zip(cells.par_iter()).for_each(|(o, c)| {
            for kz in 0..su {
                for ky in 0..su {
                    for kx in 0..su {
                        let k = [kx, ky, kz];
                        let g = [0, 1, 2].map(|a| c[a] * si + k[a] as i64);
                        let p = g.map(|v| div_floor(v, pn));
                        let l = [0, 1, 2].map(|a| (g[a] - p[a] * pn) as usize);
                        let geom = &geoms[patches.binary_search(&p).expect("patch of the cell")];
                        let ci = l[0] + lbm_core::PATCH_N * (l[1] + lbm_core::PATCH_N * l[2]);
                        o[kx + su * (ky + su * kz)] = match geom.class {
                            PatchClass::Fluid => FineCell::FLUID,
                            PatchClass::Solid => FineCell::SOLID,
                            PatchClass::Mixed => fine_cell(&geom.cells[ci]),
                        };
                    }
                }
            }
        });
        out
    }
}

/// The fine cells of the cells of one layer and the node of each (`u32::MAX` for none).
struct LayerData {
    /// Slot of the first cell of the layer.
    start: usize,
    fine: Vec<FineCell>,
    node: Vec<u32>,
}

/// Lists per node and direction (`owner * Q + q`) in one array, each in the order of
/// `entries`: the offsets (`nn * Q + 1`) and the links.
fn csr(nn: usize, entries: impl Iterator<Item = (u32, u8, Link)> + Clone, len: usize) -> (Vec<u32>, Vec<Link>) {
    assert!(len < u32::MAX as usize, "too many links");
    let mut start = vec![0u32; nn * Q + 1];
    for (o, q, _) in entries.clone() {
        start[o as usize * Q + q as usize + 1] += 1;
    }
    for k in 0..nn * Q {
        start[k + 1] += start[k];
    }
    let mut cursor = start.clone();
    let mut out = vec![Link { node: 0, volume: 0.0 }; len];
    for (o, q, l) in entries {
        let k = o as usize * Q + q as usize;
        out[cursor[k] as usize] = l;
        cursor[k] += 1;
    }
    (start, out)
}

/// The connected groups of fluid fine cells of one cell: their first fine cells (the
/// union-find roots, in order of the first fine cell), and the group of every fine cell
/// (`u32::MAX` for a solid one).
fn cell_components(fc: &[FineCell], su: usize) -> (Vec<usize>, Vec<u32>) {
    let s3 = su * su * su;
    let sub = |k: [usize; 3]| k[0] + su * (k[1] + su * k[2]);
    let mut uf = UnionFind((0..s3).collect());
    for kz in 0..su {
        for ky in 0..su {
            for kx in 0..su {
                let k = [kx, ky, kz];
                let a = sub(k);
                if fc[a].is_solid() {
                    continue;
                }
                for ax in 0..3 {
                    if k[ax] + 1 >= su {
                        continue;
                    }
                    let mut kb = k;
                    kb[ax] += 1;
                    let b = sub(kb);
                    if !fc[b].is_solid() && fc[a].face_open[2 * ax + 1] > 0.0 {
                        uf.union(a, b);
                    }
                }
            }
        }
    }
    let mut roots: Vec<usize> = Vec::new();
    let mut comp = vec![u32::MAX; s3];
    for a in 0..s3 {
        if fc[a].is_solid() {
            continue;
        }
        let r = uf.find(a);
        let i = match roots.iter().position(|&x| x == r) {
            Some(i) => i,
            None => {
                roots.push(r);
                roots.len() - 1
            }
        };
        comp[a] = i as u32;
    }
    (roots, comp)
}

/// The nodes of one cell from its fine cells and their groups ([`cell_components`]); the
/// wall velocity is set by the caller.
fn cell_node_values(fc: &[FineCell], comps: &(Vec<usize>, Vec<u32>), cell: [i64; 3], s: u32, ghost: bool) -> Vec<Node> {
    let su = s as usize;
    let sf = f64::from(s);
    let s3 = (su * su * su) as f64;
    let sub = |k: [usize; 3]| k[0] + su * (k[1] + su * k[2]);
    let center = cell.map(|v| v as f64 + 0.5);
    let mut out = Vec::with_capacity(comps.0.len());
    for r in 0..comps.0.len() as u32 {
        let mut vol = 0.0;
        let mut cen = [0.0; 3];
        let mut area = 0.0;
        let mut avec = [0.0; 3];
        let mut wcen = [0.0; 3];
        for kz in 0..su {
            for ky in 0..su {
                for kx in 0..su {
                    let a = sub([kx, ky, kz]);
                    if comps.1[a] != r {
                        continue;
                    }
                    let f = &fc[a];
                    let lc = match f.plane {
                        Some(h) => cube_cut(&[h]).1,
                        None => [0.5; 3],
                    };
                    let k = [kx, ky, kz];
                    for d in 0..3 {
                        cen[d] += f.phi * (cell[d] as f64 + (k[d] as f64 + lc[d]) / sf);
                        avec[d] += f.wall_vector[d] / (sf * sf);
                        wcen[d] += f.wall_area * (cell[d] as f64 + (k[d] as f64 + 0.5 + f.wall_centroid[d]) / sf);
                    }
                    vol += f.phi;
                    area += f.wall_area / (sf * sf);
                }
            }
        }
        let wsum = area * sf * sf;
        let centroid = cen.map(|v| v / vol);
        let wall_centroid = if wsum > 0.0 { wcen.map(|v| v / wsum) } else { center };
        out.push(Node {
            cell,
            ghost,
            volume: vol / s3,
            centroid,
            wall_area: area,
            wall_vector: avec,
            wall_centroid,
            u_wall: [0.0; 3],
            cut: false,
        });
    }
    out
}

/// True when all 26 neighbours of `cell` are cells of the geometry.
fn all_neighbours_in(geo: &WallGeometry, cell: [i64; 3]) -> bool {
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                if (dx, dy, dz) != (0, 0, 0) && geo.cell_slot([cell[0] + dx, cell[1] + dy, cell[2] + dz]).is_none() {
                    return false;
                }
            }
        }
    }
    true
}

/// The loaded layers while a layer's links and pieces are made.
struct Window<'a> {
    geo: &'a WallGeometry,
    layer_of_z: &'a [u32],
    plane: u64,
    window: &'a [Option<LayerData>],
    s: u32,
}

/// The fine cells and nodes of one cell.
type CellView<'a> = Option<(&'a [FineCell], &'a [u32])>;

impl<'a> Window<'a> {
    fn cell(&self, cell: [i64; 3]) -> CellView<'a> {
        let slot = self.geo.cell_slot(cell)?;
        let key = self.geo.band.as_ref().map_or(slot as u64, |b| b[slot]);
        let l = self.layer_of_z[(key / self.plane) as usize] as usize;
        let d = self.window[l].as_ref().expect("the layer of a neighbour is loaded");
        let su = self.s as usize;
        let s3 = su * su * su;
        let i = slot - d.start;
        Some((&d.fine[i * s3..(i + 1) * s3], &d.node[i * s3..(i + 1) * s3]))
    }

    /// The 27 cells around `cell`, `(dx + 1) + 3 (dy + 1) + 9 (dz + 1)`.
    fn hood(&self, cell: [i64; 3]) -> [CellView<'a>; 27] {
        std::array::from_fn(|i| {
            let d = [(i % 3) as i64 - 1, ((i / 3) % 3) as i64 - 1, (i / 9) as i64 - 1];
            self.cell([cell[0] + d[0], cell[1] + d[1], cell[2] + d[2]])
        })
    }

    /// The fine cell at `p`, fine coordinates relative to the first fine cell of the centre of
    /// `hood` (each within one cell of it), with its node.
    fn at(&self, hood: &[CellView<'a>; 27], p: [i64; 3]) -> Option<(FineCell, u32)> {
        let si = i64::from(self.s);
        let su = self.s as usize;
        let d = p.map(|v| v.div_euclid(si));
        debug_assert!(d.iter().all(|v| (-1..=1).contains(v)));
        let (f, nd) = hood[((d[0] + 1) + 3 * (d[1] + 1) + 9 * (d[2] + 1)) as usize]?;
        let l = p.map(|v| v.rem_euclid(si) as usize);
        let k = l[0] + su * (l[1] + su * l[2]);
        Some((f[k], nd[k]))
    }

    /// Links of node `a` along the upper half of the directions (`docs`: `O_q(a, b)`).
    fn node_links(&self, a: usize) -> Vec<(u8, Vec<Link>)> {
        let geo = self.geo;
        let node = &geo.nodes[a];
        let su = self.s as usize;
        let si = i64::from(self.s);
        let s3 = (su * su * su) as f64;
        let hood = self.hood(node.cell);
        let (_, own) = hood[13].expect("the node's own cell");
        // Beside a ghost node a cell outside the geometry is fluid: no cell next to a ghost
        // meets the surface (the band holds every cell within its reach of one that does, and
        // two touching cells that both miss it lie on one side), and the ghost has fluid. Its
        // links to cells of the geometry are then those of a regular cell, also where their
        // span crosses a cell outside a band. (A box's boundary layer has no such span.)
        let outside = if node.ghost { FineCell::FLUID } else { FineCell::SOLID };
        // a cell of one node whose fine cells are all fluid without a plane
        let pure: [bool; 27] = std::array::from_fn(|i| match hood[i] {
            Some((f, nd)) => f.iter().all(|x| x.plane.is_none() && x.phi > 0.0) && nd.iter().all(|&v| v == nd[0]),
            None => node.ghost,
        });
        let fine_at = |p: [i64; 3]| -> FineCell { self.at(&hood, p).map_or(outside, |x| x.0) };
        let mut out = Vec::new();
        for q in (Q / 2 + 1)..Q {
            let c = C[q].map(i64::from);
            // every fine pair is fluid without a plane: the whole cell, one link of volume 1
            let mut all_pure = true;
            for dz in [0, c[2]] {
                for dy in [0, c[1]] {
                    for dx in [0, c[0]] {
                        all_pure &= pure[((dx + 1) + 3 * (dy + 1) + 9 * (dz + 1)) as usize];
                    }
                }
            }
            if all_pure {
                // no link to a cell outside the geometry (the level's own link)
                let links = match hood[((c[0] + 1) + 3 * (c[1] + 1) + 9 * (c[2] + 1)) as usize] {
                    Some((_, nd)) => vec![Link { node: nd[0], volume: 1.0 }],
                    None => Vec::new(),
                };
                out.push((q as u8, links));
                continue;
            }
            let mut acc: Vec<Link> = Vec::new();
            for kz in 0..su {
                for ky in 0..su {
                    for kx in 0..su {
                        let k = [kx, ky, kz];
                        if own[kx + su * (ky + su * kz)] != a as u32 {
                            continue;
                        }
                        let g0 = k.map(|v| v as i64);
                        let g1 = [0, 1, 2].map(|d| g0[d] + si * c[d]);
                        let Some(b) = self.at(&hood, g1).map(|x| x.1).filter(|&b| b != u32::MAX) else {
                            continue;
                        };
                        // the straight path through the fine cells must stay open
                        let mut open = true;
                        for m in 0..si {
                            let p0 = [0, 1, 2].map(|d| g0[d] + m * c[d]);
                            let p1 = [0, 1, 2].map(|d| g0[d] + (m + 1) * c[d]);
                            if su > 1 && pair_overlap(&fine_at(p0), &fine_at(p1)) <= 1e-12 {
                                open = false;
                                break;
                            }
                        }
                        if !open {
                            continue;
                        }
                        let o = pair_overlap(&fine_at(g0), &fine_at(g1)) / s3;
                        if o <= 0.0 {
                            continue;
                        }
                        match acc.iter_mut().find(|l| l.node == b) {
                            Some(l) => l.volume += o,
                            None => acc.push(Link { node: b, volume: o }),
                        }
                    }
                }
            }
            for l in &mut acc {
                let vb = geo.nodes[l.node as usize].volume;
                l.volume = l.volume.min(node.volume).min(vb);
            }
            out.push((q as u8, acc));
        }
        out
    }

    /// The pieces of wall of node `a` (none for a ghost), lattice coordinates.
    fn node_pieces(&self, a: usize) -> Vec<WallPiece> {
        let geo = self.geo;
        let node = &geo.nodes[a];
        let mut out = Vec::new();
        if node.ghost {
            return out;
        }
        let su = self.s as usize;
        let si = i64::from(self.s);
        let sf = f64::from(self.s);
        let hood = self.hood(node.cell);
        let (fc, own) = hood[13].expect("the node's own cell");
        for kz in 0..su {
            for ky in 0..su {
                for kx in 0..su {
                    let k = [kx, ky, kz];
                    let ki = kx + su * (ky + su * kz);
                    if own[ki] != a as u32 {
                        continue;
                    }
                    let f = fc[ki];
                    let kl = k.map(|v| v as i64);
                    let mut nb = [None; 6];
                    for axis in 0..3 {
                        for side in 0..2 {
                            let mut kn = kl;
                            kn[axis] += if side == 1 { 1 } else { -1 };
                            nb[2 * axis + side] = self.at(&hood, kn).map(|x| x.0);
                        }
                    }
                    let g = [0, 1, 2].map(|d| node.cell[d] * si + kl[d]);
                    for p in fine_pieces(&f, &nb) {
                        let verts = p.verts.iter().map(|v| [0, 1, 2].map(|d| (g[d] as f64 + v[d]) / sf)).collect();
                        out.push((verts, p.normal));
                    }
                }
            }
        }
        out
    }
}
