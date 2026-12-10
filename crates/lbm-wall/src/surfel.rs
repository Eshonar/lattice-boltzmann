//! Wall elements (surfels) of the wall model, `docs/spec/wall.md` 5.2.
//!
//! The wall of every wall-bearing node is one wall element. A particle that moves along
//! `c_p` towards a piece of wall (`c_p . n < 0`, `n` into the fluid) reaches it within one
//! step when it starts in the prism that the piece sweeps backwards along `c_p`, of volume
//! `A |c_p . n|`. The overlap of that prism with the fluid of a node is the share of the
//! node's collected volume `C_p(b)` that goes to the surfel. The overlaps are scaled per node
//! and direction so that they add up to `C_p(b)` exactly (the reflection then conserves mass);
//! collected volume that no prism reaches goes to the node's own surfel (a node without one
//! reflects that direction by 5.1).
//!
//! The pieces of wall come from the fine cells: the interface polygon of a cut cell, and the
//! part of a cell face where the cell holds fluid and its neighbour does not.

use crate::geom::FineCell;
use crate::poly::{HalfSpace, cube_cut};

/// A wall element: the wall of one wall-bearing node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Surfel {
    /// The node whose wall it is.
    pub node: u32,
    /// Wall area of the node (`Node::wall_area`), in cell areas: the area the wall stress
    /// acts on.
    pub area: f64,
    /// Area of the pieces (with the steps between the interface planes of neighbouring fine
    /// cells, which the prisms need and the stress does not).
    pub piece_area: f64,
    /// Unit normal into the fluid: the node's wall vector (`Node::wall_vector`), or the
    /// summed area vectors of the pieces where the node has none.
    pub normal: [f64; 3],
    /// Centroid of the pieces, lattice coordinates.
    pub centroid: [f64; 3],
}

/// The share of the volume that node `node` collects along `c_p` that goes to surfel
/// `surfel`, in cell volumes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfelEntry {
    pub surfel: u32,
    pub p: u8,
    pub node: u32,
    pub volume: f64,
}

/// A planar convex piece of wall: vertices (in order) and the unit normal into the fluid.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Piece {
    pub verts: Vec<[f64; 3]>,
    pub normal: [f64; 3],
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Keeps the part of a planar polygon where `m . x <= d`.
fn clip_polygon(poly: &[[f64; 3]], m: &[f64; 3], d: f64) -> Vec<[f64; 3]> {
    let n = poly.len();
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..n {
        let (a, b) = (&poly[i], &poly[(i + 1) % n]);
        let (sa, sb) = (dot(m, a) - d, dot(m, b) - d);
        if sa <= 0.0 {
            out.push(*a);
        }
        if (sa < 0.0 && sb > 0.0) || (sa > 0.0 && sb < 0.0) {
            let t = sa / (sa - sb);
            out.push([0, 1, 2].map(|k| a[k] + t * (b[k] - a[k])));
        }
    }
    out
}

/// Area vector (half the sum of the cross products) and centroid of a planar polygon.
pub(crate) fn polygon_area(poly: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let mut av = [0.0; 3];
    let mut cen = [0.0; 3];
    let mut wsum = 0.0;
    if poly.len() < 3 {
        return (av, poly.first().copied().unwrap_or([0.0; 3]));
    }
    let o = poly[0];
    for i in 1..poly.len() - 1 {
        let t = cross(&sub(&poly[i], &o), &sub(&poly[i + 1], &o));
        let a = 0.5 * dot(&t, &t).sqrt();
        for k in 0..3 {
            av[k] += 0.5 * t[k];
            cen[k] += a * (o[k] + poly[i][k] + poly[i + 1][k]) / 3.0;
        }
        wsum += a;
    }
    if wsum > 0.0 {
        cen = cen.map(|v| v / wsum);
    } else {
        cen = o;
    }
    (av, cen)
}

/// The square face of the unit cube on `axis` at `side` (0 or 1).
fn face_square(axis: usize, side: usize) -> Vec<[f64; 3]> {
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        .iter()
        .map(|&[a, b]| {
            let mut p = [0.0; 3];
            p[axis] = side as f64;
            p[u] = a;
            p[v] = b;
            p
        })
        .collect()
}

/// The polygon of the plane `m . x = d` inside the unit cube.
fn plane_polygon(h: &HalfSpace) -> Vec<[f64; 3]> {
    let m = h.m;
    let l = dot(&m, &m).sqrt();
    if l < 1e-300 {
        return Vec::new();
    }
    let n = m.map(|v| v / l);
    let helper = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let e1 = {
        let v = cross(&n, &helper);
        let lv = dot(&v, &v).sqrt();
        v.map(|x| x / lv)
    };
    let e2 = cross(&n, &e1);
    // a square of side 4 in the plane around the point nearest the cube centre
    let c0 = [0.5; 3];
    let t = (h.d / l - dot(&n, &c0)) * 1.0;
    let base = [0, 1, 2].map(|k| c0[k] + t * n[k]);
    let mut poly: Vec<[f64; 3]> = [[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]]
        .iter()
        .map(|&[a, b]| [0, 1, 2].map(|k| base[k] + a * e1[k] + b * e2[k]))
        .collect();
    for axis in 0..3 {
        let mut lo = [0.0; 3];
        lo[axis] = -1.0;
        let mut hi = [0.0; 3];
        hi[axis] = 1.0;
        poly = clip_polygon(&poly, &lo, 0.0);
        poly = clip_polygon(&poly, &hi, 1.0);
        if poly.len() < 3 {
            return Vec::new();
        }
    }
    poly
}

/// Pieces of wall of a fine cell, in its local coordinates `[0, 1]^3`: the interface polygon
/// and the parts of its faces where it holds fluid and the neighbour across does not.
/// `nbr` holds the neighbours across the faces -x, +x, -y, +y, -z, +z (`None` outside the
/// grid: no wall there).
pub(crate) fn fine_pieces(f: &FineCell, nbr: &[Option<FineCell>; 6]) -> Vec<Piece> {
    let mut out = Vec::new();
    if f.phi <= 0.0 {
        return out;
    }
    const MIN_AREA: f64 = 1e-12;
    if let Some(h) = f.plane {
        let poly = plane_polygon(&h);
        let (av, _) = polygon_area(&poly);
        let a = dot(&av, &av).sqrt();
        if a > MIN_AREA {
            let l = dot(&h.m, &h.m).sqrt();
            out.push(Piece {
                verts: poly,
                normal: h.m.map(|v| -v / l),
            });
        }
    }
    for axis in 0..3 {
        for side in 0..2 {
            let Some(g) = nbr[2 * axis + side] else {
                continue;
            };
            if g.phi > 0.0 && g.plane.is_none() {
                continue;
            }
            let mut poly = face_square(axis, side);
            if let Some(h) = f.plane {
                poly = clip_polygon(&poly, &h.m, h.d);
            }
            if g.phi > 0.0 {
                // the neighbour's fluid in this cell's coordinates: x' = x -+ e_axis
                let h = g.plane.unwrap_or(HalfSpace {
                    m: [0.0; 3],
                    d: 0.0,
                });
                let shift = if side == 1 { h.m[axis] } else { -h.m[axis] };
                let d = h.d + shift;
                // keep where the neighbour is solid: m . x >= d
                poly = clip_polygon(&poly, &h.m.map(|v| -v), -d);
            }
            if poly.len() < 3 {
                continue;
            }
            let (av, _) = polygon_area(&poly);
            if dot(&av, &av).sqrt() <= MIN_AREA {
                continue;
            }
            let mut normal = [0.0; 3];
            normal[axis] = if side == 1 { -1.0 } else { 1.0 };
            out.push(Piece {
                verts: poly,
                normal,
            });
        }
    }
    out
}

/// Half-spaces of the prism that the piece `verts` (lattice coordinates, unit normal `n` into
/// the fluid) sweeps backwards along `c` in one step; `None` when `c` does not move towards
/// the piece.
pub(crate) fn prism(verts: &[[f64; 3]], n: &[f64; 3], c: &[f64; 3]) -> Option<Vec<HalfSpace>> {
    let alpha = -dot(n, c);
    if alpha <= 1e-12 || verts.len() < 3 {
        return None;
    }
    let k = verts.len() as f64;
    let mut cen = [0.0; 3];
    for v in verts {
        for a in 0..3 {
            cen[a] += v[a] / k;
        }
    }
    let e = dot(n, &cen);
    let mut hs = Vec::with_capacity(verts.len() + 2);
    hs.push(HalfSpace {
        m: n.map(|v| -v),
        d: -e,
    });
    hs.push(HalfSpace { m: *n, d: e + alpha });
    for i in 0..verts.len() {
        let (a0, a1) = (&verts[i], &verts[(i + 1) % verts.len()]);
        let mut a = cross(&sub(a1, a0), n);
        let la = dot(&a, &a).sqrt();
        if la < 1e-14 {
            continue;
        }
        a = a.map(|v| v / la);
        if dot(&a, &sub(&cen, a0)) > 0.0 {
            a = a.map(|v| -v);
        }
        let b = dot(&a, a0);
        let ac = dot(&a, c);
        hs.push(HalfSpace {
            m: [0, 1, 2].map(|i| a[i] + ac / alpha * n[i]),
            d: b + ac * e / alpha,
        });
    }
    Some(hs)
}

/// Volume of the prism `hs` (lattice coordinates) inside the cube with corner `z` and edge
/// `h`, in cell volumes.
pub(crate) fn prism_in_cube(hs: &[HalfSpace], z: &[f64; 3], h: f64) -> f64 {
    let local: Vec<HalfSpace> = hs
        .iter()
        .map(|s| HalfSpace {
            m: s.m.map(|v| v * h),
            d: s.d - dot(&s.m, z),
        })
        .collect();
    cube_cut(&local).0 * h * h * h
}

/// Axis-aligned box of the prism of `verts` along `c`, as the range of unit cells it touches.
pub(crate) fn prism_cells(verts: &[[f64; 3]], c: &[f64; 3]) -> ([i64; 3], [i64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for v in verts {
        for a in 0..3 {
            for x in [v[a], v[a] - c[a]] {
                lo[a] = lo[a].min(x);
                hi[a] = hi[a].max(x);
            }
        }
    }
    let lo = lo.map(|v| (v + 1e-12).floor() as i64);
    let hi = hi.map(|v| (v - 1e-12).ceil() as i64);
    (lo, [0, 1, 2].map(|a| hi[a].max(lo[a] + 1)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::poly::plic_offset;

    fn cut(m: [f64; 3], phi: f64) -> FineCell {
        let l = dot(&m, &m).sqrt();
        let m = m.map(|v| v / l);
        FineCell {
            phi,
            plane: Some(HalfSpace {
                m,
                d: plic_offset(m, phi),
            }),
            ..FineCell::FLUID
        }
    }

    #[test]
    fn plane_piece_area() {
        // x + y <= 1 inside the cube: a rectangle of sides sqrt 2 and 1
        let f = cut([1.0, 1.0, 0.0], 0.5);
        let nb = [Some(FineCell::FLUID); 6];
        let p = fine_pieces(&f, &nb);
        assert_eq!(p.len(), 1);
        let (av, _) = polygon_area(&p[0].verts);
        assert!((dot(&av, &av).sqrt() - 2f64.sqrt()).abs() < 1e-12);
        let s = 1.0 / 2f64.sqrt();
        assert!((p[0].normal[0] + s).abs() < 1e-12 && (p[0].normal[1] + s).abs() < 1e-12);
    }

    #[test]
    fn face_pieces_next_to_solid() {
        // a full cell with solid below: one piece on -z, normal +z
        let mut nb = [Some(FineCell::FLUID); 6];
        nb[4] = Some(FineCell::SOLID);
        let p = fine_pieces(&FineCell::FLUID, &nb);
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].normal, [0.0, 0.0, 1.0]);
        let (av, _) = polygon_area(&p[0].verts);
        assert!((dot(&av, &av).sqrt() - 1.0).abs() < 1e-14);
        // a cut cell (fluid y <= 0.3... solid above) next to a full fluid cell: no face piece
        let f = cut([0.0, 1.0, 0.0], 0.3);
        let p = fine_pieces(&f, &[Some(FineCell::FLUID); 6]);
        assert_eq!(p.len(), 1);
        // the same cell next to a solid cell on +x: the face piece is the open part, 0.3
        let mut nb = [Some(FineCell::FLUID); 6];
        nb[1] = Some(FineCell::SOLID);
        let p = fine_pieces(&f, &nb);
        assert_eq!(p.len(), 2);
        let (av, _) = polygon_area(&p[1].verts);
        assert!((dot(&av, &av).sqrt() - 0.3).abs() < 1e-12);
        // two cut cells along x with the steps of their planes: the part of this cell's
        // +x face that is fluid here and solid there, 0.3 - 0.2
        let mut nb = [Some(FineCell::FLUID); 6];
        nb[1] = Some(cut([0.0, 1.0, 0.0], 0.2));
        let p = fine_pieces(&f, &nb);
        assert_eq!(p.len(), 2);
        let (av, _) = polygon_area(&p[1].verts);
        assert!((dot(&av, &av).sqrt() - 0.1).abs() < 1e-12, "{av:?}");
    }

    #[test]
    fn prism_volume() {
        // unit square on z = 0 facing +z, swept back along c = (1, 0, -1): volume 1, split
        // between the cells (-1, 0, 0) and (0, 0, 0) as 1/2 and 1/2
        let verts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let hs = prism(&verts, &[0.0, 0.0, 1.0], &[1.0, 0.0, -1.0]).unwrap();
        let (lo, hi) = prism_cells(&verts, &[1.0, 0.0, -1.0]);
        let mut total = 0.0;
        for x in lo[0]..hi[0] {
            for y in lo[1]..hi[1] {
                for z in lo[2]..hi[2] {
                    let v = prism_in_cube(&hs, &[x as f64, y as f64, z as f64], 1.0);
                    if x == -1 && y == 0 && z == 0 {
                        assert!((v - 0.5).abs() < 1e-12, "{v}");
                    }
                    total += v;
                }
            }
        }
        assert!((total - 1.0).abs() < 1e-12, "{total}");
        // fine cubes of edge 1/2 add up to the same
        let mut fine = 0.0;
        for i in -4..4 {
            for j in 0..2 {
                for k in 0..2 {
                    fine += prism_in_cube(&hs, &[i as f64 * 0.5, j as f64 * 0.5, k as f64 * 0.5], 0.5);
                }
            }
        }
        assert!((fine - 1.0).abs() < 1e-12, "{fine}");
        // an inclined piece: volume A |c . n|
        let f = cut([0.3, -0.5, 0.8], 0.4);
        let p = &fine_pieces(&f, &[Some(FineCell::FLUID); 6])[0];
        let (av, _) = polygon_area(&p.verts);
        let area = dot(&av, &av).sqrt();
        let c = [1.0, -1.0, 0.0];
        let hs = prism(&p.verts, &p.normal, &c).unwrap();
        let (lo, hi) = prism_cells(&p.verts, &c);
        let mut total = 0.0;
        for x in lo[0]..hi[0] {
            for y in lo[1]..hi[1] {
                for z in lo[2]..hi[2] {
                    total += prism_in_cube(&hs, &[x as f64, y as f64, z as f64], 1.0);
                }
            }
        }
        let want = area * dot(&c, &p.normal).abs();
        assert!((total - want).abs() < 1e-12, "{total} vs {want}");
    }
}
