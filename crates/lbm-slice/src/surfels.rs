//! The sections of the wall elements (surfels, `docs/spec/wall.md` 5.2) in the plane of a
//! slice: the pieces of wall of every wall node of the finest level, made again from the
//! surface by the code the run uses, since a slice data file holds only the cells.

use lbm_geom::{GridFrame, Surface, SurfaceOptions, TriMesh, vec3};
use lbm_io::{Plane, plane_section};
use lbm_wall::{AxisKind, WallGeometry};

/// Fine cells per cell edge of the run's wall geometry (`lbm_sim::wall::FINE_CELLS`).
const FINE_CELLS: u32 = 4;

/// Where the layer of cells is cut, in cells from its lower side: the middle of the fine cells
/// just above its own middle. The pieces of wall end on the planes between the fine cells, so
/// a cut there would find some pieces and miss others by the rounding of their corners.
const CUT: f64 = (0.5 * FINE_CELLS as f64 + 0.5) / FINE_CELLS as f64;

/// The lattice of the finest level: cell `i` spans `min + [i, i + 1] dx`, m.
#[derive(Clone, Copy, Debug)]
pub struct Lattice {
    pub min: [f64; 3],
    pub dx: f64,
    /// Cells of the domain along each axis.
    pub cells: [i64; 3],
}

/// Joins segments `[u0, v0, u1, v1]` whose ends lie within `tol` of each other to lines: the
/// points of each in order, the first one again at the end of a closed line. Points on the way
/// between their neighbours (within `tol`) are left out, segments no longer than `tol` too.
pub fn join(segments: &[[f64; 4]], tol: f64) -> Vec<Vec<[f64; 2]>> {
    let near = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) <= tol;
    let mut left: Vec<([f64; 2], [f64; 2])> = segments
        .iter()
        .map(|s| ([s[0], s[1]], [s[2], s[3]]))
        .filter(|&(a, b)| !near(a, b))
        .collect();
    let mut lines = Vec::new();
    while let Some((a, b)) = left.pop() {
        let mut line = std::collections::VecDeque::from([a, b]);
        let mut next = |from: [f64; 2]| {
            let i = left.iter().position(|&(a, b)| near(a, from) || near(b, from))?;
            let (a, b) = left.swap_remove(i);
            Some(if near(a, from) { b } else { a })
        };
        while !near(line[0], line[line.len() - 1]) {
            if let Some(p) = next(line[line.len() - 1]) {
                line.push_back(p);
            } else if let Some(p) = next(line[0]) {
                line.push_front(p);
            } else {
                break;
            }
        }
        let mut out: Vec<[f64; 2]> = Vec::with_capacity(line.len());
        for p in line {
            while let [.., a, b] = out[..] {
                let (d, e) = ([p[0] - a[0], p[1] - a[1]], [b[0] - a[0], b[1] - a[1]]);
                let (l2, along) = (d[0] * d[0] + d[1] * d[1], d[0] * e[0] + d[1] * e[1]);
                if (d[0] * e[1] - d[1] * e[0]).abs() > tol * l2.sqrt() || along < 0.0 || along > l2 {
                    break;
                }
                out.pop();
            }
            out.push(p);
        }
        lines.push(out);
    }
    lines
}

/// The wall elements of the layer of cells that holds `plane`, cut near the middle of that
/// layer ([`CUT`]), within `region` (`[u0, u1, v0, v1]`, m): the section of each as a line of
/// points `[u, v]` in m (more than one line where an element has parts that do not touch).
/// The end of a line is the end of the next element's, so together they close around a body.
pub fn sections(mesh: &TriMesh, lattice: Lattice, plane: Plane, region: [f64; 4]) -> Vec<Vec<[f64; 2]>> {
    let Lattice { min, dx, cells } = lattice;
    let na = plane.axis.index();
    let (ua, va) = plane.axis.in_plane();
    let bounds = mesh.bounding_box();
    let (bmin, bmax) = (
        [bounds.min.x, bounds.min.y, bounds.min.z],
        [bounds.max.x, bounds.max.y, bounds.max.z],
    );

    // a box one layer thick around the part of the bodies in the region; its boundary layers
    // (`AxisKind::Open`) are the neighbours the elements of the layer need
    let cell = |a: usize, x: f64| ((x - min[a]) / dx).floor() as i64;
    let (mut lo, mut n) = ([0i64; 3], [1usize; 3]);
    for a in 0..3 {
        if a == na {
            lo[a] = cell(a, plane.position).min(cells[a] - 1);
            continue;
        }
        let (r0, r1) = if a == ua { (region[0], region[1]) } else { (region[2], region[3]) };
        let (c0, c1) = (cell(a, bmin[a].max(r0)) - 2, cell(a, bmax[a].min(r1)) + 3);
        if c1 <= c0 {
            return Vec::new();
        }
        (lo[a], n[a]) = (c0, (c1 - c0) as usize);
    }
    let corner: [f64; 3] = std::array::from_fn(|a| min[a] + lo[a] as f64 * dx);
    let frame = GridFrame::new(vec3(corner[0], corner[1], corner[2]), dx);
    let axes = [AxisKind::Open; 3];
    let surface = Surface::new(mesh, SurfaceOptions::default());
    let band = WallGeometry::band_around(&surface, &frame, n, axes, 0);
    if band.is_empty() {
        return Vec::new();
    }
    let (_, pieces) = WallGeometry::from_surface_band_pieces(&surface, &frame, FINE_CELLS, n, axes, band, |_| [0.0; 3]);

    let middle = Plane {
        axis: plane.axis,
        position: CUT,
    };
    let mut out = Vec::new();
    for pieces in &pieces {
        let fans = pieces
            .iter()
            .flat_map(|(c, _)| (1..c.len().saturating_sub(1)).map(move |i| [c[0], c[i], c[i + 1]]));
        for line in join(&plane_section(fans, middle), 1e-7) {
            out.push(line.iter().map(|p| [corner[ua] + p[0] * dx, corner[va] + p[1] * dx]).collect());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use lbm_geom::shapes;
    use lbm_io::Axis;

    use super::*;

    const LATTICE: Lattice = Lattice {
        min: [-2.0, -2.0, -1.0],
        dx: 0.0625,
        cells: [64, 64, 32],
    };
    const PLANE: Plane = Plane {
        axis: Axis::Z,
        position: 0.0,
    };
    const ALL: [f64; 4] = [-2.0, 2.0, -2.0, 2.0];

    fn length(lines: &[Vec<[f64; 2]>]) -> f64 {
        lines
            .iter()
            .flat_map(|l| l.windows(2))
            .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
            .sum()
    }

    /// Every end of a line is the end of exactly one other line.
    fn assert_closed(lines: &[Vec<[f64; 2]>]) {
        let ends: Vec<[f64; 2]> = lines.iter().flat_map(|l| [l[0], l[l.len() - 1]]).collect();
        for (i, a) in ends.iter().enumerate() {
            let met = ends
                .iter()
                .enumerate()
                .filter(|&(j, b)| j != i && (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-7 * LATTICE.dx)
                .count();
            assert_eq!(met, 1, "the end {a:?} of line {}", i / 2);
        }
    }

    #[test]
    fn segments_are_joined_to_lines() {
        // a square out of order and with its sides turned, one side in two parts
        let square = [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.4, 1.0],
            [1.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 0.4, 1.0],
        ];
        let lines = join(&square, 1e-9);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0][0], lines[0][lines[0].len() - 1]);
        assert!((length(&lines) - 4.0).abs() < 1e-12);
        assert!(lines[0].len() <= 6, "{lines:?}");
        // two lines that do not touch, one of them with a point of no length
        let two = [
            [0.0, 0.0, 1.0, 0.0],
            [5.0, 5.0, 6.0, 6.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 2.0, 0.0],
        ];
        let mut lines = join(&two, 1e-9);
        lines.sort_by(|a, b| f64::total_cmp(&length(std::slice::from_ref(a)), &length(std::slice::from_ref(b))));
        assert_eq!(lines.iter().map(Vec::len).collect::<Vec<_>>(), [2, 2]);
        assert!((length(&lines[1..]) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn the_sections_of_a_sphere_close_along_its_circle() {
        let r = 1.03;
        let mesh = shapes::icosphere(vec3(0.01, -0.02, 0.0), r, 5);
        let lines = sections(&mesh, LATTICE, PLANE, ALL);
        assert_closed(&lines);
        // the circle where the layer of cells above z = 0 is cut
        let z = CUT * LATTICE.dx;
        let circle = (r * r - z * z).sqrt();
        for p in lines.iter().flatten() {
            let off = (p[0] - 0.01).hypot(p[1] + 0.02) - circle;
            assert!(off.abs() < 0.03 * LATTICE.dx, "{p:?} is {off} m from the circle");
        }
        // the steps between the planes of neighbouring fine cells add a little
        let (got, want) = (length(&lines), std::f64::consts::TAU * circle);
        assert!(got > 0.995 * want && got < 1.03 * want, "{got} for {want}");
    }

    #[test]
    fn the_faces_of_a_box_have_one_element_a_cell() {
        // faces a quarter of a cell inside cells
        let (a, b) = (0.5 + 0.25 * LATTICE.dx, 0.5 - 0.25 * LATTICE.dx);
        let mesh = shapes::cuboid(vec3(-a, -a, -0.8), vec3(b, b, 0.8));
        let lines = sections(&mesh, LATTICE, PLANE, ALL);
        assert_closed(&lines);
        assert!((length(&lines) - 4.0 * (a + b)).abs() < 1e-6, "{}", length(&lines));
        // along the upper face: one straight line a cell, from side to side of the cell
        let upper = |l: &&Vec<[f64; 2]>| l.iter().all(|p| (p[1] - b).abs() < 1e-9);
        let mut starts: Vec<f64> = lines
            .iter()
            .filter(upper)
            .filter(|l| (length(&[l.to_vec()]) - LATTICE.dx).abs() < 1e-9)
            .map(|l| l[0][0].min(l[l.len() - 1][0]))
            .collect();
        starts.sort_by(f64::total_cmp);
        assert_eq!(starts.len(), 15);
        for (i, u) in starts.iter().enumerate() {
            assert!((u - (-0.5 + i as f64 * LATTICE.dx)).abs() < 1e-9, "element {i} starts at {u}");
        }
        // a region keeps the elements near it only, the same ones
        let part = sections(&mesh, LATTICE, PLANE, [-0.1, 0.1, 0.3, 0.7]);
        assert!(!part.is_empty() && part.len() < lines.len() / 4);
        assert!(sections(&mesh, LATTICE, PLANE, [1.0, 1.5, 1.0, 1.5]).is_empty());
    }
}
