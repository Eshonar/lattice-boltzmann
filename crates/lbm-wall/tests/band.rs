//! The geometry of a band of cells around the bodies (`WallGeometry::from_surface_band`): with
//! every cell of the box it is the box's geometry bit for bit, and a band of reach 3 gives every
//! node within it the nodes, links, collected volumes and wall elements of the box, and the
//! compressible kernel table of the box.

mod common;

use common::prism;
use lbm_core::Q;
use lbm_geom::{GridFrame, Surface, SurfaceOptions, TriMesh, shapes, vec3};
use lbm_comp::CompParams as RefParams;
use lbm_wall::sim::comp::CompKernelTable;
use lbm_wall::{
    AxisKind, CompWallSim, Face, KernelTable, SaOuter, SaWallNodes, SpalartAllmaras, Spalding, WallGeometry, WallRule,
    WallSim,
};

const OPEN: [AxisKind; 3] = [AxisKind::Open; 3];
const P3: [AxisKind; 3] = [AxisKind::Periodic; 3];
const PZ: [AxisKind; 3] = [AxisKind::Open, AxisKind::Open, AxisKind::Periodic];

fn frame() -> GridFrame {
    GridFrame::new(vec3(0.0, 0.0, 0.0), 1.0)
}

fn box_and_band(mesh: &TriMesh, n: [usize; 3], axes: [AxisKind; 3], s: u32, band: Option<u32>) -> (WallGeometry, WallGeometry) {
    let surface = Surface::new(mesh, SurfaceOptions::default());
    let u = |x: [f64; 3]| [0.01 * x[1], -0.02 * x[0], 0.003];
    let dense = WallGeometry::from_surface(&surface, &frame(), s, n, axes, u);
    let cells = match band {
        Some(reach) => WallGeometry::band_around(&surface, &frame(), n, axes, reach),
        None => {
            let (lo, hi) = WallGeometry::cell_range(n, axes);
            (0..(0..3).map(|a| (hi[a] - lo[a]) as u64).product()).collect()
        }
    };
    let sparse = WallGeometry::from_surface_band(&surface, &frame(), s, n, axes, cells, u);
    (dense, sparse)
}

/// Debug text: equal text is equal bits for the floats.
fn t<T: std::fmt::Debug>(v: &T) -> String {
    format!("{v:?}")
}

fn assert_same(a: &WallGeometry, b: &WallGeometry, what: &str) {
    assert_eq!(a.nodes.len(), b.nodes.len(), "{what}: nodes");
    assert_eq!(t(&a.nodes), t(&b.nodes), "{what}: nodes");
    assert_eq!(t(&a.cell_nodes), t(&b.cell_nodes), "{what}: cell nodes");
    assert_eq!(t(&a.cell_u_wall), t(&b.cell_u_wall), "{what}: cell wall velocity");
    assert_eq!(t(&a.collected), t(&b.collected), "{what}: collected");
    assert_eq!(a.split_cells, b.split_cells, "{what}: split cells");
    for x in 0..a.nodes.len() {
        for q in 0..Q {
            assert_eq!(t(&a.out_links(x, q)), t(&b.out_links(x, q)), "{what}: out-links of node {x} along {q}");
            assert_eq!(t(&a.in_links(x, q)), t(&b.in_links(x, q)), "{what}: in-links of node {x} along {q}");
        }
        assert_eq!(
            t(&a.node_surfel_entries(x).collect::<Vec<_>>()),
            t(&b.node_surfel_entries(x).collect::<Vec<_>>()),
            "{what}: node {x} surfel entries"
        );
    }
    assert_eq!(t(&a.surfels), t(&b.surfels), "{what}: surfels");
    assert_eq!(t(&a.surfel_of), t(&b.surfel_of), "{what}: surfel of");
    assert_eq!(t(&a.surfel_raw()), t(&b.surfel_raw()), "{what}: raw overlaps");
    assert_eq!(t(&a.all_surfel_entries()), t(&b.all_surfel_entries()), "{what}: scaled overlaps");
    assert_eq!(a.surfel_uncovered.to_bits(), b.surfel_uncovered.to_bits(), "{what}: uncovered");
    assert_eq!(a.surfel_bounced.to_bits(), b.surfel_bounced.to_bits(), "{what}: bounced");
}

/// The node of `geo` as its cell (wrapped) and its index among the nodes of the cell.
fn key(geo: &WallGeometry, x: usize) -> ([i64; 3], usize) {
    let c = geo.nodes[x].cell;
    let w: [i64; 3] = std::array::from_fn(|a| match geo.axes[a] {
        AxisKind::Periodic => c[a].rem_euclid(geo.n[a] as i64),
        AxisKind::Open => c[a],
    });
    (w, x - geo.nodes_of(c).start)
}

fn node_of(geo: &WallGeometry, k: ([i64; 3], usize)) -> usize {
    let r = geo.nodes_of(k.0);
    assert!(k.1 < r.len(), "cell {:?} has no node {}", k.0, k.1);
    r.start + k.1
}

/// Every non-ghost node of the band against the box's node in the same place.
fn assert_band_matches(dense: &WallGeometry, band: &WallGeometry, what: &str) -> usize {
    let mut checked = 0;
    let links = |g: &WallGeometry, l: &[lbm_wall::Link]| -> Vec<(([i64; 3], usize), u64)> {
        l.iter().map(|l| (key(g, l.node as usize), l.volume.to_bits())).collect()
    };
    for b in 0..band.nodes.len() {
        let nb = &band.nodes[b];
        if nb.ghost {
            continue;
        }
        let d = node_of(dense, key(band, b));
        let nd = dense.nodes[d];
        assert_eq!(t(&nb), t(&nd), "{what}: node {:?}", nb.cell);
        assert_eq!(t(&band.collected[b]), t(&dense.collected[d]), "{what}: collected at {:?}", nb.cell);
        for q in 0..Q {
            assert_eq!(links(band, band.out_links(b, q)), links(dense, dense.out_links(d, q)), "{what}: out-links at {:?} along {q}", nb.cell);
            assert_eq!(links(band, band.in_links(b, q)), links(dense, dense.in_links(d, q)), "{what}: in-links at {:?} along {q}", nb.cell);
        }
        let surf = |g: &WallGeometry, x: usize| -> Vec<(([i64; 3], usize), u8, u64)> {
            g.node_surfel_entries(x)
                .map(|e| (key(g, g.surfels[e.surfel as usize].node as usize), e.p, e.volume.to_bits()))
                .collect()
        };
        assert_eq!(surf(band, b), surf(dense, d), "{what}: surfel entries of {:?}", nb.cell);
        let (sb, sd) = (band.surfel_of[b], dense.surfel_of[d]);
        assert_eq!(sb == u32::MAX, sd == u32::MAX, "{what}: surfel at {:?}", nb.cell);
        if sb != u32::MAX {
            let (eb, ed) = (band.surfel_entries(sb as usize), dense.surfel_entries(sd as usize));
            let m = |g: &WallGeometry, e: &[lbm_wall::SurfelEntry]| -> Vec<(u8, ([i64; 3], usize), u64)> {
                e.iter().map(|e| (e.p, key(g, e.node as usize), e.volume.to_bits())).collect()
            };
            assert_eq!(m(band, eb), m(dense, ed), "{what}: overlaps of the surfel at {:?}", nb.cell);
            let (fb, fd) = (band.surfels[sb as usize], dense.surfels[sd as usize]);
            assert_eq!(t(&(fb.area, fb.piece_area, fb.normal, fb.centroid)), t(&(fd.area, fd.piece_area, fd.normal, fd.centroid)));
        }
        checked += 1;
    }
    checked
}

fn sphere() -> TriMesh {
    shapes::icosphere(vec3(11.3, 12.1, 10.7), 6.3, 4)
}

fn wedge() -> TriMesh {
    let (tip, len, yc) = (40.0, 30.0, 16.3);
    let h = len * 6f64.to_radians().tan();
    prism(&[(tip - len, yc - h), (tip, yc), (tip - len, yc + h)], -2.0, 3.0)
}

fn airfoil_like() -> TriMesh {
    // a thin, cambered section spanning the periodic z axis
    let mut poly = Vec::new();
    for i in 0..=24 {
        let x = 4.0 + 20.0 * f64::from(i) / 24.0;
        poly.push((x, 10.0 + 1.5 * ((x - 4.0) / 20.0 * std::f64::consts::PI).sin() - 0.3));
    }
    for i in (0..=24).rev() {
        let x = 4.0 + 20.0 * f64::from(i) / 24.0;
        let th = 2.2 * ((x - 4.0) / 20.0).sqrt() * (1.0 - (x - 4.0) / 20.0);
        poly.push((x, 10.0 + 1.5 * ((x - 4.0) / 20.0 * std::f64::consts::PI).sin() + th));
    }
    poly.dedup();
    prism(&poly, -3.0, 11.0)
}

#[test]
fn a_band_of_every_cell_is_the_box() {
    for (mesh, n, axes, s, what) in [
        (sphere(), [24usize, 24, 22], OPEN, 4u32, "sphere, open box, s = 4"),
        (sphere(), [24, 24, 22], OPEN, 2, "sphere, open box, s = 2"),
        (wedge(), [64, 32, 1], P3, 4, "wedge, periodic box one cell thick"),
        (airfoil_like(), [30, 20, 8], PZ, 4, "thin section, periodic z"),
    ] {
        let (dense, band) = box_and_band(&mesh, n, axes, s, None);
        assert!(band.band().is_some());
        assert_same(&dense, &band, what);
        println!("{what}: {} nodes, {} split cells, {} surfels: same bits", dense.nodes.len(), dense.split_cells, dense.surfels.len());
    }
}

#[test]
fn a_band_of_reach_three_gives_the_box_near_the_wall() {
    for (mesh, n, axes, what) in [
        (sphere(), [24usize, 24, 22], OPEN, "sphere, open box"),
        (airfoil_like(), [30, 20, 8], PZ, "thin section, periodic z"),
    ] {
        let (dense, band) = box_and_band(&mesh, n, axes, 4, Some(3));
        let ghosts = band.nodes.iter().filter(|x| x.ghost).count();
        let checked = assert_band_matches(&dense, &band, what);
        assert!(checked > 0 && ghosts > 0);
        // every node of the box near a wall is in the band
        let walls = dense.nodes.iter().filter(|x| x.wall_area > 0.0 || x.cut).count();
        let band_walls = band.nodes.iter().filter(|x| !x.ghost && (x.wall_area > 0.0 || x.cut)).count();
        assert_eq!(walls, band_walls, "{what}: wall nodes");
        println!(
            "{what}: box {} nodes, band {} nodes ({ghosts} ghosts), {checked} checked, {walls} wall nodes",
            dense.nodes.len(),
            band.nodes.len()
        );
    }
}

/// What [`comp_table`] gives: the kernel table, the compressible one, and the cells and slots
/// of the table nodes and of the ring cells.
type CompTable = (KernelTable, CompKernelTable, Vec<([i64; 3], usize)>, Vec<([i64; 3], usize)>);

/// The compressible kernel table (wall model) of `geo` on the slots of its extended box, and the
/// cells of its table nodes and ring cells; the arrays indexed by the geometry's nodes are
/// left empty.
fn comp_table(geo: WallGeometry) -> CompTable {
    comp_table_with(geo, None)
}

/// [`comp_table`], with the Spalart-Allmaras model (no shielding, the solved wall condition) at
/// the distance to the body `sa` when given.
fn comp_table_with(
    geo: WallGeometry,
    sa: Option<&TriMesh>,
) -> CompTable {
    let (n, axes) = (geo.n, geo.axes);
    let faces = axes.map(|k| match k {
        AxisKind::Periodic => [Face::Periodic; 2],
        AxisKind::Open => [Face::Outflow; 2],
    });
    let par = RefParams::air(0.02, 0.6);
    let rule = WallRule::WallModel {
        law: Spalding::default(),
        y_min: 0.75,
    };
    let mut sim = WallSim::new(geo, par.base, faces, rule);
    if let Some(mesh) = sa {
        let surface = Surface::new(mesh, SurfaceOptions::default());
        let dist = move |x: [f64; 3]| surface.distance(vec3(x[0], x[1], x[2])).abs().max(0.25);
        sim.set_spalart_allmaras(Some(SpalartAllmaras {
            distance: Box::new(dist),
            free_stream: 3.0,
            outer: SaOuter::Rans,
            wall_nodes: SaWallNodes::Solved { model_eddy: false },
        }));
    }
    let comp = CompWallSim::new(sim, par);
    let (lo, hi) = WallGeometry::cell_range(n, axes);
    let ext = [0, 1, 2].map(|a| hi[a] - lo[a]);
    let (mut t, mut c) = comp
        .kernel_table(|c| {
            let w: [i64; 3] = std::array::from_fn(|a| match axes[a] {
                AxisKind::Periodic => c[a].rem_euclid(n[a] as i64),
                AxisKind::Open => c[a],
            });
            ((w[2] - lo[2]) * ext[1] + (w[1] - lo[1])) * ext[0] + (w[0] - lo[0])
        })
        .expect("kernel table");
    let g = comp.wall_sim().geometry();
    let nodes = t.node.iter().map(|&b| key(g, b as usize)).collect();
    let rings = c.ring_node.iter().map(|&b| key(g, b as usize)).collect();
    t.node.clear();
    t.table_of.clear();
    t.storage.clear();
    c.ring_node.clear();
    (t, c, nodes, rings)
}

/// The kernel table of a band of reach 3 is the table of the box: the same table nodes and ring
/// cells in the same order, every array bit for bit. (The ghost nodes of the band are regular
/// cells of the level, as the boundary layer of a part box.)
#[test]
fn the_kernel_table_of_a_band_is_the_table_of_the_box() {
    for (mesh, n, axes, what) in [
        (sphere(), [24usize, 24, 22], OPEN, "sphere, open box"),
        (airfoil_like(), [30, 20, 8], PZ, "thin section, periodic z"),
    ] {
        let (dense, band) = box_and_band(&mesh, n, axes, 4, Some(3));
        let (mut dt, mut dc, dn, dr) = comp_table(dense);
        let (mut bt, mut bc, bn, br) = comp_table(band);
        // the buffers' length follows the largest slot the table looks at (the box's boundary
        // layer, the band's ghosts); the run gives its own: the words past the band's are empty
        for c in [&mut dc, &mut bc] {
            while c.mask.last() == Some(&0) {
                c.mask.pop();
            }
        }
        assert!(bt.n_patches <= dt.n_patches, "{what}: the band's buffers");
        bt.n_patches = 0;
        dt.n_patches = 0;
        assert_eq!(dn, bn, "{what}: table nodes");
        assert_eq!(dr, br, "{what}: ring cells");
        // field by field, the first difference of each
        macro_rules! same {
            ($a:expr, $b:expr, $($f:ident),*) => {{
                let mut bad = Vec::new();
                $(
                    if t(&$a.$f) != t(&$b.$f) {
                        let (x, y) = (&$a.$f, &$b.$f);
                        let k = (0..x.len().min(y.len())).find(|&i| t(&x[i]) != t(&y[i]));
                        bad.push(format!("{} (lengths {} and {}, first at {:?}: {:?} / {:?})", stringify!($f), x.len(), y.len(), k, k.map(|i| t(&x[i])), k.map(|i| t(&y[i]))));
                    }
                )*
                bad
            }};
        }
        let mut bad = same!(dt, bt, node_slot, kind, volume, in_case, in_start, in_node, in_w, refl_w, col_start, col_dir, col_vol, col_uw, uw_node, uw, geom, frame, cap_inv, wall_y, area, sample_ref, sample_y, grad_ref, grad_wall, mass_g, mass_vbar, adj_start, adj_node, adj_h, out_slot, sf_owner, sf_normal, sf_area, sf_start, sf_node, sf_dir, sf_vol, nd_start, nd_surfel, nd_dir, nd_vol, node_surfel);
        bad.extend(same!(dc, bc, ring_slot, ring_cell, ring_face, mf_keep, mf_excl, lk_a, lk_b, lk_q, lk_o, lk_bh_start, lk_bh_ref, lk_bh_w, lk_ah_start, lk_ah_ref, lk_ah_w, mx_start, mx_node, sf_slot, eg_start, eg_item, mask));
        assert!(bad.is_empty(), "{what}: {}", bad.join("
"));
        assert_eq!(t(&dt), t(&bt), "{what}: table");
        assert_eq!(t(&dc), t(&bc), "{what}: compressible table");
        println!("{what}: {} table nodes, {} ring cells: the same table", dn.len(), dr.len());
    }
}

/// With the Spalart-Allmaras model (`docs/spec/turbulence.md` 9.4) the table of a band carries
/// the classes, wall distances and full cells of the box's table. The stencil of a ring cell at
/// the edge of the band leaves the band, and the cells it misses there are full cells of the
/// level. The periodic box holds every cell, so its classes are the stepper's own: the band's
/// rule for the cells outside is compared with them.
#[test]
fn the_kernel_table_of_a_band_carries_the_model_of_the_box() {
    for (mesh, n, axes, what) in [
        (sphere(), [24usize, 24, 22], OPEN, "sphere, open box"),
        (sphere(), [24, 24, 22], P3, "sphere, periodic box"),
        (airfoil_like(), [30, 20, 8], PZ, "thin section, periodic z"),
    ] {
        let (dense, band) = box_and_band(&mesh, n, axes, 4, Some(3));
        let whole = !dense.nodes.iter().any(|x| x.ghost);
        assert!(band.nodes.iter().any(|x| x.ghost), "{what}: a band without boundary nodes");
        let (_, dc, dn, dr) = comp_table_with(dense, Some(&mesh));
        let (_, bc, bn, br) = comp_table_with(band, Some(&mesh));
        assert!(dc.sa && bc.sa, "{what}: a table without the model");
        assert_eq!(dn, bn, "{what}: table nodes");
        assert_eq!(dr, br, "{what}: ring cells");
        let first = |a: &[String], b: &[String]| (0..a.len().min(b.len())).find(|&i| a[i] != b[i]);
        let text = |v: &dyn Fn(usize) -> String, len: usize| (0..len).map(v).collect::<Vec<String>>();
        for (name, a, b, cells) in [
            ("class of table node", text(&|i| t(&dc.sa_class[i]), dc.sa_class.len()), text(&|i| t(&bc.sa_class[i]), bc.sa_class.len()), &dn),
            ("wall distance of table node", text(&|i| t(&dc.sa_dist[i]), dc.sa_dist.len()), text(&|i| t(&bc.sa_dist[i]), bc.sa_dist.len()), &dn),
            ("full cells around table node", text(&|i| t(&dc.sa_full[i]), dc.sa_full.len()), text(&|i| t(&bc.sa_full[i]), bc.sa_full.len()), &dn),
            ("class of ring cell", text(&|i| t(&dc.sa_ring[i]), dc.sa_ring.len()), text(&|i| t(&bc.sa_ring[i]), bc.sa_ring.len()), &dr),
        ] {
            assert_eq!((a.len(), b.len()), (cells.len(), cells.len()), "{what}: {name}: lengths");
            if let Some(i) = first(&a, &b) {
                panic!("{what}: {name} at {:?}: box {} band {}", cells[i], a[i], b[i]);
            }
        }
        let (mut classes, mut ring) = ([0usize; 6], [0usize; 6]);
        for &c in &dc.sa_class {
            classes[c as usize] += 1;
        }
        for &c in &dc.sa_ring {
            ring[c as usize] += 1;
        }
        // the comparison is not empty: the nodes of the wall condition and the near ones, and
        // ring cells with a step of their own (which of the classes a shape has is the
        // shape's: the sphere has no upwind table node)
        assert!(classes[0] + classes[1] > 0 && classes[5] > 0, "{what}: table nodes by class {classes:?}, ring cells {ring:?}");
        assert!(ring[2] + ring[3] + ring[4] > 0, "{what}: ring cells by class {ring:?}");
        println!(
            "{what}{}: table nodes by class (given, curve, cubic, quadratic, upwind, near) {classes:?}, ring cells (cubic, \
             quadratic, upwind) {:?}: the band's table has the model of the box",
            if whole { " (the box's classes are the stepper's own)" } else { "" },
            &ring[2..5]
        );
    }
}
