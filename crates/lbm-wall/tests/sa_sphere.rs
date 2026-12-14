//! The Spalart-Allmaras model at strongly curved walls (`docs/spec/turbulence.md` 4.3): spheres
//! of a radius of a few cells in a uniform stream that starts at once, `nu~` at its free
//! stream. The plane of the wall piece beside a full node lies much nearer than the wall
//! there, and a curve through the node's own value at that distance fed the value back many
//! times larger (1112 times the free stream after six steps on the sphere of three cells).
//! With the model's length at the true wall distance and the bounded curve `nu~` stays near
//! its free stream. The same start around bodies with sharp edges and thin ends (a small wing
//! with a sharp trailing edge and capped tips, a thin box turned off the grid) leaves `nu~`
//! bounded too.

use lbm_comp::CompParams as RefParams;
use lbm_geom::{GridFrame, Surface, SurfaceOptions, Transform, TriMesh, shapes, vec3};
use lbm_wall::{
    AxisKind, CompWallSim, Face, SaOuter, SaWallNodes, SpalartAllmaras, Spalding, WallGeometry,
    WallModelVariant, WallRule, WallSim,
};

/// Viscosity, speed and temperature of the run of `lbm-sim/tests/comp_pool_sa.rs` at its
/// wall level (lattice units).
const NU: f64 = 9.5372e-4;
const U: f64 = 0.0894;
const THETA: f64 = 0.55;
/// `nu~ / nu` of the free stream.
const FAR: f64 = 3.0;
const CENTRE: [f64; 3] = [12.8, 11.2, 12.0];

/// The compressible reference stepper around a sphere of `radius` cells with the model
/// (no shielding, the solved wall condition) at the true distance to the surface.
fn sphere(radius: f64) -> CompWallSim {
    around(
        shapes::icosphere(vec3(CENTRE[0], CENTRE[1], CENTRE[2]), radius, 4),
        [28, 24, 24],
    )
}

/// The stepper around the body `mesh` in a periodic box of `n` cells, the stream along +x.
fn around(mesh: TriMesh, n: [usize; 3]) -> CompWallSim {
    let surface = std::sync::Arc::new(Surface::new(&mesh, SurfaceOptions::default()));
    let frame = GridFrame::new(vec3(0.0, 0.0, 0.0), 1.0);
    let geo = WallGeometry::from_surface(&surface, &frame, 4, n, [AxisKind::Periodic; 3], |_| {
        [0.0; 3]
    });
    let mut par = RefParams::air(NU, 0.6);
    par.base.c_wale = 0.0;
    let rule = WallRule::WallModel {
        law: Spalding::default(),
        y_min: 0.75,
    };
    let mut sim = WallSim::new(geo, par.base, [[Face::Periodic; 2]; 3], rule);
    sim.set_wall_model_variant(WallModelVariant::SURFEL);
    sim.set_spalart_allmaras(Some(SpalartAllmaras {
        distance: Box::new(move |x: [f64; 3]| surface.distance(vec3(x[0], x[1], x[2])).abs()),
        free_stream: FAR,
        outer: SaOuter::Rans,
        wall_nodes: SaWallNodes::Solved { model_eddy: false },
    }));
    let mut comp = CompWallSim::new(sim, par);
    comp.set_state(|_| (1.0, [U, 0.0, 0.0], THETA));
    comp
}

/// Largest and smallest `nu~ / (FAR nu)` over the nodes that are no boundary nodes, and the
/// values that are not finite.
fn spread(comp: &CompWallSim) -> (f64, f64, usize) {
    let s = comp.wall_sim();
    let (class, nt) = (s.sa_node_classes(), s.nu_tilde());
    let far = FAR * NU;
    let (mut lo, mut hi, mut bad) = (f64::INFINITY, f64::NEG_INFINITY, 0);
    for b in 0..nt.len() {
        if class[b] == 0 {
            continue;
        }
        if !nt[b].is_finite() {
            bad += 1;
            continue;
        }
        lo = lo.min(nt[b] / far);
        hi = hi.max(nt[b] / far);
    }
    (lo, hi, bad)
}

/// A full node that sees the wall has the true wall distance as the model's length, which is
/// half a cell or more, whatever the plane of the wall piece beside it says.
#[test]
fn the_length_of_a_full_node_is_the_true_wall_distance() {
    for radius in [2.2, 3.0, 6.0] {
        let comp = sphere(radius);
        let s = comp.wall_sim();
        let (g, class, d, w) = (
            s.geometry(),
            s.sa_node_classes(),
            s.sa_distances(),
            s.node_walls(),
        );
        let (mut near, mut least, mut least_plane, mut worst) =
            (0usize, f64::INFINITY, f64::INFINITY, 0.0f64);
        for b in 0..class.len() {
            // the class of a full node that sees the wall and has a cell that is not full
            // around it
            if class[b] != 5 {
                continue;
            }
            assert_eq!(
                g.nodes[b].volume, 1.0,
                "radius {radius}: node {b} of the class of full nodes"
            );
            let p = g.nodes[b].centroid;
            let r = (0..3)
                .map(|a| (p[a] - CENTRE[a]).powi(2))
                .sum::<f64>()
                .sqrt();
            near += 1;
            least = least.min(d[b]);
            least_plane = least_plane.min(w[b].distance);
            // the surface is a mesh of triangles inside the sphere: a little farther than the sphere
            worst = worst.max((d[b] - (r - radius)).abs());
        }
        println!(
            "radius {radius}: {near} full nodes see the wall, length {least:.4} or more (the plane of the wall piece beside them: {least_plane:.4} or more), {worst:.1e} from the distance to the sphere"
        );
        assert!(
            near > 100,
            "radius {radius}: {near} full nodes that see the wall"
        );
        assert!(least >= 0.5 - 1e-6, "radius {radius}: a length of {least}");
        assert!(
            worst < 0.02,
            "radius {radius}: lengths {worst} from the distance to the sphere"
        );
        // what the test is for: on the sphere of three cells the plane lies much nearer
        if radius == 3.0 {
            assert!(
                least_plane < 0.25,
                "radius {radius}: the nearest plane at {least_plane}"
            );
        }
    }
}

/// `nu~` stays near its free stream through 300 steps of the impulsive start, on spheres of
/// 2.2, 3 and 6 cells.
#[test]
fn nu_tilde_stays_bounded_on_small_spheres() {
    for radius in [2.2, 3.0, 6.0] {
        let mut comp = sphere(radius);
        let mut top = 0.0f64;
        for step in 1..=300 {
            comp.step();
            if step <= 8 || step % 50 == 0 {
                let (lo, hi, bad) = spread(&comp);
                assert_eq!(
                    bad, 0,
                    "radius {radius}, step {step}: values that are not finite"
                );
                assert!(
                    lo >= 0.0 && hi < 4.0,
                    "radius {radius}, step {step}: nu~ / free stream in {lo:e}..{hi:e}"
                );
                top = top.max(hi);
            }
        }
        let (lo, hi, _) = spread(&comp);
        println!(
            "radius {radius}: nu~ / free stream at most {top:.3} in 300 steps, {lo:.2e}..{hi:.3} at the end"
        );
    }
}

/// The curve of a node that sees the wall (4.1): the wall law's line and the node's
/// difference from it, which goes to zero at the wall as `(y / y0)^2` and is carried as it is
/// beyond the node and beyond its mirror point behind the wall, however small `y0` is.
#[test]
fn the_wall_curve_carries_the_difference_beyond_the_node() {
    use lbm_wall::sa::wall_curve;
    let (k, x0) = (0.004, 0.01);
    let y0 = 0.5;
    let diff = x0 - k * y0;
    // through the wall and the node
    assert_eq!(wall_curve(k, 0.0, y0, x0), 0.0);
    assert!((wall_curve(k, y0, y0, x0) - x0).abs() < 1e-17);
    // between the mirror point and the node: the quadratic
    for y in [-0.5, -0.25, 0.1, 0.3, 0.5] {
        let q = y / y0;
        assert!(
            (wall_curve(k, y, y0, x0) - (k * y + diff * q * q)).abs() < 1e-17,
            "y = {y}"
        );
    }
    // beyond: the difference as it is
    for y0 in [0.5, 0.1, 1e-3, 1e-9] {
        let diff = x0 - k * y0;
        for y in [0.6, 1.0, 2.5, -0.7, -1.2, -3.0] {
            let v = wall_curve(k, y, y0, x0);
            assert!(
                (v - (k * y + diff)).abs() < 1e-15,
                "y = {y}, y0 = {y0}: {v}"
            );
        }
    }
    // no distance: the wall law alone
    assert_eq!(wall_curve(k, 0.7, 0.0, x0), k * 0.7);
}

/// The body `mesh` turned about z by `about_z` and then about x by `about_x` (degrees), then
/// moved by `to`.
fn placed(mut mesh: TriMesh, about_z: f64, about_x: f64, to: [f64; 3]) -> TriMesh {
    let turn = Transform::from_axis_angle(vec3(0.0, 0.0, 1.0), about_z.to_radians())
        .then(&Transform::from_axis_angle(
            vec3(1.0, 0.0, 0.0),
            about_x.to_radians(),
        ))
        .then(&Transform::from_translation(vec3(to[0], to[1], to[2])));
    mesh.transform(&turn);
    mesh
}

/// Sharp edges, corners and ends thinner than a cell: a wing of 26 cells of chord and 10 of
/// span with a sharp trailing edge and flat tips at 6 degrees to the stream, and a box of
/// 14 x 2.6 x 9 cells turned off the grid. `nu~` stays finite and bounded through 300 steps
/// of the impulsive start. The cells that hold the end of the trailing edge count as full
/// (the edge is thinner there than the cells the geometry is cut on), so their length, the
/// true distance, is below half a cell: 0.39 here.
#[test]
fn nu_tilde_stays_bounded_at_sharp_edges() {
    let wing = || {
        let section = shapes::Naca4::parse("0012").expect("section");
        placed(
            shapes::naca4_wing(section, 26.0, 10.0, 48, 4),
            -6.0,
            0.0,
            [8.3, 11.4, 5.2],
        )
    };
    let slab = || {
        let half = [7.0, 1.3, 4.5];
        let m = shapes::cuboid(
            vec3(-half[0], -half[1], -half[2]),
            vec3(half[0], half[1], half[2]),
        );
        placed(m, -20.0, 10.0, [20.3, 10.2, 10.6])
    };
    let bodies: [(&str, TriMesh); 2] = [("wing", wing()), ("thin box", slab())];
    for (name, mesh) in bodies {
        let mut comp = around(mesh, [44, 20, 20]);
        {
            let s = comp.wall_sim();
            let (class, d, w) = (s.sa_node_classes(), s.sa_distances(), s.node_walls());
            let mut count = [0usize; 6];
            let (mut least, mut least_plane) = (f64::INFINITY, f64::INFINITY);
            for b in 0..class.len() {
                count[class[b] as usize] += 1;
                if class[b] == 5 {
                    least = least.min(d[b]);
                    least_plane = least_plane.min(w[b].distance);
                }
            }
            println!(
                "{name}: nodes by class {count:?}; full nodes that see the wall: length {least:.4} or more (the plane of the wall piece beside them: {least_plane:.4} or more)"
            );
            // The geometry is cut on cells of a quarter: it misses the end of an edge thinner
            // than that, and the cell there counts as full though the surface is inside it.
            let inside = (0..class.len())
                .filter(|&b| class[b] == 5 && d[b] < 0.5)
                .count();
            println!(
                "{name}: {inside} full nodes that see the wall have the surface nearer than half a cell"
            );
            assert!(least > 0.25, "{name}: a length of {least}");
            assert!(
                count[1] > 100 && count[5] > 100,
                "{name}: classes {count:?}"
            );
        }
        let mut top = 0.0f64;
        for step in 1..=300 {
            comp.step();
            if step <= 8 || step % 25 == 0 {
                let (lo, hi, bad) = spread(&comp);
                assert_eq!(bad, 0, "{name}, step {step}: values that are not finite");
                assert!(
                    lo >= 0.0 && hi < 20.0,
                    "{name}, step {step}: nu~ / free stream in {lo:e}..{hi:e}"
                );
                top = top.max(hi);
                if step % 100 == 0 || step == 8 {
                    println!("{name}, step {step}: nu~ / free stream {lo:.2e}..{hi:.3}");
                }
            }
        }
        println!("{name}: nu~ / free stream at most {top:.3} in 300 steps");
    }
}
