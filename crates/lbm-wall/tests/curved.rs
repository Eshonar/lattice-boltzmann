//! The wall model on small spheres (wall.md 5.2): the stress shared by tangential capacity
//! keeps curved walls finite. With the stress shared by area (the earlier 5.2), two of these
//! spheres diverge within ten steps (docs/reports/wall_curved.md).

use lbm_geom::{GridFrame, Surface, SurfaceOptions, shapes, vec3};
use lbm_ref::Params;
use lbm_wall::{AxisKind, Face, Spalding, WallGeometry, WallModelVariant, WallRule, WallSim};

/// Radius and centre offset (from the box centre) of the spheres of the report.
const SPHERES: [(f64, [f64; 3]); 4] = [
    (4.3, [0.137, -0.073, 0.227]),
    (2.7, [0.31, 0.05, -0.17]),
    (3.6, [0.0, 0.5, 0.25]),
    (5.9, [0.41, 0.13, 0.07]),
];

struct Outcome {
    /// Steps run (fewer than asked when the run stopped on a non-finite or runaway value).
    steps: usize,
    u_max: f64,
    drho_max: f64,
    /// Change of the total mass per fluid volume.
    dmass: f64,
    /// x force of the wall at the end.
    fx: f64,
}

/// Largest value, NaN winning (so a NaN anywhere shows).
fn max_nan(it: impl Iterator<Item = f64>) -> f64 {
    it.fold(0.0, |a: f64, v| if v.is_nan() || v > a { v } else { a })
}

/// A sphere of radius `r` in a 16^3 periodic box, body force 1e-5 in x, started impulsively
/// from a sheared equilibrium that crosses the sphere.
fn sphere(var: WallModelVariant, steps: usize, r: f64, off: [f64; 3]) -> Outcome {
    let n = 16usize;
    let c = 0.5 * n as f64;
    let mesh = shapes::icosphere(vec3(c + off[0], c + off[1], c + off[2]), r, 4);
    let surface = Surface::new(&mesh, SurfaceOptions::default());
    let frame = GridFrame::new(vec3(0.0, 0.0, 0.0), 1.0);
    let geo = WallGeometry::from_surface(&surface, &frame, 1, [n, n, n], [AxisKind::Periodic; 3], |_| {
        [0.0; 3]
    });
    let nn = geo.nodes.len();
    let volume: f64 = geo.nodes.iter().filter(|nd| !nd.ghost).map(|nd| nd.volume).sum();
    let rule = WallRule::WallModel { law: Spalding::default(), y_min: 0.75 };
    let mut sim = WallSim::new(geo, Params::new(0.01, 0.6), [[Face::Periodic; 2]; 3], rule);
    sim.set_wall_model_variant(var);
    sim.set_force(lbm_core::force::Force::uniform([1e-5, 0.0, 0.0]));
    let tau = std::f64::consts::TAU;
    let nf = n as f64;
    sim.set_equilibrium(|x| {
        let (sx, sy, sz) = ((tau * x[0] / nf).sin(), (tau * x[1] / nf).sin(), (tau * x[2] / nf).cos());
        (1e-3 * sx * sy, [0.04 + 0.01 * sy, 0.015 * sx + 0.005 * sz, 0.008 * sx * sy])
    });
    // The totals are of the deviation f - w, so the mass change is their difference.
    let m0 = sim.totals().0;
    let mut out = Outcome { steps: 0, u_max: 0.0, drho_max: 0.0, dmass: 0.0, fx: 0.0 };
    for step in 1..=steps {
        sim.step();
        out.steps = step;
        if step % 8 == 0 || step == steps {
            let mac = sim.macroscopic();
            out.u_max = max_nan((0..nn).map(|b| {
                (mac[b][1] * mac[b][1] + mac[b][2] * mac[b][2] + mac[b][3] * mac[b][3]).sqrt()
            }));
            out.drho_max = max_nan((0..nn).map(|b| mac[b][0].abs()));
            if !out.u_max.is_finite() || out.u_max > 1.0 {
                break;
            }
        }
    }
    out.dmass = (sim.totals().0 - m0).hi() / volume;
    out.fx = sim.wall_exchange()[0];
    out
}

#[test]
fn wall_model_on_spheres_stays_finite() {
    let steps = 512;
    let mut bad = Vec::new();
    for (r, off) in SPHERES {
        let o = sphere(WallModelVariant::SPEC, steps, r, off);
        println!(
            "r {r}, offset {off:?}: {} steps, max |u| {:.3e}, max |drho| {:.3e}, mass {:+.1e}, Fx {:.4e}",
            o.steps, o.u_max, o.drho_max, o.dmass, o.fx
        );
        let ok = o.steps == steps && o.u_max < 0.1 && o.drho_max < 0.02 && o.dmass.abs() < 1e-12;
        if !ok {
            bad.push(r);
        }
    }
    assert!(bad.is_empty(), "spheres of radius {bad:?} went wrong");
}

/// The comparison of the report: the stress shared by area (earlier 5.2), by capacity
/// (5.2 now) and by capacity with the mass flux of the seen velocity only (an experiment).
#[test]
#[ignore = "about a minute at the default 4096 steps (LBM_STEPS)"]
fn sphere_stress_sharing_compared() {
    let s = WallModelVariant::SPEC;
    let steps: usize = std::env::var("LBM_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
    let variants = [
        ("stress by area (earlier 5.2)", WallModelVariant { phi_capacity: false, ..s }),
        ("stress by capacity (5.2)", s),
        ("stress by capacity, seen X", WallModelVariant { x_seen: true, ..s }),
    ];
    for (r, off) in SPHERES {
        println!("r {r}, offset {off:?}");
        for (label, var) in variants {
            let o = sphere(var, steps, r, off);
            println!(
                "    {label:<30} {:>5} steps  max |u| {:.3e}  max |drho| {:.3e}  mass {:+.1e}  Fx {:.4e}",
                o.steps, o.u_max, o.drho_max, o.dmass, o.fx
            );
        }
    }
}
