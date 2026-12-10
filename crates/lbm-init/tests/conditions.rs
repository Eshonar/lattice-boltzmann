//! A source computed at one condition starts a target at another
//! (`docs/DESIGN.md` section 4.10): other units, size, orientation, reference velocity
//! and frame of reference.

mod common;

use std::f64::consts::FRAC_PI_2;

use common::Rng;
use lbm_core::FLAG_FLUID;
use lbm_init::conditions::rotation_about;
use lbm_init::{
    Column, Conditions, FieldMap, InitOptions, InterpOptions, Model, PointCloud, Target, initialize,
};

/// Source: potential flow at 10 m/s along +x around a cylinder of radius 50 mm along z,
/// coordinates in millimetres, pressure in Pa about 101325 Pa, density 1.2 kg/m^3.
const U_SOURCE: f64 = 10.0;
const RADIUS_MM: f64 = 50.0;
const P_REF: f64 = 101_325.0;
const RHO: f64 = 1.2;
/// Target: 30 m/s, twice the size, metres, turned by 90 degrees about z (flow along +y),
/// cylinder axis through (1.0, 0.5) m. Speed of sound 340 m/s, so dx/dt = 588.9 m/s.
const U_TARGET: f64 = 30.0;
const SPEED: f64 = 588.897_274_573_352_6;
const CENTRE: [f64; 3] = [1.0, 0.5, 0.0];

/// Velocity over the free-stream velocity and pressure coefficient of the flow around a
/// cylinder of radius 1 at `(x, y)`, the free stream along +x.
fn cylinder(x: f64, y: f64) -> ([f64; 2], f64) {
    let r2 = x * x + y * y;
    let u = [1.0 - (x * x - y * y) / (r2 * r2), -2.0 * x * y / (r2 * r2)];
    (u, 1.0 - u[0] * u[0] - u[1] * u[1])
}

fn source_cloud(points: usize) -> PointCloud {
    let mut rng = Rng(31);
    let mut cloud = PointCloud::default();
    let (mut p, mut u) = (Vec::new(), Vec::new());
    while cloud.points.len() < points {
        let x = [
            300.0 * rng.uniform(),
            300.0 * rng.uniform(),
            100.0 * rng.unit(),
        ];
        let (xn, yn) = (x[0] / RADIUS_MM, x[1] / RADIUS_MM);
        if xn * xn + yn * yn < 1.0 {
            continue;
        }
        let (v, cp) = cylinder(xn, yn);
        cloud.points.push(x);
        p.push(P_REF + cp * 0.5 * RHO * U_SOURCE * U_SOURCE);
        u.extend([U_SOURCE * v[0], U_SOURCE * v[1], 0.0]);
    }
    cloud.columns = vec![
        Column {
            name: "p".to_string(),
            components: 1,
            data: p,
        },
        Column {
            name: "U".to_string(),
            components: 3,
            data: u,
        },
    ];
    cloud
}

fn conditions() -> Conditions {
    Conditions {
        length_unit: 1e-3,
        scale: 2.0,
        rotation: rotation_about([0.0, 0.0, 1.0], FRAC_PI_2),
        translation: CENTRE,
        source_velocity: U_SOURCE,
        target_velocity: U_TARGET,
        source_pressure: P_REF,
        source_density: RHO,
        lattice_speed: SPEED,
        ..Conditions::default()
    }
}

fn map() -> FieldMap {
    FieldMap {
        pressure: Some("p".to_string()),
        velocity: vec!["U".to_string()],
        ..FieldMap::default()
    }
}

/// The exact state of the target at a point (m): density deviation and lattice velocity.
fn target_state(x: [f64; 3]) -> [f64; 4] {
    // Back into the axes of the source: the target is the source turned by +90 degrees.
    let (dx, dy) = (x[0] - CENTRE[0], x[1] - CENTRE[1]);
    let a = 2.0 * RADIUS_MM * 1e-3;
    let (v, cp) = cylinder(dy / a, -dx / a);
    let u = [-v[1] * U_TARGET, v[0] * U_TARGET];
    [
        3.0 * cp * 0.5 * U_TARGET * U_TARGET / (SPEED * SPEED),
        u[0] / SPEED,
        u[1] / SPEED,
        0.0,
    ]
}

#[test]
fn source_at_another_velocity_size_and_orientation() {
    let cloud = source_cloud(60_000);
    let source = conditions().apply(&cloud, &map()).unwrap();
    println!(
        "source: potential flow at 10 m/s along +x around a cylinder of radius 50 mm, coordinates in mm, p about 101325 Pa"
    );
    println!(
        "target: 30 m/s along +y, radius 100 mm, axis through (1.0, 0.5) m, dx/dt = 588.9 m/s"
    );
    println!(
        "    source point (mm)            U (m/s)           p - p_ref (Pa)   ->  target point (m)          velocity (m/s)     \
         p - p_ref (Pa)   lattice velocity         drho"
    );
    let pressure = &cloud.column("p").unwrap().data;
    let velocity = &cloud.column("U").unwrap().data;
    let mut worst = (0.0f64, 0.0f64);
    for i in 0..cloud.len() {
        let (xs, us) = (cloud.points[i], &velocity[3 * i..3 * i + 3]);
        let (xt, ut, drho) = (source.points[i], source.u[i], source.drho[i]);
        // In physical units of the target.
        let ut_phys = [ut[0] * SPEED, ut[1] * SPEED, ut[2] * SPEED];
        let pt = drho * RHO * SPEED * SPEED / 3.0;
        if i < 4 {
            println!(
                "    ({:>7.1}, {:>7.1}, {:>5.1})   ({:>6.2}, {:>6.2})   {:>14.2}   ->  ({:.4}, {:.4}, {:.4})   ({:>6.2}, {:>6.2})   {:>14.2}   \
                 ({:+.5}, {:+.5})   {:+.4e}",
                xs[0],
                xs[1],
                xs[2],
                us[0],
                us[1],
                pressure[i] - P_REF,
                xt[0],
                xt[1],
                xt[2],
                ut_phys[0],
                ut_phys[1],
                pt,
                ut[0],
                ut[1],
                drho
            );
        }
        // Velocity over the reference velocity, turned by 90 degrees; pressure coefficient.
        let e_u = ((ut_phys[0] / U_TARGET + us[1] / U_SOURCE).abs())
            .max((ut_phys[1] / U_TARGET - us[0] / U_SOURCE).abs());
        let cp_s = (pressure[i] - P_REF) / (0.5 * RHO * U_SOURCE * U_SOURCE);
        let cp_t = pt / (0.5 * RHO * U_TARGET * U_TARGET);
        worst = (worst.0.max(e_u), worst.1.max((cp_s - cp_t).abs()));
        let exact = target_state(xt);
        assert!(
            (drho - exact[0]).abs() < 1e-14
                && (ut[0] - exact[1]).abs() < 1e-14
                && (ut[1] - exact[2]).abs() < 1e-14
        );
    }
    println!(
        "    over all {} points: velocity over reference velocity differs by at most {:.1e}, pressure coefficient by {:.1e} (tolerance 1e-12)",
        cloud.len(),
        worst.0,
        worst.1
    );
    assert!(worst.0 < 1e-12 && worst.1 < 1e-12);

    // A target of 64 x 64 x 8 cells of 12.5 mm around the cylinder; cells inside it are solid.
    let dx = 0.0125;
    let mut target = Target::dense_box(
        [64, 64, 8],
        [CENTRE[0] - 0.4, CENTRE[1] - 0.4, 0.05],
        dx,
        [false; 3],
    );
    for i in 0..target.len() {
        let c = target.center(i);
        if (c[0] - CENTRE[0]).hypot(c[1] - CENTRE[1]) < 0.1 {
            target.flags[i] = 1;
        }
    }
    let options = InitOptions {
        interp: InterpOptions::default(),
        // Air at 12.5 mm cells and dx/dt = 588.9 m/s: 1.5e-5 m^2/s is 2.04e-6 in lattice units.
        model: Model::new(1.5e-5 / (dx * SPEED), 0.6),
        equilibrium_only: false,
    };
    let state = initialize(&source, &target, &options).unwrap();
    println!("summary of the initial state on 64 x 64 x 8 cells of 12.5 mm:");
    for line in state.summary.to_string().lines() {
        println!("    {line}");
    }
    let (mut e_u, mut e_rho, mut fluid) = (0.0f64, 0.0f64, 0usize);
    for i in 0..target.len() {
        if target.flags[i] != FLAG_FLUID {
            assert_eq!(state.mac[i], [0.0; 4]);
            assert_eq!(state.df[i], [0.0; 27]);
            continue;
        }
        let exact = target_state(target.center(i));
        e_rho += (state.mac[i][0] - exact[0]).powi(2);
        e_u += (state.mac[i][1] - exact[1]).powi(2) + (state.mac[i][2] - exact[2]).powi(2);
        fluid += 1;
    }
    let u_ref = U_TARGET / SPEED;
    let e_u = (e_u / fluid as f64).sqrt() / u_ref;
    let e_cp = (e_rho / fluid as f64).sqrt() / (1.5 * u_ref * u_ref);
    println!(
        "    against the exact flow of the target: rms error of the velocity {e_u:.2e} of the free stream, of the \
         pressure coefficient {e_cp:.2e} (tolerances 5e-3, 1e-2)"
    );
    assert!(e_u < 5e-3 && e_cp < 1e-2);
    assert_eq!(state.summary.counts.filled, 0);
}

#[test]
fn target_in_a_moving_or_rotating_frame() {
    let cloud = source_cloud(2000);
    // A frame that moves with the free stream of the target sees air at rest far away.
    let moving = Conditions {
        frame_velocity: [0.0, U_TARGET, 0.0],
        ..conditions()
    };
    let at_rest = moving.apply(&cloud, &map()).unwrap();
    let fixed = conditions().apply(&cloud, &map()).unwrap();
    let mut worst = 0.0f64;
    for (a, b) in at_rest.u.iter().zip(&fixed.u) {
        worst = worst
            .max((a[1] - (b[1] - U_TARGET / SPEED)).abs())
            .max((a[0] - b[0]).abs());
    }
    println!(
        "frame moving at 30 m/s along +y: every velocity lower by 30 m/s along y; largest deviation {worst:.1e} (lattice units, tolerance 1e-15)"
    );
    assert!(worst < 1e-15);

    // A rigid rotation seen from the frame that rotates with it is at rest.
    let omega = [0.0, 0.0, 40.0];
    let axis = [0.2, -0.1, 0.0];
    let mut rng = Rng(32);
    let points: Vec<[f64; 3]> = (0..500)
        .map(|_| [rng.uniform(), rng.uniform(), rng.uniform()])
        .collect();
    let mut u = Vec::new();
    for p in &points {
        let r = [p[0] - axis[0], p[1] - axis[1], p[2] - axis[2]];
        u.extend([
            omega[1] * r[2] - omega[2] * r[1],
            omega[2] * r[0] - omega[0] * r[2],
            omega[0] * r[1] - omega[1] * r[0],
        ]);
    }
    let cloud = PointCloud {
        points,
        columns: vec![
            Column {
                name: "rho".to_string(),
                components: 1,
                data: vec![RHO; 500],
            },
            Column {
                name: "U".to_string(),
                components: 3,
                data: u,
            },
        ],
    };
    let rotating = Conditions {
        frame_omega: omega,
        frame_origin: axis,
        source_density: RHO,
        lattice_speed: SPEED,
        ..Conditions::default()
    };
    let map = FieldMap {
        density: Some("rho".to_string()),
        velocity: vec!["U".to_string()],
        ..FieldMap::default()
    };
    let source = rotating.apply(&cloud, &map).unwrap();
    let worst = source
        .u
        .iter()
        .flatten()
        .fold(0.0f64, |m, v| m.max(v.abs()));
    println!(
        "rigid rotation at 40 rad/s seen from the frame rotating with it: largest velocity {worst:.1e} (lattice units, tolerance 1e-16)"
    );
    assert!(worst < 1e-16);
    assert!(source.drho.iter().all(|d| *d == 0.0));
}
