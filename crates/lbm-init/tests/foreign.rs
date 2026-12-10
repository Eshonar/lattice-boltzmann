//! A solution that did not come from this solver: an analytic field sampled at random
//! points, written to a table and to a `.vtu`, read back, converted and interpolated.

mod common;

use std::f64::consts::PI;
use std::time::Instant;

use common::files::{self, Grid, VtuStyle};
use common::{Rng, scratch};
use lbm_init::{
    Blend, Column, Conditions, CsvOptions, FieldMap, InitOptions, InterpOptions, Model, PointCloud,
    Source, SourceIndex, Target, initialize, read_csv, read_vtk,
};

/// Free-stream velocity (m/s), density (kg/m^3) and pressure (Pa) of the foreign solution,
/// and the lattice speed dx/dt (m/s) of the target, for which the speed of sound is 340 m/s.
const U0: f64 = 30.0;
const RHO0: f64 = 1.2;
const P0: f64 = 101_325.0;
const SPEED: f64 = 588.897_274_573_352_6;

/// Pressure (Pa) and velocity (m/s) at a point (m): a divergence-free vortex pattern of
/// wavelength 1 m on a uniform flow.
fn field(x: [f64; 3]) -> (f64, [f64; 3]) {
    let k = 2.0 * PI;
    let (sx, cx) = (k * x[0]).sin_cos();
    let (sy, cy) = (k * x[1]).sin_cos();
    let (sz, cz) = (k * x[2]).sin_cos();
    let a = 0.3 * U0;
    (
        P0 + 0.25
            * RHO0
            * a
            * a
            * ((2.0 * k * x[0]).cos() + (2.0 * k * x[1]).cos())
            * (1.0 + 0.5 * sz),
        [U0 + a * sx * cy * cz, -a * cx * sy * cz, 0.2 * a * sx * sy],
    )
}

/// The same in lattice units: density deviation and velocity.
fn lattice(x: [f64; 3]) -> [f64; 4] {
    let (p, u) = field(x);
    [
        3.0 * (p - P0) / (RHO0 * SPEED * SPEED),
        u[0] / SPEED,
        u[1] / SPEED,
        u[2] / SPEED,
    ]
}

/// `n` random points in the unit cube with the field as the columns `p` and `U`.
fn sample(n: usize, seed: u64) -> PointCloud {
    let mut rng = Rng(seed);
    let points: Vec<[f64; 3]> = (0..n)
        .map(|_| [rng.unit(), rng.unit(), rng.unit()])
        .collect();
    let mut p = Vec::with_capacity(n);
    let mut u = Vec::with_capacity(3 * n);
    for x in &points {
        let (pp, uu) = field(*x);
        p.push(pp);
        u.extend(uu);
    }
    PointCloud {
        points,
        columns: vec![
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
        ],
    }
}

fn conditions() -> Conditions {
    Conditions {
        source_pressure: P0,
        source_density: RHO0,
        lattice_speed: SPEED,
        ..Conditions::default()
    }
}

/// Root mean square and maximum over the cells of the largest component of `a - b`.
fn errors<const N: usize>(
    a: &[[f64; N]],
    b: &[[f64; N]],
    comps: std::ops::Range<usize>,
) -> (f64, f64) {
    let (mut sum, mut max) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let e = comps
            .clone()
            .map(|k| (x[k] - y[k]).abs())
            .fold(0.0, f64::max);
        sum += e * e;
        max = max.max(e);
    }
    ((sum / a.len() as f64).sqrt(), max)
}

#[test]
fn random_points_through_csv_and_vtu() {
    let dir = scratch("foreign");
    // 16^3 cells of 12.5 mm in the middle of the unit cube, away from the edge of the source.
    let target = Target::dense_box([16; 3], [0.4; 3], 0.0125, [false; 3]);
    let topology = target.topology().unwrap();
    let exact: Vec<[f64; 4]> = (0..target.len())
        .map(|i| lattice(target.center(i)))
        .collect();
    let flat = |g: &lbm_init::Gradients| {
        let u = g.u;
        [
            u[0][0], u[0][1], u[0][2], u[1][0], u[1][1], u[1][2], u[2][0], u[2][1], u[2][2],
            g.rho[0], g.rho[1], g.rho[2],
        ]
    };
    let exact_grad: Vec<[f64; 12]> = target
        .gradients(&topology, &exact)
        .iter()
        .map(flat)
        .collect();
    let u_size = 0.3 * U0 / SPEED;
    let rho_size = exact.iter().map(|m| m[0].abs()).fold(0.0, f64::max);
    let grad_size = exact_grad
        .iter()
        .flat_map(|g| g[..9].iter().map(|v| v.abs()))
        .fold(0.0, f64::max);

    println!(
        "analytic field (wavelength 1 m, 30 m/s, vortex amplitude 9 m/s) at random points in a 1 m cube,"
    );
    println!(
        "written as .csv and as .vtu, read back and interpolated to 16^3 cells of 12.5 mm; errors relative"
    );
    println!(
        "to the amplitude of the velocity, of the density and of the velocity gradient on the target grid"
    );
    println!(
        "    points   spacing   velocity rms (max)       order   density rms (max)        order   gradient rms (max)       order"
    );
    let mut last: Option<[f64; 4]> = None;
    let mut orders = Vec::new();
    let started = Instant::now();
    for n in [1000usize, 8000, 64000, 512000] {
        let cloud = sample(n, 21 + n as u64);

        // The table: velocity as three scalar columns.
        let csv_path = dir.join("cloud.csv");
        std::fs::write(&csv_path, files::csv(&cloud, ',')).unwrap();
        let csv_map = FieldMap {
            pressure: Some("p".to_string()),
            velocity: vec!["U:0".to_string(), "U:1".to_string(), "U:2".to_string()],
            ..FieldMap::default()
        };
        let from_csv = conditions()
            .apply(
                &read_csv(&csv_path, &CsvOptions::default()).unwrap(),
                &csv_map,
            )
            .unwrap();

        // The .vtu: points with point data, compressed.
        let vtu_path = dir.join("cloud.vtu");
        let style = VtuStyle {
            compress: Some(1 << 15),
            ..VtuStyle::appended_raw()
        };
        std::fs::write(&vtu_path, files::vtu(&[&Grid::vertices(&cloud)], style)).unwrap();
        let vtu_map = FieldMap {
            pressure: Some("p".to_string()),
            velocity: vec!["U".to_string()],
            ..FieldMap::default()
        };
        let from_vtu = conditions()
            .apply(&read_vtk(&vtu_path).unwrap().points, &vtu_map)
            .unwrap();
        assert_eq!(from_csv, from_vtu, "the two files give the same source");

        let options = InterpOptions {
            // Keeps the fit to the nearest points also where a cell happens to hold many.
            average_min_points: usize::MAX,
            ..InterpOptions::default()
        };
        let index = SourceIndex::build(&from_vtu, [None; 3]).unwrap();
        let result = index.interpolate(&target, &options).unwrap();
        assert_eq!(result.counts.fitted, target.len(), "{:?}", result.counts);
        let grad: Vec<[f64; 12]> = target
            .gradients(&topology, &result.mac)
            .iter()
            .map(flat)
            .collect();
        let (u_rms, u_max) = errors(&result.mac, &exact, 1..4);
        let (r_rms, r_max) = errors(&result.mac, &exact, 0..1);
        let (g_rms, g_max) = errors(&grad, &exact_grad, 0..9);
        let h = (1.0 / n as f64).cbrt();
        let now = [h, u_rms / u_size, r_rms / rho_size, g_rms / grad_size];
        let order = last.map(|l| [1, 2, 3].map(|k| (l[k] / now[k]).ln() / (l[0] / h).ln()));
        let show = |k: usize| order.map_or("-".to_string(), |o| format!("{:.2}", o[k]));
        println!(
            "    {n:>6}   {:>4.1} mm   {:.3e} ({:.3e})   {:>5}   {:.3e} ({:.3e})   {:>5}   {:.3e} ({:.3e})   {:>5}",
            h * 1e3,
            now[1],
            u_max / u_size,
            show(0),
            now[2],
            r_max / rho_size,
            show(1),
            now[3],
            g_max / grad_size,
            show(2)
        );
        orders.extend(order);
        last = Some(now);
    }
    println!(
        "    {:.1} s for the four sizes, files included",
        started.elapsed().as_secs_f64()
    );
    let _ = std::fs::remove_dir_all(&dir);
    // The quadratic fit: third order in the values, second in the gradients, once the
    // points resolve the field.
    let fine = orders[orders.len() - 1];
    println!(
        "    accepted at the finest pair: order above 2.5 in the values and above 1.6 in the gradient"
    );
    assert!(fine[0] > 2.5 && fine[1] > 2.5 && fine[2] > 1.6, "{fine:?}");
}

/// A source that covers a sphere in the middle of the target: outside it the state goes
/// over into the reference state across the given width.
#[test]
fn partial_source_is_blended_into_the_reference_state() {
    let cloud = sample(40_000, 5);
    let map = FieldMap {
        pressure: Some("p".to_string()),
        velocity: vec!["U".to_string()],
        ..FieldMap::default()
    };
    let mut source = conditions().apply(&cloud, &map).unwrap();
    // Keep the points within 0.25 m of the centre.
    let keep: Vec<usize> = (0..source.len())
        .filter(|&i| {
            let p = source.points[i];
            (0..3).map(|a| (p[a] - 0.5).powi(2)).sum::<f64>().sqrt() < 0.25
        })
        .collect();
    source = Source {
        points: keep.iter().map(|&i| source.points[i]).collect(),
        drho: keep.iter().map(|&i| source.drho[i]).collect(),
        u: keep.iter().map(|&i| source.u[i]).collect(),
        ..Source::default()
    };
    let target = Target::dense_box([40; 3], [0.0; 3], 0.025, [false; 3]);
    let reference = [0.0, U0 / SPEED, 0.0, 0.0];
    let width = 0.1;
    let options = |blend: Option<Blend>| InitOptions {
        interp: InterpOptions {
            blend,
            ..InterpOptions::default()
        },
        model: Model::new(1e-4, 0.6),
        equilibrium_only: false,
    };
    let blended = initialize(
        &source,
        &target,
        &options(Some(Blend {
            reference,
            reference_temperature: 0.0,
            width,
        })),
    )
    .unwrap();
    let filled = initialize(&source, &target, &options(None)).unwrap();
    println!(
        "source of {} points inside a sphere of radius 0.25 m, target 40^3 cells of 25 mm over 1 m^3, blend width 0.1 m",
        source.len()
    );
    for (name, state) in [
        ("blended into the reference", &blended),
        ("nearest values only", &filled),
    ] {
        let c = state.summary.counts;
        println!(
            "    {name:<27} fitted {:>5}, averaged {:>4}, filled {:>5}, blended {:>5}, reference {:>5}; largest \
             |div u| {:.2e} per step, largest speed {:.4}",
            c.fitted,
            c.averaged,
            c.filled,
            c.blended,
            c.reference,
            state.summary.max_divergence,
            state.summary.max_speed
        );
        assert_eq!(
            c.fitted + c.averaged + c.filled + c.blended + c.reference + c.copied,
            target.len()
        );
    }
    // Far from the sphere the blended state is the reference state exactly.
    let corner = blended.mac[0];
    assert_eq!(corner, reference);
    let c = blended.summary.counts;
    assert!(c.blended > 0 && c.reference > 0 && c.filled == 0);
    assert!(filled.summary.counts.filled == c.blended + c.reference);
    // Radial profile of the deviation from the reference along the cells of one line.
    println!("    distance from the centre (m)   |u - reference| / U0 along x through the centre");
    let mut previous = f64::INFINITY;
    for i in (20..40).step_by(2) {
        let cell = i + 40 * (20 + 40 * 20);
        let m = blended.mac[cell];
        let d = ((m[1] - reference[1]).powi(2) + m[2] * m[2] + m[3] * m[3]).sqrt() * SPEED / U0;
        let r = target.center(cell)[0] - 0.5;
        println!("    {r:>28.4}   {d:.4}   {:?}", blended.how[cell]);
        if r > 0.3 {
            assert!(d <= previous + 1e-12, "the deviation decays outwards");
            previous = d;
        }
    }
}

/// A source much finer than the target: the cell takes the average of the points inside
/// it, which removes what the target cannot resolve instead of aliasing it.
#[test]
fn finer_source_is_averaged_over_the_cell() {
    // 96^3 source points on a regular grid carrying a resolved wave plus a wave of two
    // source cells per wavelength, the worst case for sampling.
    let n = 96usize;
    let h = 1.0 / n as f64;
    let mut points = Vec::with_capacity(n * n * n);
    let mut mac = Vec::with_capacity(n * n * n);
    let smooth = |x: [f64; 3]| 0.05 * (2.0 * PI * x[0]).sin() * (2.0 * PI * x[1]).cos();
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let x = [
                    (i as f64 + 0.5) * h,
                    (j as f64 + 0.5) * h,
                    (k as f64 + 0.5) * h,
                ];
                let saw = if (i + j + k) % 2 == 0 { 0.02 } else { -0.02 };
                points.push(x);
                mac.push([1e-3 * smooth(x) + 1e-3 * saw, smooth(x) + saw, 0.0, 0.0]);
            }
        }
    }
    let source = Source::from_lattice(points, &mac);
    let index = SourceIndex::build(&source, [Some(1.0); 3]).unwrap();
    println!(
        "source 96^3 points with a wave the target resolves (amplitude 0.05) and a point-to-point saw (0.02)"
    );
    println!("    target   points per cell   mode       rms error of u against the resolved wave");
    for (cells, average) in [(24usize, true), (24, false), (32, true), (32, false)] {
        let target = Target::dense_box([cells; 3], [0.0; 3], 1.0 / cells as f64, [true; 3]);
        let options = InterpOptions {
            periodic: [Some(1.0); 3],
            average_min_points: if average { 8 } else { usize::MAX },
            ..InterpOptions::default()
        };
        let result = index.interpolate(&target, &options).unwrap();
        let exact: Vec<[f64; 4]> = (0..target.len())
            .map(|i| {
                let s = smooth(target.center(i));
                [1e-3 * s, s, 0.0, 0.0]
            })
            .collect();
        let (rms, _) = errors(&result.mac, &exact, 1..2);
        let per_cell = (n / cells).pow(3);
        let c = result.counts;
        let mode = if c.averaged == target.len() {
            "average"
        } else if c.fitted + c.copied == target.len() {
            "fit"
        } else {
            "mixed"
        };
        println!("    {cells:>4}^3   {per_cell:>15}   {mode:<8}   {rms:.3e}");
        if average {
            assert_eq!(c.averaged, target.len());
            assert!(rms < 2e-3, "{rms}");
        }
    }
}
