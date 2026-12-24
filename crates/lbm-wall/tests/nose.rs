//! The stream's total head over the front of a small cylinder, with and without the wall columns
//! (`docs/spec/wall_column.md`). The cylinder starts in its potential flow, so outside the thin
//! layer at the wall the head of a steady isothermal stream, `c_s^2 ln rho + u^2 / 2`, is the
//! free stream's everywhere on the front. A column is as high as the radius of the wall's
//! curvature or higher here (`NOSE_R`, default `4,8,16,32` cells against `NOSE_HEIGHT`, default
//! 8): the nose of an aerofoil on few cells.
//!
//! `cargo test -p lbm-wall --release --test nose -- --ignored --nocapture`
mod common;
use common::{geometry, out_file, prism, tee};
use lbm_ref::Params;
use lbm_wall::{
    AxisKind, ColumnFluid, ColumnOptions, Face, SaOuter, SaWallNodes, SpalartAllmaras, Spalding, WallColumns, WallRule, WallSim,
};

/// U D / nu.
const RE: f64 = 3.6e6;
const U: f64 = 0.1;
/// Angles from the front stagnation point (degrees) and distances from the wall (cells) of the table.
const ANGLES: [f64; 6] = [20.0, 40.0, 60.0, 80.0, 100.0, 120.0];
const ROWS: usize = 16;

fn env(k: &str, d: f64) -> f64 {
    std::env::var(k).map_or(d, |v| v.parse().expect("a number"))
}

/// Head above the free stream's over the dynamic pressure, and the speed over U.
fn head(m: &[f64; 4]) -> (f64, f64) {
    let q = m[1] * m[1] + m[2] * m[2] + m[3] * m[3];
    (((1.0 + m[0]).ln() / 3.0 + 0.5 * q) / (0.5 * U * U) - 1.0, q.sqrt() / U)
}

/// Means of head and speed by angle and distance from the wall, and the largest head on the
/// front (angle 10 to 100 degrees, up to `ROWS` cells off the wall) with its place.
struct Front {
    mean: Vec<[(f64, f64); ROWS]>,
    most: (f64, f64, f64),
}

fn run(r: f64, height: Option<f64>, turns: f64) -> Front {
    let n = (16.0 * r).max(128.0) as usize;
    let c = [0.5 * n as f64 + 0.137, 0.5 * n as f64 - 0.073];
    let poly: Vec<(f64, f64)> = (0..720)
        .map(|i| {
            let a = std::f64::consts::TAU * f64::from(i) / 720.0;
            (c[0] + r * a.cos(), c[1] + r * a.sin())
        })
        .collect();
    let axes = [AxisKind::Open, AxisKind::Open, AxisKind::Periodic];
    let geo = geometry(&prism(&poly, -2.0, 3.0), [n, n, 1], axes, 1, |_| [0.0; 3]);
    let nu = U * 2.0 * r / RE;
    let mut p = Params::<f64>::new(nu, 0.6);
    p.c_wale = 0.0;
    p.sigma = 0.98;
    let far = Face::FarField { drho: 0.0, u: [U, 0.0, 0.0] };
    let faces = [[far, Face::Pressure { drho: 0.0 }], [far, far], [Face::Periodic, Face::Periodic]];
    let mut sim = WallSim::new(geo, p, faces, WallRule::WallModel { law: Spalding::default(), y_min: 0.75 });
    // the potential flow around the cylinder and its pressure
    sim.set_equilibrium(|x| {
        let (dx, dy) = (x[0] - c[0], x[1] - c[1]);
        let r2 = (dx * dx + dy * dy).max(r * r);
        let k = r * r / (r2 * r2);
        let u = [U * (1.0 - k * (dx * dx - dy * dy)), -U * 2.0 * k * dx * dy, 0.0];
        ((1.5 * (U * U - u[0] * u[0] - u[1] * u[1])).exp() - 1.0, u)
    });
    sim.set_spalart_allmaras(Some(SpalartAllmaras {
        distance: Box::new(move |x| ((x[0] - c[0]).hypot(x[1] - c[1]) - r).max(0.0)),
        free_stream: 3.0,
        outer: SaOuter::Rans,
        wall_nodes: SaWallNodes::Solved { model_eddy: false },
    }));
    sim.set_nu_tilde(move |_| 3.0 * nu);
    if let Some(height) = height {
        let opt = ColumnOptions { height, first: 0.2 * nu / (0.04 * U), grow: 1.3, free_stream: 3.0, sst: None };
        let made = WallColumns::new(sim.geometry(), ColumnFluid::Incompressible(nu), opt);
        println!("R {r}: {} columns on {} wall elements", made.sites.len(), sim.geometry().surfels.iter().filter(|s| s.area > 0.0).count());
        sim.set_columns(Some(made));
    }
    sim.run((turns * r / U) as usize);
    let mac = sim.macroscopic();
    let mut sum = vec![[(0.0f64, 0.0f64, 0.0f64); ROWS]; ANGLES.len()];
    let mut most = (f64::NEG_INFINITY, 0.0, 0.0);
    for (node, m) in sim.geometry().nodes.iter().zip(&mac) {
        let (dx, dy) = (node.centroid[0] - c[0], node.centroid[1] - c[1]);
        let d = dx.hypot(dy) - r;
        if !(0.0..ROWS as f64).contains(&d) {
            continue;
        }
        // from the front stagnation point, both sides alike
        let a = dy.abs().atan2(-dx).to_degrees();
        let (e, s) = head(m);
        if (10.0..=100.0).contains(&a) && e > most.0 {
            most = (e, a, d);
        }
        if let Some(i) = ANGLES.iter().position(|t| (a - t).abs() < 5.0) {
            let o = &mut sum[i][d as usize];
            *o = (o.0 + e, o.1 + s, o.2 + 1.0);
        }
    }
    let mean = sum.iter().map(|l| l.map(|(e, s, w)| if w > 0.0 { (e / w, s / w) } else { (f64::NAN, f64::NAN) })).collect();
    Front { mean, most }
}

#[test]
#[ignore = "an experiment of a few minutes; writes runs/wall/nose.txt"]
fn the_head_over_the_front_of_a_small_cylinder() {
    let mut f = out_file(&std::env::var("NOSE_OUT").unwrap_or("nose.txt".into()));
    let radii: Vec<f64> = std::env::var("NOSE_R").unwrap_or("4,8,16,32".into()).split(',').map(|v| v.parse().expect("a radius")).collect();
    let height = env("NOSE_HEIGHT", 8.0);
    let turns = env("NOSE_TURNS", 6.0);
    tee(&mut f, &format!("head above the free stream's over the dynamic pressure; U {U}, {turns} R/U from the potential flow, columns {height} cells"));
    for r in radii {
        for h in [None, Some(height)] {
            let o = run(r, h, turns);
            let name = if h.is_some() { "columns" } else { "no columns" };
            tee(&mut f, &format!("R {r} cells, {name}: largest head {:+.3} at {:.0} degrees, {:.1} cells off the wall", o.most.0, o.most.1, o.most.2));
            for (a, l) in ANGLES.iter().zip(&o.mean) {
                let e: Vec<String> = l.iter().map(|v| format!("{:+.2}", v.0)).collect();
                let s: Vec<String> = l.iter().map(|v| format!("{:.2}", v.1)).collect();
                tee(&mut f, &format!("  {a:3.0} deg head  {}", e.join(" ")));
                tee(&mut f, &format!("          speed {}", s.join("  ")));
            }
        }
    }
}

/// An outline and, by vertex, the place along the chord and the side (upper: true).
type Section = (Vec<(f64, f64)>, Vec<(f64, bool)>);

/// The RAE 2822 section at `chord` cells and 2.81 degrees with its leading edge at `le`, and by
/// vertex the place along the chord and the side (upper: true).
fn wing(chord: f64, le: [f64; 2]) -> Section {
    let file = concat!(env!("CARGO_MANIFEST_DIR"), "/../../cases/geometry/rae2822_ar138.dat");
    let text = std::fs::read_to_string(file).expect("the ordinates of the section");
    let section = lbm_geom::airfoil::Ordinates::parse_columns(&text).expect("ordinates").section(1e-5);
    let (s, c) = 2.81f64.to_radians().sin_cos();
    let poly = section.iter().map(|&(x, y)| (le[0] + chord * (c * x + s * y), le[1] + chord * (c * y - s * x))).collect();
    (poly, section.iter().map(|&(x, y)| (x, y >= 0.0)).collect())
}

/// Distance of `x` from the closed polygon and the vertex nearest to the foot.
fn off(poly: &[(f64, f64)], x: [f64; 2]) -> (f64, usize) {
    let mut best = (f64::INFINITY, 0);
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        let (ex, ey) = (b.0 - a.0, b.1 - a.1);
        let t = (((x[0] - a.0) * ex + (x[1] - a.1) * ey) / (ex * ex + ey * ey).max(1e-300)).clamp(0.0, 1.0);
        let d = (x[0] - a.0 - t * ex).hypot(x[1] - a.1 - t * ey);
        if d < best.0 {
            best = (d, if t < 0.5 { i } else { (i + 1) % poly.len() });
        }
    }
    best
}

/// Places along the chord of the table.
const PLACES: [f64; 9] = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7];

#[test]
#[ignore = "an experiment of some minutes; writes runs/wall/nose_wing.txt"]
fn the_head_over_the_nose_of_an_aerofoil() {
    let mut f = out_file(&std::env::var("NOSE_OUT").unwrap_or("nose_wing.txt".into()));
    let chord = env("NOSE_CHORD", 128.0);
    let height = env("NOSE_HEIGHT", 8.0);
    let turns = env("NOSE_TURNS", 1.0);
    let which: Vec<bool> = match std::env::var("NOSE_COLUMNS").as_deref() {
        Ok("0") => vec![false],
        Ok("1") => vec![true],
        _ => vec![false, true],
    };
    let n = [(2.5 * chord) as usize, (1.5 * chord) as usize, 1];
    let le = [0.75 * chord + 0.137, 0.75 * chord - 0.073];
    let (poly, along) = wing(chord, le);
    let nu = U * chord / 6.2e6;
    tee(&mut f, &format!("RAE 2822 on {chord} cells per chord, U {U}, {turns} chords of time from rest in the stream, columns {height} cells"));
    tee(&mut f, "head above the free stream's over the dynamic pressure and speed over U by cells off the upper wall (0-1, 1-2, ..)");
    for columns in which {
        let axes = [AxisKind::Open, AxisKind::Open, AxisKind::Periodic];
        let geo = geometry(&prism(&poly, -2.0, 3.0), n, axes, 1, |_| [0.0; 3]);
        let mut p = Params::<f64>::new(nu, 0.6);
        p.c_wale = 0.0;
        p.sigma = 0.98;
        let far = Face::FarField { drho: 0.0, u: [U, 0.0, 0.0] };
        let faces = [[far, Face::Pressure { drho: 0.0 }], [far, far], [Face::Periodic, Face::Periodic]];
        let mut sim = WallSim::new(geo, p, faces, WallRule::WallModel { law: Spalding::default(), y_min: 0.75 });
        sim.set_equilibrium(|_| (0.0, [U, 0.0, 0.0]));
        let body = poly.clone();
        sim.set_spalart_allmaras(Some(SpalartAllmaras {
            distance: Box::new(move |x| off(&body, [x[0], x[1]]).0),
            free_stream: 3.0,
            outer: SaOuter::Rans,
            wall_nodes: SaWallNodes::Solved { model_eddy: false },
        }));
        sim.set_nu_tilde(move |_| 3.0 * nu);
        if columns {
            let opt = ColumnOptions { height, first: 0.2 * nu / (0.04 * U), grow: 1.3, free_stream: 3.0, sst: None };
            let made = WallColumns::new(sim.geometry(), ColumnFluid::Incompressible(nu), opt);
            // where the columns begin on the two sides
            let mut first = [f64::INFINITY; 2];
            for s in &made.sites {
                let (x, upper) = along[off(&poly, [s.x[0], s.x[1]]).1];
                let o = &mut first[usize::from(!upper)];
                *o = o.min(x);
            }
            tee(&mut f, &format!("{} columns, from {:.4} (upper) and {:.4} (lower) of the chord", made.sites.len(), first[0], first[1]));
            sim.set_columns(Some(made));
        }
        sim.run((turns * chord / U) as usize);
        let mac = sim.macroscopic();
        let mut sum = vec![[[(0.0f64, 0.0f64, 0.0f64); ROWS]; 2]; PLACES.len()];
        let mut far_head = (0.0, 0.0);
        let wide = (1.0 / chord).max(0.004);
        for (node, m) in sim.geometry().nodes.iter().zip(&mac) {
            let (d, v) = off(&poly, [node.centroid[0], node.centroid[1]]);
            let (e, s) = head(m);
            if (40.0..44.0).contains(&d) && along[v].0 < 0.5 {
                far_head = (far_head.0 + e, far_head.1 + 1.0);
            }
            if d >= ROWS as f64 || !e.is_finite() {
                continue;
            }
            if let Some(i) = PLACES.iter().position(|t| (along[v].0 - t).abs() < wide) {
                let o = &mut sum[i][usize::from(!along[v].1)][d as usize];
                *o = (o.0 + e, o.1 + s, o.2 + 1.0);
            }
        }
        let finite = mac.iter().all(|m| m.iter().all(|v| v.is_finite()));
        tee(&mut f, &format!("{}: finite {finite}, head 40 to 44 cells off the front half {:+.3}", if columns { "columns" } else { "no columns" }, far_head.0 / far_head.1));
        for (side, name) in ["upper", "lower"].iter().enumerate() {
            for (x, l) in PLACES.iter().zip(&sum) {
                let e: Vec<String> = l[side].iter().map(|v| if v.2 > 0.0 { format!("{:+.2}", v.0 / v.2) } else { "  .  ".into() }).collect();
                let s: Vec<String> = l[side].iter().map(|v| if v.2 > 0.0 { format!("{:.2}", v.1 / v.2) } else { " .  ".into() }).collect();
                tee(&mut f, &format!("  {name} {x:5.3} head  {}", e.join(" ")));
                tee(&mut f, &format!("              speed {}", s.join("  ")));
            }
        }
    }
}
