//! Temporary exploration: noise in a box of 24 cells along each axis with matched layers
//! on its faces and a mean flow, as the long-run check of `crates/lbm-sim/tests/farfield.rs`
//! builds it, to tell whether a growth there comes from the method or from the solver's
//! implementation.

mod common;

use common::{CS, Rng, params};
use lbm_bc::{BoxSim, Condition, Face, Layer, PmlOptions, Prescribed, Source, SpongeMode};

fn env_s(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.into())
}

fn env_f(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Environment: `X_KIND` = pml | sponge | none, `X_FACES` (default all six, e.g.
/// `xmin,xmax`), `X_SIGMA` (0.05), `X_THICKNESS` (10), `X_MACH` (0.3), `X_FLOW` = rest | x |
/// y | diagonal, `X_STEPS` (5000), `X_CORNER` = 1 | 0 (cross term), `X_HYPER` (0.0125),
/// `X_TANGENTIAL`, `X_NORMAL_FLOW`, `X_TANGENTIAL_FLOW` = 1 | 0 (terms of `PmlOptions`).
#[test]
#[ignore = "exploration"]
fn explore_noise_in_a_box_with_layers() {
    let kind = env_s("X_KIND", "pml");
    let faces = env_s("X_FACES", "xmin,xmax,ymin,ymax,zmin,zmax");
    let sigma = env_f("X_SIGMA", 0.05);
    let l = env_f("X_THICKNESS", 10.0);
    let mach = env_f("X_MACH", 0.3);
    let flow = env_s("X_FLOW", "x");
    let steps = env_f("X_STEPS", 5000.0) as usize;
    let options = PmlOptions {
        corner: env_f("X_CORNER", 1.0) != 0.0,
        hyper_tangential: env_f("X_HYPER", 0.0125),
        tangential: env_f("X_TANGENTIAL", 1.0) != 0.0,
        normal_flow: env_f("X_NORMAL_FLOW", 1.0) != 0.0,
        tangential_flow: env_f("X_TANGENTIAL_FLOW", 1.0) != 0.0,
        inflow_zero: env_f("X_INFLOW_ZERO", 0.0) != 0.0,
        leak: env_f("X_LEAK", 0.0),
        ..PmlOptions::default()
    };
    let m = mach * CS;
    let u0 = match flow.as_str() {
        "rest" => [0.0; 3],
        "x" => [m, 0.0, 0.0],
        "y" => [0.0, m, 0.0],
        "diagonal" => [m / 3f64.sqrt(); 3],
        other => panic!("flow {other}"),
    };
    let n = env_f("X_N", 24.0) as usize;
    let far = || Condition::FarField(Source::constant(Prescribed::state(0.0, u0)));
    let cond: [Condition; 6] = std::array::from_fn(|_| far());
    let mut sim = BoxSim::new([n, n, n], cond, params(1e-5)).expect("box");
    let mut rng = Rng::new(11);
    let noise: Vec<[f64; 4]> = (0..n * n * n)
        .map(|_| [rng.uniform(), rng.uniform(), rng.uniform(), rng.uniform()])
        .collect();
    sim.set_equilibrium(|x, y, z| {
        let v = noise[x + n * (y + n * z)];
        (
            1.0 + 1e-8 * v[0],
            [u0[0] + 1e-8 * v[1], u0[1] + 1e-8 * v[2], u0[2] + 1e-8 * v[3]],
        )
    });
    let names = ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"];
    let layers: Vec<Layer> = Face::ALL
        .into_iter()
        .zip(names)
        .filter(|(_, name)| faces.split(',').any(|f| f.trim() == *name))
        .map(|(face, _)| Layer::new(face, l, sigma))
        .collect();
    let target = Source::constant(Prescribed::state(0.0, u0));
    match kind.as_str() {
        "pml" => sim.set_pml(&layers, target, options).expect("layer"),
        "sponge" => sim
            .set_sponge(&layers, target, SpongeMode::Both)
            .expect("layer"),
        "none" => {}
        other => panic!("kind {other}"),
    }
    let start = {
        let d = common::deviation_from(&sim, 0.0, u0);
        d.0.max(d.1)
    };
    let mut logs = Vec::new();
    for _ in 0..10 {
        sim.run(steps / 10);
        let d = common::deviation_from(&sim, 0.0, u0);
        logs.push((d.0.max(d.1) / start).log10());
    }
    // where the disturbance sits at the end: the largest deviation among the cells in no
    // layer, in one, in two and in three layers, and the cell of the largest one
    let in_band = |axis: usize, x: usize| {
        let lo = faces.split(',').any(|f| f.trim() == names[2 * axis]);
        let hi = faces.split(',').any(|f| f.trim() == names[2 * axis + 1]);
        (lo && (x as f64) < l) || (hi && ((n - 1 - x) as f64) < l)
    };
    let mut by_count = [0.0f64; 4];
    let mut worst = (0.0f64, [0usize; 3]);
    for (i, m) in sim.macroscopic().iter().enumerate() {
        if sim.flag(i) != 0 {
            continue;
        }
        let pos = [i % n, (i / n) % n, i / (n * n)];
        let d = (0..3)
            .map(|a| (m[a + 1] - u0[a]).abs())
            .fold(m[0].abs(), f64::max);
        let c = (0..3).filter(|&a| in_band(a, pos[a])).count();
        by_count[c] = by_count[c].max(d);
        if d > worst.0 {
            worst = (d, pos);
        }
    }
    println!(
        "  largest deviation in 0/1/2/3 layers: {:.2e} {:.2e} {:.2e} {:.2e}, worst cell {:?}",
        by_count[0], by_count[1], by_count[2], by_count[3], worst.1
    );
    println!(
        "lbm-bc: {kind} on {faces}, sigma {sigma}, thickness {l}, flow {flow} Mach {mach}, corner {}, filter {}, tangential {}, normal flow {}, tangential flow {}, inflow zero {}, leak {}, box {n}: log10 every {} steps: {}",
        options.corner,
        options.hyper_tangential,
        options.tangential,
        options.normal_flow,
        options.tangential_flow,
        options.inflow_zero,
        options.leak,
        steps / 10,
        logs.iter()
            .map(|v| format!("{v:6.2}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
}

/// Spec check 22 as the spec states it: a periodic box of 12 cells along each axis that is a
/// layer of constant strength on one, two or three axes, noise, and a mean flow. Environment:
/// `X_SIGMA` (0.05), `X_AXES` (3), `X_FLOW` = rest | x | diagonal, `X_MACH` (0.3), `X_STEPS`
/// (50000), `X_N` (12).
#[test]
#[ignore = "exploration"]
fn explore_noise_in_periodic_layers() {
    use lbm_bc::Profile;
    let sigma = env_f("X_SIGMA", 0.05);
    let axes = env_f("X_AXES", 3.0) as usize;
    let mach = env_f("X_MACH", 0.3);
    let flow = env_s("X_FLOW", "x");
    let steps = env_f("X_STEPS", 50000.0) as usize;
    let n = env_f("X_N", 12.0) as usize;
    // X_NZ = 1 makes it two-dimensional
    let nz = env_f("X_NZ", n as f64) as usize;
    let m = mach * CS;
    let u0 = match flow.as_str() {
        "rest" => [0.0; 3],
        "x" => [m, 0.0, 0.0],
        "diagonal" => [m / 3f64.sqrt(); 3],
        other => panic!("flow {other}"),
    };
    let cond: [Condition; 6] = std::array::from_fn(|_| Condition::Periodic);
    let mut sim = BoxSim::new([n, n, nz], cond, params(1e-5)).expect("box");
    let mut rng = Rng::new(11);
    let noise: Vec<[f64; 4]> = (0..n * n * nz)
        .map(|_| [rng.uniform(), rng.uniform(), rng.uniform(), rng.uniform()])
        .collect();
    sim.set_equilibrium(|x, y, z| {
        let v = noise[x + n * (y + n * z)];
        (
            1.0 + 1e-8 * v[0],
            [u0[0] + 1e-8 * v[1], u0[1] + 1e-8 * v[2], u0[2] + 1e-8 * v[3]],
        )
    });
    let layers: Vec<Layer> = [Face::Xmax, Face::Ymax, Face::Zmax][..axes]
        .iter()
        .map(|&f| Layer::new(f, 4.0 * n as f64, sigma).with_profile(Profile::Power(0.0)))
        .collect();
    let target = Source::constant(Prescribed::state(0.0, u0));
    sim.set_pml(&layers, target, PmlOptions::default())
        .expect("layer");
    let start = {
        let d = common::deviation_from(&sim, 0.0, u0);
        d.0.max(d.1)
    };
    let mut logs = Vec::new();
    for _ in 0..10 {
        sim.run(steps / 10);
        let d = common::deviation_from(&sim, 0.0, u0);
        logs.push((d.0.max(d.1) / start).log10());
    }
    println!(
        "lbm-bc periodic {n}x{n}x{nz}: sigma {sigma}, axes {axes}, flow {flow} Mach {mach}: log10 every {} steps: {}",
        steps / 10,
        logs.iter()
            .map(|v| format!("{v:6.2}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
}
