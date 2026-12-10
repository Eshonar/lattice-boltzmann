//! Temporary exploration: which part of the matched layer grows with a mean flow.

mod common;

use common::{CS, Rng, params, pool};
use lbm_bc::{BoxSim, Condition, Face, Layer, PmlOptions, Prescribed, Source, SpongeMode};
use rayon::prelude::*;

#[derive(Clone, Copy)]
enum Kind {
    Plain,
    Matched(PmlOptions),
}

fn env_f(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Box: x faces far field with layers of `l` cells, y periodic (`ny` cells), uniform flow
/// `u0` plus white noise of 1e-8. Returns the largest deviation every `every` steps.
fn run(u0: [f64; 3], l: usize, product: f64, kind: Kind, steps: usize, every: usize) -> Vec<f64> {
    let (interior, ny) = (32usize, 32usize);
    let nx = interior + 2 * l;
    let far = || Condition::FarField(Source::constant(Prescribed::state(0.0, u0)));
    let cond = [
        far(),
        far(),
        Condition::Periodic,
        Condition::Periodic,
        Condition::Periodic,
        Condition::Periodic,
    ];
    let mut sim = BoxSim::new([nx, ny, 1], cond, params(1e-5)).expect("box");
    sim.set_parallel(false);
    let mut rng = Rng::new(11);
    let noise: Vec<[f64; 3]> = (0..nx * ny)
        .map(|_| [rng.uniform(), rng.uniform(), rng.uniform()])
        .collect();
    sim.set_equilibrium(|x, y, _| {
        let n = noise[x + nx * y];
        (
            1.0 + 1e-8 * n[0],
            [u0[0] + 1e-8 * n[1], u0[1] + 1e-8 * n[2], 0.0],
        )
    });
    let lim = match kind {
        Kind::Plain => 1.0,
        Kind::Matched(_) => 0.5,
    };
    let sigma = (product / l as f64).min(lim);
    let layers = [
        Layer::new(Face::Xmin, l as f64, sigma),
        Layer::new(Face::Xmax, l as f64, sigma),
    ];
    let target = Source::constant(Prescribed::state(0.0, u0));
    match kind {
        Kind::Plain => sim.set_sponge(&layers, target, SpongeMode::Both),
        Kind::Matched(o) => sim.set_pml(&layers, target, o),
    }
    .expect("layer");
    let mut out = Vec::new();
    for _ in 0..steps / every {
        sim.run(every);
        let d = common::deviation_from(&sim, 0.0, u0);
        out.push(d.0.max(d.1));
        if !d.0.is_finite() {
            break;
        }
    }
    out
}

#[test]
#[ignore = "exploration"]
fn explore_growth() {
    let steps = env_f("X_STEPS", 6000.0) as usize;
    let every = steps / 6;
    let flows: Vec<(&str, [f64; 3])> = vec![
        ("rest", [0.0, 0.0, 0.0]),
        ("M0.1 normal", [0.1 * CS, 0.0, 0.0]),
        ("M0.3 normal", [0.3 * CS, 0.0, 0.0]),
        ("M0.3 tangential", [0.0, 0.3 * CS, 0.0]),
        ("M0.1 at 30", [0.1 * CS * 0.866, 0.1 * CS * 0.5, 0.0]),
        ("M0.3 at 30", [0.3 * CS * 0.866, 0.3 * CS * 0.5, 0.0]),
    ];
    let d = PmlOptions::default();
    let with = |f: fn(&mut PmlOptions)| {
        let mut o = d;
        f(&mut o);
        Kind::Matched(o)
    };
    let variants: Vec<(&str, Kind, f64)> = vec![
        ("plain p1.25", Kind::Plain, 1.25),
        ("matched p8", Kind::Matched(d), 8.0),
        ("matched p4", Kind::Matched(d), 4.0),
        ("matched p2", Kind::Matched(d), 2.0),
        ("leak 0.01", with(|o| o.leak = 0.01), 8.0),
        ("leak 0.05", with(|o| o.leak = 0.05), 8.0),
        ("smooth 0.25", with(|o| o.smooth = 0.25), 8.0),
        ("no beta", with(|o| o.normal_flow = false), 8.0),
        (
            "integrals at rest",
            with(|o| o.tangential_flow = false),
            8.0,
        ),
        ("no tangential", with(|o| o.tangential = false), 8.0),
    ];
    let cases: Vec<(usize, usize)> = (0..flows.len())
        .flat_map(|f| (0..variants.len()).map(move |v| (f, v)))
        .collect();
    let r: Vec<Vec<f64>> = pool().install(|| {
        cases
            .par_iter()
            .map(|&(f, v)| run(flows[f].1, 16, variants[v].2, variants[v].1, steps, every))
            .collect()
    });
    println!(
        "largest deviation every {every} steps, noise 1e-8, layers 16 cells on x faces, y periodic 32"
    );
    for (k, &(f, v)) in cases.iter().enumerate() {
        let h = &r[k];
        let rate = if h.len() >= 2 && h[h.len() - 1].is_finite() {
            (h[h.len() - 1] / h[h.len() - 2]).ln() / every as f64
        } else {
            f64::INFINITY
        };
        let line: Vec<String> = h.iter().map(|v| format!("{v:.1e}")).collect();
        println!(
            "  {:<16} {:<18} rate {:+.2e}  {}",
            flows[f].0,
            variants[v].0,
            rate,
            line.join(" ")
        );
    }
}
