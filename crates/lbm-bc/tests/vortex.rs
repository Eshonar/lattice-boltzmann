//! Pressure that comes back when a vortex leaves through an open face.
//!
//! A vortex of core radius 6 cells drifts with a Mach 0.1 stream through the upper x face.
//! A reference box that continues 104 cells past that face runs alongside from the same
//! state; the vortex never reaches its end. The measure is the largest density difference
//! between the two boxes, at least 3 core radii upstream of the face (or of the layer),
//! divided by the density deficit in the centre of the vortex.

mod common;

use common::{CS, far_field, params, pool};
use lbm_bc::{
    BoxSim, Condition, Face, FarFieldRule, Layer, PmlOptions, Prescribed, Source, SpongeMode,
};
use rayon::prelude::*;

const RADIUS: f64 = 6.0;
const SWIRL: f64 = 0.02;
const NY: usize = 64;
const INTERIOR: usize = 120;
const START: f64 = 72.0;
const NU: f64 = 1e-4;

fn stream() -> [f64; 3] {
    [0.1 * CS, 0.0, 0.0]
}

/// Density deficit in the centre of the vortex.
fn deficit() -> f64 {
    1.5 * SWIRL * SWIRL * 1f64.exp()
}

/// A vortex with swirl velocity `SWIRL (r / R) exp((1 - r^2 / R^2) / 2)` and the density
/// that balances it, on the uniform stream.
fn state(x: usize, y: usize) -> (f64, [f64; 3]) {
    let dx = x as f64 - START;
    let dy = y as f64 - (NY / 2) as f64;
    let r2 = (dx * dx + dy * dy) / (RADIUS * RADIUS);
    let g = SWIRL * (0.5 * (1.0 - r2)).exp() / RADIUS;
    let u0 = stream();
    (
        1.0 - 1.5 * SWIRL * SWIRL * (1.0 - r2).exp(),
        [u0[0] - g * dy, g * dx, 0.0],
    )
}

fn build(
    nx: usize,
    upper: Condition,
    layers: &[Layer],
    mode: SpongeMode,
    matched: Option<Layer>,
) -> BoxSim {
    let u0 = stream();
    let mut cond: [Condition; 6] = std::array::from_fn(|_| Condition::Periodic);
    cond[Face::Xmin.index()] = far_field(0.0, u0);
    cond[Face::Xmax.index()] = upper;
    let mut sim = BoxSim::new([nx, NY, 1], cond, params(NU)).expect("box");
    sim.set_parallel(false);
    if !layers.is_empty() {
        let target = Source::constant(Prescribed::state(0.0, u0));
        sim.set_sponge(layers, target, mode).expect("layer");
    }
    if let Some(layer) = matched {
        let target = Source::constant(Prescribed::state(0.0, u0));
        sim.set_pml(&[layer], target, PmlOptions::default())
            .expect("matched layer");
    }
    sim.set_equilibrium(|x, y, _| state(x, y));
    sim
}

struct Case {
    name: String,
    upper: Condition,
    layers: Vec<Layer>,
    mode: SpongeMode,
    far_field_rule: FarFieldRule,
    /// A matched layer in front of the face, next to the bands in `layers`.
    matched: Option<Layer>,
}

impl Case {
    fn thickness(&self) -> f64 {
        self.layers
            .iter()
            .chain(&self.matched)
            .map(|l| l.thickness)
            .fold(0.0, f64::max)
    }
}

fn bare(name: &str, upper: Condition) -> Case {
    Case {
        name: format!("{name}, no layer"),
        upper,
        layers: vec![],
        mode: SpongeMode::Both,
        far_field_rule: FarFieldRule::Shift,
        matched: None,
    }
}

/// A layer of `thickness` cells with strength `sigma` and added viscosity `nu_add`.
fn layered(name: &str, upper: Condition, thickness: f64, sigma: f64, nu_add: f64) -> Case {
    let mut name = format!("{name} + layer {thickness:.0} cells");
    if sigma > 0.0 {
        name += &format!(", sigma_max {sigma}");
    }
    if nu_add > 0.0 {
        name += &format!(", viscosity + {nu_add}");
    }
    Case {
        name,
        upper,
        layers: vec![Layer::new(Face::Xmax, thickness, sigma).with_viscosity(nu_add)],
        mode: SpongeMode::Both,
        far_field_rule: FarFieldRule::Shift,
        matched: None,
    }
}

/// Largest density difference to the reference, relative to the deficit of the vortex, for
/// each case, the step at which it occurred and the number of steps run.
fn measure(cases: &[Case]) -> Vec<(f64, usize, usize)> {
    let u0 = stream();
    let thickest = cases.iter().map(Case::thickness).fold(0.0, f64::max);
    // Until the centre of the vortex is 4 radii past the outer face of the thickest layer.
    let travel = INTERIOR as f64 - START + thickest + 4.0 * RADIUS;
    let steps = (travel / u0[0]).ceil() as usize;
    // The vortex stays 3 radii clear of the layer that ends the reference box.
    let reference_length = (START + travel + 3.0 * RADIUS).ceil() as usize + 32;
    let mut reference = build(
        reference_length,
        far_field(0.0, u0),
        &[Layer::new(Face::Xmax, 32.0, 0.16)],
        SpongeMode::Both,
        None,
    );
    let mut boxes: Vec<BoxSim> = cases
        .iter()
        .map(|c| {
            let mut sim = build(
                INTERIOR + c.thickness() as usize,
                c.upper.clone(),
                &c.layers,
                c.mode,
                c.matched,
            );
            sim.set_far_field_rule(c.far_field_rule);
            sim
        })
        .collect();
    let window = INTERIOR - (3.0 * RADIUS) as usize;
    let density = |sim: &BoxSim| -> Vec<f64> {
        let f = sim.populations();
        let mut out = Vec::with_capacity(window * NY);
        for y in 0..NY {
            for x in 0..window {
                out.push(f[sim.index(x, y, 0)].iter().sum());
            }
        }
        out
    };
    let mut worst = vec![(0.0f64, 0usize); cases.len()];
    for step in 1..=steps {
        rayon::join(
            || reference.step(),
            || boxes.par_iter_mut().for_each(BoxSim::step),
        );
        if step % 4 != 0 {
            continue;
        }
        let want = density(&reference);
        worst.par_iter_mut().zip(&boxes).for_each(|(w, sim)| {
            let d = density(sim)
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            if d > w.0 {
                *w = (d, step);
            }
        });
    }
    worst
        .into_iter()
        .map(|(d, step)| (d / deficit(), step, steps))
        .collect()
}

fn print(cases: &[Case], results: &[(f64, usize, usize)]) {
    println!(
        "vortex (core radius {RADIUS} cells, swirl {SWIRL}, density deficit {:.3e}) leaving \
         with a Mach 0.1 stream, nu = {NU}:\nlargest density difference to the reference box \
         at least 3 radii upstream, relative to the deficit",
        deficit()
    );
    for (c, (value, step, steps)) in cases.iter().zip(results) {
        println!(
            "  {:<58} {value:.3e} = {:6.1} dB (step {step} of {steps})",
            c.name,
            20.0 * value.log10()
        );
    }
}

fn mean() -> Source {
    Source::constant(Prescribed::state(0.0, stream()))
}

fn far() -> Condition {
    far_field(0.0, stream())
}

#[test]
fn vortex_through_an_open_face() {
    let cases = [
        bare("pressure", Condition::Pressure(mean())),
        bare("outflow", Condition::outflow()),
        bare("far field", far()),
        layered("far field", far(), 32.0, 0.04, 0.0),
        layered("far field", far(), 32.0, 0.04, 0.1),
        layered("outflow", Condition::outflow(), 32.0, 0.0, 0.1),
    ];
    let r = pool().install(|| measure(&cases));
    print(&cases, &r);
    println!(
        "  limits: bare faces above 0.1; far field + layer of 32 cells with sigma_max 0.04 \
         below 0.08"
    );
    assert!(r[..3].iter().all(|bare| bare.0 > 0.1));
    assert!(r[3].0 < 0.08);
}

/// The full table of the report. About two minutes on twelve threads.
#[test]
#[ignore = "long: the full table of docs/reports/boundary.md"]
fn vortex_table() {
    let mut cases = vec![
        bare("pressure", Condition::Pressure(mean())),
        bare("outflow", Condition::outflow()),
        bare("far field", far()),
        bare("velocity", Condition::Velocity(mean())),
    ];
    for (thickness, sigma) in [
        (16.0, 0.16),
        (32.0, 0.02),
        (32.0, 0.04),
        (32.0, 0.08),
        (32.0, 0.16),
        (64.0, 0.01),
        (64.0, 0.02),
        (64.0, 0.04),
        (64.0, 0.08),
    ] {
        cases.push(layered("far field", far(), thickness, sigma, 0.0));
    }
    cases.push(layered(
        "pressure",
        Condition::Pressure(mean()),
        32.0,
        0.04,
        0.0,
    ));
    cases.push(layered("outflow", Condition::outflow(), 32.0, 0.04, 0.0));
    cases.push(layered("far field", far(), 32.0, 0.04, 0.1));
    cases.push(layered("far field", far(), 64.0, 0.02, 0.1));
    cases.push(layered("outflow", Condition::outflow(), 32.0, 0.0, 0.1));
    cases.push(layered("outflow", Condition::outflow(), 64.0, 0.0, 0.1));
    cases.push(layered("outflow", Condition::outflow(), 64.0, 0.0, 0.3));
    cases.push(Case {
        name: "far field + viscosity + 0.1 over 64 cells, sigma_max 0.04 over the outer 32"
            .to_string(),
        upper: far(),
        layers: vec![
            Layer::new(Face::Xmax, 64.0, 0.0).with_viscosity(0.1),
            Layer::new(Face::Xmax, 32.0, 0.04),
        ],
        mode: SpongeMode::Both,
        far_field_rule: FarFieldRule::Shift,
        matched: None,
    });
    cases.push(Case {
        name: "far field, equilibrium only (DESIGN 4.11), no layer".to_string(),
        far_field_rule: FarFieldRule::Equilibrium,
        ..bare("far field", far())
    });
    for (name, mode) in [
        ("density only", SpongeMode::Density),
        ("velocity only", SpongeMode::Velocity),
    ] {
        cases.push(Case {
            name: format!("far field + layer 32 cells, sigma_max 0.04, pulls {name}"),
            upper: far(),
            layers: vec![Layer::new(Face::Xmax, 32.0, 0.04)],
            mode,
            far_field_rule: FarFieldRule::Shift,
            matched: None,
        });
    }
    let r = pool().install(|| measure(&cases));
    print(&cases, &r);
}

/// The layer that leaves the velocity along the face alone, for the vortex.
#[test]
#[ignore = "long: variant for docs/reports/boundary.md"]
fn vortex_through_a_layer_that_spares_the_tangential_velocity() {
    let mut cases = Vec::new();
    for (thickness, sigma) in [(32.0, 0.04), (64.0, 0.02)] {
        for (name, mode) in [
            ("spec", SpongeMode::Both),
            ("normal only", SpongeMode::Normal(0)),
        ] {
            cases.push(Case {
                name: format!("far field + layer {thickness:.0} cells, sigma_max {sigma}, {name}"),
                upper: far(),
                layers: vec![Layer::new(Face::Xmax, thickness, sigma)],
                mode,
                far_field_rule: FarFieldRule::Shift,
                matched: None,
            });
        }
    }
    let r = pool().install(|| measure(&cases));
    print(&cases, &r);
}

/// The matched layer for the vortex: alone, weaker, and behind a band of added viscosity.
#[test]
#[ignore = "long: table of docs/reports/boundary.md"]
fn vortex_through_a_matched_layer() {
    let matched = |name: &str, thickness: f64, product: f64, viscous: Option<(f64, f64)>| Case {
        name: name.to_string(),
        layers: viscous
            .map(|(depth, nu_add)| Layer::new(Face::Xmax, depth, 0.0).with_viscosity(nu_add))
            .into_iter()
            .collect(),
        matched: Some(Layer::new(Face::Xmax, thickness, product / thickness)),
        ..bare("far field", far())
    };
    let mut cases = Vec::new();
    for thickness in [16.0, 32.0, 64.0] {
        cases.push(layered(
            "far field",
            far(),
            thickness,
            1.25 / thickness,
            0.0,
        ));
        for product in [1.25, 4.0, 8.0] {
            cases.push(matched(
                &format!("matched {thickness:.0} cells, sigma_max x thickness {product}"),
                thickness,
                product,
                None,
            ));
        }
        cases.push(matched(
            &format!("matched {thickness:.0} cells, product 8, viscosity + 0.1 over 64 cells"),
            thickness,
            8.0,
            Some((64.0, 0.1)),
        ));
    }
    let r = pool().install(|| measure(&cases));
    print(&cases, &r);
}
