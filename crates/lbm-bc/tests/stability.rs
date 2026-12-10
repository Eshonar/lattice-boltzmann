//! Growth of a small disturbance on a uniform flow, for combinations of faces.
//!
//! A uniform flow is a fixed point of every face rule, so what is measured here is whether
//! a disturbance of the size of rounding errors stays there.

mod common;

use common::{deviation_from, far_field, params, pool, pressure, velocity};
use lbm_bc::{
    BoxSim, Condition, Face, Layer, Prescribed, PressureRule, Source, SpongeMode, VelocityRule,
};
use lbm_ref::{Params, Sim};

struct Setup {
    name: &'static str,
    n: [usize; 3],
    cond: [Condition; 6],
    u: [f64; 3],
    layers: Vec<Layer>,
    rules: (VelocityRule, PressureRule),
}

const SPEC: (VelocityRule, PressureRule) = (VelocityRule::Shift, PressureRule::Shift);
const DESIGN: (VelocityRule, PressureRule) = (VelocityRule::Reflect, PressureRule::AntiBounceBack);

/// Largest deviation from the uniform state after each of `blocks` blocks of `block` steps,
/// starting from the uniform state plus `1e-12` in one population.
fn history(setup: &Setup, par: Params<f64>, block: usize, blocks: usize) -> Vec<f64> {
    let n = setup.n;
    let u = setup.u;
    let mut sim = BoxSim::new(n, setup.cond.clone(), par).unwrap();
    sim.set_velocity_rule(setup.rules.0);
    sim.set_pressure_rule(setup.rules.1);
    if !setup.layers.is_empty() {
        let target = Source::constant(Prescribed::state(0.0, u));
        sim.set_sponge(&setup.layers, target, SpongeMode::Both)
            .unwrap();
    }
    sim.set_equilibrium(|_, _, _| (1.0, u));
    let seed = sim.index(n[0] / 2, n[1] / 2, 0);
    sim.populations_mut()[seed][13] += 1e-12;
    (0..blocks)
        .map(|_| {
            sim.run(block);
            let d = deviation_from(&sim, 0.0, u);
            let v = d.0.max(d.1);
            if v.is_finite() { v } else { f64::INFINITY }
        })
        .collect()
}

fn line(values: &[f64]) -> String {
    values
        .iter()
        .map(|v| format!("{v:.1e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn periodic() -> Condition {
    Condition::Periodic
}

fn duct(u: [f64; 3], side: fn() -> Condition) -> [Condition; 6] {
    [
        velocity(u),
        pressure(0.0),
        side(),
        side(),
        periodic(),
        periodic(),
    ]
}

#[test]
fn recommended_combinations_stay_at_rounding_level() {
    let w = [0.04, -0.03, 0.0];
    let u = [0.04, 0.0, 0.0];
    let far = move || far_field(0.0, w);
    let n = [16, 12, 1];
    let setups = [
        Setup {
            name: "far field on x and y",
            n,
            cond: [far(), far(), far(), far(), periodic(), periodic()],
            u: w,
            layers: vec![],
            rules: SPEC,
        },
        Setup {
            name: "x: far field | pressure, y: pressure",
            n,
            cond: [
                far(),
                pressure(0.0),
                pressure(0.0),
                pressure(0.0),
                periodic(),
                periodic(),
            ],
            u: w,
            layers: vec![],
            rules: SPEC,
        },
        Setup {
            name: "x: far field | outflow, y: far field",
            n,
            cond: [
                far(),
                Condition::outflow(),
                far(),
                far(),
                periodic(),
                periodic(),
            ],
            u: w,
            layers: vec![],
            rules: SPEC,
        },
        Setup {
            name: "x: velocity | outflow, y: symmetry",
            n,
            cond: [
                velocity(u),
                Condition::outflow(),
                Condition::Symmetry,
                Condition::Symmetry,
                periodic(),
                periodic(),
            ],
            u,
            layers: vec![],
            rules: SPEC,
        },
        Setup {
            name: "x: velocity | far field, y: far field",
            n,
            cond: [velocity(w), far(), far(), far(), periodic(), periodic()],
            u: w,
            layers: vec![],
            rules: SPEC,
        },
        Setup {
            name: "x: velocity | velocity (flow leaves through a velocity face)",
            n,
            cond: [
                velocity(u),
                velocity(u),
                periodic(),
                periodic(),
                periodic(),
                periodic(),
            ],
            u,
            layers: vec![],
            rules: SPEC,
        },
        Setup {
            name: "y: velocity faces, flow along them",
            n,
            cond: [
                periodic(),
                periodic(),
                velocity(u),
                velocity(u),
                periodic(),
                periodic(),
            ],
            u,
            layers: vec![],
            rules: SPEC,
        },
        Setup {
            name: "x: velocity | pressure, y: symmetry, layer of 16 cells at the outlet",
            n: [48, 12, 1],
            cond: duct(u, || Condition::Symmetry),
            u,
            layers: vec![Layer::new(Face::Xmax, 16.0, 0.3)],
            rules: SPEC,
        },
    ];
    println!(
        "uniform flow of 0.04 to 0.05 plus 1e-12 in one population, box 16 x 12, nu = 1e-5,\n\
         largest deviation after each 2000 steps (limit 1e-11):"
    );
    for setup in &setups {
        let h = pool().install(|| history(setup, params(1e-5), 2000, 4));
        println!("  {:<66} {}", setup.name, line(&h));
        assert!(h.iter().all(|v| *v < 1e-11), "{}", setup.name);
    }
}

/// A duct with a velocity inlet and a pressure outlet and nothing that absorbs sound.
#[test]
#[ignore = "long: growth rates for docs/reports/boundary.md"]
fn duct_between_a_velocity_and_a_pressure_face() {
    let u = [0.04, 0.0, 0.0];
    let sym: fn() -> Condition = || Condition::Symmetry;
    let per: fn() -> Condition = periodic;
    let layer = |face: Face, thickness: f64, sigma: f64| Layer::new(face, thickness, sigma);
    let setups = [
        ("periodic sides, 16 x 12", [16, 12, 1], per, vec![], SPEC),
        ("periodic sides, 16 x 24", [16, 24, 1], per, vec![], SPEC),
        ("symmetry sides, 16 x 12", [16, 12, 1], sym, vec![], SPEC),
        ("symmetry sides, 48 x 12", [48, 12, 1], sym, vec![], SPEC),
        ("symmetry sides, 48 x 36", [48, 36, 1], sym, vec![], SPEC),
        (
            "symmetry sides, 48 x 12, layer 16 cells 0.3 at the outlet",
            [48, 12, 1],
            sym,
            vec![layer(Face::Xmax, 16.0, 0.3)],
            SPEC,
        ),
        (
            "symmetry sides, 48 x 12, layer 16 cells 0.3 at the inlet",
            [48, 12, 1],
            sym,
            vec![layer(Face::Xmin, 16.0, 0.3)],
            SPEC,
        ),
        (
            "symmetry sides, 48 x 12, layer 16 cells 0.3 at both",
            [48, 12, 1],
            sym,
            vec![layer(Face::Xmax, 16.0, 0.3), layer(Face::Xmin, 16.0, 0.3)],
            SPEC,
        ),
        (
            "symmetry sides, 64 x 12, layer 32 cells 0.08 at the outlet",
            [64, 12, 1],
            sym,
            vec![layer(Face::Xmax, 32.0, 0.08)],
            SPEC,
        ),
        (
            "periodic sides, 16 x 12, rules of DESIGN 4.11",
            [16, 12, 1],
            per,
            vec![],
            DESIGN,
        ),
        (
            "symmetry sides, 16 x 12, rules of DESIGN 4.11",
            [16, 12, 1],
            sym,
            vec![],
            DESIGN,
        ),
    ];
    for nu in [1e-3, 1e-5] {
        println!(
            "duct with velocity inlet and pressure outlet, uniform flow 0.04 plus 1e-12, nu = \
             {nu}: largest deviation after each 8000 steps"
        );
        for (name, n, side, layers, rules) in &setups {
            let setup = Setup {
                name,
                n: *n,
                cond: duct(u, *side),
                u,
                layers: layers.clone(),
                rules: *rules,
            };
            let h = pool().install(|| history(&setup, params(nu), 8000, 5));
            let rate = (h[4] / h[3]).ln() / 8000.0;
            println!("  {name:<62} {}   rate {rate:+.1e} per step", line(&h));
        }
    }
}

/// The six conditions of a box for a given stream velocity.
type Faces = fn([f64; 3]) -> [Condition; 6];

/// Other combinations with the rules of DESIGN 4.11 against the rules of the spec.
#[test]
#[ignore = "long: comparison of the face rules for docs/reports/boundary.md"]
fn reflecting_rules_against_the_rules_of_the_spec() {
    let u = [0.04, 0.0, 0.0];
    let combos: [(&str, Faces); 4] = [
        ("x: velocity | pressure, y: periodic", |u| duct(u, periodic)),
        (
            "x: pressure | velocity (flow leaves through the velocity face)",
            |u| {
                [
                    pressure(0.0),
                    velocity(u),
                    periodic(),
                    periodic(),
                    periodic(),
                    periodic(),
                ]
            },
        ),
        ("x: velocity | velocity", |u| {
            [
                velocity(u),
                velocity(u),
                periodic(),
                periodic(),
                periodic(),
                periodic(),
            ]
        }),
        ("y: velocity faces, flow along them", |u| {
            [
                periodic(),
                periodic(),
                velocity(u),
                velocity(u),
                periodic(),
                periodic(),
            ]
        }),
    ];
    for nu in [1e-3, 1e-5] {
        println!(
            "uniform flow 0.04 plus 1e-12, box 16 x 12, nu = {nu}: largest deviation after each 4000 steps"
        );
        for (name, cond) in combos {
            for (label, rules) in [("spec", SPEC), ("DESIGN 4.11", DESIGN)] {
                let setup = Setup {
                    name,
                    n: [16, 12, 1],
                    cond: cond(u),
                    u,
                    layers: vec![],
                    rules,
                };
                let h = pool().install(|| history(&setup, params(nu), 4000, 5));
                println!("  {name:<62} {label:<12} {}", line(&h));
            }
        }
    }
}

/// Minimal reproduction with `lbm_ref::Sim` alone: plug flow between two solid layers that
/// move with the fluid, periodic along the flow. The exact solution is the uniform flow.
#[test]
#[ignore = "long: instability of the wall rule of lbm-ref, see docs/reports/boundary.md"]
fn plug_flow_between_walls_moving_with_the_fluid_in_lbm_ref() {
    println!(
        "lbm_ref::Sim, 16 x 14 x 1 (12 fluid rows between two solid rows that move with the \
         fluid), uniform flow plus 1e-12:\nlargest |u - U| after each 1000 steps"
    );
    for (speed, nu, sigma) in [
        (0.02, 1e-3, 0.98),
        (0.04, 1e-3, 0.98),
        (0.08, 1e-3, 0.98),
        (0.04, 1e-2, 0.98),
        (0.04, 1e-4, 0.98),
        (0.04, 1e-3, 0.95),
        (0.04, 1e-3, 0.90),
        (0.04, 1e-5, 0.90),
    ] {
        let par = Params {
            sigma,
            ..params(nu)
        };
        let mut sim = Sim::<f64>::new(16, 14, 1, par).unwrap();
        let flag = sim.add_wall([speed, 0.0, 0.0]).unwrap();
        for x in 0..16 {
            sim.set_flag(x, 0, 0, flag).unwrap();
            sim.set_flag(x, 13, 0, flag).unwrap();
        }
        sim.set_equilibrium(|_, _, _| (1.0, [speed, 0.0, 0.0]));
        let seed = sim.index(8, 7, 0);
        sim.populations_mut()[seed][13] += 1e-12;
        let mut h = Vec::new();
        for _ in 0..6 {
            sim.run(1000);
            let mut worst = 0.0f64;
            for (i, m) in sim.macroscopic().iter().enumerate() {
                if sim.flag(i) == 0 {
                    worst = worst
                        .max((m[1] - speed).abs())
                        .max(m[2].abs())
                        .max(m[0].abs());
                }
            }
            h.push(if worst.is_finite() {
                worst
            } else {
                f64::INFINITY
            });
        }
        println!(
            "  U = {speed}, nu = {nu}, blend factor {sigma}: {}",
            line(&h)
        );
    }
}
