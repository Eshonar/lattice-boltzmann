//! Checks of the link rules, of the macroscopic values of boundary cells, of the edge rule
//! and of the counters (`docs/spec/boundary.md`, the required checks of section 11).

mod common;

use common::{Rng, deviation_from, far_field, params, pressure, velocity};
use lbm_bc::{
    BoxSim, Condition, Face, FarFieldRule, Layer, Prescribed, Profile, RefDist, Source, SpongeMode,
    VelocityRule,
};
use lbm_core::Q;
use lbm_ref::{Dd, equilibrium};

/// Runs a uniform flow through a box with open faces and returns the largest deviation of
/// the density and of the velocity from the uniform state.
fn uniform_flow(cond: [Condition; 6], drho: f64, u: [f64; 3], rule: VelocityRule) -> (f64, f64) {
    let mut sim = BoxSim::new([10, 8, 6], cond, params(1e-3)).unwrap();
    sim.set_velocity_rule(rule);
    sim.set_equilibrium(|_, _, _| (1.0 + drho, u));
    let mut worst = (0.0f64, 0.0f64);
    for _ in 0..10 {
        sim.run(30);
        let d = deviation_from(&sim, drho, u);
        worst = (worst.0.max(d.0), worst.1.max(d.1));
    }
    worst
}

#[test]
fn uniform_flow_is_a_fixed_point_of_every_open_face() {
    let drho = 0.01;
    // (name, velocity, conditions in the order x-, x+, y-, y+, z-, z+)
    let cases: Vec<(&str, [f64; 3], [Condition; 6])> = vec![
        (
            "velocity | pressure | far field | outflow | symmetry | symmetry",
            [0.05, 0.03, 0.0],
            [
                velocity([0.05, 0.03, 0.0]),
                pressure(drho),
                far_field(drho, [0.05, 0.03, 0.0]),
                Condition::outflow(),
                Condition::Symmetry,
                Condition::Symmetry,
            ],
        ),
        (
            "velocity | outflow | pressure | pressure | far field | far field",
            [0.04, -0.03, 0.02],
            [
                velocity([0.04, -0.03, 0.02]),
                Condition::outflow(),
                pressure(drho),
                pressure(drho),
                far_field(drho, [0.04, -0.03, 0.02]),
                far_field(drho, [0.04, -0.03, 0.02]),
            ],
        ),
        (
            "far field on all six faces",
            [-0.03, 0.05, 0.04],
            std::array::from_fn(|_| far_field(drho, [-0.03, 0.05, 0.04])),
        ),
        (
            "pressure | pressure | outflow | outflow | velocity | far field",
            [0.02, 0.05, 0.04],
            [
                pressure(drho),
                pressure(drho),
                Condition::outflow(),
                Condition::outflow(),
                velocity([0.02, 0.05, 0.04]),
                far_field(drho, [0.02, 0.05, 0.04]),
            ],
        ),
    ];
    println!("uniform flow through open faces, 300 steps, box 10 x 8 x 6 (limit 2e-14):");
    for (name, u, cond) in cases {
        let spec = uniform_flow(cond.clone(), drho, u, VelocityRule::Shift);
        let reflect = uniform_flow(cond.clone(), drho, u, VelocityRule::Reflect);
        let linear = uniform_flow(cond, drho, u, VelocityRule::Linear);
        println!("  {name}");
        for (rule, r) in [
            ("rule of the spec", spec),
            ("reflection + odd part of G", reflect),
            ("reflection + wall term", linear),
        ] {
            println!(
                "    {rule:<27}: max |drho - drho0| = {:.2e}, max |u - u0| = {:.2e}",
                r.0, r.1
            );
        }
        assert!(spec.0 < 2e-14 && spec.1 < 2e-14, "{name}: {spec:?}");
        assert!(
            reflect.0 < 2e-14 && reflect.1 < 2e-14,
            "{name}: {reflect:?}"
        );
    }
}

#[test]
fn velocity_face_lets_exactly_rho_u_through() {
    // A duct that is periodic in y and z: every link through the x faces belongs to them.
    let (drho, u) = (0.02, [0.06, 0.02, -0.01]);
    let mut cond = common::all_periodic();
    cond[Face::Xmin.index()] = velocity(u);
    cond[Face::Xmax.index()] = pressure(drho);
    let n = [8, 6, 5];
    let mut sim = BoxSim::new(n, cond, params(1e-3)).unwrap();
    sim.set_equilibrium(|_, _, _| (1.0 + drho, u));
    sim.run(5);
    sim.reset_counters();
    sim.step();
    let c = sim.counters();
    let area = (n[1] * n[2]) as f64;
    let want = (1.0 + drho) * u[0] * area;
    let (inflow, outflow) = (
        c.faces[Face::Xmin.index()].mass.to_f64(),
        c.faces[Face::Xmax.index()].mass.to_f64(),
    );
    println!(
        "mass through the velocity face per step: {inflow:.15e}, rho u_n A = {want:.15e}, \
         difference {:.2e} (limit 1e-14); through the pressure face {outflow:.15e}",
        inflow - want
    );
    assert!((inflow - want).abs() < 1e-14);
    assert!((outflow + want).abs() < 1e-14);
    // momentum through the inlet: rho u_n u A plus the pressure deviation on the face
    let mx = c.faces[Face::Xmin.index()].momentum[0].to_f64();
    let want_mx = ((1.0 + drho) * u[0] * u[0] + drho / 3.0) * area;
    println!(
        "x momentum through the velocity face per step: {mx:.15e}, (rho u_n^2 + drho / 3) A = \
         {want_mx:.15e}, difference {:.2e} (limit 1e-14)",
        mx - want_mx
    );
    assert!((mx - want_mx).abs() < 1e-14);
}

/// A box with one face of every kind, a solid block, a body force, an absorbing layer and a
/// rough initial state.
fn mixed_box(audit: bool) -> BoxSim {
    let inlet = Source::field(|t, pos| {
        let ramp = 1.0 + 0.01 * t;
        Prescribed {
            u: [
                0.03 * ramp * (1.0 + 0.1 * (0.5 * pos[1]).sin()),
                0.004,
                0.002 * (0.3 * pos[2]).cos(),
            ],
            drho_n: 1e-3,
            ..Prescribed::default()
        }
    });
    let outlet = Source::uniform(|t| Prescribed {
        drho: 0.002 * (0.05 * t).sin(),
        u_n: [1e-3, 0.0, -1e-3],
        ..Prescribed::default()
    });
    let far = Source::constant(Prescribed::state(0.001, [0.02, 0.0, 0.01]));
    let free = Source::constant(Prescribed {
        drho_n: 2e-4,
        u_n: [0.0, 1e-3, 0.0],
        ..Prescribed::default()
    });
    let cond = [
        Condition::Velocity(inlet),
        Condition::Pressure(outlet),
        Condition::Wall {
            velocity: [0.02, 0.0, 0.01],
        },
        Condition::Symmetry,
        Condition::FarField(far.clone()),
        Condition::Outflow(free),
    ];
    let n = [12, 10, 6];
    let mut sim = BoxSim::new(n, cond, params(2e-3)).unwrap();
    sim.set_audit(audit);
    sim.set_accel([2e-5, -1e-5, 1e-5]);
    let flag = sim.add_wall([0.0, 0.01, 0.0]).unwrap();
    for z in 2..4 {
        for y in 4..6 {
            for x in 5..7 {
                sim.set_flag(x, y, z, flag).unwrap();
            }
        }
    }
    sim.set_sponge(
        &[
            Layer::new(Face::Zmin, 3.0, 0.2).with_viscosity(0.01),
            Layer::new(Face::Xmax, 4.0, 0.1).with_profile(Profile::Power(2.0)),
        ],
        far,
        SpongeMode::Both,
    )
    .unwrap();
    let mut rng = Rng::new(7);
    let cells = sim.cells();
    let state: Vec<(f64, [f64; 3])> = (0..cells)
        .map(|_| {
            (
                1.0 + 0.01 * rng.uniform(),
                [
                    0.02 + 0.02 * rng.uniform(),
                    0.02 * rng.uniform(),
                    0.02 * rng.uniform(),
                ],
            )
        })
        .collect();
    sim.set_equilibrium(|x, y, z| state[x + n[0] * (y + n[1] * z)]);
    sim
}

#[test]
fn counters_account_for_every_change_of_the_totals() {
    // In audit mode the collision is counted too. Then the change of the total mass and
    // momentum per step is the sum of the counters up to the rounding of the double-double
    // sums themselves.
    let mut sim = mixed_box(true);
    let mut worst = [0.0f64; 4];
    let mut gross = [0.0f64; 4];
    for _ in 0..30 {
        let before = sim.totals();
        sim.reset_counters();
        sim.step();
        let after = sim.totals();
        let total = sim.counters().total();
        let d = (after.0 - before.0) - total.mass;
        worst[0] = worst[0].max(d.abs().to_f64());
        gross[0] = gross[0].max((after.0 - before.0).abs().to_f64());
        for a in 0..3 {
            let d = (after.1[a] - before.1[a]) - total.momentum[a];
            worst[a + 1] = worst[a + 1].max(d.abs().to_f64());
            gross[a + 1] = gross[a + 1].max((after.1[a] - before.1[a]).abs().to_f64());
        }
    }
    println!(
        "audit mode, 30 steps, every kind of face, solid block, layer, body force:\n  \
         largest change per step   mass {:.3e}  momentum {:.3e} {:.3e} {:.3e}\n  \
         largest |change - counters| mass {:.3e}  momentum {:.3e} {:.3e} {:.3e} (limit 1e-26)",
        gross[0], gross[1], gross[2], gross[3], worst[0], worst[1], worst[2], worst[3]
    );
    for w in worst {
        assert!(w < 1e-26, "{worst:?}");
    }
    // every counter that should be active is
    let c = sim.counters();
    for face in Face::ALL {
        assert!(
            c.faces[face.index()]
                .momentum
                .iter()
                .any(|m| m.to_f64() != 0.0),
            "{face:?}"
        );
    }
    assert_eq!(
        c.faces[Face::Ymax.index()].mass,
        Dd::ZERO,
        "a symmetry face passes no mass"
    );
    assert!(c.sponge.mass.to_f64() != 0.0 && c.solids.momentum[0].to_f64() != 0.0);
}

#[test]
fn mass_balance_closes_to_rounding_without_audit() {
    // Without the audit the only thing not counted is the rounding error of the collision.
    let mut sim = mixed_box(false);
    let before = sim.totals().0;
    sim.reset_counters();
    let steps = 200;
    sim.run(steps);
    let change = sim.totals().0 - before;
    let counted = sim.counters().total().mass;
    let residual = (change - counted).to_f64();
    let fluid = (0..sim.cells()).filter(|&i| sim.flag(i) == 0).count();
    let limit = 1e-17 * (fluid * steps) as f64;
    println!(
        "{steps} steps, {fluid} fluid cells: mass change {:.6e}, counters {:.6e}, residual \
         {residual:.3e} = {:.2e} per cell and step (limit 1e-17 per cell and step)",
        change.to_f64(),
        counted.to_f64(),
        residual / (fluid * steps) as f64
    );
    assert!(residual.abs() < limit);
}

#[test]
fn boundary_cells_hold_the_values_of_section_5() {
    let sim = {
        let mut sim = mixed_box(false);
        sim.step();
        sim
    };
    let mac = sim.macroscopic();
    let _ = mac;
    // The macroscopic values the stencil used in the last step are those of the pass at
    // its start: recompute them from a copy that has not stepped.
    let mut fresh = mixed_box(false);
    let pre = fresh.macroscopic();
    fresh.step();
    let i = fresh.index(0, 3, 2);
    let own = pre[i];
    // velocity face (x-): velocity on the face, density of the ghost cell
    let b = fresh.boundary_macro(i, 0, -1).unwrap();
    let p = fresh.prescribed(Face::Xmin, [-0.5, 3.0, 2.0], 0);
    assert!(b.u_on_face && !b.drho_on_face);
    assert_eq!(b.u, p.u);
    assert_eq!(b.drho, own[0] + p.drho_n);
    // pressure face (x+): density on the face, ghost velocity
    let i = fresh.index(11, 3, 2);
    let own = pre[i];
    let b = fresh.boundary_macro(i, 0, 1).unwrap();
    let p = fresh.prescribed(Face::Xmax, [11.5, 3.0, 2.0], 0);
    assert!(!b.u_on_face && b.drho_on_face);
    assert_eq!(b.drho, p.drho);
    assert_eq!(
        b.u,
        [own[1] + p.u_n[0], own[2] + p.u_n[1], own[3] + p.u_n[2]]
    );
    // wall (y-): wall velocity on the face, the cell's own density
    let i = fresh.index(3, 0, 2);
    let own = pre[i];
    let b = fresh.boundary_macro(i, 1, -1).unwrap();
    assert!(b.u_on_face && !b.drho_on_face);
    assert_eq!((b.drho, b.u), (own[0], [0.02, 0.0, 0.01]));
    // symmetry (y+): the mirror image
    let i = fresh.index(3, 9, 2);
    let own = pre[i];
    let b = fresh.boundary_macro(i, 1, 1).unwrap();
    assert!(!b.u_on_face && !b.drho_on_face);
    assert_eq!((b.drho, b.u), (own[0], [own[1], -own[2], own[3]]));
    // far field (z-): the prescribed state at the centre of the boundary cell
    let i = fresh.index(3, 3, 0);
    let b = fresh.boundary_macro(i, 2, -1).unwrap();
    assert!(!b.u_on_face && !b.drho_on_face);
    assert_eq!((b.drho, b.u), (0.001, [0.02, 0.0, 0.01]));
    // free outflow (z+): the cell's own values plus the prescribed gradients
    let i = fresh.index(3, 3, 5);
    let own = pre[i];
    let b = fresh.boundary_macro(i, 2, 1).unwrap();
    assert!(!b.u_on_face && !b.drho_on_face);
    assert_eq!(b.drho, own[0] + 2e-4);
    assert_eq!(b.u, [own[1], own[2] + 1e-3, own[3]]);
    // an interior neighbour is not a boundary cell
    assert!(fresh.boundary_macro(fresh.index(3, 3, 2), 0, 1).is_none());
    println!("boundary-cell values of all six kinds agree with section 5 of the spec");
}

#[test]
fn edges_belong_to_the_face_of_the_highest_rank() {
    let wall = Condition::wall();
    let lid = Condition::Wall {
        velocity: [0.1, 0.0, 0.0],
    };
    let open = [
        velocity([0.0; 3]),
        far_field(0.0, [0.0; 3]),
        pressure(0.0),
        Condition::outflow(),
        Condition::Symmetry,
    ];
    // wall > velocity > far field > pressure > outflow > symmetry
    let mut order = vec![wall.clone()];
    order.extend(open.iter().cloned());
    for hi in 0..order.len() {
        for lo in hi + 1..order.len() {
            for swap in [false, true] {
                let (cx, cy) = if swap {
                    (order[lo].clone(), order[hi].clone())
                } else {
                    (order[hi].clone(), order[lo].clone())
                };
                let cond = [
                    cx.clone(),
                    cx,
                    cy.clone(),
                    cy,
                    Condition::Periodic,
                    Condition::Periodic,
                ];
                let sim = BoxSim::new([4, 4, 4], cond, params(1e-3)).unwrap();
                let owner = sim.owner([-1, 1, 0]);
                let want = if swap { Face::Ymax } else { Face::Xmin };
                assert_eq!(owner, want, "{} vs {}", order[hi].name(), order[lo].name());
            }
        }
    }
    // equal rank: the face of the higher axis, except that a moving wall beats one at rest
    let sim = BoxSim::new(
        [4, 4, 4],
        [
            lid.clone(),
            wall.clone(),
            wall.clone(),
            wall.clone(),
            wall.clone(),
            lid,
        ],
        params(1e-3),
    )
    .unwrap();
    assert_eq!(sim.owner([-1, 1, 0]), Face::Xmin); // moving x- against y+ at rest
    assert_eq!(sim.owner([1, 1, 0]), Face::Ymax); // both at rest: higher axis
    assert_eq!(sim.owner([-1, 0, 1]), Face::Zmax); // both moving: higher axis
    assert_eq!(sim.owner([-1, 1, 1]), Face::Zmax);
    assert_eq!(sim.owner([1, -1, -1]), Face::Zmin);
    // a periodic axis is never outside
    let sim = BoxSim::new(
        [4, 4, 4],
        [
            pressure(0.0),
            pressure(0.0),
            Condition::Periodic,
            Condition::Periodic,
            velocity([0.0; 3]),
            velocity([0.0; 3]),
        ],
        params(1e-3),
    )
    .unwrap();
    assert_eq!(sim.owner([1, 0, -1]), Face::Zmin);
    println!(
        "edge ownership follows the rank wall > velocity > far field > pressure > outflow > symmetry"
    );
}

#[test]
fn prescribed_gradients_reproduce_a_linear_shear_flow() {
    // u_y = g x between a velocity face (x-) and a face with prescribed normal gradient
    // d u_y / d n = g (x+). The linear profile is an exact steady solution, so with the
    // gradient prescribed it must stay; with a zero gradient the profile bends.
    let g = 1e-3;
    let n = [24, 4, 1];
    let run = |upper: Condition| {
        let mut cond = common::all_periodic();
        cond[Face::Xmin.index()] = velocity([0.0, -0.5 * g, 0.0]);
        cond[Face::Xmax.index()] = upper;
        let mut sim = BoxSim::new(n, cond, params(0.05)).unwrap();
        sim.set_equilibrium(|x, _, _| (1.0, [0.0, g * x as f64, 0.0]));
        sim.run(12000);
        let mac = sim.macroscopic();
        (0..sim.cells())
            .map(|i| (mac[i][2] - g * sim.coords(i)[0] as f64).abs())
            .fold(0.0, f64::max)
            / (g * n[0] as f64)
    };
    let grad = Prescribed {
        u_n: [0.0, g, 0.0],
        ..Prescribed::default()
    };
    let with_out = run(Condition::Outflow(Source::constant(grad)));
    let with_p = run(Condition::Pressure(Source::constant(grad)));
    let zero_out = run(Condition::outflow());
    let zero_p = run(pressure(0.0));
    println!(
        "linear shear flow, 12000 steps, largest error of u_y relative to its range:\n  \
         outflow face  with d u / d n = g: {with_out:.2e}   with zero gradient: {zero_out:.2e}\n  \
         pressure face with d u / d n = g: {with_p:.2e}   with zero gradient: {zero_p:.2e}\n  \
         (limit with the gradient 1e-7)"
    );
    assert!(with_out < 1e-7 && with_p < 1e-7);
    assert!(zero_out > 1e-3 && zero_p > 1e-3);
}

#[test]
fn layer_does_nothing_to_the_target_state_and_nothing_outside_the_band() {
    let (drho, u) = (0.004, [0.05, -0.02, 0.03]);
    let target = Source::constant(Prescribed::state(drho, u));
    // (a) the target state is a fixed point
    let mut sim = BoxSim::periodic([8, 8, 8], params(1e-3)).unwrap();
    sim.set_sponge(
        &[Layer::new(Face::Xmax, 4.0, 0.3)],
        target.clone(),
        SpongeMode::Both,
    )
    .unwrap();
    sim.set_equilibrium(|_, _, _| (1.0 + drho, u));
    sim.run(100);
    let d = deviation_from(&sim, drho, u);
    println!(
        "target state in the layer, 100 steps: max |drho - target| = {:.2e}, max |u - target| = \
         {:.2e} (limit 1e-14); counted mass source {:.2e}",
        d.0,
        d.1,
        sim.counters().sponge.mass.to_f64()
    );
    assert!(d.0 < 1e-14 && d.1 < 1e-14);

    // (b) one step with and without the layer differs only in cells the band can reach
    let n = [16, 6, 6];
    let build = |layer: bool| {
        let mut sim = BoxSim::periodic(n, params(1e-3)).unwrap();
        if layer {
            sim.set_sponge(
                &[Layer::new(Face::Xmax, 4.0, 0.3)],
                target.clone(),
                SpongeMode::Both,
            )
            .unwrap();
        }
        let mut rng = Rng::new(3);
        let state: Vec<f64> = (0..sim.cells()).map(|_| 0.01 * rng.uniform()).collect();
        sim.set_equilibrium(|x, y, z| (1.0 + state[x + n[0] * (y + n[1] * z)], [0.02, 0.0, 0.0]));
        sim.step();
        sim
    };
    let (a, b) = (build(true), build(false));
    let mut differing = 0;
    for i in 0..a.cells() {
        let x = a.coords(i)[0];
        let same =
            (0..Q).all(|q| a.populations()[i][q].to_bits() == b.populations()[i][q].to_bits());
        // band: x = 12..16; after one streaming step its neighbours 11 and 0 change too
        if (1..11).contains(&x) {
            assert!(same, "cell {i} at x = {x} changed outside the band");
        } else if !same {
            differing += 1;
        }
    }
    println!("cells changed by the layer after one step: {differing} (all with x outside 1..11)");
    assert!(differing > 0);
}

/// Makes a condition from the source of its prescribed values.
type Kind = fn(Source) -> Condition;

#[test]
fn open_faces_send_the_shifted_distribution_of_the_nearest_cell() {
    // One step from a rough state. What entered through an open face must be the
    // post-collision value of the nearest fluid cell with its equilibrium part moved to the
    // state of the boundary cell (section 4 of the spec), computed here independently.
    let value = Prescribed {
        drho: 0.003,
        u: [0.04, 0.01, -0.02],
        drho_n: 2e-4,
        u_n: [1e-3, -5e-4, 2e-4],
    };
    let n = [6, 5, 4];
    let kinds: [(&str, Kind); 4] = [
        ("velocity", Condition::Velocity),
        ("pressure", Condition::Pressure),
        ("outflow", Condition::Outflow),
        ("far field", Condition::FarField),
    ];
    println!("values that entered through an open face against the rule of the spec:");
    for (name, make) in kinds {
        let mut cond = common::all_periodic();
        cond[Face::Xmin.index()] = make(Source::constant(value));
        cond[Face::Xmax.index()] = make(Source::constant(value));
        let mut sim = BoxSim::new(n, cond, params(1e-3)).unwrap();
        let mut rng = Rng::new(11);
        let state: Vec<(f64, [f64; 3])> = (0..sim.cells())
            .map(|_| {
                (
                    1.0 + 0.02 * rng.uniform(),
                    [
                        0.03 * rng.uniform(),
                        0.03 * rng.uniform(),
                        0.03 * rng.uniform(),
                    ],
                )
            })
            .collect();
        sim.set_equilibrium(|x, y, z| state[x + n[0] * (y + n[1] * z)]);
        sim.step();
        let lat = sim.lattice().clone();
        let post = sim.post_collision();
        let mut worst: f64 = 0.0;
        for i in 0..sim.cells() {
            let [x, y, z] = sim.coords(i);
            for q in 0..Q {
                let c = lbm_core::C[q];
                let entering = (x == 0 && c[0] == 1) || (x == n[0] - 1 && c[0] == -1);
                if !entering {
                    continue;
                }
                // The nearest fluid cell of the boundary cell the value came from.
                let wrap =
                    |v: usize, d: i32, len: usize| ((v as i32 - d).rem_euclid(len as i32)) as usize;
                let j = sim.index(x, wrap(y, c[1], n[1]), wrap(z, c[2], n[2]));
                let drho_s: f64 = post[j].iter().sum();
                let rho_s = 1.0 + drho_s;
                let u_s: [f64; 3] = std::array::from_fn(|a| {
                    (0..Q)
                        .map(|k| f64::from(lbm_core::C[k][a]) * post[j][k])
                        .sum::<f64>()
                        / rho_s
                });
                let (rho_b, u_b) = match name {
                    "velocity" => (
                        rho_s + value.drho_n,
                        [0, 1, 2].map(|a| 2.0 * value.u[a] - u_s[a]),
                    ),
                    "pressure" => (
                        2.0 * (1.0 + value.drho) - rho_s,
                        [0, 1, 2].map(|a| u_s[a] + value.u_n[a]),
                    ),
                    "outflow" => (
                        rho_s + value.drho_n,
                        [0, 1, 2].map(|a| u_s[a] + value.u_n[a]),
                    ),
                    _ => (1.0 + value.drho, value.u),
                };
                let want = post[j][q] + rho_b * RefDist::new(&lat, &u_b).unit(q)
                    - rho_s * RefDist::new(&lat, &u_s).unit(q);
                worst = worst.max((sim.populations()[i][q] - want).abs());
            }
        }
        println!("  {name:<10} max difference {worst:.2e} (limit 1e-15)");
        assert!(worst < 1e-15, "{name}");
    }
}

#[test]
fn far_field_rule_of_the_design_sends_the_equilibrium_only() {
    let (drho, u) = (0.003, [0.04, 0.01, -0.02]);
    let mut cond = common::all_periodic();
    cond[Face::Xmin.index()] = far_field(drho, u);
    cond[Face::Xmax.index()] = far_field(drho, u);
    let n = [6, 5, 4];
    let mut sim = BoxSim::new(n, cond, params(1e-3)).unwrap();
    sim.set_far_field_rule(FarFieldRule::Equilibrium);
    let mut rng = Rng::new(11);
    let state: Vec<f64> = (0..sim.cells()).map(|_| 0.02 * rng.uniform()).collect();
    sim.set_equilibrium(|x, y, z| (1.0 + state[x + n[0] * (y + n[1] * z)], [0.0; 3]));
    sim.step();
    let want = equilibrium(sim.lattice(), 1.0 + drho, &u);
    let mut worst: f64 = 0.0;
    for i in 0..sim.cells() {
        let x = sim.coords(i)[0];
        for (q, c) in lbm_core::C.iter().enumerate() {
            let entering = (x == 0 && c[0] == 1) || (x == n[0] - 1 && c[0] == -1);
            if entering {
                worst = worst.max((sim.populations()[i][q] - want[q]).abs());
            }
        }
    }
    println!(
        "far-field face with the rule of DESIGN 4.11: max |f_in - f_eq(prescribed)| =          {worst:.2e} (limit 1e-16)"
    );
    assert!(worst < 1e-16);
}
