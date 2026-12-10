//! With periodic faces and walls only, the box reproduces `lbm_ref::Sim` bit for bit.
//!
//! `lbm_ref::Sim` is periodic in every direction and makes walls from solid cells. The
//! reference box is therefore one cell larger at each end of every wall axis, with a layer
//! of solid cells there, and fluid cell `(x, y, z)` of the `BoxSim` is its cell shifted by
//! the padding.

mod common;

use common::Rng;
use lbm_bc::{BoxSim, Condition, Face};
use lbm_core::Q;
use lbm_ref::{Params, Sim};

/// Builds both simulators with the same walls, solid block and initial state, runs them and
/// returns the number of fluid cells and of population values that differ.
fn compare(
    n: [usize; 3],
    cond: [Condition; 6],
    par: Params<f64>,
    accel: [f64; 3],
    block: Option<([usize; 3], [usize; 3], [f64; 3])>,
    steps: usize,
) -> (usize, usize) {
    let pad: [usize; 3] =
        std::array::from_fn(|a| usize::from(!matches!(cond[2 * a], Condition::Periodic)));
    let mut sim = BoxSim::new(n, cond.clone(), par).unwrap();
    let mut reference =
        Sim::<f64>::new(n[0] + 2 * pad[0], n[1] + 2 * pad[1], n[2] + 2 * pad[2], par).unwrap();
    sim.set_accel(accel);
    reference.set_force(lbm_core::force::Force::uniform(accel)).unwrap();

    // Solid layers of the reference box. A cell outside several faces takes the wall of the
    // face that owns the corresponding links of the `BoxSim`.
    let dims = reference.dims();
    let mut table: Vec<([f64; 3], u8)> = vec![([0.0; 3], 1)];
    for z in 0..dims[2] {
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                let p = [x, y, z];
                let out: [i32; 3] = std::array::from_fn(|a| {
                    if pad[a] == 0 {
                        0
                    } else if p[a] == 0 {
                        -1
                    } else if p[a] == dims[a] - 1 {
                        1
                    } else {
                        0
                    }
                });
                if out == [0; 3] {
                    continue;
                }
                let Condition::Wall { velocity } = sim.condition(sim.owner(out)) else {
                    panic!("only walls here");
                };
                let flag = match table.iter().find(|(v, _)| v == velocity) {
                    Some((_, flag)) => *flag,
                    None => {
                        let flag = reference.add_wall(*velocity).unwrap();
                        table.push((*velocity, flag));
                        flag
                    }
                };
                reference.set_flag(x, y, z, flag).unwrap();
            }
        }
    }
    // A solid block inside the fluid, moving with its own velocity.
    if let Some((lo, hi, velocity)) = block {
        let fa = sim.add_wall(velocity).unwrap();
        let fb = reference.add_wall(velocity).unwrap();
        for z in lo[2]..hi[2] {
            for y in lo[1]..hi[1] {
                for x in lo[0]..hi[0] {
                    sim.set_flag(x, y, z, fa).unwrap();
                    reference
                        .set_flag(x + pad[0], y + pad[1], z + pad[2], fb)
                        .unwrap();
                }
            }
        }
    }

    // The same random smooth-ish state in both.
    let mut rng = Rng::new(0x5EED);
    let cells = sim.cells();
    let state: Vec<(f64, [f64; 3])> = (0..cells)
        .map(|_| {
            (
                1.0 + 0.01 * rng.uniform(),
                [
                    0.05 * rng.uniform(),
                    0.05 * rng.uniform(),
                    0.05 * rng.uniform(),
                ],
            )
        })
        .collect();
    let at = |x: usize, y: usize, z: usize| state[x + n[0] * (y + n[1] * z)];
    sim.set_equilibrium(at);
    reference.set_equilibrium(|x, y, z| {
        // only fluid cells are set, and those lie inside the padding
        at(
            (x + n[0] - pad[0]) % n[0],
            (y + n[1] - pad[1]) % n[1],
            (z + n[2] - pad[2]) % n[2],
        )
    });

    sim.run(steps);
    reference.run(steps);

    let (mut bad_cells, mut bad_values) = (0, 0);
    for i in 0..cells {
        if sim.flag(i) != 0 {
            continue;
        }
        let [x, y, z] = sim.coords(i);
        let r = reference.index(x + pad[0], y + pad[1], z + pad[2]);
        assert_eq!(reference.flag(r), 0);
        let differing = (0..Q)
            .filter(|&q| {
                sim.populations()[i][q].to_bits() != reference.populations()[r][q].to_bits()
            })
            .count();
        bad_values += differing;
        bad_cells += usize::from(differing > 0);
    }
    (bad_cells, bad_values)
}

fn report(name: &str, result: (usize, usize)) {
    println!(
        "{name}: {} cells, {} population values differ from lbm_ref::Sim (required: 0)",
        result.0, result.1
    );
    assert_eq!(result, (0, 0), "{name}");
}

#[test]
fn periodic_box_is_bit_identical() {
    let cond = common::all_periodic();
    let par = Params::<f64>::new(1e-3, 0.6);
    report(
        "periodic 9 x 7 x 5, body force, 20 steps",
        compare([9, 7, 5], cond, par, [1e-5, -2e-5, 3e-5], None, 20),
    );
}

#[test]
fn walls_on_faces_are_bit_identical() {
    let wall = |v: [f64; 3]| Condition::Wall { velocity: v };
    let par = Params::<f64>::new(2e-3, 0.6);
    // channel: walls in y, a moving one on top
    let mut cond = common::all_periodic();
    cond[Face::Ymin.index()] = wall([0.0; 3]);
    cond[Face::Ymax.index()] = wall([0.04, 0.0, 0.01]);
    report(
        "channel 8 x 6 x 5 with a moving wall, 20 steps",
        compare([8, 6, 5], cond, par, [2e-5, 0.0, 0.0], None, 20),
    );
    // closed cavity with a lid: every edge and corner rule is exercised
    let mut cond: [Condition; 6] = std::array::from_fn(|_| wall([0.0; 3]));
    cond[Face::Ymax.index()] = wall([0.05, 0.0, -0.02]);
    report(
        "lid-driven cavity 7 x 6 x 5, 20 steps",
        compare([7, 6, 5], cond, par, [0.0; 3], None, 20),
    );
    // two moving walls that meet in an edge, and a moving solid block inside
    let mut cond: [Condition; 6] = std::array::from_fn(|_| wall([0.0; 3]));
    cond[Face::Xmin.index()] = wall([0.0, 0.03, 0.0]);
    cond[Face::Zmax.index()] = wall([0.02, 0.01, 0.0]);
    report(
        "box 8 x 7 x 6, two moving walls and a moving block, 20 steps",
        compare(
            [8, 7, 6],
            cond,
            par,
            [1e-5, 1e-5, -1e-5],
            Some(([3, 2, 2], [5, 4, 4], [0.01, -0.02, 0.0])),
            20,
        ),
    );
}

#[test]
fn large_box_runs_in_parallel_with_the_same_bits() {
    // More than 2048 cells, so both simulators use the thread pool.
    let mut cond = common::all_periodic();
    cond[Face::Zmin.index()] = Condition::wall();
    cond[Face::Zmax.index()] = Condition::Wall {
        velocity: [0.03, -0.02, 0.0],
    };
    let par = Params::<f64>::new(1e-4, 0.6);
    let result =
        common::pool().install(|| compare([24, 20, 12], cond, par, [1e-5, 0.0, 0.0], None, 8));
    report("channel 24 x 20 x 12 in parallel, 8 steps", result);
}
