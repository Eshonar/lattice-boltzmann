//! Symmetry faces against the mirrored full domain.
//!
//! The half box has symmetry faces at its lower y and z ends. The full box is twice as
//! large along y and z and starts from the mirrored state; its upper quarter must stay
//! equal to the half box.

mod common;

use common::{far_field, params, pressure};
use lbm_bc::{BoxSim, Condition, Prescribed, Source};
use lbm_core::Q;

/// Density and velocity as functions of the signed distances `eta`, `zeta` from the two
/// symmetry planes: even in both, except the velocity component normal to a plane, which
/// is odd in the distance from it.
fn state(x: f64, eta: f64, zeta: f64) -> (f64, [f64; 3]) {
    let bump = (-((x - 5.0).powi(2) + eta * eta + zeta * zeta) / 9.0).exp();
    (
        1.0 + 0.01 * bump,
        [
            0.03 * (1.0 + 0.2 * (0.4 * eta).cos() * (0.3 * zeta).cos()),
            0.01 * (0.4 * eta).sin(),
            0.008 * (0.3 * zeta).sin(),
        ],
    )
}

/// The inlet profile: even in both distances, and it changes in time.
fn inlet(t: f64, eta: f64, zeta: f64) -> Prescribed {
    let ux = 0.03 * (1.0 + 1e-3 * t) * (1.0 + 0.2 * (0.4 * eta).cos() * (0.3 * zeta).cos());
    Prescribed {
        u: [ux, 0.0, 0.0],
        drho_n: 1e-4,
        ..Prescribed::default()
    }
}

fn build(n: [usize; 3], full: bool) -> BoxSim {
    let (ny, nz) = (n[1] as f64, n[2] as f64);
    // Signed distances of a cell centre from the symmetry planes.
    let dist = move |y: f64, z: f64| {
        if full {
            (y - ny + 0.5, z - nz + 0.5)
        } else {
            (y + 0.5, z + 0.5)
        }
    };
    let side = far_field(0.0, [0.03, 0.0, 0.0]);
    let cond = [
        Condition::Velocity(Source::field(move |t, pos| {
            let (eta, zeta) = dist(pos[1], pos[2]);
            inlet(t, eta, zeta)
        })),
        pressure(0.0),
        if full {
            Condition::wall()
        } else {
            Condition::Symmetry
        },
        Condition::wall(),
        if full {
            side.clone()
        } else {
            Condition::Symmetry
        },
        side,
    ];
    let dims = if full { [n[0], 2 * n[1], 2 * n[2]] } else { n };
    let mut sim = BoxSim::new(dims, cond, params(0.01)).unwrap();
    sim.set_accel([1e-5, 0.0, 0.0]);
    // A solid block that straddles both symmetry planes.
    let flag = sim.add_wall([0.0; 3]).unwrap();
    let (ylo, yhi, zlo, zhi) = if full {
        (n[1] - 2, n[1] + 2, n[2] - 1, n[2] + 1)
    } else {
        (0, 2, 0, 1)
    };
    for z in zlo..zhi {
        for y in ylo..yhi {
            for x in 7..9 {
                sim.set_flag(x, y, z, flag).unwrap();
            }
        }
    }
    sim.set_equilibrium(|x, y, z| {
        let (eta, zeta) = dist(y as f64, z as f64);
        state(x as f64, eta, zeta)
    });
    sim
}

#[test]
fn symmetry_faces_match_the_mirrored_full_domain() {
    let n = [12, 8, 6];
    let mut half = build(n, false);
    let mut whole = build(n, true);
    let steps = 300;
    let mut worst = 0.0f64;
    let mut asymmetry = 0.0f64;
    let mut moved = 0.0f64;
    let start = half.populations().to_vec();
    for step in 1..=steps {
        half.step();
        whole.step();
        if step % 50 != 0 {
            continue;
        }
        let (a, b) = (half.populations(), whole.populations());
        for z in 0..n[2] {
            for y in 0..n[1] {
                for x in 0..n[0] {
                    let i = half.index(x, y, z);
                    let j = whole.index(x, n[1] + y, n[2] + z);
                    // The mirror image across the y plane inside the full box.
                    let k = whole.index(x, n[1] - 1 - y, n[2] + z);
                    for q in 0..Q {
                        worst = worst.max((a[i][q] - b[j][q]).abs());
                        moved = moved.max((a[i][q] - start[i][q]).abs());
                    }
                    let (sj, sk): (f64, f64) = (b[j].iter().sum(), b[k].iter().sum());
                    asymmetry = asymmetry.max((sj - sk).abs());
                }
            }
        }
    }
    println!(
        "half box 12 x 8 x 6 with two symmetry faces against the full box 12 x 16 x 12, \
         {steps} steps\n  (velocity inlet that varies over the face and in time, pressure \
         outlet, wall, far field, solid block on the planes, body force):\n  largest \
         difference of a population {worst:.2e} (limit 1e-13); the populations changed by up \
         to {moved:.2e};\n  the full box itself departs from mirror symmetry by {asymmetry:.2e}"
    );
    assert!(moved > 1e-4, "the state must evolve");
    assert!(worst < 1e-13);
}
