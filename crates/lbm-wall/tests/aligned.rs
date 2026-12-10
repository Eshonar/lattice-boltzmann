//! Walls on cell faces: the volumetric wall must be the half-way bounce-back of
//! `docs/spec/layout.md` section 6, bit for bit, and give the channel results of
//! `crates/lbm-kernels/tests/walls.rs`.

#![allow(clippy::needless_range_loop)]

mod common;

use common::{Channel, geometry};
use lbm_core::Q;
use lbm_ref::{Params, Sim};
use lbm_wall::{AxisKind, Face, WallRule, WallSim};

const P3: [AxisKind; 3] = [AxisKind::Periodic; 3];
const FP: [[Face; 2]; 3] = [[Face::Periodic; 2]; 3];

/// Channel between solid rows 0 and ny-1 of a periodic box, walls on the faces y = 1 and
/// y = ny - 1; the upper wall moves with `u_top`.
fn aligned_sim(n: [usize; 3], params: Params<f64>, u_top: [f64; 3]) -> WallSim {
    let ny = n[1] as f64;
    let ch = Channel {
        alpha: 0.0,
        a: 1.0,
        h: ny - 2.0,
        period: ny,
    };
    let mesh = ch.mesh(n[0] as f64, ny, -2.0, n[2] as f64 + 2.0);
    let geo = geometry(
        &mesh,
        n,
        P3,
        1,
        |x| if ch.upper(x) { u_top } else { [0.0; 3] },
    );
    WallSim::new(geo, params, FP, WallRule::BounceBack)
}

#[test]
fn face_walls_are_bit_identical_to_half_way_bounce_back() {
    let n = [4usize, 10, 3];
    let u_top = [0.05, 0.0, 0.02];
    let accel = [1e-5, 0.0, -2e-6];
    println!("walls on cell faces vs lbm_ref::Sim (half-way bounce-back), 4 x 10 x 3, 150 steps:");
    for (label, params) in [
        ("default (sigma 0.98, WALE)", Params::<f64>::new(0.05, 0.6)),
        ("plain cumulant", Params::<f64>::plain(0.1, 0.6)),
        (
            "sigma 0.5, nu 0.005",
            Params::<f64> {
                sigma: 0.5,
                ..Params::new(0.005, 0.6)
            },
        ),
    ] {
        let mut reference = Sim::new(n[0], n[1], n[2], params).unwrap();
        let top = reference.add_wall(u_top).unwrap();
        for z in 0..n[2] {
            for x in 0..n[0] {
                reference.set_flag(x, 0, z, 1).unwrap();
                reference.set_flag(x, n[1] - 1, z, top).unwrap();
            }
        }
        reference.set_force(lbm_core::force::Force::uniform(accel)).unwrap();
        let tau = std::f64::consts::TAU;
        reference.set_equilibrium(|x, y, z| {
            let (x, y, z) = (x as f64, y as f64, z as f64);
            (
                1.0 + 0.01 * (tau * x / 4.0).sin() * (tau * z / 3.0).cos(),
                [
                    0.03 * (tau * y / 10.0).sin(),
                    0.01 * (tau * x / 4.0).cos(),
                    0.02 * (tau * (y + z) / 10.0).sin(),
                ],
            )
        });
        let mut sim = aligned_sim(n, params, u_top);
        sim.set_force(lbm_core::force::Force::uniform(accel));
        let geo = sim.geometry().clone();
        assert_eq!(
            geo.nodes.len(),
            n[0] * (n[1] - 2) * n[2],
            "one node per fluid cell"
        );
        assert!(geo.nodes.iter().all(|nd| !nd.cut && nd.volume == 1.0));
        let idx = |c: [i64; 3]| c[0] as usize + n[0] * (c[1] as usize + n[1] * c[2] as usize);
        for (b, node) in geo.nodes.iter().enumerate() {
            sim.populations_mut()[b] = reference.populations()[idx(node.cell)];
        }
        let (m0, _) = sim.totals();
        let mut worst = 0u64;
        for _ in 0..150 {
            reference.step();
            sim.step();
        }
        for (b, node) in geo.nodes.iter().enumerate() {
            let a = &reference.populations()[idx(node.cell)];
            for q in 0..Q {
                if a[q].to_bits() != sim.populations()[b][q].to_bits() {
                    worst += 1;
                }
            }
        }
        let (m1, _) = sim.totals();
        let dm = (m1 - m0).to_f64();
        println!(
            "  {label:<28} differing values: {worst} of {} (tolerance 0), mass change {dm:+.1e}",
            geo.nodes.len() * Q
        );
        assert_eq!(worst, 0, "{label}");
    }
}

fn cumulant_only(nu: f64) -> Params<f64> {
    Params {
        omega2: Some(1.0),
        ..Params::plain(nu, 0.6)
    }
}

/// Steady channel; returns the x velocity per fluid row.
fn channel_profile(
    ny: usize,
    params: Params<f64>,
    gradient: bool,
    u_top: [f64; 3],
    accel: f64,
    steps: usize,
) -> Vec<f64> {
    let mut sim = aligned_sim([1, ny, 1], params, u_top);
    sim.set_gradient_enabled(gradient);
    sim.set_force(lbm_core::force::Force::uniform([accel, 0.0, 0.0]));
    sim.set_equilibrium(|_| (0.0, [0.0; 3]));
    sim.run(steps);
    let mac = sim.macroscopic();
    let geo = sim.geometry();
    let mut prof = vec![0.0; ny - 2];
    for (b, node) in geo.nodes.iter().enumerate() {
        prof[node.cell[1] as usize - 1] = mac[b][1];
    }
    prof
}

#[test]
fn couette_and_poiseuille_on_face_walls() {
    let nu = 0.1;
    let pi2 = std::f64::consts::PI.powi(2);
    // Couette: error of the linear profile is third order in the wall velocity
    let ny = 18;
    let h = (ny - 2) as f64;
    let steps = (60.0 * h * h / (nu * pi2)) as usize;
    let mut errs = Vec::new();
    for uw in [0.1, 0.05] {
        let prof = channel_profile(ny, Params::new(nu, 0.6), true, [uw, 0.0, 0.0], 0.0, steps);
        let e = prof
            .iter()
            .enumerate()
            .map(|(i, u)| (u - uw * (i as f64 + 0.5) / h).abs())
            .fold(0.0, f64::max)
            / uw;
        errs.push(e);
    }
    let order = (errs[0] / errs[1]).log2() + 1.0;
    println!(
        "Couette, face walls, default params: max |u - u_exact| / u_w = {:.2e} at u_w 0.1 (tolerance 1e-4), {:.2e} at 0.05; order in u_w of |u - u_exact| {order:.2} (expected 3, accepted 2.8..3.2)",
        errs[0], errs[1]
    );
    assert!(errs[0] < 1e-4 && (2.8..3.2).contains(&order));

    // Poiseuille: second order, the same parabola test as walls.rs
    let u_max = 0.02;
    let mut errors = Vec::new();
    for ny in [8usize, 16, 32] {
        let h = (ny - 2) as f64;
        let accel = 8.0 * nu * u_max / (h * h);
        let steps = (45.0 * h * h / (nu * pi2)) as usize;
        let prof = channel_profile(ny, cumulant_only(nu), false, [0.0; 3], accel, steps);
        let err = prof
            .iter()
            .enumerate()
            .map(|(i, u)| {
                let y = i as f64 + 0.5;
                (u - accel * y * (h - y) / (2.0 * nu)).abs()
            })
            .fold(0.0, f64::max)
            / u_max;
        let slip = prof
            .iter()
            .enumerate()
            .map(|(i, u)| {
                let y = i as f64 + 0.5;
                u - accel * y * (h - y) / (2.0 * nu)
            })
            .sum::<f64>()
            / h;
        println!(
            "Poiseuille, face walls, cumulant only: H = {h:<3} max error / u_max = {err:.3e}, slip x H^2 / u_max = {:+.4} (walls.rs model 12 nu - 1 = {:+.4}, not asserted)",
            slip * h * h / u_max,
            12.0 * nu - 1.0
        );
        errors.push(err);
    }
    let o1 = (errors[0] / errors[1]).log2() / (14.0f64 / 6.0).log2();
    let o2 = (errors[1] / errors[2]).log2() / (30.0f64 / 14.0).log2();
    println!(
        "  observed order {o1:.2} (H 6 -> 14), {o2:.2} (H 14 -> 30); expected 2, accepted 1.8..2.2; error at H = 30 {:.2e} (tolerance 2e-3)",
        errors[2]
    );
    assert!((1.8..2.2).contains(&o1) && (1.8..2.2).contains(&o2) && errors[2] < 2e-3);
}
