//! The reconstruction formula against developed flows of the reference simulator
//! (`docs/spec/reconstruct.md` section 8): the non-equilibrium second moments the simulator
//! holds before the collision are compared with the formula evaluated on its own density
//! and velocity, with gradients taken on the grid.

mod common;

use std::f64::consts::PI;

use common::*;

const ALL: [usize; 6] = [0, 1, 2, 3, 4, 5];

/// Runs `flow` in an `n`-cell periodic box until the stress is developed and returns the
/// largest difference between the actual and the formula stress over the largest actual
/// stress, for the stored stress of the reconstruction and for `N^FD` of the collision spec.
fn stress_error(flow: Flow, dims: [usize; 3], nu: f64, sigma: f64, steps: usize) -> (f64, f64) {
    let mut sim = sim_from_flow(dims, flow, params(nu, sigma));
    sim.run(steps);
    let target = box_target(&sim);
    let topo = target.topology().unwrap();
    let actual = sim_stress(&sim);
    let stored = formula_stress(&sim, &target, &topo, false);
    let fd = formula_stress(&sim, &target, &topo, true);
    let size = max_abs(&actual, &ALL);
    (
        max_diff(&actual, &stored, &ALL) / size,
        max_diff(&actual, &fd, &ALL) / size,
    )
}

/// Prints the errors of a refinement series and returns the observed orders.
fn series(name: &str, flow: Flow, sizes: &[[usize; 3]], nu: f64, steps: usize) -> Vec<f64> {
    println!("{name} (nu = {nu}, sigma = 0.98, {steps} steps)");
    println!("    cells per wavelength   error of the formula   order   error of N^FD");
    let mut orders = Vec::new();
    let mut last: Option<(usize, f64)> = None;
    for &dims in sizes {
        let (stored, fd) = stress_error(flow, dims, nu, 0.98, steps);
        let order = last.map(|(n, e)| (e / stored).ln() / (dims[0] as f64 / n as f64).ln());
        println!(
            "    {:>20}   {stored:>20.3e}   {:>5}   {fd:>13.3e}",
            dims[0],
            order.map_or("-".to_string(), |o| format!("{o:.2}"))
        );
        orders.extend(order);
        last = Some((dims[0], stored));
    }
    orders
}

#[test]
fn taylor_green_vortex_on_a_background_flow_is_second_order() {
    let flow = Flow::TaylorGreen {
        u0: 0.02,
        base: [0.1, 0.05, 0.0],
    };
    let sizes = [16, 32, 64, 128].map(|n| [n, n, 1]);
    let orders = series(
        "Taylor-Green vortex, 2D, on the flow (0.1, 0.05)",
        flow,
        &sizes,
        0.002,
        500,
    );
    println!("    expected order 2 (accepted 1.8 to 2.2)");
    assert!(orders.iter().all(|o| (1.8..2.2).contains(o)), "{orders:?}");
}

#[test]
fn shear_wave_on_a_background_flow_is_second_order() {
    let flow = Flow::Shear {
        eps: 1e-3,
        base: [0.1, 0.05, 0.0],
    };
    let sizes = [16, 32, 64, 128].map(|n| [n, 1, 1]);
    let orders = series(
        "shear wave u_y(x) on the flow (0.1, 0.05)",
        flow,
        &sizes,
        0.002,
        500,
    );
    println!("    expected order 2 (accepted 1.8 to 2.2)");
    assert!(orders.iter().all(|o| (1.8..2.2).contains(o)), "{orders:?}");
}

#[test]
fn oblique_shear_wave_in_three_dimensions_is_second_order() {
    // The wave vector is along the space diagonal, so a box of n cells holds a wavelength
    // of n / sqrt(3) cells, and all nine velocity gradients are non-zero.
    let flow = Flow::Oblique {
        eps: 1e-3,
        base: [0.05, -0.03, 0.04],
    };
    let sizes = [16, 32, 48].map(|n| [n, n, n]);
    let orders = series(
        "shear wave along the space diagonal, 3D, on the flow (0.05, -0.03, 0.04); box size listed",
        flow,
        &sizes,
        0.002,
        300,
    );
    println!("    expected order 2 (accepted 1.8 to 2.2)");
    assert!(orders.iter().all(|o| (1.8..2.2).contains(o)), "{orders:?}");
}

/// A sound wave changes on the acoustic time scale, and the stress follows the strain rate
/// with a delay of `1/omega - 1/2` steps (`reconstruct.md` section 7). The error is the
/// sum in quadrature of that delay term, first order in the wavenumber, and the
/// second-order discretisation error.
#[test]
fn sound_wave_shows_the_delay_of_the_stress() {
    for (u0, nu) in [(0.0, 0.01), (0.0, 0.001), (0.15, 0.01)] {
        let flow = Flow::Sound {
            eps: 1e-4,
            base: [u0, 0.0, 0.0],
        };
        // omega2 = omega1 (bulk ratio 2/3), so one delay applies to the whole diagonal.
        let par = lbm_ref::Params {
            bulk_ratio: 2.0 / 3.0,
            ..params(nu, 0.98)
        };
        println!(
            "plane sound wave on the flow {u0} (nu = {nu}, zeta / nu = 2/3, sigma = 0.98, 600 steps)"
        );
        println!("    cells per wavelength   error of the formula   order");
        let mut errors = Vec::new();
        for n in [32usize, 64, 128] {
            let mut sim = sim_from_flow([n, 1, 1], flow, par);
            sim.run(600);
            let target = box_target(&sim);
            let topo = target.topology().unwrap();
            let actual = sim_stress(&sim);
            let stored = formula_stress(&sim, &target, &topo, false);
            let e = max_diff(&actual, &stored, &ALL) / max_abs(&actual, &ALL);
            let order = errors
                .last()
                .map(|&(_, last): &(usize, f64)| format!("{:.2}", (last / e).log2()));
            println!(
                "    {n:>20}   {e:>20.3e}   {:>5}",
                order.unwrap_or("-".to_string())
            );
            errors.push((n, e));
        }
        // e^2 = (a k)^2 + (b k^2)^2 through the two finest grids.
        let k = |n: usize| 2.0 * PI / n as f64;
        let (k1, e1) = (k(errors[1].0), errors[1].1);
        let (k2, e2) = (k(errors[2].0), errors[2].1);
        let b2 = ((e1 / k1).powi(2) - (e2 / k2).powi(2)) / (k1 * k1 - k2 * k2);
        let a = ((e2 / k2).powi(2) - b2 * k2 * k2).max(0.0).sqrt();
        let delay = 3.0 * nu * CS;
        let fine_order = (errors[1].1 / errors[2].1).log2();
        println!(
            "    first-order part {a:.4e} k; delay of the stress in the frame of the flow, \
             (1/omega - 1/2) c_s k = {delay:.4e} k; second-order part {:.3} k^2",
            b2.max(0.0).sqrt()
        );
        if nu < 0.005 {
            // The delay term is a tenth here and too small to separate from the rest.
            println!("    accepted: order of the finest pair above 1.9");
            assert!(fine_order > 1.9, "{fine_order}");
        } else if u0 == 0.0 {
            println!("    accepted: first-order part within 10 % of the delay term");
            assert!((a / delay - 1.0).abs() < 0.10, "{a} vs {delay}");
        } else {
            println!("    accepted: first-order part between 1 and 2.5 times the delay term");
            assert!(a > delay && a < 2.5 * delay, "{a} vs {delay}");
        }
    }
}

/// Where the stored stress and `N^FD` of the collision spec differ visibly: a velocity of
/// 0.2 and a viscosity that is not small (the difference is proportional to
/// `(1 - omega1 / 2) u^4`).
#[test]
fn stored_stress_beats_the_finite_difference_stress_at_high_velocity() {
    println!(
        "Taylor-Green vortex, 2D, on the flow (0.17, 0.1), nu = 0.02, sigma = 0.98, 500 steps"
    );
    println!("    cells   error of the formula   error of N^FD");
    let mut finest = (0.0, 0.0);
    for n in [128usize, 256] {
        let flow = Flow::TaylorGreen {
            u0: 0.02,
            base: [0.17, 0.1, 0.0],
        };
        finest = stress_error(flow, [n, n, 1], 0.02, 0.98, 500);
        println!("    {n:>5}   {:>20.3e}   {:>13.3e}", finest.0, finest.1);
    }
    println!("    accepted: at 256 cells the formula is below 1e-3 and below half of N^FD");
    assert!(finest.0 < 1e-3 && finest.0 < 0.5 * finest.1);
}

/// A uniform body force shifts the stored velocity by the kick (`reconstruct.md` section 5,
/// `docs/spec/force.md` 3) and changes nothing in the stored stress: the error of the formula
/// is the same with and without the force, and a state rebuilt with the force continues
/// like the run it was taken from. After the first step the kick of a constant force is the
/// force itself.
#[test]
fn body_force_enters_through_the_first_moment_only() {
    let accel = [2e-5, -1e-5, 0.0];
    let flow = Flow::Shear {
        eps: 1e-3,
        base: [0.1, 0.05, 0.0],
    };
    let par = params(0.002, 0.98);
    println!(
        "shear wave on the flow (0.1, 0.05) under the acceleration (2e-5, -1e-5, 0) per step^2, nu = 0.002, 400 steps"
    );
    println!("    cells   error of the formula: without force   with force");
    for n in [32usize, 64] {
        let mut errors = [0.0; 2];
        for (k, a) in [[0.0; 3], accel].into_iter().enumerate() {
            let mut sim = sim_from_flow([n, 1, 1], flow, par);
            sim.set_force(lbm_core::force::Force::uniform(a)).unwrap();
            sim.run(400);
            let target = box_target(&sim);
            let topo = target.topology().unwrap();
            let mac = sim.macroscopic();
            let grads = target.gradients(&topo, &mac);
            let rates = rates_of(&par);
            let (mut diff, mut size) = (0.0f64, 0.0f64);
            for ((f, m), g) in sim.populations().iter().zip(&mac).zip(&grads) {
                let (drho, u, actual) = lbm_init::reconstruct::moments(f, &a);
                assert!((drho - m[0]).abs() < 1e-15 && (u[0] - m[1]).abs() < 1e-15);
                let formula = lbm_init::reconstruct::stored_stress(1.0 + drho, &u, g, &rates);
                for c in 0..6 {
                    diff = diff.max((actual[c] - formula[c]).abs());
                    size = size.max(actual[c].abs());
                }
            }
            errors[k] = diff / size;
        }
        println!("    {n:>5}   {:>35.3e}   {:>10.3e}", errors[0], errors[1]);
        assert!((errors[1] / errors[0] - 1.0).abs() < 0.05, "{errors:?}");
    }

    // Interrupted under the force: rebuilt with and without the acceleration in the model.
    let n = 32;
    let mut reference = sim_from_flow([n, 1, 1], flow, par);
    reference.set_force(lbm_core::force::Force::uniform(accel)).unwrap();
    reference.run(400);
    let mac = reference.macroscopic();
    let target = box_target(&reference);
    let topo = target.topology().unwrap();
    let rebuild = |model_accel: [f64; 3]| {
        let model = lbm_init::Model {
            accel: model_accel,
            ..model_of(&par)
        };
        let f = lbm_init::reconstruct::field(&target, &topo, &mac, &model, false);
        let mut sim = lbm_ref::Sim::<f64>::new(n, 1, 1, par).unwrap();
        sim.set_force(lbm_core::force::Force::uniform(accel)).unwrap();
        sim.populations_mut().copy_from_slice(&f);
        sim
    };
    let mut with = rebuild(accel);
    let mut without = rebuild([0.0; 3]);
    let velocity_gap = |a: &lbm_ref::Sim<f64>, b: &lbm_ref::Sim<f64>| {
        a.macroscopic()
            .iter()
            .zip(&b.macroscopic())
            .flat_map(|(x, y)| (1..4).map(move |k| (x[k] - y[k]).abs()))
            .fold(0.0, f64::max)
    };
    let at_start = [
        velocity_gap(&reference, &with),
        velocity_gap(&reference, &without),
    ];
    reference.run(100);
    with.run(100);
    without.run(100);
    let later = [
        velocity_gap(&reference, &with),
        velocity_gap(&reference, &without),
    ];
    println!(
        "    interrupted after 400 steps and rebuilt: velocity differs from the uninterrupted run by {:.1e} at the \
         start and {:.1e} after 100 steps (tolerances 1e-16 and 1e-7, a ten-thousandth of the wave); with the acceleration left out of the \
         model {:.1e} and {:.1e} (half the acceleration is 1.0e-5)",
        at_start[0], later[0], at_start[1], later[1]
    );
    assert!(at_start[0] < 1e-16 && later[0] < 1e-7);
    assert!((at_start[1] / 1e-5 - 1.0).abs() < 1e-6);
}
