//! Flat plates: laminar skin friction against Blasius, and the wall model at high Reynolds
//! number against a turbulent skin-friction correlation.

mod common;

use common::{ColumnStress, out_file, plate_sim, tee};
use lbm_ref::Params;
use lbm_wall::{Spalding, WallRule};

#[test]
fn plate_smoke_runs_and_stays_finite() {
    let sim_params = Params::<f64>::new(0.01, 0.6);
    let mut sim = plate_sim(60, 24, 10.0, 0.35, 0.05, sim_params, WallRule::BounceBack);
    let t = std::time::Instant::now();
    sim.run(200);
    let dt = t.elapsed().as_secs_f64();
    let n = sim.geometry().nodes.len();
    let mac = sim.macroscopic();
    let finite = mac.iter().all(|m| m.iter().all(|v| v.is_finite()));
    println!(
        "plate 60 x 24, 200 steps: {n} nodes, {:.2} M node-steps/s, finite {finite}",
        n as f64 * 200.0 / dt / 1e6
    );
    assert!(finite);
}

#[test]
#[ignore = "about five minutes; writes runs/wall/blasius.txt"]
fn laminar_plate_against_blasius() {
    let mut f = out_file("blasius.txt");
    let (u, nu) = (0.08, 0.008);
    let (nx, ny, x_le) = (230usize, 64usize, 20.0);
    let stations = [50usize, 75, 100, 125, 150];
    tee(
        &mut f,
        &format!(
            "laminar flat plate, U = {u}, nu = {nu} (Re per cell {}), box {nx} x {ny}, leading edge at x = {x_le}",
            u / nu
        ),
    );
    tee(
        &mut f,
        "Cf from the momentum the wall takes per column, averaged over 400 steps after 3 flow-through times",
    );
    let mut aligned: Vec<f64> = Vec::new();
    for (label, rule) in [
        ("bounce-back", WallRule::BounceBack),
        (
            "specular + friction (linear law at these y+)",
            WallRule::WallModel {
                law: Spalding::default(),
                y_min: 0.75,
            },
        ),
    ] {
        for y_wall in [0.0, 0.35, 0.7] {
            let mut sim = plate_sim(nx, ny, x_le, y_wall, u, Params::new(nu, 0.6), rule);
            let flow_through = (nx as f64 / u) as usize;
            let t = std::time::Instant::now();
            sim.run(3 * flow_through);
            let mut acc = ColumnStress::new(nx);
            for _ in 0..400 {
                sim.step();
                acc.add(&sim);
            }
            let secs = t.elapsed().as_secs_f64();
            tee(
                &mut f,
                &format!(
                    "  {label}, wall at y = {y_wall}: {} steps in {secs:.0} s, links removed at the symmetry plane {}",
                    sim.steps(),
                    sim.symmetry_drops()
                ),
            );
            let first = aligned.is_empty();
            for (k, &xs) in stations.iter().enumerate() {
                let x = x_le as usize + xs;
                let xd = x as f64 + 0.5 - x_le;
                let re = u * xd / nu;
                let cf = acc.tau(x) / (0.5 * u * u);
                let blasius = 0.664 / re.sqrt();
                if first {
                    aligned.push(cf);
                }
                let rel_b = cf / blasius - 1.0;
                let rel_a = cf / aligned[k] - 1.0;
                tee(
                    &mut f,
                    &format!(
                        "    x - x_le = {xd:6.1}  Re_x = {re:7.1}  Cf = {cf:.5e}  Cf / Blasius - 1 = {rel_b:+.4} (tolerance 0.20)  Cf / (face wall, bounce-back) - 1 = {rel_a:+.4} (tolerance 0.10)"
                    ),
                );
                assert!(rel_b.abs() < 0.20 && rel_a.abs() < 0.10);
            }
        }
    }
}
