//! Mass of a closed cavity, and what the rule for the edge cells has to do with it.

mod common;

use common::{Case, advance};
use lbm_sim::{DomainBoundary, Monitor, Owner, Simulation};

/// Mass above the rest state after every `interval` steps, `samples` times.
fn mass_history(sim: &mut Simulation, interval: u64, samples: usize) -> Vec<f64> {
    let mut monitor = Monitor::new(0.05, 1.0);
    (0..samples)
        .map(|_| {
            advance(sim, interval);
            monitor.sample(sim).unwrap().mass
        })
        .collect()
}

fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |m, v| m.max(v.abs()))
}

#[test]
fn closed_cavities_keep_their_mass() {
    let mut flat = Case::cube("flat32", 32);
    flat.cells = [32, 4, 32];
    flat.periodic = [false, true, false];
    for (case, owner) in [
        (Case::cube("cube16", 16), Owner::Gpu),
        (Case::cube("cube16", 16), Owner::Cpu),
        (flat, Owner::Gpu),
    ] {
        let mut sim = case.simulation(owner);
        let cells = sim.fluid_cells(0) as f64;
        let history = mass_history(&mut sim, 500, 10);
        // the same number from the distributions themselves
        sim.sync_distributions().unwrap();
        let (from_f, _) = sim.mass_and_momentum(0);
        let tolerance = 1e-12;
        println!(
            "{} on the {}: {} fluid cells, 5000 steps: largest |mass - initial mass| = {:.3e} ({:.3e} per cell; tolerance {tolerance:e}); at the end {:+.3e} from M, {from_f:+.3e} from F",
            case.name,
            owner.name(),
            cells,
            largest(&history),
            largest(&history) / cells,
            history[history.len() - 1],
        );
        assert!(largest(&history) < tolerance);
        assert!(from_f.abs() < tolerance);
    }
}

/// The experiment behind the edge rule of `lbm_sim::boundary`: with the edge and corner
/// cells of the lid at rest instead of moving with it, the cavity is no longer closed.
#[test]
fn edge_cells_at_rest_under_a_moving_lid_leak_mass() {
    let case = Case::cube("edges", 16);
    let mut by_rule = case.simulation(Owner::Gpu);
    let mut at_rest = case.simulation(Owner::Gpu);
    let mut table = at_rest.wall_table(0).to_vec();
    let mut cleared = 0;
    for slot in 0..table.len() - 1 {
        if DomainBoundary::faces_of_slot(slot).len() >= 2 && table[1 + slot] != [0.0; 3] {
            table[1 + slot] = [0.0; 3];
            cleared += 1;
        }
    }
    at_rest.override_wall_table(&table).unwrap();
    let rule = mass_history(&mut by_rule, 500, 10);
    let rest = mass_history(&mut at_rest, 500, 10);
    println!(
        "16^3 cavity, 5000 steps, {cleared} edge and corner rows of the lid set to rest: mass change {:+.3e} ({:+.3e} per step); with the rule {:+.3e}",
        rest[rest.len() - 1],
        (rest[rest.len() - 1] - rest[0]) / 4500.0,
        rule[rule.len() - 1]
    );
    let list = |values: &[f64]| {
        let text: Vec<String> = values.iter().map(|v| format!("{v:+.3e}")).collect();
        text.join(" ")
    };
    println!("  mass every 500 steps, edges at rest: {}", list(&rest));
    println!("  mass every 500 steps, by the rule:   {}", list(&rule));
    assert_eq!(cleared, 8);
    assert!(largest(&rule) < 1e-12);
    assert!(largest(&rest) > 1e-6);
}
