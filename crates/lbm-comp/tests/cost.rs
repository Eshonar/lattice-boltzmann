//! Rough cost of the reference step against `lbm_ref::Sim` (report sections 7.7 and 9.2). Both are
//! unoptimised references; only the ratio means something. Single thread, 24^3 box.

use std::time::Instant;

use lbm_comp::{CompParams, CompSim};
use lbm_ref::{Params, Sim};

#[test]
#[ignore]
fn step_cost_against_lbm_ref() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let n = 24;
        let steps = 20;
        let mut base = Params::new(1e-4, 0.6);
        base.c_wale = 0.325;
        let mut reference = Sim::<f64>::new(n, n, n, base).unwrap();
        reference.set_equilibrium(|x, _, _| (1.0, [0.1 + 1e-3 * (x as f64).sin(), 0.0, 0.0]));
        reference.run(2);
        let t = Instant::now();
        reference.run(steps);
        let t_ref = t.elapsed().as_secs_f64();
        let mut variants: Vec<(&str, CompParams)> = Vec::new();
        variants.push(("isothermal reduction", CompParams::isothermal(base)));
        let mut air = CompParams::air(1e-4, 0.6);
        air.base.c_wale = 0.325;
        variants.push(("air, all on", air));
        let mut no_heat = air;
        no_heat.heat_sources = false;
        variants.push(("air, no heat sources", no_heat));
        let mut no_entropy = air;
        no_entropy.entropy = false;
        variants.push(("air, entropy frozen", no_entropy));
        let cells = (n * n * n * steps) as f64;
        println!("lbm_ref: {:.3} us per cell step", t_ref / cells * 1e6);
        for (name, par) in variants {
            let mut sim = CompSim::new(n, n, n, par);
            sim.set_state(|x, _, _| (1.0, [0.1 + 1e-3 * (x as f64).sin(), 0.0, 0.0], 0.55));
            sim.run(2);
            let t = Instant::now();
            sim.run(steps);
            let dt = t.elapsed().as_secs_f64();
            println!(
                "{name:<22}: {:.3} us per cell step, {:.2} x lbm_ref",
                dt / cells * 1e6,
                dt / t_ref
            );
        }
    });
}
