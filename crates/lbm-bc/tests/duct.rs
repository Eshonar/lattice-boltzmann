//! Duct flows: pressure-driven Poiseuille flow against its exact profile and flow rate, and
//! the mass balance of a duct with a velocity inlet and a pressure outlet.

mod common;

use common::{params, pool, pressure};
use lbm_bc::{BoxSim, Condition, Face, Prescribed, PressureRule, Source, VelocityRule};

const CS2: f64 = 1.0 / 3.0;

/// Plane channel of height `h` (walls on the y faces) and length `l` (pressure faces in x),
/// periodic in z. Returns the relative errors of the mass flow rate and of the velocity
/// profile at mid-length, and the relative imbalance between inflow and outflow.
fn poiseuille(
    h: usize,
    l: usize,
    nu: f64,
    drop: f64,
    steps: usize,
    rule: PressureRule,
) -> (f64, f64, f64) {
    let (hf, lf) = (h as f64, l as f64);
    let (rho_in, rho_out) = (1.0 + 0.5 * drop, 1.0 - 0.5 * drop);
    // With mu = rho nu the mass flow rate does not depend on the density, so the density
    // falls linearly along the duct: m = h^3 cs^2 (rho_in - rho_out) / (12 nu l).
    let flow = hf.powi(3) * CS2 * drop / (12.0 * nu * lf);
    let rho_at = |x: usize| rho_in - drop * (x as f64 + 0.5) / lf;
    let u_at = |x: usize, y: usize| {
        let eta = y as f64 + 0.5;
        flow / (rho_at(x) * hf) * 6.0 * eta * (hf - eta) / (hf * hf)
    };
    let cond = [
        pressure(rho_in - 1.0),
        pressure(rho_out - 1.0),
        Condition::wall(),
        Condition::wall(),
        Condition::Periodic,
        Condition::Periodic,
    ];
    let mut sim = BoxSim::new([l, h, 1], cond, params(nu)).unwrap();
    sim.set_pressure_rule(rule);
    sim.set_equilibrium(|x, y, _| (rho_at(x), [u_at(x, y), 0.0, 0.0]));
    sim.run(steps);
    sim.reset_counters();
    sim.run(100);
    let c = sim.counters();
    let inflow = c.faces[Face::Xmin.index()].mass.to_f64() / 100.0;
    let outflow = -c.faces[Face::Xmax.index()].mass.to_f64() / 100.0;
    let mac = sim.macroscopic();
    let x = l / 2;
    let peak = u_at(x, h / 2);
    let profile = (0..h)
        .map(|y| (mac[sim.index(x, y, 0)][1] - u_at(x, y)).abs())
        .fold(0.0, f64::max)
        / peak;
    (inflow / flow - 1.0, profile, (inflow - outflow) / flow)
}

#[test]
fn pressure_driven_duct_matches_poiseuille() {
    let nu = 0.05;
    println!(
        "pressure-driven plane channel 16 cells high and 32 long, nu = {nu}, pressure faces \
         at both ends, 20000 steps:"
    );
    for rule in [PressureRule::Shift, PressureRule::AntiBounceBack] {
        let r = pool().install(|| poiseuille(16, 32, nu, 2e-3, 20_000, rule));
        println!(
            "  {rule:?}: flow rate error {:+.3e}, profile error {:.3e} of the peak, inflow - \
             outflow {:+.1e} of the flow rate",
            r.0, r.1, r.2
        );
        assert!(r.2.abs() < 1e-6);
        if rule == PressureRule::Shift {
            println!("    limit for the rule of the spec: 5e-3 for both errors");
            assert!(r.0.abs() < 5e-3 && r.1 < 5e-3, "{r:?}");
        }
    }
}

/// The same duct on two grids with the same peak velocity (about 0.013).
#[test]
#[ignore = "long: grid convergence for docs/reports/boundary.md"]
fn pressure_driven_duct_converges() {
    let nu = 0.05;
    for rule in [PressureRule::Shift, PressureRule::AntiBounceBack] {
        let coarse = pool().install(|| poiseuille(16, 32, nu, 2e-3, 30_000, rule));
        let fine = pool().install(|| poiseuille(32, 64, nu, 1e-3, 100_000, rule));
        println!("pressure-driven plane channel, nu = {nu}, rule {rule:?}");
        for (name, r) in [("16 x 32", coarse), ("32 x 64", fine)] {
            println!(
                "  height x length {name}: flow rate error {:+.3e}, profile error {:.3e} of \
                 the peak",
                r.0, r.1
            );
        }
        println!(
            "  order of convergence of the flow rate: {:.2}",
            (coarse.0.abs() / fine.0.abs()).log2()
        );
    }
}

/// Inlet velocity as a function of the distance from the lower wall, the height and the
/// peak value.
type InletProfile = fn(f64, f64, f64) -> f64;

/// Duct with a velocity inlet (profile `inlet(eta)` of the distance from the lower wall)
/// and a pressure outlet. Returns the mass per step through inlet, outlet and walls in the
/// steady state, the residual of the mass balance over the whole run, and the mass per
/// step that the prescribed profile would carry at the density of the inlet cells.
fn inlet_outlet(
    h: usize,
    l: usize,
    nu: f64,
    inlet: impl Fn(f64) -> f64 + Send + Sync + Copy + 'static,
    steps: usize,
    rule: VelocityRule,
) -> ([f64; 3], f64, f64) {
    let hf = h as f64;
    let source = Source::field(move |_, pos| Prescribed::velocity([inlet(pos[1] + 0.5), 0.0, 0.0]));
    let cond = [
        Condition::Velocity(source),
        pressure(0.0),
        Condition::wall(),
        Condition::wall(),
        Condition::Periodic,
        Condition::Periodic,
    ];
    let mut sim = BoxSim::new([l, h, 1], cond, params(nu)).unwrap();
    sim.set_velocity_rule(rule);
    let mean = (0..h).map(|y| inlet(y as f64 + 0.5)).sum::<f64>() / hf;
    sim.set_equilibrium(|_, y, _| {
        let eta = y as f64 + 0.5;
        (1.0, [mean * 6.0 * eta * (hf - eta) / (hf * hf), 0.0, 0.0])
    });
    let before = sim.totals().0;
    sim.run(steps);
    let closure = ((sim.totals().0 - before) - sim.counters().total().mass).to_f64();
    sim.reset_counters();
    sim.run(100);
    let c = sim.counters();
    let per_step = |face: Face| c.faces[face.index()].mass.to_f64() / 100.0;
    let mac = sim.macroscopic();
    let nominal = (0..h)
        .map(|y| (1.0 + mac[sim.index(0, y, 0)][0]) * inlet(y as f64 + 0.5))
        .sum::<f64>();
    (
        [
            per_step(Face::Xmin),
            per_step(Face::Xmax),
            per_step(Face::Ymin) + per_step(Face::Ymax),
        ],
        closure,
        nominal,
    )
}

/// Runs the duct for both inlet profiles and prints the mass balance.
fn balance(steps: usize, rules: &[VelocityRule]) {
    let (h, l, nu) = (16usize, 48usize, 0.05);
    let hf = h as f64;
    let peak = 0.02;
    println!(
        "duct {h} x {l} with a velocity inlet and a pressure outlet, nu = {nu}, {steps} steps:"
    );
    let cases: [(&str, InletProfile); 2] = [
        ("parabolic inlet profile", |eta, hf, peak| {
            peak * 4.0 * eta * (hf - eta) / (hf * hf)
        }),
        ("uniform inlet profile", |_, _, peak| peak * 2.0 / 3.0),
    ];
    for &rule in rules {
        for (name, profile) in cases {
            let (flux, closure, nominal) = pool()
                .install(|| inlet_outlet(h, l, nu, move |eta| profile(eta, hf, peak), steps, rule));
            let fluid = (h * l) as f64;
            println!(
                "  {rule:?}, {name}: mass per step in {:.9e}, out {:.9e}, through the walls {:.1e}",
                flux[0], flux[1], flux[2]
            );
            println!(
                "    (in + out) / in = {:+.2e} (limit 1e-7); sum of rho u over the inlet cells                  {nominal:.9e}, counted / that = {:.6}",
                (flux[0] + flux[1]) / flux[0],
                flux[0] / nominal
            );
            println!(
                "    change of the total mass minus the counters over the run: {closure:.2e} =                  {:.1e} per cell and step (limit 1e-17)",
                closure / (fluid * steps as f64)
            );
            assert!(((flux[0] + flux[1]) / flux[0]).abs() < 1e-7);
            assert!(flux[2].abs() < 1e-15, "walls at rest pass no mass");
            assert!(closure.abs() < 1e-17 * fluid * steps as f64);
        }
    }
}

#[test]
fn velocity_inlet_and_pressure_outlet_balance() {
    balance(12_000, &[VelocityRule::Shift]);
}

/// The same with the reflecting rule of DESIGN 4.11 alongside, run longer.
#[test]
#[ignore = "long: comparison of the velocity rules for docs/reports/boundary.md"]
fn velocity_inlet_and_pressure_outlet_balance_of_both_rules() {
    balance(30_000, &[VelocityRule::Shift, VelocityRule::Reflect]);
}
