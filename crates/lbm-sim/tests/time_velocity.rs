//! The velocity the outputs show is the one at the time of the step, `V`, not the velocity `u`
//! of M half a step of the coming force ahead (`docs/spec/force.md` 3.1, user decision
//! 2026-12-08). A uniform periodic box accelerated from rest by the frame is uniform at every
//! step, and its velocity at step n is the sum of the accelerations of the steps before:
//!
//! * T1: the isothermal run's M at the time of the step, its monitor sample and its dense
//!   array follow the commanded frame velocity `U(t_n)`;
//! * T2: the compressible run on one level and on the pool, in fp64 and on the integer path:
//!   the momentum of the samples over the mass is `sum_{k < n} a_k`.
//!
//! The velocity of M (`u = V + a_n / 2`) is at least `1e-4` away from it in the middle of the
//! ramp, far above the tolerances.

mod common;

use lbm_core::{FLAG_FLUID, PATCH_CELLS, macro_index};
use lbm_io::Config;
use lbm_sim::comp::CompRun;
use lbm_sim::comp::pool::CompPoolRun;
use lbm_sim::{Monitor, Owner};

use common::{Case, advance, fresh_dir};

// ------------------------------------------------------------------ T1: isothermal

#[test]
fn t1_the_isothermal_outputs_follow_the_commanded_frame_velocity() {
    let target = [0.8, -0.4, 0.2]; // m/s; 0.05 lattice units per m/s
    let lattice = 0.05;
    let mut case = Case::cube("time_velocity_t1", 8);
    case.cells = [16, 8, 8];
    case.periodic = [true; 3];
    case.lid = [0.0; 3];
    case.ramp_time = 100.0 * case.dt();
    let mut sim = case.simulation(Owner::Cpu);
    sim.command_frame_velocity(target);
    let mut monitor = Monitor::new(lattice, 10.0);
    let (mut worst, mut worst_speed, mut worst_dense, mut largest_half_kick) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for step in 0..130u64 {
        let commanded = sim.commands().frame.value_before(step);
        let next = sim.commands().frame.value_at(step + 1);
        let v_expected: [f64; 3] = std::array::from_fn(|k| lattice * commanded[k]);
        sim.sync_macros().unwrap();
        let m = sim.macros_at_time(0);
        let flags = sim.flags(0);
        for p in 0..flags.len() / PATCH_CELLS {
            for c in 0..PATCH_CELLS {
                if flags[p * PATCH_CELLS + c] != FLAG_FLUID {
                    continue;
                }
                for k in 0..3 {
                    worst = worst.max((m[macro_index(p, 1 + k, c)] - v_expected[k]).abs());
                    largest_half_kick = largest_half_kick.max(0.25 * lattice * (next[k] - commanded[k]).abs());
                }
            }
        }
        let speed = v_expected.iter().map(|v| v * v).sum::<f64>().sqrt() / lattice;
        let sample = monitor.sample(&mut sim).unwrap();
        worst_speed = worst_speed.max((sample.max_speed - speed).abs());
        let dense = sim.dense_macros().unwrap();
        for value in &dense.values {
            for k in 0..3 {
                worst_dense = worst_dense.max((value[1 + k] - v_expected[k]).abs());
            }
        }
        advance(&mut sim, 1);
    }
    println!(
        "T1 isothermal periodic box, frame to {target:?} m/s over 100 steps: largest |V - U(t_n)| of M at the time of the step {worst:.3e}, of the dense array {worst_dense:.3e}, largest |max_speed - |U(t_n)|| {worst_speed:.3e} (reference units); largest a_n / 2 {largest_half_kick:.3e}"
    );
    assert!(largest_half_kick > 1e-4);
    assert!(worst < 1e-15, "{worst:e}");
    assert!(worst_dense < 1e-15, "{worst_dense:e}");
    assert!(worst_speed < 1e-13, "{worst_speed:e}");
}

// ------------------------------------------------------------------ T2: compressible

/// A periodic box of 16 x 8 x 8 cells at Mach 0.75, the frame ramp over `ramp_steps` steps.
fn comp_text(output: &std::path::Path, extra: &str, arithmetic: &str, pool: bool) -> String {
    let amr = if pool { "[amr]\nmax_level = 1\nmax_cells = 100000\n" } else { "" };
    format!(
        r#"
[case]
name = "time_velocity"
output_dir = "{}"
[reference]
length = 0.08
velocity = 255.0
sound_speed = 340.0
[fluid]
viscosity = 1.5e-5
[domain]
min = [0.0, 0.0, 0.0]
max = [0.16, 0.08, 0.08]
dx0 = 0.01
periodic = [true, true, true]
[frame]
free_stream = [255.0, 0.0, 0.0]
{amr}[run]
max_steps = 1000
{extra}
[compressible]
theta = 0.55
arithmetic = "{arithmetic}"
"#,
        output.display().to_string().replace('\\', "/")
    )
}

/// The velocity of a sample of a uniform box: momentum over mass, lattice units.
fn mean_velocity(momentum: [f64; 3], mass: f64, cells: f64) -> [f64; 3] {
    momentum.map(|j| j / (cells + mass))
}

#[test]
fn t2_the_compressible_samples_follow_the_sum_of_the_accelerations() {
    let dir = fresh_dir("time_velocity_t2");
    let ramp_steps = 60.0;
    let cells = 16.0 * 8.0 * 8.0;
    for arithmetic in ["fp64", "int64"] {
        let storage = if arithmetic == "fp64" { "[storage]\nformat = \"fp64\"\n" } else { "" };
        let base = Config::from_toml_str(&comp_text(&dir.join("o"), storage, arithmetic, false)).expect("valid");
        let dt0 = base.compressible_units().expect("units").dt0;
        let extra = format!("{storage}[startup]\nramp_time = {:e}", ramp_steps * dt0);
        let single_config = Config::from_toml_str(&comp_text(&dir.join("o"), &extra, arithmetic, false)).expect("single");
        let pool_config = Config::from_toml_str(&comp_text(&dir.join("o"), &extra, arithmetic, true)).expect("pool");
        let mut single = CompRun::new(&single_config, Owner::Cpu, Some(2)).expect("single level");
        let mut pool = CompPoolRun::new(&pool_config, Owner::Cpu, Some(2)).expect("pool");
        let (mut worst_single, mut worst_pool, mut largest_half_kick) = (0.0f64, 0.0f64, 0.0f64);
        let mut v_expected = [0.0f64; 3];
        for step in 0..80u64 {
            let a = single.commands().accel_of(step).unwrap();
            assert_eq!(a, pool.commands().accel_of(step).unwrap());
            let (s, p) = (single.sample().unwrap(), pool.sample().unwrap());
            assert!(s.finite && p.finite);
            let (vs, vp) = (mean_velocity(s.momentum, s.mass, cells), mean_velocity(p.momentum, p.mass, cells));
            for k in 0..3 {
                worst_single = worst_single.max((vs[k] - v_expected[k]).abs());
                worst_pool = worst_pool.max((vp[k] - v_expected[k]).abs());
                largest_half_kick = largest_half_kick.max(0.5 * a[k].abs());
            }
            single.step().unwrap();
            pool.step().unwrap();
            for k in 0..3 {
                v_expected[k] += a[k];
            }
        }
        println!(
            "T2 compressible periodic box, {arithmetic}, ramp of {ramp_steps} steps to Mach 0.75: largest |momentum / mass - sum a_k| one level {worst_single:.3e}, pool {worst_pool:.3e}; largest a_n / 2 {largest_half_kick:.3e} (lattice units)"
        );
        assert!(largest_half_kick > 1e-4);
        assert!(worst_single < 1e-13, "{arithmetic}: {worst_single:e}");
        assert!(worst_pool < 1e-13, "{arithmetic}: {worst_pool:e}");
    }
}
