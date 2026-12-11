//! Bodies inside the domain (`[[geometry]]`) with cut-cell walls on a level the CPU or the
//! GPU holds (`docs/spec/wall_kernel.md` W2, fx64 storage W3a): the two devices give the
//! same bits, the mass of the fluid (wall nodes counted with their volume) is kept to
//! rounding, and what W2 does not have is refused.

mod common;

use std::path::Path;

use common::{Case, fresh_dir, sim_options};
use lbm_geom::io::stl::write_stl_binary;
use lbm_geom::{shapes, vec3};
use lbm_io::Config;
use lbm_sim::{Owner, SimError, Simulation};

/// A unit sphere in a binary STL file of `dir`; returns its file name.
fn unit_sphere(dir: &Path) -> &'static str {
    let mesh = shapes::icosphere(vec3(0.0, 0.0, 0.0), 1.0, 4);
    write_stl_binary(&dir.join("sphere.stl"), &mesh).expect("sphere is written");
    "sphere.stl"
}

const FP64: &str = "format = \"fp64\"";
const FX64: &str = "format = \"fx64\"
frac_bits = 52";

/// The lid-driven cube of `n` cells with a sphere of radius `r` cells around `center`
/// (in cells), of surface model `surface`; the sphere file is relative to the case.
fn case_with_sphere(name: &str, n: u32, r: f64, center: [f64; 3], surface: &str) -> String {
    case_in(name, n, r, center, surface, FP64)
}

/// As [`case_with_sphere`] with the lines of `[storage]`.
fn case_in(
    name: &str,
    n: u32,
    r: f64,
    center: [f64; 3],
    surface: &str,
    storage: &'static str,
) -> String {
    let mut case = Case::cube(name, n);
    case.storage = storage;
    let dx = 1.0 / f64::from(n);
    let toml = case.toml(Path::new("unused"));
    format!(
        "{toml}\n[[geometry]]\nfile = \"sphere.stl\"\nscale = {s:e}\nrotate = [10.0, 20.0, 30.0]\ntranslate = [{x:e}, {y:e}, {z:e}]\nsurface = \"{surface}\"\n",
        s = r * dx,
        x = center[0] * dx,
        y = center[1] * dx,
        z = center[2] * dx,
    )
}

fn build(toml: &str, dir: &Path, owner: Owner) -> Result<Simulation, SimError> {
    let config = Config::from_toml_str(toml).expect("test case is valid");
    Simulation::new_in(&config, &sim_options(owner), dir)
}

#[test]
fn bodies_run_identically_on_cpu_and_gpu_and_keep_mass() {
    let dir = fresh_dir("bodies_cpu_gpu");
    unit_sphere(&dir);
    let steps = 150;
    let mut failures = Vec::new();
    for (surface, storage) in [("no_slip", FP64), ("wall_model", FP64), ("wall_model", FX64)] {
        let toml = case_in(surface, 24, 4.3, [12.137, 11.927, 10.773], surface, storage);
        let surface = if storage == FX64 { "wall_model, fx64" } else { surface };
        let mut cpu = build(&toml, &dir, Owner::Cpu).expect("CPU run is built");
        let mut gpu = build(&toml, &dir, Owner::Gpu).expect("GPU run is built");
        let (nodes, secondary) = cpu.wall_nodes(0).expect("the sphere has wall nodes");
        assert!(nodes > 0, "{surface}: no wall nodes");
        println!("{surface}: {}", cpu.bodies_summary(0).unwrap());
        let m0 = cpu.mass_with_bodies(0).unwrap();
        let mut mass_drift = 0.0f64;
        for s in 1..=steps {
            cpu.step().unwrap();
            gpu.step().unwrap();
            if s % 50 == 0 {
                mass_drift = mass_drift.max((cpu.mass_with_bodies(0).unwrap() - m0).abs());
            }
        }
        cpu.sync_distributions().unwrap();
        gpu.sync_distributions().unwrap();
        let (a, b) = (cpu.distribution_bits(0), gpu.distribution_bits(0));
        let differ = a.iter().zip(b).filter(|(x, y)| x != y).count();
        let (mc, mg) = (cpu.mass_with_bodies(0).unwrap(), gpu.mass_with_bodies(0).unwrap());
        cpu.sync_macros().unwrap();
        let m = cpu.macros(0);
        let finite = m.iter().all(|v| v.is_finite());
        let u_max = m
            .chunks(lbm_core::PATCH_CELLS)
            .enumerate()
            .filter(|(k, _)| k % 4 != 0)
            .flat_map(|(_, c)| c.iter())
            .fold(0.0f64, |acc, v| acc.max(v.abs()));
        println!(
            "{surface}: {nodes} wall nodes ({secondary} secondary), {steps} steps: {differ} slots differ between CPU and GPU, mass drift {mass_drift:.1e} (CPU {:.1e}, GPU {:.1e}), max |u| {u_max:.3}",
            mc - m0,
            mg - m0
        );
        if differ != 0 || mc.to_bits() != mg.to_bits() {
            failures.push(format!("{surface}: GPU differs from CPU ({differ} slots)"));
        }
        if !finite || u_max > 0.2 {
            failures.push(format!("{surface}: not finite or too fast ({u_max})"));
        }
        if mass_drift.max((mc - m0).abs()) > 1e-11 {
            failures.push(format!("{surface}: mass drift {mass_drift:.1e}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn what_w2_does_not_have_is_refused() {
    let dir = fresh_dir("bodies_refused");
    unit_sphere(&dir);
    let unsupported = |toml: &str, owner: Owner| match build(toml, &dir, owner) {
        Err(SimError::Unsupported(text)) => text,
        Err(e) => panic!("expected `not supported`, got {e}"),
        Ok(_) => panic!("expected `not supported`, the run was built"),
    };
    // too close to the floor of the cube
    let near = case_with_sphere("near", 24, 4.0, [12.0, 12.0, 6.0], "no_slip");
    println!("near a face: {}", unsupported(&near, Owner::Cpu));
    // free-slip surfaces
    let slip = case_with_sphere("slip", 24, 4.0, [12.0, 12.0, 12.0], "free_slip");
    println!("free slip: {}", unsupported(&slip, Owner::Cpu));
    // a level shared by the two devices
    if lbm_kernels::gpu_for_test() {
        let centre = case_with_sphere("shared", 24, 4.0, [12.0, 12.0, 12.0], "no_slip");
        println!("shared: {}", unsupported(&centre, Owner::Both));
    }
}

/// A thin plate (0.35 cells thick, tilted) splits cells into two nodes: the secondary nodes
/// start from the first node of their cell after `set_equilibrium`, and the two devices
/// still agree bit for bit with the mass kept.
#[test]
fn split_cells_start_from_their_first_node_and_run_identically() {
    split_case(FP64, "plate");
    split_case(FX64, "plate, fx64");
}

fn split_case(storage: &'static str, label: &str) {
    let dir = fresh_dir(if storage == FP64 { "bodies_split" } else { "bodies_split_fx64" });
    let n = 24u32;
    let dx = 1.0 / f64::from(n);
    let half = [4.0 * dx, 3.0 * dx, 0.175 * dx];
    let plate = shapes::cuboid(vec3(-half[0], -half[1], -half[2]), vec3(half[0], half[1], half[2]));
    write_stl_binary(&dir.join("plate.stl"), &plate).expect("plate is written");
    let mut case = Case::cube("plate", n);
    case.storage = storage;
    let toml = format!(
        "{}\n[[geometry]]\nfile = \"plate.stl\"\nrotate = [0.0, 23.0, 11.0]\ntranslate = [{x:e}, {y:e}, {z:e}]\nsurface = \"wall_model\"\n",
        case.toml(Path::new("unused")),
        x = 12.31 * dx,
        y = 11.87 * dx,
        z = 11.43 * dx,
    );
    let tau = std::f64::consts::TAU;
    let state = |x: [i64; 3]| {
        let s = (tau * (x[0] as f64 + 0.5) / 24.0).sin();
        (1e-3 * s, [0.03, 0.005 * s, 0.01])
    };
    let mut cpu = build(&toml, &dir, Owner::Cpu).expect("CPU run is built");
    let mut gpu = build(&toml, &dir, Owner::Gpu).expect("GPU run is built");
    let (nodes, secondary) = cpu.wall_nodes(0).unwrap();
    println!("{label}: {}", cpu.bodies_summary(0).unwrap());
    assert!(secondary > 0, "the plate splits no cell");
    cpu.set_equilibrium(state).unwrap();
    gpu.set_equilibrium(state).unwrap();
    let m0 = cpu.mass_with_bodies(0).unwrap();
    assert_eq!(m0.to_bits(), gpu.mass_with_bodies(0).unwrap().to_bits());
    let steps = 120;
    for _ in 0..steps {
        cpu.step().unwrap();
        gpu.step().unwrap();
    }
    cpu.sync_distributions().unwrap();
    gpu.sync_distributions().unwrap();
    let differ = cpu
        .distribution_bits(0)
        .iter()
        .zip(gpu.distribution_bits(0))
        .filter(|(x, y)| x != y)
        .count();
    let (mc, mg) = (cpu.mass_with_bodies(0).unwrap(), gpu.mass_with_bodies(0).unwrap());
    cpu.sync_macros().unwrap();
    let finite = cpu.macros(0).iter().all(|v| v.is_finite());
    println!(
        "{label}: {nodes} wall nodes ({secondary} secondary), {steps} steps from a moving state: {differ} slots differ, mass change CPU {:.1e} GPU {:.1e} (of {m0:.3e})",
        mc - m0,
        mg - m0
    );
    assert!(finite, "not finite");
    assert_eq!(differ, 0, "GPU differs from CPU");
    assert_eq!(mc.to_bits(), mg.to_bits(), "masses differ");
    assert!((mc - m0).abs() < 1e-11, "mass change {:.1e}", mc - m0);
}
