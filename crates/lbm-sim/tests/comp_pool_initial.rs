//! A compressible run with refinement that starts from a file (`[initial]`,
//! `docs/spec/compressible.md` 20.3): every level of the start forest (refined around a body
//! down to level 2) gets the file's fit at its own spacing, the covered patches are made from
//! their children, the walls take their cells, and the CPU with any number of threads and the
//! GPU give the same bits. On the integer path (the default without `[storage]`, spec 17.10)
//! the start without the body has the fp64 start's values to the rounding of the slots.

mod common;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

use lbm_core::{PATCH_CELLS, Q};
use lbm_geom::io::stl::write_stl_binary;
use lbm_geom::{shapes, vec3};
use lbm_io::Config;
use lbm_kernels::gpu_count;
use lbm_mesh::PatchKey;
use lbm_sim::Owner;
use lbm_sim::comp::pool::{CompPoolRun, PatchState};

use common::fresh_dir;

/// Centre and width of the bump of the source field, and the body.
const BUMP: [f64; 3] = [1.2, 0.55, 0.45];
const WIDTH: f64 = 0.3;
const SPHERE: [f64; 3] = [1.0, 0.5, 0.5];
const RADIUS: f64 = 0.09375;
const DX0: f64 = 0.0625;

/// A bump along x, periodic along y and z (the box is periodic there), between 0 and 1.
fn bump(p: [f64; 3]) -> f64 {
    let tau = 2.0 * std::f64::consts::PI;
    let gx = (-(p[0] - BUMP[0]).powi(2) / (WIDTH * WIDTH)).exp();
    let gy = 1.0 + 0.5 * (tau * (p[1] - BUMP[1])).cos();
    let gz = 1.0 + 0.5 * (tau * (p[2] - BUMP[2])).cos();
    gx * gy * gz / 2.25
}

/// Density deviation, velocity (m/s) and temperature ratio of the source at `p`.
fn source(p: [f64; 3]) -> (f64, [f64; 3], f64) {
    let g = bump(p);
    (0.04 * g, [60.0 * (1.0 - 0.2 * g), 6.0 * g, -3.0 * g], 1.0 + 0.02 * g)
}

/// The case of `tests/comp_pool_walls.rs` (a 3 x 1 x 1 m box, cells of 1/16 m, far fields at
/// both x faces, y and z periodic, a sphere refined down to level 2) started from `start.csv`.
fn case_text(out: &Path, initial: bool) -> String {
    let start = if initial {
        "[initial]\nfile = \"start.csv\"\n[initial.columns]\ndensity = \"density\"\nvelocity = [\"u\", \"v\", \"w\"]\ntemperature = \"temperature\"\n"
    } else {
        ""
    };
    format!(
        r#"
[case]
name = "comp_pool_initial"
output_dir = "{out}"
[reference]
length = 0.2
velocity = 60.0
sound_speed = 340.0
[fluid]
viscosity = 0.02
[domain]
min = [0.0, 0.0, 0.0]
max = [3.0, 1.0, 1.0]
dx0 = {DX0}
periodic = [false, true, true]
[frame]
free_stream = [60.0, 0.0, 0.0]
[boundary.xmin]
type = "far_field"
[boundary.xmax]
type = "far_field"
[amr]
max_level = 2
max_cells = 400000
regrid_interval = [4]
[storage]
format = "fp64"
[run]
max_steps = 1000
{start}
[compressible]
theta = 0.55
[[geometry]]
file = "sphere.stl"
scale = {RADIUS}
translate = [{}, {}, {}]
surface = "no_slip"
"#,
        SPHERE[0],
        SPHERE[1],
        SPHERE[2],
        out = out.display().to_string().replace('\\', "/"),
    )
}

/// Writes the sphere and the source table (points every 1/32 m over the box, once along the
/// periodic axes) into `dir`.
fn case(dir: &Path, initial: bool) -> Config {
    let mesh = shapes::icosphere(vec3(0.0, 0.0, 0.0), 1.0, 4);
    write_stl_binary(&dir.join("sphere.stl"), &mesh).expect("sphere is written");
    let config = Config::from_toml_str(&case_text(&dir.join("out"), initial)).expect("valid case");
    if initial {
        let units = config.compressible_units().expect("units");
        let rho_inf = config.fluid.density;
        let mut text = String::from("x,y,z,density,u,v,w,temperature\n");
        let h = 1.0 / 32.0;
        for k in 0..32 {
            for j in 0..32 {
                for i in 0..=96 {
                    let p = [f64::from(i) * h, f64::from(j) * h, f64::from(k) * h];
                    let (d, u, t) = source(p);
                    writeln!(
                        text,
                        "{:e},{:e},{:e},{:e},{:e},{:e},{:e},{:e}",
                        p[0],
                        p[1],
                        p[2],
                        rho_inf * (1.0 + d),
                        u[0],
                        u[1],
                        u[2],
                        units.temperature * t
                    )
                    .unwrap();
                }
            }
        }
        std::fs::write(dir.join("start.csv"), text).expect("source is written");
    }
    config
}

fn gpu_present() -> bool {
    let present = gpu_count().is_ok_and(|n| n > 0);
    if !present {
        println!("  (no GPU: the GPU comparison is skipped)");
    }
    present
}

/// Density deviation of every cell of every patch, by level and cell coordinates of the tree
/// (boundary layer included).
fn densities(states: &[PatchState]) -> HashMap<(u8, [i64; 3]), f64> {
    densities_of(states, false)
}

/// As [`densities`], of fp64 slots or of fx64 slots with 60 fractional bits (`fixed`).
fn densities_of(states: &[PatchState], fixed: bool) -> HashMap<(u8, [i64; 3]), f64> {
    let value = |bits: u64| if fixed { bits as i64 as f64 * (-60f64).exp2() } else { f64::from_bits(bits) };
    let mut out = HashMap::new();
    for s in states {
        let c0 = PatchKey::from_morton(s.level, s.key).coords;
        for c in 0..PATCH_CELLS {
            let x: [i64; 3] = std::array::from_fn(|a| i64::from(c0[a]) * 4 + ((c >> (2 * a)) & 3) as i64);
            let mut d = 0.0;
            for q in 0..Q {
                d += value(s.f[q * PATCH_CELLS + c]);
            }
            out.insert((s.level, x), d);
        }
    }
    out
}

/// Centre of tree cell `x` of level `l` in metres (the boundary layer is one patch below x).
fn centre(l: u8, x: [i64; 3]) -> [f64; 3] {
    let dx = DX0 / f64::from(1u32 << l);
    let pad = [4i64 << l, 0, 0];
    std::array::from_fn(|a| (x[a] - pad[a]) as f64 * dx + 0.5 * dx)
}

fn near_body(p: [f64; 3]) -> bool {
    let r2: f64 = (0..3).map(|a| (p[a] - SPHERE[a]).powi(2)).sum();
    r2.sqrt() < RADIUS + 3.0 * DX0
}

#[test]
fn every_level_of_the_start_forest_gets_the_file_at_its_own_spacing() {
    let dir = fresh_dir("comp_pool_initial");
    let config = case(&dir, true);
    let mut pool = CompPoolRun::new_in(&config, Owner::Cpu, Some(1), &dir).expect("pool from the file");
    for line in pool.initial_summary() {
        println!("{line}");
    }
    assert_eq!(pool.initial_summary().len(), 2, "the log lines of the start");
    let states = pool.patch_states().unwrap();
    let rho = densities(&states);
    let finest = states.iter().map(|s| s.level).max().unwrap();
    assert_eq!(finest, 2, "the start forest reaches the body's level");

    // the leaves away from the body have the source's density at their own centres (the
    // covered patches are not in the list: the build makes them from their children)
    let mut worst = [0.0f64; 3];
    let mut at = [[0.0f64; 3]; 3];
    let mut counted = [0usize; 3];
    for (&(l, x), &d) in &rho {
        let p = centre(l, x);
        if near_body(p) {
            continue;
        }
        let (want, _, _) = source(p);
        let i = usize::from(l);
        if (d - want).abs() > worst[i] {
            worst[i] = (d - want).abs();
            at[i] = p;
        }
        counted[i] += 1;
    }
    println!(
        "leaves away from the body per level {counted:?}: largest |drho - source| {:.3e} at {:?}, {:.3e} at {:?}, {:.3e} at {:?}",
        worst[0], at[0], worst[1], at[1], worst[2], at[2]
    );
    for l in 0..3 {
        assert!(counted[l] > 0, "level {l} has leaves");
        assert!(worst[l] < 2e-4, "level {l}: the fit is the source's to {:.3e}", worst[l]);
    }

    // the level-2 cells inside one level-0 cell are not one value: they carry the source's
    // detail at their own spacing (their error above is below the level-0 cells' own)
    let mut spread: HashMap<[i64; 3], (f64, f64)> = HashMap::new();
    for (&(l, x), &d) in &rho {
        if l == 2 && !near_body(centre(2, x)) {
            let e = spread.entry(x.map(|v| v >> 2)).or_insert((f64::INFINITY, f64::NEG_INFINITY));
            *e = (e.0.min(d), e.1.max(d));
        }
    }
    let widest = spread.values().map(|(lo, hi)| hi - lo).fold(0.0, f64::max);
    println!("level-2 cells in one level-0 cell: density spread up to {widest:.3e}");
    assert!(widest > 100.0 * worst[2], "the fine cells carry their own detail: {widest:e}");

    // the same bits with three threads and on the GPU, at the start and after four steps
    let mut three = CompPoolRun::new_in(&config, Owner::Cpu, Some(3), &dir).expect("three threads");
    assert!(three.patch_states().unwrap() == states, "three threads build the same start");
    let gpu = gpu_present();
    let mut on_gpu = gpu.then(|| CompPoolRun::new_in(&config, Owner::Gpu, None, &dir).expect("GPU"));
    if let Some(g) = &mut on_gpu {
        assert!(g.patch_states().unwrap() == states, "the GPU builds the same start");
    }
    for _ in 0..4 {
        pool.step().unwrap();
        three.step().unwrap();
        if let Some(g) = &mut on_gpu {
            g.step().unwrap();
        }
    }
    let after = pool.patch_states().unwrap();
    assert!(three.patch_states().unwrap() == after, "three threads after four steps");
    if let Some(g) = &mut on_gpu {
        assert!(g.patch_states().unwrap() == after, "the GPU after four steps");
    }
    // the first macroscopic pass made the total energy from A
    assert!(after.iter().filter(|s| s.level == 2).all(|s| s.e.iter().any(|&e| e != lbm_kernels::comp::ENERGY_NONE)));

    // without the file the start is the free stream
    let plain_dir = fresh_dir("comp_pool_initial_plain");
    let plain = case(&plain_dir, false);
    let mut free = CompPoolRun::new_in(&plain, Owner::Cpu, Some(1), &plain_dir).expect("free stream");
    assert!(free.initial_summary().is_empty());
    assert!(free.patch_states().unwrap() != states, "the file changes the start");
}

/// The case without the body and without `[storage]` (the integer path by default), and the
/// same case with fp64 slots.
fn no_body_texts(out: &Path) -> (String, String) {
    let text = case_text(out, true);
    let body = text.find("[[geometry]]").expect("the body");
    let fp = text[..body].to_string();
    assert!(fp.contains("[storage]\nformat = \"fp64\"\n"));
    (fp.replace("[storage]\nformat = \"fp64\"\n", ""), fp)
}

#[test]
fn the_integer_path_starts_from_the_file_alike_on_every_device() {
    let dir = fresh_dir("comp_pool_initial_int64");
    case(&dir, true);
    let (int_text, fp_text) = no_body_texts(&dir.join("out"));
    let config = Config::from_toml_str(&int_text).expect("valid case");
    let fp_config = Config::from_toml_str(&fp_text).expect("valid case");
    let mut pool = CompPoolRun::new_in(&config, Owner::Cpu, Some(1), &dir).expect("integer path from the file");
    assert!(pool.int_arithmetic());
    for line in pool.initial_summary() {
        println!("{line}");
    }
    let mut fp = CompPoolRun::new_in(&fp_config, Owner::Cpu, Some(1), &dir).expect("fp64 from the file");
    assert!(!fp.int_arithmetic());
    let states = pool.patch_states().unwrap();
    let (rho, rho_fp) = (densities_of(&states, true), densities(&fp.patch_states().unwrap()));
    assert_eq!(rho.len(), rho_fp.len());
    let worst = rho.iter().map(|(k, d)| (d - rho_fp[k]).abs()).fold(0.0, f64::max);
    let source_worst = rho
        .iter()
        .filter(|((l, x), _)| centre(*l, *x)[0] > 0.0 && centre(*l, *x)[0] < 3.0)
        .map(|(&(l, x), d)| (d - source(centre(l, x)).0).abs())
        .fold(0.0, f64::max);
    println!(
        "integer path from the file, {} cells: largest |drho - fp64 start| {worst:.1e}, |drho - source| {source_worst:.3e}",
        rho.len()
    );
    assert!(worst < 1e-14, "the integer start is the fp64 start to the rounding of the slots: {worst:e}");
    assert!(source_worst < 2e-4);

    // three threads and the GPU: the same start, the same steps and regrid
    let mut three = CompPoolRun::new_in(&config, Owner::Cpu, Some(3), &dir).expect("three threads");
    assert!(three.patch_states().unwrap() == states, "three threads build the same start");
    let mut on_gpu = gpu_present().then(|| CompPoolRun::new_in(&config, Owner::Gpu, None, &dir).expect("GPU"));
    if let Some(g) = &mut on_gpu {
        assert!(g.patch_states().unwrap() == states, "the GPU builds the same start");
    }
    for n in 1..=8 {
        pool.step().unwrap();
        three.step().unwrap();
        if let Some(g) = &mut on_gpu {
            g.step().unwrap();
        }
        if n == 4 {
            println!("  {}", pool.regrid(&config, None).unwrap());
            three.regrid(&config, None).unwrap();
            if let Some(g) = &mut on_gpu {
                g.regrid(&config, None).unwrap();
            }
        }
    }
    let after = pool.patch_states().unwrap();
    assert_eq!(pool.range_record().unwrap(), 0, "inside the working range");
    assert!(three.patch_states().unwrap() == after, "three threads after eight steps and a regrid");
    if let Some(g) = &mut on_gpu {
        assert!(g.patch_states().unwrap() == after, "the GPU after eight steps and a regrid");
    }
    println!("after 8 steps and a regrid: real patches per level {:?}, 1 and 3 threads and the GPU give the same bits", pool.real_patches());
}
