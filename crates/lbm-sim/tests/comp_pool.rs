//! The compressible run on several levels (`lbm_sim::comp::pool`, `docs/spec/compressible.md`
//! 18): the pool with one level has the bits of the single-level run (P1, also with the
//! start-up ramp and a schedule of section 19), a regrid keeps the total energy exactly
//! (P2), the CPU with any number of threads and the GPU build the same mesh with the same
//! bits (P3), a run continued from a checkpoint at an odd step is the run in one piece (P4),
//! `lbm run` writes the files of a refined case and refuses what it cannot run (P5), and the
//! integer path, the default (spec 17.10), does P2 to P4 alike (P6).

mod common;

use std::path::Path;

use lbm_core::{PATCH_CELLS, Q};
use lbm_io::config::CompArithmetic;
use lbm_io::{CheckpointStore, Config};
use lbm_kernels::comp_open::PaddedBox;
use lbm_kernels::gpu_count;
use lbm_sim::Owner;
use lbm_sim::comp::pool::{CompPoolRun, PatchState};
use lbm_sim::comp::{CompRun, CompSample, run_pool, uses_pool};

use common::{fresh_dir, run_options};

fn gpu_present() -> bool {
    let present = gpu_count().is_ok_and(|n| n > 0);
    if !present {
        println!("  (no GPU: the GPU comparisons are skipped)");
    }
    present
}

// ------------------------------------------------------------------ P1: one level

/// The box of `tests/comp.rs`: 16 x 8 x 8 cells, Mach 0.75 along x, y periodic, an inlet with
/// another velocity and a pressure gradient, an outlet at another pressure with a velocity
/// gradient, a symmetry plane and a far field with a matched layer. `extra` goes before
/// `[compressible]`; `amr` adds `[amr]` with refinement allowed (no regrid interval).
fn box_text(output: &Path, storage: &str, extra: &str, amr: bool) -> String {
    let amr = if amr { "[amr]\nmax_level = 1\nmax_cells = 100000\n" } else { "" };
    format!(
        r#"
[case]
name = "comp_pool"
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
periodic = [false, true, false]
[frame]
free_stream = [255.0, 0.0, 0.0]
[boundary.xmin]
type = "velocity_inlet"
velocity = [20.0, 0.0, 5.0]
pressure_gradient = 1000.0
[boundary.xmax]
type = "pressure_outlet"
pressure = 500.0
velocity_gradient = [10.0, 0.0, 0.0]
[boundary.zmin]
type = "symmetry"
[boundary.zmax]
type = "far_field"
[boundary.zmax.layer]
kind = "pml"
thickness = 0.04
attenuation = 0.6
[storage]
{storage}
{amr}[run]
max_steps = 1000
{extra}
[compressible]
theta = 0.55
"#,
        output.display().to_string().replace('\\', "/")
    )
}

const FP64: &str = "format = \"fp64\"";
const FX64: &str = "format = \"fx64\"\nfrac_bits = 60";

/// `[startup]` with a ramp of 50 steps, a jump of the outlet pressure at step 11 and a slower
/// free stream from step 56 over 10 steps (spec 19).
fn ramp_extra(dt0: f64) -> String {
    format!(
        "[startup]\nramp_time = {:e}\n[[schedule]]\nkey = \"boundary.xmax.pressure\"\nstart = {:e}\nvalue = 800.0\nduration = 0.0\n[[schedule]]\nkey = \"frame.free_stream\"\nstart = {:e}\nvalue = [230.0, 0.0, 0.0]\nduration = {:e}",
        50.0 * dt0,
        10.5 * dt0,
        56.0 * dt0,
        10.0 * dt0
    )
}

/// The single-level run's F, A and E in the order of the pool's `level0_state` (cells
/// `x + n_x (y + n_y z)`, F of a cell direction after direction), at an even step.
fn single_state(run: &mut CompRun, n: [usize; 3], periodic: [bool; 3]) -> (Vec<u64>, Vec<f64>, Vec<i64>) {
    let (f, a, e, odd) = run.state().expect("state");
    assert!(!odd, "an even step");
    let bx = PaddedBox::new(n, periodic, true).expect("box");
    let cells = n[0] * n[1] * n[2];
    let (mut fo, mut ao, mut eo) = (vec![0u64; cells * Q], vec![0.0; cells], vec![0i64; cells]);
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let i = x + n[0] * (y + n[1] * z);
                let (p, c) = bx.locate([x as i64, y as i64, z as i64]).expect("cell");
                for q in 0..Q {
                    fo[i * Q + q] = f[(p * Q + q) * PATCH_CELLS + c];
                }
                ao[i] = a[p * PATCH_CELLS + c];
                eo[i] = e[p * PATCH_CELLS + c];
            }
        }
    }
    (fo, ao, eo)
}

fn differing(a: &(Vec<u64>, Vec<f64>, Vec<i64>), b: &(Vec<u64>, Vec<f64>, Vec<i64>)) -> usize {
    a.0.iter().zip(&b.0).filter(|(x, y)| x != y).count()
        + a.1.iter().zip(&b.1).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
        + a.2.iter().zip(&b.2).filter(|(x, y)| x != y).count()
}

#[test]
fn p1_the_pool_with_one_level_has_the_bits_of_the_single_level_run() {
    let dir = fresh_dir("comp_pool_p1");
    let base = Config::from_toml_str(&box_text(&dir.join("o"), FP64, "", false)).expect("valid");
    let dt0 = base.compressible_units().expect("units").dt0;
    let (n, periodic) = ([16, 8, 8], [false, true, false]);
    for (name, storage, int, extra) in [
        ("fp64", FP64, false, String::new()),
        ("fx64 + int64", FX64, true, String::new()),
        ("fp64, ramp and schedule", FP64, false, ramp_extra(dt0)),
        ("int64, ramp and schedule", FX64, true, ramp_extra(dt0)),
    ] {
        let text = |amr: bool| {
            let t = box_text(&dir.join("o"), storage, &extra, amr);
            if int { t.replace("[compressible]\n", "[compressible]\narithmetic = \"int64\"\n") } else { t }
        };
        let single_config = Config::from_toml_str(&text(false)).expect("single-level case");
        let pool_config = Config::from_toml_str(&text(true)).expect("pool case");
        let mut single = CompRun::new(&single_config, Owner::Cpu, Some(3)).expect("single level");
        let mut pool = CompPoolRun::new(&pool_config, Owner::Cpu, Some(3)).expect("pool");
        assert_eq!(pool.levels(), 1);
        let steps = if extra.is_empty() { 30 } else { 70 };
        let mut checked = 0;
        for step in 1..=steps {
            single.step().unwrap();
            pool.step().unwrap();
            if step % 10 == 0 {
                let d = differing(&pool.level0_state().unwrap(), &single_state(&mut single, n, periodic));
                assert_eq!(d, 0, "{name}: {d} values differ after step {step}");
                checked += 1;
            }
        }
        assert_eq!(pool.range_record().unwrap(), 0, "{name}: inside the range");
        let (cp, cs) = (pool.counters().unwrap(), single.counters().unwrap());
        let (sp, ss) = (pool.sample().unwrap(), single.sample().unwrap());
        println!(
            "{name}: the pool's level 0 = the single level at {checked} steps up to {steps}; mass {:e} / {:e}, energy {:e} / {:e}, face counters equal: {}",
            sp.mass,
            ss.mass,
            sp.energy,
            ss.energy,
            cp == cs
        );
        assert_eq!(sp.energy.to_bits(), ss.energy.to_bits(), "{name}: total energy");
        assert!((sp.mass - ss.mass).abs() < 1e-12, "{name}: mass {} {}", sp.mass, ss.mass);
        for f in 0..6 {
            assert_eq!(cp.faces[f].energy, cs.faces[f].energy, "{name}: face {f} energy");
            let (a, b) = (cp.faces[f].mass.value(), cs.faces[f].mass.value());
            assert!((a - b).abs() <= 1e-14 * a.abs().max(1.0), "{name}: face {f} mass {a} {b}");
        }
        assert_eq!(cp.absorbed.energy, cs.absorbed.energy, "{name}: layer energy");
    }
}

// ------------------------------------------------------------------ P2 to P4: refinement

/// A 48 x 16 x 16 box, y and z periodic, free stream 100 m/s along x: a far field with a
/// matched layer upstream, an outlet downstream whose pressure jumps by 3000 Pa at step 2. The
/// jump sends a plane pressure wave upstream, which the indicator refines around.
fn wave_text(output: &Path, max_level: u8, interval: u64, max_steps: u64, extra: &str) -> String {
    format!(
        r#"
[case]
name = "comp_wave"
output_dir = "{}"
[reference]
length = 0.16
velocity = 100.0
sound_speed = 340.0
[fluid]
viscosity = 1.5e-5
[domain]
min = [0.0, 0.0, 0.0]
max = [0.48, 0.16, 0.16]
dx0 = 0.01
periodic = [false, true, true]
[frame]
free_stream = [100.0, 0.0, 0.0]
[boundary.xmin]
type = "far_field"
[boundary.xmin.layer]
kind = "pml"
thickness = 0.04
attenuation = 0.6
[boundary.xmax]
type = "pressure_outlet"
pressure = 0.0
[[schedule]]
key = "boundary.xmax.pressure"
start = 2.0e-5
value = 3000.0
duration = 0.0
[amr]
max_level = {max_level}
max_cells = 400000
regrid_interval = [{interval}]
[storage]
format = "fp64"
[run]
max_steps = {max_steps}
{extra}
[compressible]
theta = 0.55
"#,
        output.display().to_string().replace('\\', "/")
    )
}

fn wave_config(output: &Path) -> Config {
    Config::from_toml_str(&wave_text(output, 2, 4, 1000, "")).expect("valid wave case")
}

/// `steps` steps with a regrid after every fourth (the run's own rule, spec 18.4); the
/// samples right before and after each regrid.
fn advance(pool: &mut CompPoolRun, config: &Config, steps: u64, regrids: &mut Vec<(CompSample, CompSample)>) {
    for _ in 0..steps {
        pool.step().expect("step");
        if pool.step_count() % 4 == 0 {
            let before = pool.sample().expect("sample");
            let line = pool.regrid(config, None).expect("regrid");
            println!("  {line}");
            let after = pool.sample().expect("sample");
            regrids.push((before, after));
        }
    }
}

#[test]
fn p2_a_regrid_refines_around_the_wave_and_keeps_the_total_energy() {
    let dir = fresh_dir("comp_pool_p2");
    let config = wave_config(&dir.join("o"));
    let mut pool = CompPoolRun::new(&config, Owner::Cpu, Some(4)).expect("pool");
    let start = pool.sample().unwrap();
    let mut regrids = Vec::new();
    advance(&mut pool, &config, 40, &mut regrids);
    assert!(pool.levels() >= 2, "the wave is refined: {:?}", pool.real_patches());
    for (k, (b, a)) in regrids.iter().enumerate() {
        assert_eq!(b.energy.to_bits(), a.energy.to_bits(), "regrid {k}: total energy {} -> {}", b.energy, a.energy);
        let dm = (a.mass - b.mass).abs();
        assert!(dm < 1e-10, "regrid {k}: mass {} -> {} ({dm:e})", b.mass, a.mass);
        for c in 0..3 {
            let dj = (a.momentum[c] - b.momentum[c]).abs();
            assert!(dj < 1e-10, "regrid {k}: momentum {c} {} -> {}", b.momentum[c], a.momentum[c]);
        }
    }
    // the mass balance of the box: what crossed the faces and what the layer put in
    let now = pool.sample().unwrap();
    let c = pool.counters().unwrap();
    let inflow: f64 = c.faces.iter().map(|t| t.mass.value()).sum::<f64>() + c.absorbed.mass.value();
    let balance = now.mass - start.mass - inflow;
    println!(
        "after 40 steps: real patches per level {:?}, mass {:e} (in through faces and layer {inflow:e}, balance {balance:e}), max Mach {:.3}",
        pool.real_patches(),
        now.mass,
        now.mach_max
    );
    assert!(balance.abs() < 1e-9 * now.mass.abs().max(1.0), "mass balance {balance:e}");
    assert!(now.finite);
}

#[test]
fn p3_threads_and_the_gpu_build_the_same_mesh_with_the_same_bits() {
    let dir = fresh_dir("comp_pool_p3");
    let config = wave_config(&dir.join("o"));
    let mut regrids = Vec::new();
    let mut runs: Vec<(String, Vec<u64>, Vec<PatchState>, CompSample)> = Vec::new();
    let mut owners = vec![(Owner::Cpu, 1usize), (Owner::Cpu, 3)];
    if gpu_present() {
        owners.push((Owner::Gpu, 1));
    }
    for (owner, threads) in owners {
        let mut pool = CompPoolRun::new(&config, owner, Some(threads)).expect("pool");
        advance(&mut pool, &config, 24, &mut regrids);
        let name = pool.device_name();
        let states = pool.patch_states().unwrap();
        let sample = pool.sample().unwrap();
        runs.push((name, pool.real_patches().to_vec(), states, sample));
    }
    let (name0, mesh0, states0, s0) = &runs[0];
    assert!(mesh0.len() >= 2, "{name0}: refined {mesh0:?}");
    for (name, mesh, states, s) in &runs[1..] {
        assert_eq!(mesh, mesh0, "{name} and {name0}: patches per level");
        let differ = states.iter().zip(states0).filter(|(a, b)| a != b).count();
        assert_eq!(states.len(), states0.len());
        assert_eq!(differ, 0, "{name} and {name0}: {differ} patches differ");
        assert_eq!(s.energy.to_bits(), s0.energy.to_bits());
        println!("{name} = {name0}: patches per level {mesh:?}, the same bits");
    }
}

#[test]
fn p4_a_run_continued_from_a_checkpoint_at_an_odd_step_is_the_run_in_one_piece() {
    let dir = fresh_dir("comp_pool_p4");
    let config = wave_config(&dir.join("o"));
    let mut regrids = Vec::new();
    let mut straight = CompPoolRun::new(&config, Owner::Cpu, Some(2)).expect("pool");
    advance(&mut straight, &config, 30, &mut regrids);
    let want = straight.patch_states().unwrap();
    let want_mesh = straight.real_patches().to_vec();

    let mut first = CompPoolRun::new(&config, Owner::Cpu, Some(3)).expect("pool");
    advance(&mut first, &config, 13, &mut regrids);
    assert!(first.levels() >= 2, "refined before the checkpoint: {:?}", first.real_patches());
    let store = CheckpointStore::new(dir.join("chk"));
    let info = first.write_checkpoint(&store, &config, false).expect("checkpoint at step 13");
    let mut resumed = CompPoolRun::new(&config, Owner::Cpu, Some(1)).expect("pool");
    resumed.restore(&info.path).expect("restore");
    assert_eq!(resumed.step_count(), 13);
    assert_eq!(resumed.real_patches(), first.real_patches());
    advance(&mut resumed, &config, 17, &mut regrids);
    assert_eq!(resumed.real_patches(), &want_mesh[..], "the mesh after step 30");
    let got = resumed.patch_states().unwrap();
    let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    assert_eq!((got.len(), differ), (want.len(), 0), "patches differing after the continuation");
    assert_eq!(resumed.counters().unwrap(), straight.counters().unwrap(), "face counters");
    println!("checkpoint at step 13 (odd), continued to step 30: the same mesh {want_mesh:?} and bits");

    // the same state written raw (`checkpoint.compress = false`) and as content version 1
    // wrote it (the rows of every patch, the ghosts too, raw): the same continuation from
    // each, and the compressed file without ghosts is the smallest (amr_pool.md 14.54)
    let mut raw_config = config.clone();
    raw_config.checkpoint.compress = false;
    let raw = first
        .write_checkpoint(&CheckpointStore::new(dir.join("chk_raw")), &raw_config, false)
        .expect("raw checkpoint");
    let v1 = first
        .write_checkpoint_v1(&CheckpointStore::new(dir.join("chk_v1")), &config)
        .expect("checkpoint of content version 1");
    assert!(info.bytes < raw.bytes && raw.bytes < v1.bytes, "bytes: packed {}, raw {}, version 1 {}", info.bytes, raw.bytes, v1.bytes);
    for (what, file) in [("raw", &raw.path), ("version 1", &v1.path)] {
        let mut resumed = CompPoolRun::new(&config, Owner::Cpu, Some(2)).expect("pool");
        resumed.restore(file).expect("restore");
        advance(&mut resumed, &config, 17, &mut regrids);
        let got = resumed.patch_states().unwrap();
        let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert_eq!((got.len(), differ), (want.len(), 0), "patches differing after the continuation from the {what} file");
    }
    println!(
        "packed {} bytes, raw without ghosts {}, version 1 {}: the same continuation from each",
        info.bytes, raw.bytes, v1.bytes
    );

    if gpu_present() {
        let mut moved = CompPoolRun::new(&config, Owner::Gpu, None).expect("GPU pool");
        moved.restore(&info.path).expect("restore on the GPU");
        advance(&mut moved, &config, 17, &mut regrids);
        let got = moved.patch_states().unwrap();
        let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert_eq!((got.len(), differ), (want.len(), 0), "the CPU checkpoint continued on the GPU");
        println!("the CPU checkpoint continued on the GPU: the same bits");
    }
}

// ------------------------------------------------------------------ P6: the integer path

/// The wave case of P2 to P4 without `[storage]`: the integer path by default (decision A-D1,
/// spec 17.10). Regrids keep the total energy, the mass balance holds, one and three threads,
/// a checkpoint at an odd step and the GPU give the same mesh and bits, the run stays inside
/// its working range, and it follows the fp64 run of the same case.
#[test]
fn p6_the_integer_path_refines_regrids_and_continues_alike_everywhere() {
    let dir = fresh_dir("comp_pool_p6");
    let fp_text = wave_text(&dir.join("o"), 2, 4, 1000, "");
    let text = fp_text.replace("[storage]\nformat = \"fp64\"\n", "");
    let config = Config::from_toml_str(&text).expect("valid case");
    assert_eq!(config.compressible.as_ref().unwrap().arithmetic, CompArithmetic::Int64);

    let mut regrids = Vec::new();
    let mut straight = CompPoolRun::new(&config, Owner::Cpu, Some(1)).expect("pool");
    assert!(straight.int_arithmetic());
    let start = straight.sample().unwrap();
    advance(&mut straight, &config, 24, &mut regrids);
    assert!(straight.levels() >= 2, "the wave is refined: {:?}", straight.real_patches());
    assert_eq!(straight.range_record().unwrap(), 0, "inside the working range");
    for (k, (b, a)) in regrids.iter().enumerate() {
        assert_eq!(b.energy.to_bits(), a.energy.to_bits(), "regrid {k}: total energy {} -> {}", b.energy, a.energy);
        assert!((a.mass - b.mass).abs() < 1e-10, "regrid {k}: mass {} -> {}", b.mass, a.mass);
    }
    let now = straight.sample().unwrap();
    let c = straight.counters().unwrap();
    let inflow: f64 = c.faces.iter().map(|t| t.mass.value()).sum::<f64>() + c.absorbed.mass.value();
    let balance = now.mass - start.mass - inflow;
    assert!(balance.abs() < 1e-9 * now.mass.abs().max(1.0), "mass balance {balance:e}");
    let want = straight.patch_states().unwrap();
    let want_mesh = straight.real_patches().to_vec();
    let want_counters = straight.counters().unwrap();
    println!(
        "integer path, 24 steps: real patches per level {want_mesh:?}, {} regrids keep the total energy, mass balance {balance:e}",
        regrids.len()
    );

    // three threads with a checkpoint at step 13, continued by a new run
    let mut first = CompPoolRun::new(&config, Owner::Cpu, Some(3)).expect("pool");
    advance(&mut first, &config, 13, &mut regrids);
    let store = CheckpointStore::new(dir.join("chk"));
    let info = first.write_checkpoint(&store, &config, false).expect("checkpoint at step 13");
    let mut resumed = CompPoolRun::new(&config, Owner::Cpu, Some(3)).expect("pool");
    resumed.restore(&info.path).expect("restore");
    advance(&mut resumed, &config, 11, &mut regrids);
    assert_eq!(resumed.real_patches(), &want_mesh[..], "the mesh after step 24");
    let got = resumed.patch_states().unwrap();
    let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    assert_eq!((got.len(), differ), (want.len(), 0), "three threads after the checkpoint of step 13");
    assert_eq!(resumed.counters().unwrap(), want_counters, "face counters");
    println!("three threads, checkpoint at step 13 continued to step 24: the same mesh and bits");

    if gpu_present() {
        let mut gpu = CompPoolRun::new(&config, Owner::Gpu, None).expect("GPU pool");
        advance(&mut gpu, &config, 24, &mut regrids);
        assert_eq!(gpu.real_patches(), &want_mesh[..]);
        let got = gpu.patch_states().unwrap();
        let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert_eq!((got.len(), differ), (want.len(), 0), "the GPU");
        assert_eq!(gpu.range_record().unwrap(), 0);
        let mut moved = CompPoolRun::new(&config, Owner::Gpu, None).expect("GPU pool");
        moved.restore(&info.path).expect("restore on the GPU");
        advance(&mut moved, &config, 11, &mut regrids);
        let got = moved.patch_states().unwrap();
        let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert_eq!((got.len(), differ), (want.len(), 0), "the CPU checkpoint continued on the GPU");
        println!("GPU: the same mesh and bits, also from the CPU checkpoint");
    }

    // the fp64 run of the same case
    let fp_config = Config::from_toml_str(&fp_text).expect("valid case");
    let mut fp = CompPoolRun::new(&fp_config, Owner::Cpu, Some(4)).expect("pool");
    advance(&mut fp, &fp_config, 24, &mut regrids);
    let fs = fp.sample().unwrap();
    println!(
        "fp64 on the same case: patches per level {:?} (integer path {want_mesh:?}), mass {:e} and {:e} (difference {:.1e}), max Mach {} and {}",
        fp.real_patches(),
        fs.mass,
        now.mass,
        (fs.mass - now.mass).abs(),
        fs.mach_max,
        now.mach_max
    );
    assert!((fs.mass - now.mass).abs() < 1e-9 * now.mass.abs().max(1.0));
    assert!((fs.mach_max - now.mach_max).abs() < 1e-9);
}

// ------------------------------------------------------------------ P5: the run

#[test]
fn p5_lbm_run_writes_the_files_of_a_refined_case_and_refuses_what_it_cannot_run() {
    let dir = fresh_dir("comp_pool_p5");
    let output = dir.join("out");
    let path = dir.join("case.toml");
    let extra = "[output.vtk]\ninterval = 12\nfields = [\"density\", \"velocity\", \"pressure\", \"vorticity_magnitude\", \"level\"]\ncompress = false\n[[output.slice]]\nname = \"p\"\nplane = \"z\"\nposition = 0.08\nfield = \"pressure\"\ninterval = 12\n[checkpoint]\ninterval = 12";
    std::fs::write(&path, wave_text(&output, 2, 4, 24, extra)).unwrap();
    assert!(uses_pool(&path));
    let mut lines = Vec::new();
    let outcome = run_pool(&path, run_options(Owner::Cpu), &mut |l| {
        println!("{l}");
        lines.push(l)
    })
    .expect("run");
    assert_eq!((outcome.first_step, outcome.last_step), (0, 24));
    assert!(!outcome.diverged);
    assert!(lines.iter().any(|l| l.starts_with("regrid ")), "the log has the regrids");
    let record = std::fs::read_to_string(output.join("amr_indicator.csv")).expect("indicator record");
    assert!(record.lines().count() >= 7, "a header and six regrids: {record}");
    let vtk: Vec<_> = std::fs::read_dir(output.join("vtk")).unwrap().map(|e| e.unwrap().path()).collect();
    assert_eq!(vtk.len(), 2, "volume files at steps 12 and 24: {vtk:?}");
    // the arrays are appended raw, so the file is bytes, not text
    let bytes = std::fs::read(vtk.iter().find(|p| p.to_string_lossy().contains("24")).unwrap()).unwrap();
    assert!(bytes.windows(12).any(|w| w == b"Name=\"level\""), "the level array");
    assert!(output.join("slices").join("p_00000024.png").exists(), "the slice of step 24");
    // continued from its checkpoint of step 24 to step 36
    std::fs::write(&path, wave_text(&output, 2, 4, 36, extra)).unwrap();
    let outcome = run_pool(&path, run_options(Owner::Cpu), &mut |l| println!("{l}")).expect("continued run");
    assert_eq!((outcome.first_step, outcome.last_step), (24, 36));

    // refused: no cell budget, bodies
    let no_budget = wave_text(&output, 2, 4, 24, "").replace("max_cells = 400000\n", "");
    let e = Config::from_toml_str(&no_budget).expect_err("no budget");
    assert!(e.to_string().contains("amr.max_cells"), "{e}");
    // ==================== compressible pool walls: begin (amr_pool.md 14.26)
    // bodies with refinement are taken (amr_pool.md 14.26, tests/comp_pool_walls.rs), on the
    // integer path too (wall_kernel.md 8.10)
    let bodies = wave_text(&output, 2, 4, 24, "[[geometry]]\nfile = \"sphere.stl\"")
        .replace("theta = 0.55\n", "theta = 0.55\narithmetic = \"int64\"\n")
        .replace("[storage]\nformat = \"fp64\"\n", "");
    Config::from_toml_str(&bodies).expect("bodies on the integer path");
    // ==================== compressible pool walls: end
    // a single-level case does not go to the pool, and the pool refuses it
    let single = dir.join("single.toml");
    std::fs::write(&single, wave_text(&output, 0, 4, 24, "")).unwrap();
    assert!(!uses_pool(&single));
    let config = Config::load(&single).unwrap();
    assert!(CompPoolRun::new(&config, Owner::Cpu, Some(1)).is_err());
}

// ==================== slice view: begin (amr_pool.md 14.46, C-D76)
/// P8: a slice reads the patches its plot shows and no others, and its image is the one drawn
/// from every patch the plane cuts (C-D76): the refined wave, windows inside the refined
/// part, across levels, over the boundary layers and off the domain, fields of the cells and
/// fields that read the neighbours (the derived ones), pixel sizes given and found.
#[test]
fn p8_a_slice_of_a_window_is_the_slice_of_every_patch() {
    let dir = fresh_dir("comp_pool_p8");
    let windows = [
        "",
        "window = [0.0, 0.48, 0.0, 0.16]",
        "window = [0.31, 0.47, 0.02, 0.13]",
        "window = [0.4, 0.4801, 0.0, 0.0401]",
        "window = [0.1234, 0.2345, 0.0567, 0.0789]",
        "window = [-0.1, 0.07, -0.05, 0.2]",
        "window = [0.6, 0.7, 0.0, 0.1]",
    ];
    let fields = ["pressure", "velocity_magnitude", "vorticity_magnitude", "eddy_viscosity", "level", "density", "schlieren"];
    let mut extra = String::new();
    let mut k = 0;
    for (w, window) in windows.iter().enumerate() {
        for (f, field) in fields.iter().enumerate() {
            let plane = ["z", "y", "z"][(w + f) % 3];
            let more = ["", "grid = true\nscale = 2", "pixel_size = 0.0013", "wireframe = true"][(w + 2 * f) % 4];
            extra += &format!(
                "[[output.slice]]\nname = \"s{k}\"\nplane = \"{plane}\"\nposition = 0.0801\nfield = \"{field}\"\ninterval = 0\n{window}\n{more}\n"
            );
            k += 1;
        }
    }
    let config = Config::from_toml_str(&wave_text(&dir.join("o"), 2, 4, 1000, &extra)).expect("valid wave case");
    let mut pool = CompPoolRun::new(&config, Owner::Cpu, Some(4)).expect("pool");
    let mut regrids = Vec::new();
    advance(&mut pool, &config, 16, &mut regrids);
    assert!(pool.real_patches()[1..].iter().any(|&n| n > 0), "refined");
    let (mut same, mut fewer, mut least) = (0, 0, usize::MAX);
    for slice in &config.output.slice {
        let what = format!("slice {} ({:?} of {:?}, window {:?})", slice.name, slice.field, slice.plane, slice.window);
        let (view, whole) = pool.slice_patches(slice, &config).expect("patches");
        assert!(view <= whole, "{what}");
        let want = pool.render_slice_whole(slice, &config).expect("whole plane");
        let got = pool.render_slice(slice, &config).expect("view");
        assert_eq!((got.width, got.height, got.plot, got.range, got.cells), (want.width, want.height, want.plot, want.range, want.cells), "{what}");
        assert!(got.rgb == want.rgb, "{what}: the pixels differ");
        same += 1;
        if view < whole {
            fewer += 1;
            least = least.min(view);
        }
    }
    println!(
        "  {same} slices of the refined wave (real patches per level {:?}) are those of every patch on their plane; {fewer} read fewer patches, the fewest {least}",
        pool.real_patches()
    );
    assert!(same == windows.len() * fields.len() && fewer >= 20);
}
// ==================== slice view: end

/// P8d: a slice data file of the pool run (spec 16.10) holds, on the raster of a slice of
/// the same plane and window, the values that slice draws: across levels, with fields of the
/// cells and fields that read the neighbours, whole planes and windows.
#[test]
fn p8d_a_slice_data_file_holds_the_values_its_slices_draw() {
    let dir = fresh_dir("comp_pool_p8d");
    let windows = ["", "window = [0.31, 0.47, 0.02, 0.13]", "window = [-0.1, 0.07, -0.05, 0.2]"];
    let fields = ["pressure", "density", "vorticity_magnitude", "eddy_viscosity", "schlieren", "velocity_x", "level"];
    let mut extra = String::new();
    for (w, window) in windows.iter().enumerate() {
        let plane = ["z", "y", "z"][w];
        extra += &format!(
            "[[output.slice_data]]\nname = \"d{w}\"\nplane = \"{plane}\"\nposition = 0.0801\nfields = [\"velocity\", \"pressure\", \"density\", \"vorticity_magnitude\", \"eddy_viscosity\", \"schlieren\"]\n{window}\n"
        );
        for field in fields {
            extra += &format!(
                "[[output.slice]]\nname = \"s{w}_{field}\"\nplane = \"{plane}\"\nposition = 0.0801\nfield = \"{field}\"\ninterval = 0\n{window}\n"
            );
        }
    }
    let config = Config::from_toml_str(&wave_text(&dir.join("o"), 2, 4, 1000, &extra)).expect("valid wave case");
    let mut pool = CompPoolRun::new(&config, Owner::Cpu, Some(4)).expect("pool");
    let mut regrids = Vec::new();
    advance(&mut pool, &config, 16, &mut regrids);
    assert!(pool.real_patches()[1..].iter().any(|&n| n > 0), "refined");
    let (mut compared, mut plotted) = (0, 0);
    let mut flat: Vec<String> = Vec::new();
    for (w, stored) in config.output.slice_data.iter().enumerate() {
        let path = dir.join(format!("d{w}.vti"));
        let (summary, skipped) = pool.write_slice_data(stored, &config, &path).expect("slice data file");
        assert!(skipped.is_empty(), "{skipped:?}");
        let data = lbm_io::read_slice_data(&path).expect("read back");
        assert_eq!((data.width, data.height), (summary.width, summary.height));
        assert_eq!((data.plane.axis, data.plane.position), (stored.plane, stored.position));
        assert_eq!(data.step, Some(16));
        let pixels = data.level.iter().filter(|&&l| l != 255).count();
        assert!(pixels > 0 && pixels == summary.cells, "window {w}: {pixels} pixels with a cell, the file says {}", summary.cells);
        for field in fields {
            let slice = config.output.slice.iter().find(|s| s.name == format!("s{w}_{field}")).expect("the slice");
            let image = pool.render_slice(slice, &config).expect("slice");
            let what = format!("window {w}, {field}");
            assert_eq!((data.width as u32, data.height as u32), (image.plot.width, image.plot.height), "{what}");
            let values = data.scalar(field).expect("stored field");
            let finite: Vec<f64> = values.iter().filter(|v| v.is_finite()).map(|&v| f64::from(v)).collect();
            assert_eq!(finite.len(), pixels, "{what}: a value under every pixel with a cell");
            let (min, max) = finite.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
            let (lo, hi) = image.data_range.expect("values");
            // single precision: seven digits, and nothing below its smallest number (an eddy
            // viscosity of 3e-65 is stored as 0)
            let near = |a: f64, b: f64| (a - b).abs() <= 1e-6 * lo.abs().max(hi.abs()) + f64::from(f32::MIN_POSITIVE);
            assert!(near(min, lo) && near(max, hi), "{what}: stored {min:e} to {max:e}, drawn {lo:e} to {hi:e}");
            compared += 1;
            // the plot drawn from the stored values is the plot of the slice, to the rounding of
            // a value to single precision at the edge of a colour. Where the field is constant
            // in the window to rounding (the density of the free stream: a range 4e-16 wide),
            // or nothing but numbers single precision takes for 0 (an eddy viscosity of 3e-65),
            // the slice draws that rounding and single precision does not hold it
            let scale = lo.abs().max(hi.abs());
            if hi - lo <= 1e-3 * scale || scale <= 1e6 * f64::from(f32::MIN_POSITIVE) {
                flat.push(what);
                continue;
            }
            let plot = lbm_io::render_values(
                &data,
                &values,
                &lbm_io::PlotOptions {
                    colormap: slice.colormap,
                    range: lbm_io::ColorRange::Fixed { min: image.range.0, max: image.range.1 },
                    colorbar: false,
                    ..lbm_io::PlotOptions::default()
                },
            )
            .expect("plot of the stored values");
            let mut far = 0;
            for y in 0..image.plot.height {
                for x in 0..image.plot.width {
                    let (a, b) = (plot.pixel(x, y), image.pixel(image.plot.x + x, image.plot.y + y));
                    far += usize::from((0..3).any(|k| a[k].abs_diff(b[k]) > 2));
                }
            }
            assert_eq!(far, 0, "{what}: pixels of the plot of the stored values that differ from the slice (range {lo:e} to {hi:e})");
            plotted += 1;
        }
    }
    println!("  {compared} fields of 3 slice data files of the refined wave are the values their slices draw; {plotted} plots compared, constant to rounding: {flat:?}");
    assert_eq!(compared, windows.len() * fields.len());
    assert!(plotted >= 2 * fields.len(), "{plotted} plots compared, constant to rounding: {flat:?}");
}
