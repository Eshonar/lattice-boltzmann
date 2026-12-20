//! Bodies in the compressible run with refinement (`lbm_sim::comp::pool` with `[[geometry]]`,
//! `docs/spec/amr_pool.md` 14.26): the walls on the finest level of the pool give the same
//! bits on the CPU with any number of threads and on the GPU, through steps, samples and
//! regrids; the total energy (cells and table nodes) follows the face counters exactly and the
//! mass to rounding; a regrid keeps the wall patches and the energy; a run continued from a
//! checkpoint is the run in one piece; `lbm run` takes the case; and what the walls cannot
//! take is refused.

mod common;

use std::path::{Path, PathBuf};

use lbm_geom::io::stl::write_stl_binary;
use lbm_geom::{shapes, vec3};
use lbm_io::{CheckpointStore, Config};
use lbm_kernels::comp_open::Counters;
use lbm_kernels::gpu_count;
use lbm_mesh::PatchKey;
use lbm_sim::Owner;
use lbm_sim::comp::pool::{CompPoolRun, PatchState};
use lbm_sim::comp::run_pool;
use lbm_sim::comp_wall::WallState;

use common::{fresh_dir, run_options};

fn gpu_present() -> bool {
    let present = gpu_count().is_ok_and(|n| n > 0);
    if !present {
        println!("  (no GPU: the GPU comparisons are skipped)");
    }
    present
}

/// A box of 3 x 1 x 1 m with cells of 1/16 m at level 0, free stream 60 m/s along x, far fields
/// at both x faces, y and z periodic; a sphere of radius 0.09375 m at `(x, 0.5, 0.5)` with
/// surface model `surface`; refinement down to `max_level` (a regrid every 4 steps); the integer
/// path (the user's runs; [`fp64`] makes the fp64 case). `extra` goes before `[compressible]`.
fn case_text(out: &Path, max_level: u8, x: f64, surface: &str, extra: &str) -> String {
    format!(
        r#"
[case]
name = "comp_pool_walls"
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
dx0 = 0.0625
periodic = [false, true, true]
[frame]
free_stream = [60.0, 0.0, 0.0]
[boundary.xmin]
type = "far_field"
[boundary.xmax]
type = "far_field"
[amr]
max_level = {max_level}
max_cells = 400000
regrid_interval = [4]
[storage]
format = "fx64"
frac_bits = 60
[run]
max_steps = 1000
{extra}
[compressible]
theta = 0.55
arithmetic = "int64"
[[geometry]]
file = "sphere.stl"
scale = 0.09375
rotate = [10.0, 20.0, 30.0]
translate = [{x:e}, 0.5, 0.5]
surface = "{surface}"
"#,
        out = out.display().to_string().replace('\\', "/"),
    )
}

/// The fp64 case of the integer case `text`.
fn fp64(text: &str) -> String {
    let out = text
        .replace("format = \"fx64\"\nfrac_bits = 60\n", "format = \"fp64\"\n")
        .replace("arithmetic = \"int64\"\n", "arithmetic = \"fp64\"\n");
    assert!(out.contains("format = \"fp64\"") && out.contains("arithmetic = \"fp64\""));
    out
}

/// The case in `dir` (with the sphere's surface file) and its configuration; `int` for the
/// integer path.
fn case(dir: &Path, max_level: u8, x: f64, surface: &str, extra: &str, int: bool) -> (PathBuf, Config) {
    let mesh = shapes::icosphere(vec3(0.0, 0.0, 0.0), 1.0, 4);
    write_stl_binary(&dir.join("sphere.stl"), &mesh).expect("sphere is written");
    let path = dir.join("case.toml");
    let text = case_text(&dir.join("out"), max_level, x, surface, extra);
    let text = if int { text } else { fp64(&text) };
    std::fs::write(&path, &text).expect("case is written");
    (path, Config::from_toml_str(&text).expect("valid case"))
}

fn built(config: &Config, dir: &Path, owner: Owner, threads: usize) -> CompPoolRun {
    CompPoolRun::new_in(config, owner, Some(threads), dir).expect("pool with bodies")
}

/// What crossed the faces: mass, and the energy in units of `2^-60` of a level-0 cell.
fn counted(c: &Counters) -> (f64, i128) {
    let mut m = c.absorbed.mass.value();
    let mut e = c.absorbed.energy;
    for t in &c.faces {
        m += t.mass.value();
        e += t.energy;
    }
    (m, e)
}

/// What a run gives after one step.
#[derive(Clone, Debug)]
struct Record {
    mesh: Vec<u64>,
    /// Patch states after even steps.
    states: Option<Vec<PatchState>>,
    walls: WallState,
    energy: Option<i128>,
    mass: f64,
    counted: (f64, i128),
    counters: Counters,
    /// The range record of the integer path (0 in fp64).
    range: u32,
}

fn record(pool: &mut CompPoolRun) -> Record {
    let sample = pool.sample().expect("sample");
    assert!(sample.finite, "step {}: not finite", pool.step_count());
    let states = (pool.step_count() % 2 == 0).then(|| pool.patch_states().expect("patch states"));
    let counters = pool.counters().expect("counters");
    Record {
        mesh: pool.real_patches().to_vec(),
        states,
        walls: pool.wall_state().expect("wall state").expect("bodies"),
        energy: pool.energy_units().expect("energy"),
        mass: sample.mass,
        counted: counted(&counters),
        counters,
        range: pool.range_record().expect("range record"),
    }
}

/// `steps` steps of `pool`, a regrid after every fourth (the run's own interval): a record after
/// every step (after the regrid when there is one). The regrids keep the total energy exactly
/// and the mass to rounding.
fn advance(pool: &mut CompPoolRun, config: &Config, steps: u64, out: &mut Vec<Record>) {
    for _ in 0..steps {
        pool.step().expect("step");
        if pool.step_count() % 4 == 0 {
            let before = (pool.energy_units().unwrap(), pool.sample().unwrap().mass);
            let line = pool.regrid(config, None).expect("regrid with bodies");
            println!("  {line}");
            let after = (pool.energy_units().unwrap(), pool.sample().unwrap().mass);
            assert_eq!(before.0, after.0, "step {}: the regrid changed the total energy", pool.step_count());
            assert!((after.1 - before.1).abs() < 1e-11, "step {}: the regrid changed the mass by {:e}", pool.step_count(), after.1 - before.1);
        }
        out.push(record(pool));
    }
}

fn same_walls(a: &WallState, b: &WallState) -> bool {
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    bits(&a.f) == bits(&b.f) && bits(&a.a) == bits(&b.a) && a.e == b.e
}

fn same(a: &Record, b: &Record, what: &str) {
    assert_eq!(a.mesh, b.mesh, "{what}: patches per level");
    if let (Some(x), Some(y)) = (&a.states, &b.states) {
        assert_eq!(x.len(), y.len(), "{what}: patches");
        let differ = x.iter().zip(y).filter(|(p, q)| p != q).count();
        assert_eq!(differ, 0, "{what}: {differ} patches differ");
    }
    assert!(same_walls(&a.walls, &b.walls), "{what}: table nodes differ");
    assert_eq!(a.energy, b.energy, "{what}: total energy");
    assert_eq!(a.counters, b.counters, "{what}: face counters");
    assert_eq!(a.range, b.range, "{what}: range records");
}

/// The balances of a record chain from its first record (after step 1, when every cell and
/// node has its energy): the total energy changes by `N_0` times what crossed the faces,
/// exactly; the mass to rounding. Returns the largest mass defect.
fn balances(rs: &[Record], n0: i128, what: &str) -> f64 {
    let e1 = rs[0].energy.expect("energy after a step");
    let (cm1, ce1) = rs[0].counted;
    let mut worst = 0f64;
    for (k, r) in rs.iter().enumerate() {
        let e = r.energy.expect("energy after a step");
        assert_eq!(e - e1, n0 * (r.counted.1 - ce1), "{what}: energy balance after step {}", k + 1);
        worst = worst.max(((r.mass - rs[0].mass) - (r.counted.0 - cm1)).abs());
    }
    worst
}

/// W1: walls on the finest level (1 and 2) through 8 steps and two regrids, on the integer path
/// (`wall_kernel.md` 8.10) and in fp64: the CPU with 1 and 3 threads and the GPU give the same
/// mesh and bits after every step (samples between steps rewrite the masked cells' M on the CPU,
/// not on the GPU); the totals follow the counters.
#[test]
fn walls_on_the_finest_level_agree_on_every_device_and_balance() {
    const STEPS: u64 = 8;
    let gpu = gpu_present();
    for (int, max_level, surface) in [(true, 1u8, "no_slip"), (true, 2, "wall_model"), (false, 1, "no_slip"), (false, 2, "wall_model")] {
        let arith = if int { "int64" } else { "fp64" };
        let dir = fresh_dir(&format!("comp_pool_walls_w1_{arith}_{max_level}"));
        let (_, config) = case(&dir, max_level, 1.5, surface, "", int);
        let mut owners = vec![(Owner::Cpu, 1usize), (Owner::Cpu, 3)];
        if gpu {
            owners.push((Owner::Gpu, 1));
        }
        let mut runs = Vec::new();
        for (owner, threads) in owners {
            let mut pool = built(&config, &dir, owner, threads);
            if runs.is_empty() {
                println!("{arith}, max_level {max_level}, {surface}: {}", pool.bodies_summary().expect("bodies"));
                println!("  start: real patches per level {:?}", pool.real_patches());
            }
            let mut rs = Vec::new();
            advance(&mut pool, &config, STEPS, &mut rs);
            runs.push((pool.device_name(), rs));
        }
        let (name0, r0) = &runs[0];
        assert!(r0[0].mesh.len() == usize::from(max_level) + 1, "levels down to {max_level}: {:?}", r0[0].mesh);
        let n0 = 1i128 << (3 * u32::from(max_level));
        let worst = balances(r0, n0, name0);
        for (name, rs) in &runs[1..] {
            for (k, (a, b)) in r0.iter().zip(rs).enumerate() {
                same(a, b, &format!("{name} and {name0} after step {}", k + 1));
            }
        }
        println!(
            "  {} runs ({}) give the same bits through {STEPS} steps and 2 regrids; meshes {:?} -> {:?}; energy exact, mass balance {worst:e}",
            runs.len(),
            runs.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(", "),
            r0[0].mesh,
            r0[STEPS as usize - 1].mesh
        );
        assert!(worst < 1e-10, "mass balance {worst:e}");
        if int {
            assert_eq!(r0.last().unwrap().range, 0, "inside the working range");
        }
    }
}

/// W6 (`amr_pool.md` 14.36, C-D46): a body much larger than its band (a sphere of radius
/// 0.375 m, 24 cells of level 2; at 19 cells the band's region still covers the whole inside):
/// the patches of level 2 lie in a band around its surface, the inside
/// beyond it is absent from the tree and the cells of the band's patches inside it are masked.
/// The CPU with 1 and 3 threads and the GPU give the same bits through 8 steps and two
/// regrids, the holes stay, the totals follow the counters, and a run continued from a
/// checkpoint is the run in one piece.
#[test]
fn a_large_body_leaves_its_inside_without_patches() {
    const STEPS: u64 = 8;
    let gpu = gpu_present();
    for int in [true, false] {
        let arith = if int { "int64" } else { "fp64" };
        let dir = fresh_dir(&format!("comp_pool_walls_w6_{arith}"));
        let (path, _) = case(&dir, 2, 1.5, "wall_model", "", int);
        let text = std::fs::read_to_string(&path).expect("case").replace("scale = 0.09375", "scale = 0.375")
            .replace("max_cells = 400000", "max_cells = 800000");
        std::fs::write(&path, &text).expect("case is written");
        let config = Config::from_toml_str(&text).expect("valid case");
        let mut owners = vec![(Owner::Cpu, 1usize), (Owner::Cpu, 3)];
        if gpu {
            owners.push((Owner::Gpu, 1));
        }
        let mut runs = Vec::new();
        let mut absent = Vec::new();
        for (owner, threads) in owners {
            let mut pool = built(&config, &dir, owner, threads);
            let holes = pool.absent_positions().expect("tree");
            if runs.is_empty() {
                println!("{arith}: {}", pool.bodies_summary().expect("bodies"));
                println!("  start: real patches per level {:?}, absent positions per level {holes:?}", pool.real_patches());
                assert!(holes.iter().sum::<u64>() > 0, "the inside of the sphere has absent positions");
                absent = holes.clone();
            }
            assert_eq!(holes, absent, "{}: absent positions", pool.device_name());
            let mut rs = Vec::new();
            advance(&mut pool, &config, STEPS, &mut rs);
            assert_eq!(pool.absent_positions().expect("tree"), absent, "{}: the regrids keep the holes", pool.device_name());
            runs.push((pool.device_name(), rs));
        }
        let (name0, r0) = &runs[0];
        let worst = balances(r0, 1i128 << 6, name0);
        for (name, rs) in &runs[1..] {
            for (k, (a, b)) in r0.iter().zip(rs).enumerate() {
                same(a, b, &format!("{name} and {name0} after step {}", k + 1));
            }
        }
        println!(
            "  {} runs give the same bits through {STEPS} steps and 2 regrids; meshes {:?} -> {:?}; energy exact, mass balance {worst:e}",
            runs.len(),
            r0[0].mesh,
            r0[STEPS as usize - 1].mesh
        );
        assert!(worst < 1e-10, "mass balance {worst:e}");
        if !int {
            continue;
        }
        // a checkpoint at an odd step
        let mut first = built(&config, &dir, Owner::Cpu, 3);
        advance(&mut first, &config, 5, &mut Vec::new());
        let store = CheckpointStore::new(dir.join("chk"));
        let info = first.write_checkpoint(&store, &config, false).expect("checkpoint at step 5");
        let mut resumed = built(&config, &dir, Owner::Cpu, 2);
        resumed.restore(&info.path).expect("restore");
        assert_eq!(resumed.absent_positions().expect("tree"), absent, "the restored tree keeps the holes");
        let mut got = Vec::new();
        advance(&mut resumed, &config, 3, &mut got);
        for (k, (a, b)) in r0[5..].iter().zip(&got).enumerate() {
            same(a, b, &format!("continued, step {}", k + 6));
        }
        println!("  checkpoint at step 5 continued to step 8: the same mesh and bits");
    }
}

/// W2: a run with walls continued from a checkpoint at an odd step is the run in one piece, on
/// the CPU (other threads) and on the GPU, on the integer path and in fp64.
#[test]
fn a_checkpoint_continues_with_the_walls() {
    for int in [true, false] {
        checkpoint_continues(int);
    }
}

fn checkpoint_continues(int: bool) {
    let dir = fresh_dir(if int { "comp_pool_walls_w2_int64" } else { "comp_pool_walls_w2_fp64" });
    let (_, config) = case(&dir, 1, 1.5, "wall_model", "", int);
    let mut straight = built(&config, &dir, Owner::Cpu, 2);
    let mut want = Vec::new();
    advance(&mut straight, &config, 10, &mut want);

    let mut first = built(&config, &dir, Owner::Cpu, 3);
    advance(&mut first, &config, 5, &mut Vec::new());
    let store = CheckpointStore::new(dir.join("chk"));
    let info = first.write_checkpoint(&store, &config, false).expect("checkpoint at step 5");
    let mut owners = vec![(Owner::Cpu, 1usize)];
    if gpu_present() {
        owners.push((Owner::Gpu, 1));
    }
    for (owner, threads) in owners {
        let mut resumed = built(&config, &dir, owner, threads);
        resumed.restore(&info.path).expect("restore");
        assert_eq!(resumed.step_count(), 5);
        let mut got = Vec::new();
        advance(&mut resumed, &config, 5, &mut got);
        for (k, (a, b)) in want[5..].iter().zip(&got).enumerate() {
            same(a, b, &format!("{} continued, step {}", resumed.device_name(), k + 6));
        }
        println!(
            "{}: checkpoint at step 5 continued to step 10 on the {}: the same mesh and bits",
            if int { "int64" } else { "fp64" },
            resumed.device_name()
        );
    }
}

/// W3: `lbm run` takes a refined case with bodies: the log names them, the volume files and the
/// checkpoint are written.
#[test]
fn lbm_run_takes_a_refined_case_with_bodies() {
    let dir = fresh_dir("comp_pool_walls_w3");
    let extra = "[output.vtk]\ninterval = 4\nfields = [\"density\", \"pressure\", \"level\"]\ncompress = false\n[checkpoint]\ninterval = 8";
    let text = case_text(&dir.join("out"), 1, 1.5, "no_slip", extra).replace("max_steps = 1000", "max_steps = 8");
    let (path, _) = case(&dir, 1, 1.5, "no_slip", "", true);
    std::fs::write(&path, &text).unwrap();
    let mut lines = Vec::new();
    let outcome = run_pool(&path, run_options(Owner::Cpu), &mut |l| {
        println!("{l}");
        lines.push(l)
    })
    .expect("run");
    assert_eq!((outcome.first_step, outcome.last_step), (0, 8));
    assert!(!outcome.diverged);
    assert!(lines.iter().any(|l| l.starts_with("bodies: ")), "the log names the bodies");
    let vtk = std::fs::read_dir(dir.join("out").join("vtk")).unwrap().count();
    assert_eq!(vtk, 2, "volume files at steps 4 and 8");
}

/// F-0 (`force.md`, `amr_pool.md` 14.26): the walls' plan takes the body force of the run, at the
/// start (where level ℓ_w has its own step of the force, cell `2^-ℓw`) and at the regrids while
/// the free stream changes (a force in every step); levels 1 and 2 on the integer path, the same
/// bits with one and three threads and on the GPU.
#[test]
fn bodies_take_the_body_force_at_the_start_and_through_regrids() {
    const STEPS: u64 = 12;
    let gpu = gpu_present();
    for max_level in [1u8, 2] {
        let dir = fresh_dir(&format!("comp_pool_walls_force_{max_level}"));
        let (_, base) = case(&dir, max_level, 1.5, "wall_model", "", true);
        let dt0 = base.compressible_units().expect("units").dt0;
        // 60 to 72 m/s from step 1.5 to 13.5: every step of the run has a force
        let extra = format!(
            "[[schedule]]\nkey = \"frame.free_stream\"\nstart = {:e}\nvalue = [72.0, 0.0, 0.0]\nduration = {:e}",
            1.5 * dt0,
            12.0 * dt0
        );
        let (_, config) = case(&dir, max_level, 1.5, "wall_model", &extra, true);
        let mut owners = vec![(Owner::Cpu, 1usize), (Owner::Cpu, 3)];
        if gpu {
            owners.push((Owner::Gpu, 1));
        }
        let mut runs = Vec::new();
        for (owner, threads) in owners {
            let mut pool = built(&config, &dir, owner, threads);
            let mut rs = Vec::new();
            advance(&mut pool, &config, STEPS, &mut rs);
            assert_eq!(pool.regrids(), STEPS / 4, "the regrids with a force");
            runs.push((pool.device_name(), rs));
        }
        let (name0, r0) = &runs[0];
        assert!(r0[0].mesh.len() == usize::from(max_level) + 1, "levels down to {max_level}: {:?}", r0[0].mesh);
        for (name, rs) in &runs[1..] {
            for (k, (a, b)) in r0.iter().zip(rs).enumerate() {
                same(a, b, &format!("with a force, {name} and {name0} after step {}", k + 1));
            }
        }
        assert_eq!(r0.last().unwrap().range, 0, "inside the working range");
        println!(
            "  max_level {max_level}, free stream 60 -> 72 m/s: {} runs ({}) give the same bits through {STEPS} steps and {} regrids",
            runs.len(),
            runs.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(", "),
            STEPS / 4
        );
    }
}

/// The levels of the walls and the thresholds by distance in a run (amr_pool.md 14.60, 14.61): with
/// the flow held to level 1 the finest level is that of a run whose flow asks for nothing; with
/// thresholds that grow with the distance the patches far from the body merge and those beside
/// it stay, and a length beyond the whole box gives the bits of the run without one.
#[test]
fn the_flow_s_levels_and_thresholds_leave_the_cells_at_the_walls() {
    const STEPS: u64 = 16;
    let dir = fresh_dir("comp_pool_walls_flow_levels");
    let after = |keys: &str| {
        let extra = format!("[compressible.amr]\nacoustic_threshold = 0.0\nmerge_ratio = 0.4\n{keys}");
        let (_, mut config) = case(&dir, 2, 1.5, "wall_model", &extra, true);
        // the thresholds decide, not the budget
        config.amr.max_cells = Some(4_000_000);
        let mut pool = built(&config, &dir, Owner::Cpu, 8);
        let mut rs = Vec::new();
        advance(&mut pool, &config, STEPS, &mut rs);
        let last = rs.pop().unwrap();
        println!("  {}: patches {:?}", keys.replace('\n', ", "), last.mesh);
        last
    };
    // the patches of a level whose distance from the sphere's centre lies in a range, in m
    let near = |r: &Record, level: u8, lo: f64, hi: f64| {
        let w = 0.25 / f64::from(1u32 << level);
        r.states
            .as_ref()
            .expect("an even step")
            .iter()
            .filter(|p| p.level == level)
            .filter(|p| {
                let c = PatchKey::from_morton(level, p.key).unit_box();
                // one patch of padding beyond each open face
                let x = |a: usize| 0.125 * (c.0[a] + c.1[a]) - [1.75, 0.5, 0.5][a];
                let d = (x(0).powi(2) + x(1).powi(2) + x(2).powi(2)).sqrt();
                d > lo + w && d <= hi
            })
            .count()
    };
    let quiet = after("flow_threshold = 0.5");
    let open = after("flow_threshold = 0.004");
    let held = after("flow_threshold = 0.004\nflow_max_level = 1");
    assert!(open.mesh[2] > quiet.mesh[2], "the flow asks for level 2: {:?}", open.mesh);
    assert_eq!(held.mesh[2], quiet.mesh[2], "level 2 is the walls' own");
    assert!(held.mesh[1] > quiet.mesh[1], "level 1 follows the flow");
    let far = after("flow_threshold = 0.004\nthreshold_distance = 100.0");
    same(&open, &far, "a length beyond the box");
    let grown = after("flow_threshold = 0.004\nthreshold_distance = 0.05");
    assert_eq!(near(&grown, 2, 0.0, 0.14), near(&open, 2, 0.0, 0.14), "at the body");
    assert!(near(&grown, 2, 0.3, 9.0) < near(&open, 2, 0.3, 9.0), "far from the body");
}

/// W4: refused: bodies whose refinement reaches the patches the open faces keep, and a checkpoint
/// of the case without its bodies.
#[test]
fn refusals() {
    let dir = fresh_dir("comp_pool_walls_w4");
    // the sphere next to the inflow: its refinement reaches the open boundary's patches
    let (_, config) = case(&dir, 1, 0.4, "no_slip", "", true);
    let e = CompPoolRun::new_in(&config, Owner::Cpu, Some(1), &dir).err().expect("bodies next to the open face");
    println!("near the face: {e}");
    assert!(e.to_string().contains("[[geometry]]"), "{e}");

    // a checkpoint without the bodies
    let bare = case_text(&dir.join("out"), 1, 1.5, "no_slip", "");
    let bare = &bare[..bare.find("[[geometry]]").unwrap()];
    let bare = Config::from_toml_str(bare).expect("the case without bodies");
    let mut pool = CompPoolRun::new_in(&bare, Owner::Cpu, Some(1), &dir).expect("pool without bodies");
    pool.step().unwrap();
    pool.step().unwrap();
    let info = pool.write_checkpoint(&CheckpointStore::new(dir.join("chk")), &bare, false).unwrap();
    let (_, config) = case(&dir, 1, 1.5, "no_slip", "", true);
    let mut with = built(&config, &dir, Owner::Cpu, 1);
    let e = with.restore(&info.path).expect_err("a checkpoint without the bodies");
    println!("checkpoint without the bodies: {e}");
    assert!(e.to_string().contains("table nodes"), "{e}");
}

/// E1 (`amr_pool.md` 14.34): the force on a sphere and its wall surface. The wall area of the
/// table nodes adds up to the sphere's and their area vectors to zero (a closed body); after the
/// impulsive start the force (the momentum the nodes give their walls, `wall.md` 6) is the wall
/// integral of the pressure `Σ_b −p_b A⃗_b` to 30 % (the check of its scale: the integral takes
/// the nodes' pressure, a cell from the wall, and not their momentum flux); the drag points
/// along the stream; the CPU and the GPU give the same bits; `write_surface` writes a triangle
/// per node with wall, of the node's wall area; `lbm run` writes `forces.csv` and the surface
/// series.
#[test]
fn the_force_on_a_body_and_its_wall_surface() {
    const STEPS: u64 = 12;
    let gpu = gpu_present();
    for (max_level, surface) in [(1u8, "no_slip"), (2, "wall_model")] {
        let dir = fresh_dir(&format!("comp_pool_walls_e1_{max_level}"));
        let extra = "[output.forces]\ninterval = 1\nmoment_point = [1.5, 0.5, 0.5]\nreference_area = 0.0276117\n";
        let (_, config) = case(&dir, max_level, 1.5, surface, extra, true);
        let mut owners = vec![(Owner::Cpu, 2usize)];
        if gpu {
            owners.push((Owner::Gpu, 1));
        }
        let mut forces = Vec::new();
        for (owner, threads) in owners {
            let mut pool = built(&config, &dir, owner, threads);
            // the impulsive start: the force is the pressure's (the check of the scale)
            pool.step().expect("step");
            let start = pool.forces(&config).expect("forces").expect("the case has bodies");
            let u = *pool.units();
            let pressure = |pool: &mut CompPoolRun| -> [f64; 3] {
                let mut s = [0.0; 3];
                for (g, v) in pool.wall_values().expect("wall values").expect("bodies") {
                    for k in 0..3 {
                        s[k] -= u.pressure_to_pa(v.rho * v.theta / 3.0) * g.area_vector[k];
                    }
                }
                s
            };
            let at_start = pressure(&mut pool);
            for _ in 1..STEPS {
                pool.step().expect("step");
            }
            let f = pool.forces(&config).expect("forces").expect("the case has bodies");
            let nodes = pool.wall_values().expect("wall values").expect("bodies");
            let r = 0.09375f64;
            let (mut area, mut sum_a) = (0.0, [0.0; 3]);
            let mut integral = [0.0; 3];
            for (g, v) in &nodes {
                let a = g.area_vector.iter().map(|x| x * x).sum::<f64>().sqrt();
                area += a;
                for k in 0..3 {
                    sum_a[k] += g.area_vector[k];
                    let p = u.pressure_to_pa(v.rho * v.theta / 3.0);
                    integral[k] += -p * g.area_vector[k] + v.tau_w * u.pressure_scale() * v.t_dir[k] * a;
                }
            }
            let sphere = 4.0 * std::f64::consts::PI * r * r;
            let closed = sum_a.iter().map(|x| x.abs()).fold(0.0, f64::max) / area;
            println!(
                "max_level {max_level}, {surface}, {}: {} table nodes, wall area {area:.5} m^2 (sphere {sphere:.5}), |sum A|/area {closed:.1e}",
                pool.device_name(),
                nodes.len()
            );
            println!(
                "  after step 1: force {:.2?} N, wall integral of the pressure {:.2?} N",
                start.force, at_start
            );
            println!(
                "  after step {STEPS}: force {:.3?} N, wall integral {:.3?} N; cd {:.4}, cl {:.4}, cm {:.4}; moment {:.3?}",
                f.force, integral, f.drag, f.lift, f.pitch, f.moment
            );
            assert!((area / sphere - 1.0).abs() < 0.05, "wall area {area} against {sphere}");
            assert!(closed < 1e-9, "the area vectors of a closed body add up to zero: {closed:e}");
            assert!(f.force.iter().all(|x| x.is_finite()) && f.force[0] > 0.0, "drag along the stream: {:?}", f.force);
            let ratio = start.force[0] / at_start[0];
            assert!((0.7..1.5).contains(&ratio), "after step 1: force {} against the wall integral {}", start.force[0], at_start[0]);
            // the surface file
            let path = dir.join(format!("wall_{}.vtp", pool.device_name().replace([' ', '(', ')', ','], "_")));
            let (triangles, written) = pool.write_surface(&config, &path).expect("surface").expect("bodies");
            let with_wall = nodes.iter().filter(|(g, _)| g.area_vector.iter().any(|&x| x != 0.0)).count();
            assert_eq!(triangles, with_wall, "a triangle per node with wall");
            assert_eq!(written, config.output.surface.fields, "the default fields are computed");
            let text = std::fs::read(&path).expect("surface file");
            assert!(text.starts_with(b"<?xml") || text.starts_with(b"<VTKFile"), "a VTK file");
            forces.push((pool.device_name(), f));
        }
        for (name, f) in &forces[1..] {
            let bits = |f: &lbm_sim::comp::pool::BodyForces| {
                [f.force, f.moment].concat().iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            };
            assert_eq!(bits(f), bits(&forces[0].1), "{name} and {}: the force", forces[0].0);
        }
    }
    // lbm run: forces.csv and the surface series
    let dir = fresh_dir("comp_pool_walls_e1_run");
    let extra = "[output.forces]\ninterval = 2\n[output.surface]\ninterval = 4\nfields = [\"pressure\", \"pressure_coefficient\", \"skin_friction_coefficient\", \"y_plus\", \"heat_flux\"]\ncompress = false";
    let text = case_text(&dir.join("out"), 1, 1.5, "no_slip", extra).replace("max_steps = 1000", "max_steps = 8");
    let (path, _) = case(&dir, 1, 1.5, "no_slip", "", true);
    std::fs::write(&path, &text).unwrap();
    let mut lines = Vec::new();
    run_pool(&path, run_options(Owner::Cpu), &mut |l| {
        println!("{l}");
        lines.push(l)
    })
    .expect("run");
    let csv = std::fs::read_to_string(dir.join("out").join("forces.csv")).expect("forces.csv");
    let rows: Vec<&str> = csv.lines().collect();
    assert!(rows[0].starts_with("step,time_s,force_x_n"), "header: {}", rows[0]);
    assert_eq!(rows.len(), 5, "rows at steps 2, 4, 6, 8: {csv}");
    let vtp = std::fs::read_dir(dir.join("out").join("vtk"))
        .unwrap()
        .filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().contains("_wall_"))
        .count();
    assert_eq!(vtp, 2, "surface files at steps 4 and 8");
    assert!(dir.join("out").join("comp_pool_walls_wall.pvd").exists(), "the surface series");
    assert!(lines.iter().any(|l| l.contains("heat_flux")), "the log says heat_flux is left out");

    // both intervals 0 at the start and set in the case file while the run goes on
    let dir = fresh_dir("comp_pool_walls_e1_set");
    let case_of = |forces: u64, surface: u64| {
        let extra = format!("[output.forces]\ninterval = {forces}\n[output.surface]\ninterval = {surface}\nfields = [\"pressure\"]");
        case_text(&dir.join("out"), 1, 1.5, "no_slip", &extra).replace("max_steps = 1000", "max_steps = 24")
    };
    let (path, _) = case(&dir, 1, 1.5, "no_slip", "", true);
    std::fs::write(&path, case_of(0, 0)).unwrap();
    let mut set = false;
    run_pool(&path, run_options(Owner::Cpu), &mut |l| {
        println!("{l}");
        if !set && l.starts_with("start: ") {
            std::fs::write(&path, case_of(1, 12) + "# set during the run\n").expect("the case file");
            set = true;
        }
    })
    .expect("run");
    assert!(set, "the run logs its start");
    let csv = std::fs::read_to_string(dir.join("out").join("forces.csv")).expect("forces.csv");
    assert!(csv.lines().last().is_some_and(|l| l.starts_with("24,")), "rows up to step 24: {csv}");
    assert!(dir.join("out").join("comp_pool_walls_wall.pvd").exists(), "the surface series");
}
