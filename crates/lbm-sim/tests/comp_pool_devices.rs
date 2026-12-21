//! The compressible run with refinement on several devices (`lbm_sim::comp::pool`,
//! `docs/spec/amr_pool.md` 14.32, P-D2): the GPU with the CPU, two and three CPUs, each owning
//! a share of every level, give the bits of one device through steps, samples and regrids with
//! the open boundaries (P-T1) and with bodies on the finest level (P-T2); a checkpoint of
//! several devices continues on one and the other way round (P-T3); `lbm run` takes the GPU and
//! the CPU together (P-T4). Pools of fixed size placed by Rule P at every regrid (14.39) give the
//! bits of one device while the patches fit (P-T6), lower the cell budget or hold the mesh when
//! they do not (P-T7), and their checkpoints continue on other pools (P-T8).

mod common;

use std::path::Path;
use std::sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use lbm_geom::io::stl::write_stl_binary;
use lbm_geom::{shapes, vec3};
use lbm_io::{CheckpointStore, Config};
use lbm_kernels::comp_open::Counters;
use lbm_kernels::gpu_count;
use lbm_sim::Owner;
use lbm_sim::comp::pool::{CompPoolRun, PatchState, Placing, PoolDevice};
use lbm_sim::comp::run_pool;
use lbm_sim::comp::{CompCase, CompSample};
use lbm_sim::comp_wall::WallState;

use common::{fresh_dir, run_options};

fn gpu_present() -> bool {
    let present = gpu_count().is_ok_and(|n| n > 0);
    if !present {
        println!("  (no GPU: the GPU sets are skipped)");
    }
    present
}

/// The times of the steps and the free memory of a GPU belong to the whole process: a test that
/// reads them holds this lock [`alone`], every other test [`beside`] the others.
static PROCESS: RwLock<()> = RwLock::new(());

fn beside() -> RwLockReadGuard<'static, ()> {
    PROCESS.read().unwrap_or_else(PoisonError::into_inner)
}

fn alone() -> RwLockWriteGuard<'static, ()> {
    PROCESS.write().unwrap_or_else(PoisonError::into_inner)
}

/// SplitMix64, for the shares.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// `n` shares between 0.15 and 1.
    fn shares(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| 0.15 + 0.85 * self.next()).collect()
    }
}

/// The device sets every case runs: the GPU with the CPU (when there is a GPU), two CPUs and
/// three CPUs, with random shares.
fn device_sets(rng: &mut Rng) -> Vec<(String, Vec<PoolDevice>, Vec<f64>)> {
    let mut sets = Vec::new();
    if gpu_present() {
        sets.push(("GPU + CPU".to_string(), vec![PoolDevice::Gpu(0), PoolDevice::Cpu], rng.shares(2)));
    }
    sets.push(("two CPUs".to_string(), vec![PoolDevice::Cpu; 2], rng.shares(2)));
    sets.push(("three CPUs".to_string(), vec![PoolDevice::Cpu; 3], rng.shares(3)));
    // two CPU devices bound to NUMA node 0 (14.53), which every Linux machine has
    if cfg!(target_os = "linux") {
        sets.push(("two CPUs on NUMA node 0".to_string(), vec![PoolDevice::CpuNode(0); 2], rng.shares(2)));
    }
    sets
}

// ------------------------------------------------------------------ cases

/// The wave case of `tests/comp_pool.rs` (P2 to P6) with a sponge in front of the far field (a
/// matched layer runs on one device, C-D27): a 48 x 16 x 16 box, y and z periodic, free stream
/// 100 m/s along x, an outlet whose pressure is 3000 Pa higher from the first step on; the indicator refines
/// around the wave down to level 2, a regrid every 4 steps. The integer path (`[storage]`
/// left out); [`fp64_wave`] makes the fp64 case.
fn wave_text(output: &Path, max_steps: u64, extra: &str) -> String {
    format!(
        r#"
[case]
name = "comp_wave_devices"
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
kind = "sponge"
thickness = 0.04
attenuation = 1.25
[boundary.xmax]
type = "pressure_outlet"
pressure = 0.0
[[schedule]]
key = "boundary.xmax.pressure"
start = 0.0
value = 3000.0
duration = 0.0
[amr]
max_level = 2
max_cells = 400000
regrid_interval = [4]
[run]
max_steps = {max_steps}
{extra}
[compressible]
theta = 0.55
"#,
        output.display().to_string().replace('\\', "/")
    )
}

fn fp64_wave(text: &str) -> String {
    text.replace("[run]\n", "[storage]\nformat = \"fp64\"\n[run]\n")
}

/// The sphere case of `tests/comp_pool_walls.rs`: a box of 3 x 1 x 1 m with cells of 1/16 m at
/// level 0, far fields at both x faces, y and z periodic, free stream 60 m/s along x; a sphere
/// of radius 0.09375 m at `(1.4, 0.5, 0.5)` with the wall model, refined to `max_level`, a
/// regrid every 4 steps, the integer path.
fn sphere_case(dir: &Path, max_level: u8) -> Config {
    let mesh = shapes::icosphere(vec3(0.0, 0.0, 0.0), 1.0, 4);
    write_stl_binary(&dir.join("sphere.stl"), &mesh).expect("sphere is written");
    let text = format!(
        r#"
[case]
name = "comp_pool_devices_walls"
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
[compressible]
theta = 0.55
arithmetic = "int64"
[[geometry]]
file = "sphere.stl"
scale = 0.09375
rotate = [10.0, 20.0, 30.0]
translate = [1.4, 0.5, 0.5]
surface = "wall_model"
"#,
        out = dir.join("out").display().to_string().replace('\\', "/"),
    );
    Config::from_toml_str(&text).expect("valid case")
}

// ------------------------------------------------------------------ records

/// What a run gives after one step.
#[derive(Clone, Debug)]
struct Record {
    mesh: Vec<u64>,
    /// Patch states after even steps.
    states: Option<Vec<PatchState>>,
    sample: CompSample,
    walls: Option<WallState>,
    energy: Option<i128>,
    counters: Counters,
    range: u32,
}

fn record(pool: &mut CompPoolRun) -> Record {
    let sample = pool.sample().expect("sample");
    assert!(sample.finite, "step {}: not finite", pool.step_count());
    let states = (pool.step_count() % 2 == 0).then(|| pool.patch_states().expect("patch states"));
    Record {
        mesh: pool.real_patches().to_vec(),
        states,
        sample,
        walls: pool.wall_state().expect("wall state"),
        energy: pool.energy_units().expect("energy"),
        counters: pool.counters().expect("counters"),
        range: pool.range_record().expect("range record"),
    }
}

/// `steps` steps, a regrid after every fourth (the run's own interval), a record after every
/// step (after the regrid when there is one).
fn advance(pool: &mut CompPoolRun, config: &Config, steps: u64, out: &mut Vec<Record>) {
    for _ in 0..steps {
        pool.step().expect("step");
        if pool.step_count() % 4 == 0 {
            let line = pool.regrid(config, None).expect("regrid");
            println!("    {line}");
        }
        out.push(record(pool));
    }
}

fn bits(v: f64) -> u64 {
    v.to_bits()
}

fn same_sample(a: &CompSample, b: &CompSample) -> bool {
    bits(a.mass) == bits(b.mass)
        && a.momentum.map(bits) == b.momentum.map(bits)
        && bits(a.energy) == bits(b.energy)
        && a.cells_without_energy == b.cells_without_energy
        && bits(a.theta_min) == bits(b.theta_min)
        && bits(a.theta_max) == bits(b.theta_max)
        && bits(a.mach_max) == bits(b.mach_max)
}

fn same_walls(a: &Option<WallState>, b: &Option<WallState>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            let v = |x: &[f64]| x.iter().map(|y| y.to_bits()).collect::<Vec<_>>();
            v(&a.f) == v(&b.f) && v(&a.a) == v(&b.a) && a.e == b.e
        }
        _ => false,
    }
}

fn same(a: &Record, b: &Record, what: &str) {
    assert_eq!(a.mesh, b.mesh, "{what}: patches per level");
    if let (Some(x), Some(y)) = (&a.states, &b.states) {
        assert_eq!(x.len(), y.len(), "{what}: patches");
        let differ = x.iter().zip(y).filter(|(p, q)| p != q).count();
        assert_eq!(differ, 0, "{what}: {differ} of {} patches differ", x.len());
    }
    assert!(same_sample(&a.sample, &b.sample), "{what}: samples {:?} and {:?}", a.sample, b.sample);
    assert!(same_walls(&a.walls, &b.walls), "{what}: table nodes differ");
    assert_eq!(a.energy, b.energy, "{what}: total energy");
    assert_eq!(a.counters, b.counters, "{what}: face counters");
    assert_eq!(a.range, b.range, "{what}: range records");
}

fn one_device(config: &Config, dir: &Path) -> CompPoolRun {
    CompPoolRun::new_on(config, &[PoolDevice::Cpu], None, Some(2), dir).expect("one device")
}

/// The run of `config` on every device set against one device: `steps` steps with their
/// regrids, the same record after every step.
fn against_one(config: &Config, dir: &Path, steps: u64, seed: u64, what: &str) {
    let mut one = one_device(config, dir);
    let mut want = Vec::new();
    advance(&mut one, config, steps, &mut want);
    assert!(one.regrids() >= 2, "{what}: regrids");
    println!("  {what}, one device: real patches per level {:?} after {steps} steps", one.real_patches());
    let mut rng = Rng(seed);
    for (name, devices, shares) in device_sets(&mut rng) {
        let mut run = CompPoolRun::new_on(config, &devices, Some(&shares), Some(2), dir).expect("devices");
        let mut got = Vec::new();
        advance(&mut run, config, steps, &mut got);
        for (k, (a, b)) in got.iter().zip(&want).enumerate() {
            same(a, b, &format!("{what}, {name} (shares {shares:.3?}), step {}", k + 1));
        }
        println!("  {what}, {name} (shares {shares:.3?}): {} steps, {} regrids, the bits of one device", steps, run.regrids());
    }
}

// ------------------------------------------------------------------ NUMA nodes (14.53)

/// `devices.cpu_nodes` makes one CPU device per listed node, after the GPUs of a run of both
/// devices; a node this machine does not have is refused at the start.
#[test]
fn cpu_nodes_make_one_cpu_device_per_node() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_numa");
    let text = wave_text(&dir.join("o"), 1000, "[devices]\ncpu_nodes = [0, 0]\n");
    let config = Config::from_toml_str(&text).expect("valid case");
    assert_eq!(
        PoolDevice::of(Owner::Cpu, &config),
        vec![PoolDevice::CpuNode(0); 2]
    );
    let plain = Config::from_toml_str(&wave_text(&dir.join("o"), 1000, "")).expect("valid case");
    assert_eq!(PoolDevice::of(Owner::Cpu, &plain), vec![PoolDevice::Cpu]);
    assert!(
        PoolDevice::of(Owner::Both, &config)
            .ends_with(&[PoolDevice::CpuNode(0), PoolDevice::CpuNode(0)])
    );
    let missing = CompPoolRun::new_on(&config, &[PoolDevice::CpuNode(4000)], None, Some(2), &dir);
    let error = missing
        .err()
        .expect("a node the machine does not have")
        .to_string();
    println!("{error}");
    assert!(error.contains("devices.cpu_nodes"), "{error}");
    if cfg!(target_os = "linux") {
        let mut run = CompPoolRun::new_on(
            &config,
            &PoolDevice::of(Owner::Cpu, &config),
            None,
            Some(4),
            &dir,
        )
        .expect("node 0");
        let notes = CompCase::take_notes(&mut run);
        let note = notes
            .iter()
            .find(|n| n.contains("NUMA"))
            .expect("the run tells about its nodes");
        println!("{note}");
    }
}

// ------------------------------------------------------------------ P-T1, P-T2

#[test]
fn p_t1_open_boundaries_and_regrids_on_several_devices_give_the_bits_of_one() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t1");
    let text = wave_text(&dir.join("o"), 1000, "");
    let int = Config::from_toml_str(&text).expect("valid case");
    against_one(&int, &dir, 24, 11, "wave, int64");
    let fp = Config::from_toml_str(&fp64_wave(&text)).expect("valid case");
    against_one(&fp, &dir, 12, 12, "wave, fp64");
}

#[test]
fn p_t2_bodies_on_several_devices_give_the_bits_of_one() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t2");
    for max_level in [1u8, 2] {
        let config = sphere_case(&dir, max_level);
        against_one(&config, &dir, 8, 20 + u64::from(max_level), &format!("sphere, int64, max_level {max_level}"));
    }
}

// ------------------------------------------------------------------ P-T13 (C-D72)

/// P-T13 (`amr_pool.md` 14.44, C-D72): a regrid keeps the walls' parts when the new tree gives
/// them the same cuts and slots. The sphere case on one device and on several, with the parts
/// kept and with the parts made anew at every regrid: the same bits after every step; the
/// kept runs kept them at some regrids, and the runs whose cuts moved made them anew at others.
#[test]
fn p_t13_kept_walls_give_the_bits_of_walls_made_anew() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t13");
    let config = sphere_case(&dir, 2);
    let steps = 12;
    let mut anew = one_device(&config, &dir);
    anew.set_keep_walls(false);
    let mut want = Vec::new();
    advance(&mut anew, &config, steps, &mut want);
    assert_eq!(anew.walls_kept(), 0, "the parts made anew at every regrid");
    assert!(anew.regrids() >= 2, "regrids");
    let mut kept_any = 0;
    let mut one = one_device(&config, &dir);
    let mut got = Vec::new();
    advance(&mut one, &config, steps, &mut got);
    for (k, (a, b)) in got.iter().zip(&want).enumerate() {
        same(a, b, &format!("one device, kept, step {}", k + 1));
    }
    println!("  one device: {} of {} regrids kept the walls", one.walls_kept(), one.regrids());
    kept_any += one.walls_kept();
    let mut rng = Rng(31);
    for (name, devices, shares) in device_sets(&mut rng) {
        for keep in [true, false] {
            let mut run = CompPoolRun::new_on(&config, &devices, Some(&shares), Some(2), &dir).expect("devices");
            run.set_keep_walls(keep);
            let mut got = Vec::new();
            advance(&mut run, &config, steps, &mut got);
            for (k, (a, b)) in got.iter().zip(&want).enumerate() {
                same(a, b, &format!("{name}, keep {keep}, step {}", k + 1));
            }
            println!("  {name} (shares {shares:.3?}), keep {keep}: {} of {} regrids kept the walls, the bits of one device", run.walls_kept(), run.regrids());
            if keep {
                kept_any += run.walls_kept();
            } else {
                assert_eq!(run.walls_kept(), 0, "{name}: the parts made anew");
            }
        }
    }
    assert!(kept_any > 0, "some regrid kept the walls");
}

// ------------------------------------------------------------------ P-T3

/// `config` in one piece for `steps` steps against the same run with a checkpoint after step
/// `at`, written on several devices and read on one, and written on one and read on several:
/// the same record after the last step.
fn checkpoints_move(config: &Config, dir: &Path, steps: u64, at: u64, what: &str) {
    let mut straight = one_device(config, dir);
    let mut want = Vec::new();
    advance(&mut straight, config, steps, &mut want);
    let want = want.last().expect("records").clone();
    let several: Vec<PoolDevice> = if gpu_present() {
        vec![PoolDevice::Gpu(0), PoolDevice::Cpu]
    } else {
        vec![PoolDevice::Cpu; 2]
    };
    let shares = [0.62, 0.38];
    let several_run = |cfg: &Config| CompPoolRun::new_on(cfg, &several, Some(&shares), Some(2), dir).expect("devices");
    let mut scratch = Vec::new();
    // several devices write at step `at`, one device goes on
    let mut first = several_run(config);
    advance(&mut first, config, at, &mut scratch);
    let store = CheckpointStore::new(dir.join("chk_several"));
    let info = first.write_checkpoint(&store, config, false).expect("checkpoint of several devices");
    let mut resumed = one_device(config, dir);
    resumed.restore(&info.path).expect("restore on one device");
    let mut got = Vec::new();
    advance(&mut resumed, config, steps - at, &mut got);
    same(got.last().expect("records"), &want, &format!("{what}: several devices to one at step {at}"));
    println!("  {what}: {several:?} wrote step {at}, one device went on to step {steps}: the bits of the run in one piece");
    // one device writes at step `at`, several go on
    let mut first = one_device(config, dir);
    advance(&mut first, config, at, &mut scratch);
    let store = CheckpointStore::new(dir.join("chk_one"));
    let info = first.write_checkpoint(&store, config, false).expect("checkpoint of one device");
    let mut resumed = several_run(config);
    resumed.restore(&info.path).expect("restore on several devices");
    let mut got = Vec::new();
    advance(&mut resumed, config, steps - at, &mut got);
    same(got.last().expect("records"), &want, &format!("{what}: one device to several at step {at}"));
    println!("  {what}: one device wrote step {at}, {several:?} went on to step {steps}: the bits of the run in one piece");
}

#[test]
fn p_t3_checkpoints_move_between_device_counts() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t3");
    let config = Config::from_toml_str(&wave_text(&dir.join("o"), 1000, "")).expect("valid case");
    checkpoints_move(&config, &dir, 24, 13, "wave");
}

// ------------------------------------------------------------------ F-T5, F-T6

/// The wave case with a free stream that changes in every step from step 1.5 to step 17.5
/// (`frame.free_stream` from 100 to 110 m/s): a body force in every step (`docs/spec/force.md`).
fn ramped_wave(dir: &Path) -> Config {
    let base = Config::from_toml_str(&wave_text(&dir.join("o"), 1000, "")).expect("valid case");
    let dt0 = base.compressible_units().expect("units").dt0;
    let extra = format!(
        "[[schedule]]
key = \"frame.free_stream\"
start = {:e}
value = [110.0, 0.0, 0.0]
duration = {:e}",
        1.5 * dt0,
        16.0 * dt0
    );
    Config::from_toml_str(&wave_text(&dir.join("o"), 1000, &extra)).expect("valid case")
}

/// F-T6 (`docs/spec/force.md` 7): a body force in every step on several devices gives the bits
/// of one device through the regrids; F-T5: a checkpoint in the middle of the ramp moves
/// between device counts and the run goes on with the bits of the run in one piece.
#[test]
fn p_t5_a_body_force_on_several_devices_and_through_checkpoints() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t5");
    let config = ramped_wave(&dir);
    against_one(&config, &dir, 12, 31, "wave with a ramp of the free stream, int64");
    checkpoints_move(&config, &dir, 14, 7, "wave with a ramp of the free stream");
}

// ------------------------------------------------------------------ P-T4

#[test]
fn p_t4_lbm_run_takes_the_gpu_and_the_cpu_together() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t4");
    let output = dir.join("out");
    let path = dir.join("case.toml");
    let extra = "[output.vtk]\ninterval = 12\nfields = [\"density\", \"pressure\", \"level\"]\ncompress = false\n[checkpoint]\ninterval = 12";
    std::fs::write(&path, wave_text(&output, 24, extra)).unwrap();
    let mut lines = Vec::new();
    let outcome = run_pool(&path, run_options(Owner::Both), &mut |l| {
        println!("{l}");
        lines.push(l)
    })
    .expect("run");
    assert_eq!((outcome.first_step, outcome.last_step), (0, 24));
    assert!(!outcome.diverged);
    assert!(lines.iter().any(|l| l.starts_with("regrid ")), "the log has the regrids");
    if gpu_present() {
        assert!(
            lines.iter().any(|l| l.contains("devices: GPU") && l.contains("CPU")),
            "the log has the devices' shares"
        );
    }
    let vtk: Vec<_> = std::fs::read_dir(output.join("vtk")).unwrap().map(|e| e.unwrap().path()).collect();
    assert_eq!(vtk.len(), 2, "volume files at steps 12 and 24: {vtk:?}");
    // the run of both devices continued from its checkpoint of step 24
    std::fs::write(&path, wave_text(&output, 36, extra)).unwrap();
    let outcome = run_pool(&path, run_options(Owner::Both), &mut |l| println!("{l}")).expect("continued run");
    assert_eq!((outcome.first_step, outcome.last_step), (24, 36));
}

/// A matched layer runs on one device (C-D27): several are refused with a reason.
#[test]
fn a_matched_layer_on_several_devices_is_refused() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_pml");
    let text = wave_text(&dir.join("o"), 1000, "").replace("kind = \"sponge\"\nthickness = 0.04\nattenuation = 1.25", "kind = \"pml\"\nthickness = 0.04\nattenuation = 0.6");
    let config = Config::from_toml_str(&text).expect("valid case");
    let e = CompPoolRun::new_on(&config, &[PoolDevice::Cpu; 2], Some(&[0.5, 0.5]), Some(1), &dir).err().expect("refused");
    assert!(e.to_string().contains("C-D27"), "{e}");
    CompPoolRun::new_on(&config, &[PoolDevice::Cpu], None, Some(1), &dir).expect("one device takes it");
}

// ------------------------------------------------------------------ P-T6 to P-T8 (amr_pool.md 14.39)

/// The cell budget of the cases, in patches.
const BUDGET_PATCHES: u64 = 400_000 / 64;

/// Device sets with pools of fixed size (`amr_pool.md` 14.39): speeds and data slots. Together
/// the pools hold the cell budget beside the copies between the devices, so the regrids decide
/// as on one device; each of the small pools holds less than the old and the new patches of a
/// regrid, so the placement goes by the slots and rehearses the regrids there (C-D51, C-D52).
fn pool_sets() -> Vec<(String, Vec<PoolDevice>, Vec<f64>, Vec<u64>)> {
    let b = BUDGET_PATCHES;
    let mut sets = Vec::new();
    if gpu_present() {
        sets.push(("GPU + CPU".to_string(), vec![PoolDevice::Gpu(0), PoolDevice::Cpu], vec![1.0, 1.0], vec![b, b]));
    }
    // the faster device is short of slots: the finest levels fill it, the rest goes to the other
    sets.push(("two CPUs".to_string(), vec![PoolDevice::Cpu; 2], vec![3.0, 1.0], vec![b / 4, 2 * b]));
    sets.push(("three CPUs".to_string(), vec![PoolDevice::Cpu; 3], vec![1.0, 2.0, 3.0], vec![b / 2, b / 2, 2 * b]));
    sets
}

/// One step of `run` (with its regrid) and the checks of pools of `slots` slots: they keep
/// their size and hold every patch the devices have a slot for.
fn pool_step(run: &mut CompPoolRun, config: &Config, slots: &[u64], out: &mut Vec<Record>, most: &mut [u64], what: &str) {
    advance(run, config, 1, out);
    assert_eq!(run.pool_slots(), slots, "{what}: the pools keep their size");
    for (d, held) in run.held_patches().into_iter().enumerate() {
        assert!(held <= slots[d], "{what}: device {d} holds {held} patches in {} slots", slots[d]);
        most[d] = most[d].max(held);
    }
}

/// The run of `config` on every set of fixed pools against one device: the same record after
/// every step, through regrids that move the cuts.
fn pools_against_one(config: &Config, dir: &Path, steps: u64, what: &str) {
    let mut one = one_device(config, dir);
    let mut want = Vec::new();
    advance(&mut one, config, steps, &mut want);
    assert!(one.regrids() >= 2, "{what}: regrids");
    println!("  {what}, one device: real patches per level {:?} after {steps} steps", one.real_patches());
    let mut recuts = 0;
    for (name, devices, speeds, slots) in pool_sets() {
        let placing = Placing::Given {
            speeds: &speeds,
            slots: &slots,
        };
        let mut run = CompPoolRun::new_placed(config, &devices, placing, Some(2), dir).expect("devices");
        let mut got = Vec::new();
        let mut most = vec![0u64; devices.len()];
        for k in 0..steps as usize {
            let at = format!("{what}, {name} (speeds {speeds:?}, pools {slots:?}), step {}", k + 1);
            pool_step(&mut run, config, &slots, &mut got, &mut most, &at);
            same(&got[k], &want[k], &at);
        }
        assert_eq!(run.back_offs(), (0, 0), "{what}, {name}: the patches fit the pools");
        recuts += run.recuts();
        println!(
            "  {what}, {name} (speeds {speeds:?}, pools {slots:?}): {steps} steps, {} regrids of which {} moved the cuts, at most {most:?} patches held, owned now {:?}: the bits of one device",
            run.regrids(),
            run.recuts(),
            run.owned_patches()
        );
    }
    assert!(recuts > 0, "{what}: no regrid moved the cuts");
}

/// P-T6: pools of fixed size, filled by Rule P at every regrid, give the bits of one device
/// with the open boundaries and with bodies.
#[test]
fn p_t6_pools_of_fixed_size_give_the_bits_of_one_device() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t6");
    let wave = Config::from_toml_str(&wave_text(&dir.join("o"), 1000, "")).expect("valid case");
    pools_against_one(&wave, &dir, 24, "wave, int64");
    let sphere = sphere_case(&dir, 2);
    pools_against_one(&sphere, &dir, 12, "sphere, int64, max_level 2");
}

/// P-T7: pools that do not hold what the indicator asks for (C-D50, C-D52). The pools never
/// grow and the run goes on. Pools of the first grid leave the search no budget for a
/// refinement: the mesh stays. Larger ones have the budget for it but not the slots a device
/// needs at once in the regrid: the regrid lowers its cell budget until the patches fit (the
/// mesh a regrid keeps after the last lowering is in the unit test
/// `a_regrid_that_fits_no_placement_holds_the_mesh`).
#[test]
fn p_t7_pools_too_small_lower_the_budget_or_hold_the_mesh() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t7");
    let config = Config::from_toml_str(&wave_text(&dir.join("o"), 1000, "")).expect("valid case");
    let devices = vec![PoolDevice::Cpu; 2];
    for (what, slots, short) in [
        ("pools of the first grid", vec![200u64, 200], false),
        ("pools without the slots of a regrid", vec![500u64, 500], true),
        ("pools of one refinement", vec![650u64, 650], true),
    ] {
        let placing = Placing::Given {
            speeds: &[1.0, 1.0],
            slots: &slots,
        };
        let mut run = CompPoolRun::new_placed(&config, &devices, placing, Some(2), &dir).expect("devices");
        let first = run.real_patches().to_vec();
        let mut records = Vec::new();
        let mut most = vec![0u64; devices.len()];
        for k in 0..24 {
            pool_step(&mut run, &config, &slots, &mut records, &mut most, &format!("{what} {slots:?}, step {}", k + 1));
        }
        let (lowered, held) = run.back_offs();
        println!(
            "  {what} {slots:?}: 24 steps, {} regrids, the budget lowered in {lowered}, the mesh held in {held}; real patches per level {first:?} -> {:?}, at most {most:?} patches held",
            run.regrids(),
            run.real_patches()
        );
        assert_eq!(run.regrids(), 6, "{what}: regrids");
        if short {
            assert!(lowered > 0, "{what}: no regrid lowered its budget");
        } else {
            assert_eq!((lowered, held), (0, 0), "{what}: the budget of the pools leaves no refinement to place");
            assert_eq!(run.real_patches(), first, "{what}: the mesh changed");
        }
    }
}

/// P-T8: a checkpoint written on pools of fixed size continues on one device and on other
/// pools with the bits of the run in one piece (C-D42, C-D51: the patches are placed anew).
#[test]
fn p_t8_a_checkpoint_of_fixed_pools_continues_on_other_pools() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t8");
    let config = Config::from_toml_str(&wave_text(&dir.join("o"), 1000, "")).expect("valid case");
    let (steps, at) = (24u64, 13u64);
    let mut straight = one_device(&config, &dir);
    let mut want = Vec::new();
    advance(&mut straight, &config, steps, &mut want);
    let want = want.last().expect("records").clone();
    let b = BUDGET_PATCHES;
    let devices = vec![PoolDevice::Cpu; 2];
    let pools = |speeds: &[f64], slots: &[u64]| {
        CompPoolRun::new_placed(&config, &devices, Placing::Given { speeds, slots }, Some(2), &dir).expect("devices")
    };
    let mut scratch = Vec::new();
    let mut first = pools(&[3.0, 1.0], &[b / 4, 2 * b]);
    advance(&mut first, &config, at, &mut scratch);
    assert_eq!(first.back_offs(), (0, 0), "the patches fit the pools");
    let store = CheckpointStore::new(dir.join("chk_pools"));
    let info = first.write_checkpoint(&store, &config, false).expect("checkpoint of fixed pools");
    drop(first);
    // one device goes on
    let mut resumed = one_device(&config, &dir);
    resumed.restore(&info.path).expect("restore on one device");
    let mut got = Vec::new();
    advance(&mut resumed, &config, steps - at, &mut got);
    same(got.last().expect("records"), &want, "fixed pools to one device");
    // other pools go on
    let slots = [b, b];
    let mut resumed = pools(&[1.0, 2.0], &slots);
    resumed.restore(&info.path).expect("restore on other pools");
    assert_eq!(resumed.pool_slots(), &slots, "the pools keep their size through a restore");
    let mut got = Vec::new();
    advance(&mut resumed, &config, steps - at, &mut got);
    same(got.last().expect("records"), &want, "fixed pools to other pools");
    assert_eq!(resumed.back_offs(), (0, 0), "the patches fit the other pools");
    println!("  two CPUs on pools [{}, {}] wrote step {at}; one device and pools {slots:?} went on to step {steps}: the bits of the run in one piece", b / 4, 2 * b);
}

// ------------------------------------------------------------------ P-T9 (amr_pool.md 14.39, C-D55)

/// The patches of two checkpoints whose section `name` differs, per level and role, as a
/// line for a message (empty when every patch agrees). `per` values per patch.
fn differing(patches: &[u64], per: usize, a: &[u64], b: &[u64]) -> String {
    let n = patches.len() / 3;
    let mut by: std::collections::BTreeMap<(u64, u64), (u64, u64)> = std::collections::BTreeMap::new();
    for k in 0..n {
        let e = by.entry((patches[3 * k], patches[3 * k + 2])).or_default();
        e.1 += 1;
        if a[k * per..(k + 1) * per] != b[k * per..(k + 1) * per] {
            e.0 += 1;
        }
    }
    by.iter()
        .filter(|(_, v)| v.0 > 0)
        .map(|(k, v)| format!("level {} role {}: {} of {}", k.0, k.1, v.0, v.1))
        .collect::<Vec<_>>()
        .join("; ")
}

/// The checkpoint files `one` (one device) and `several` hold the same patch list and the
/// same values of every patch of it (real, ghost and covered), and the same table nodes.
fn same_files(one: &Path, several: &Path, what: &str) {
    use lbm_io::CheckpointReader;
    let mut a = CheckpointReader::open(one).expect("the file of one device");
    let mut b = CheckpointReader::open(several).expect("the file of several devices");
    let pa: Vec<u64> = a.read_vec("pool/patches").expect("patches");
    let pb: Vec<u64> = b.read_vec("pool/patches").expect("patches");
    assert!(pa == pb, "{what}: the patch lists differ");
    let fa: Vec<u64> = a.read_vec("pool/f").expect("f");
    let fb: Vec<u64> = b.read_vec("pool/f").expect("f");
    let d = differing(&pa, 27 * 64, &fa, &fb);
    assert!(d.is_empty(), "{what}: F differs: {d}");
    let bits = |v: Vec<f64>| v.into_iter().map(f64::to_bits).collect::<Vec<u64>>();
    let xa = bits(a.read_vec("pool/a").expect("a"));
    let xb = bits(b.read_vec("pool/a").expect("a"));
    let d = differing(&pa, 64, &xa, &xb);
    assert!(d.is_empty(), "{what}: A differs: {d}");
    let ea: Vec<i64> = a.read_vec("pool/e").expect("e");
    let eb: Vec<i64> = b.read_vec("pool/e").expect("e");
    let d = differing(&pa, 64, &ea.iter().map(|&v| v as u64).collect::<Vec<_>>(), &eb.iter().map(|&v| v as u64).collect::<Vec<_>>());
    assert!(d.is_empty(), "{what}: E differs: {d}");
    let ra: Vec<u32> = a.read_vec("pool/r").expect("r");
    let rb: Vec<u32> = b.read_vec("pool/r").expect("r");
    let d = differing(&pa, 64, &ra.iter().map(|&v| u64::from(v)).collect::<Vec<_>>(), &rb.iter().map(|&v| u64::from(v)).collect::<Vec<_>>());
    assert!(d.is_empty(), "{what}: the energy remainders differ: {d}");
    assert_eq!(a.has_section("pool/wall/f"), b.has_section("pool/wall/f"), "{what}: table nodes");
    if a.has_section("pool/wall/f") {
        for name in ["pool/wall/f", "pool/wall/a"] {
            let wa = bits(a.read_vec(name).expect("table nodes"));
            let wb = bits(b.read_vec(name).expect("table nodes"));
            assert!(wa == wb, "{what}: `{name}` differs");
        }
        let wa: Vec<i64> = a.read_vec("pool/wall/e").expect("table nodes");
        let wb: Vec<i64> = b.read_vec("pool/wall/e").expect("table nodes");
        assert!(wa == wb, "{what}: `pool/wall/e` differs");
    }
}

/// The compressed row sections of the checkpoint files `one` and `several` are the same bytes.
fn same_packed(one: &Path, several: &Path, what: &str) {
    use lbm_io::CheckpointReader;
    let a = CheckpointReader::open(one).expect("the file of one device");
    let b = CheckpointReader::open(several).expect("the file of several devices");
    for name in ["pool/f.pack", "pool/a.pack", "pool/e.pack", "pool/r.pack"] {
        let (x, y) = (a.section(name).expect("packed section"), b.section(name).expect("packed section"));
        assert_eq!((x.bytes, x.crc32), (y.bytes, y.crc32), "{what}: `{name}` differs");
    }
}

/// `steps` steps of `config` on one device and on `devices`, a checkpoint of both after every
/// step: the same files.
fn files_against_one(config: &Config, dir: &Path, devices: &[PoolDevice], shares: &[f64], steps: u64, what: &str) {
    let mut one = one_device(config, dir);
    let mut several = CompPoolRun::new_on(config, devices, Some(shares), Some(2), dir).expect("devices");
    let mut scratch = Vec::new();
    for step in 1..=steps {
        advance(&mut one, config, 1, &mut scratch);
        advance(&mut several, config, 1, &mut scratch);
        // the rows of every patch, raw (content version 1), so that the ghosts are compared too
        let a = one.write_checkpoint_v1(&CheckpointStore::new(dir.join("one")), config).expect("checkpoint of one device");
        let b = several.write_checkpoint_v1(&CheckpointStore::new(dir.join("several")), config).expect("checkpoint of several devices");
        same_files(&a.path, &b.path, &format!("{what}, step {step}"));
        // and the files the run writes (no ghost rows, compressed, amr_pool.md 14.54): the
        // same coded rows
        let a = one.write_checkpoint(&CheckpointStore::new(dir.join("one_packed")), config, false).expect("checkpoint of one device");
        let b = several.write_checkpoint(&CheckpointStore::new(dir.join("several_packed")), config, false).expect("checkpoint of several devices");
        same_packed(&a.path, &b.path, &format!("{what}, step {step}"));
    }
    println!(
        "  {what}: {steps} checkpoints of {} devices (shares {shares:.3?}, {} regrids, {} moved the cuts) hold what those of one device hold",
        devices.len(),
        several.regrids(),
        several.recuts()
    );
}

/// P-T9: the checkpoint several devices write holds, for every patch of the list, the values
/// one device holds, after odd steps too (C-D55: at parity 1 a device keeps values of its
/// cells in its copies of other devices' patches, and the owners take them before the file is
/// written), through regrids that move the cuts, with open boundaries and with bodies.
#[test]
fn p_t9_the_files_of_several_devices_are_those_of_one_at_every_step() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t9");
    let wave = Config::from_toml_str(&wave_text(&dir.join("o"), 1000, "")).expect("valid case");
    files_against_one(&wave, &dir, &[PoolDevice::Cpu; 2], &[0.62, 0.38], 14, "wave, two CPUs");
    if gpu_present() {
        files_against_one(&wave, &dir, &[PoolDevice::Gpu(0), PoolDevice::Cpu], &[0.62, 0.38], 10, "wave, GPU + CPU");
    }
    let sphere = sphere_case(&dir, 1);
    let mut rng = Rng(21);
    for (name, devices, shares) in device_sets(&mut rng) {
        files_against_one(&sphere, &dir, &devices, &shares, 6, &format!("sphere, {name}"));
    }
}

// ------------------------------------------------------------------ P-T10: load movement

/// The lanes every device set of P-T10 runs: `(home, buffer, slots, moved)`, the patches of
/// device `home` computed in a buffer of `slots` slots on device `buffer`, all that may move,
/// a few of them, or as many as the rule of C-D62 asks for.
const LANES: [(usize, usize, u64, Option<u64>); 4] = [
    (0, 1, 4096, Some(u64::MAX)),
    (1, 0, 96, Some(u64::MAX)),
    (0, 1, 64, Some(24)),
    (1, 0, 512, None),
];

/// As [`advance`], with the step times read before every regrid as `lbm run` reads them.
/// Adds the patches the lane moved in a window of every level in every step to `moved`.
fn advance_lane(pool: &mut CompPoolRun, config: &Config, steps: u64, out: &mut Vec<Record>, moved: &mut u64) {
    for _ in 0..steps {
        *moved += pool.transit_levels().expect("a lane").iter().map(|v| v[0]).sum::<u64>();
        pool.step().expect("step");
        if pool.step_count() % 4 == 0 {
            if let Some(line) = pool.step_times() {
                println!("    {line}");
            }
            let line = pool.regrid(config, None).expect("regrid");
            println!("    {line}");
        }
        out.push(record(pool));
    }
}

/// P-T10 (`amr_pool.md` 14.40): the run of `config` with a lane of load movement on every
/// device set against one device, the same record after every step through the regrids.
/// Returns the patches moved, summed over the windows' plans of all steps and runs, and those of
/// the first plans below the finest level (`docs/spec/load_queue.md` Q-D7).
fn lanes_against_one(config: &Config, dir: &Path, steps: u64, seed: u64, what: &str) -> [u64; 2] {
    let mut one = one_device(config, dir);
    let mut want = Vec::new();
    advance(&mut one, config, steps, &mut want);
    println!("  {what}, one device: real patches per level {:?} after {steps} steps", one.real_patches());
    let mut rng = Rng(seed);
    let mut all = [0u64; 2];
    for (name, devices, shares) in device_sets(&mut rng) {
        for (home, buffer, slots, at_most) in LANES {
            let mut run = CompPoolRun::new_on(config, &devices, Some(&shares), Some(2), dir).expect("devices");
            let line = run.set_transit(home, buffer, slots, at_most).expect("lane").expect("a lane");
            println!("    {line}");
            all[1] += run.transit_levels().expect("a lane").iter().rev().skip(1).map(|v| v[0]).sum::<u64>();
            let (mut got, mut moved) = (Vec::new(), 0u64);
            advance_lane(&mut run, config, steps, &mut got, &mut moved);
            for (k, (a, b)) in got.iter().zip(&want).enumerate() {
                same(a, b, &format!("{what}, {name} (shares {shares:.3?}), lane {home} to {buffer} of {slots} slots, step {}", k + 1));
            }
            println!(
                "  {what}, {name} (shares {shares:.3?}), lane {home} to {buffer} of {slots} slots (at most {at_most:?}): {moved} patches moved in the plans of {steps} steps, the bits of one device"
            );
            all[0] += moved;
        }
    }
    all
}

#[test]
fn p_t10_load_movement_gives_the_bits_of_one_device() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t10");
    let text = wave_text(&dir.join("o"), 1000, "");
    let int = Config::from_toml_str(&text).expect("valid case");
    let mut moved = [0u64; 2];
    let mut add = |v: [u64; 2]| {
        moved[0] += v[0];
        moved[1] += v[1];
    };
    add(lanes_against_one(&int, &dir, 16, 41, "wave, int64, load movement"));
    let fp = Config::from_toml_str(&fp64_wave(&text)).expect("valid case");
    add(lanes_against_one(&fp, &dir, 8, 42, "wave, fp64, load movement"));
    // a body force in every step: the two steps of a window take the forces of their steps
    add(lanes_against_one(&ramped_wave(&dir), &dir, 12, 43, "wave with a ramp of the free stream, load movement"));
    // bodies: the patches at the walls stay at home
    add(lanes_against_one(&sphere_case(&dir, 2), &dir, 8, 44, "sphere, int64, load movement"));
    println!("  {} patches moved, {} below the finest level in the first plans", moved[0], moved[1]);
    assert!(moved[0] > 0, "no patch moved in any run");
    assert!(moved[1] > 0, "no patch below the finest level moved in any run");
}

/// The homes and the buffers of P-T20, the slots of a buffer and the patches that move.
type Ends = (&'static [usize], &'static [usize], u64, Option<u64>);

/// P-T20 (`docs/spec/load_queue.md` Q-D26, Q-D27): load movement with several buffers for one
/// home, with several homes into the buffers of one device, and with two of each, all that may
/// move and as many as the rule asks for, through regrids: the bits of one device.
#[test]
fn p_t20_several_homes_and_buffers_give_the_bits_of_one_device() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t20");
    let wave = Config::from_toml_str(&wave_text(&dir.join("o"), 1000, "")).expect("valid case");
    // (the regrid after step 12 of the wave asks for more than four pools of fixed size find room
    // for, which lowers the budget: C-D52)
    let cases = [("wave", wave, 11u64), ("sphere", sphere_case(&dir, 2), 8)];
    let ends: [Ends; 4] = [
        (&[1], &[0, 2], 96, Some(u64::MAX)),
        (&[1, 2], &[0], 128, Some(u64::MAX)),
        (&[1, 3], &[0, 2], 96, None),
        (&[1, 2, 3], &[0], 256, None),
    ];
    let mut rng = Rng(20);
    let mut all = [0u64; 4];
    for (what, config, steps) in cases {
        let mut one = one_device(&config, &dir);
        let mut want = Vec::new();
        advance(&mut one, &config, steps, &mut want);
        for ((homes, buffers, slots, at_most), all) in ends.into_iter().zip(&mut all) {
            let nd = homes.iter().chain(buffers).max().expect("ends") + 1;
            let mut devices = vec![PoolDevice::Cpu; nd];
            if gpu_present() {
                devices[0] = PoolDevice::Gpu(0);
            }
            // by the rule: fast devices with small pools wait for slow ones with large pools
            let of = |fast: f64, slow: f64| -> Vec<f64> { (0..nd).map(|d| if buffers.contains(&d) { fast } else { slow }).collect() };
            let (shares, slots_of) = match at_most {
                Some(_) => (rng.shares(nd), None),
                None => (of(6.0, 1.0), Some(of(0.5, 2.0).iter().map(|x| (x * BUDGET_PATCHES as f64) as u64).collect::<Vec<_>>())),
            };
            let placing = match &slots_of {
                Some(slots) => Placing::Given { speeds: &shares, slots },
                None => Placing::Shares(&shares),
            };
            let mut run = CompPoolRun::new_placed(&config, &devices, placing, Some(2), &dir).expect("devices");
            let line = run.set_transits(homes, buffers, slots, at_most).expect("lanes").expect("lanes");
            println!("    {line}");
            assert_eq!(line.matches("are computed on").count(), homes.len(), "a line for every home");
            let (mut got, mut moved) = (Vec::new(), 0u64);
            advance_lane(&mut run, &config, steps, &mut got, &mut moved);
            for (k, (a, b)) in got.iter().zip(&want).enumerate() {
                same(a, b, &format!("{what} (shares {shares:.3?}), homes {homes:?}, buffers {buffers:?}, step {}", k + 1));
            }
            // (with pools too small for the patches the mesh is another one, C-D52)
            assert_eq!(run.back_offs(), (0, 0), "{what}, homes {homes:?}, buffers {buffers:?}: the patches fit the pools");
            println!("  {what} (shares {shares:.3?}), homes {homes:?}, buffers {buffers:?} of {slots} slots (at most {at_most:?}): {moved} patches moved in the plans of {steps} steps, the bits of one device");
            *all += moved;
        }
    }
    // (a small sphere on four devices has no patch away from the walls and the cuts)
    assert!(all.iter().all(|&m| m > 0), "no patch moved with some of the ends: {all:?}");
}

/// P-T11: a checkpoint written with a lane continues without one and the other way round,
/// with the bits of the run in one piece.
#[test]
fn p_t11_checkpoints_with_load_movement() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t11");
    let config = ramped_wave(&dir);
    let (steps, at) = (14u64, 7u64);
    let mut straight = one_device(&config, &dir);
    let mut want = Vec::new();
    advance(&mut straight, &config, steps, &mut want);
    let want = want.last().expect("records").clone();
    let several: Vec<PoolDevice> = if gpu_present() {
        vec![PoolDevice::Gpu(0), PoolDevice::Cpu]
    } else {
        vec![PoolDevice::Cpu; 2]
    };
    let shares = [0.62, 0.38];
    let lane_run = || {
        let mut run = CompPoolRun::new_on(&config, &several, Some(&shares), Some(2), &dir).expect("devices");
        run.set_transit(1, 0, 256, Some(u64::MAX)).expect("lane");
        run
    };
    let mut moved = 0u64;
    // the lane writes at step `at`, one device goes on
    let mut first = lane_run();
    advance_lane(&mut first, &config, at, &mut Vec::new(), &mut moved);
    let store = CheckpointStore::new(dir.join("chk_lane"));
    let info = first.write_checkpoint(&store, &config, false).expect("checkpoint with a lane");
    let mut resumed = one_device(&config, &dir);
    resumed.restore(&info.path).expect("restore on one device");
    let mut got = Vec::new();
    advance(&mut resumed, &config, steps - at, &mut got);
    same(got.last().expect("records"), &want, "a lane to one device");
    // one device writes at step `at`, the lane goes on
    let mut first = one_device(&config, &dir);
    advance(&mut first, &config, at, &mut Vec::new());
    let store = CheckpointStore::new(dir.join("chk_one_lane"));
    let info = first.write_checkpoint(&store, &config, false).expect("checkpoint of one device");
    let mut resumed = lane_run();
    resumed.restore(&info.path).expect("restore with a lane");
    let mut got = Vec::new();
    advance_lane(&mut resumed, &config, steps - at, &mut got, &mut moved);
    same(got.last().expect("records"), &want, "one device to a lane");
    println!("  checkpoints with load movement: {moved} patches moved in the plans, the bits of the run in one piece");
    assert!(moved > 0, "no patch moved");
}

/// P-T12 (`amr_pool.md` 14.40.4): pools of fixed size whose faster device is short of slots, as
/// in a run that fills the memory. The slower device holds what does not fit there, and the
/// lane moves as many of its patches of the finest level as the rule asks for (C-D62: by the
/// speeds first, then by the windows timed before every regrid). The bits of one device.
#[test]
fn p_t12_the_rule_of_load_movement_on_pools_of_fixed_size() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t12");
    let config = Config::from_toml_str(&wave_text(&dir.join("o"), 1000, "")).expect("valid case");
    let steps = 24u64;
    let mut one = one_device(&config, &dir);
    let mut want = Vec::new();
    advance(&mut one, &config, steps, &mut want);
    let b = BUDGET_PATCHES;
    let mut sets = vec![("two CPUs".to_string(), vec![PoolDevice::Cpu; 2])];
    if gpu_present() {
        sets.push(("GPU + CPU".to_string(), vec![PoolDevice::Gpu(0), PoolDevice::Cpu]));
    }
    for (name, devices) in sets {
        let (speeds, slots) = ([6.0, 1.0], [b / 4, 2 * b]);
        let placing = Placing::Given {
            speeds: &speeds,
            slots: &slots,
        };
        let mut run = CompPoolRun::new_placed(&config, &devices, placing, Some(2), &dir).expect("devices");
        let line = run.set_transit(1, 0, 256, None).expect("lane").expect("a lane");
        println!("    {line}");
        let (mut got, mut moved) = (Vec::new(), 0u64);
        advance_lane(&mut run, &config, steps, &mut got, &mut moved);
        for (k, (a, b)) in got.iter().zip(&want).enumerate() {
            same(a, b, &format!("{name}, the rule of load movement, step {}", k + 1));
        }
        println!("  {name} (speeds {speeds:?}, pools {slots:?}): {moved} patches moved in the plans of {steps} steps, owned now {:?}: the bits of one device", run.owned_patches());
        assert!(moved > 0, "{name}: the rule moved no patch");
    }
}

// ==================== side rows: begin (amr_pool.md 14.50, C-D81)
/// P-T16 (C-D81): pools of fixed size whose slower device, the home of the lane, has few free
/// slots, as in a run whose regrids fill the pools. With the free slots alone the lane moves
/// fewer patches than it is asked for (C-D64); with host memory outside the pool for the rows
/// that wait it moves more, through regrids: the memory leaves before every regrid and is
/// taken anew after it. The bits of one device either way; two CPUs, and the CPU's patches
/// through a buffer on the GPU.
#[test]
fn p_t16_rows_that_wait_outside_the_pool() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t16");
    let config = Config::from_toml_str(&wave_text(&dir.join("o"), 1000, "")).expect("valid case");
    let steps = 24u64;
    let mut one = one_device(&config, &dir);
    let mut want = Vec::new();
    advance(&mut one, &config, steps, &mut want);
    println!("  one device: real patches per level {:?} after {steps} steps", one.real_patches());
    let b = BUDGET_PATCHES;
    // the home's pool: the patches it comes to hold, old and new of a regrid at once, and
    // few slots more
    let home_slots: u64 = std::env::var("P_T16_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(HOME_SLOTS_T16);
    let buffer_slots: u64 = std::env::var("P_T16_BUFFER").ok().and_then(|v| v.parse().ok()).unwrap_or(BUFFER_SLOTS_T16);
    let mut sets = vec![("two CPUs".to_string(), vec![PoolDevice::Cpu; 2])];
    if gpu_present() {
        sets.push(("GPU + CPU".to_string(), vec![PoolDevice::Gpu(0), PoolDevice::Cpu]));
        // P_T16_GPU_ONLY: the set with the GPU alone (a short check of the GPU's end)
        if std::env::var_os("P_T16_GPU_ONLY").is_some() {
            sets.remove(0);
        }
    }
    for (name, devices) in sets {
        let mut moved_by = [0u64; 2];
        for (mode, side) in [None, Some(u64::MAX)].into_iter().enumerate() {
            let (speeds, slots) = ([6.0, 1.0], [b / 4, home_slots]);
            let placing = Placing::Given {
                speeds: &speeds,
                slots: &slots,
            };
            let mut run = CompPoolRun::new_placed(&config, &devices, placing, Some(2), &dir).expect("devices");
            // every patch that may move is asked for, whatever the windows' times say
            run.set_transit(1, 0, buffer_slots, Some(u64::MAX)).expect("lane").expect("a lane");
            let line = run.set_transit_side(side).expect("lane").expect("a lane");
            println!("    {line}");
            let (mut got, mut moved, mut outside, mut most) = (Vec::new(), 0u64, 0u64, 0u64);
            for k in 0..steps {
                let [kept, held, bytes] = run.transit_side().expect("a lane");
                assert_eq!(bytes, lbm_pool::transit::SideRows::bytes_of(lbm_pool::transit::TransitRows::default(), kept, held), "{name}, step {}: the memory of the side rows", k + 1);
                outside += kept + held;
                most = most.max(bytes);
                advance_lane(&mut run, &config, 1, &mut got, &mut moved);
            }
            for (k, (a, b)) in got.iter().zip(&want).enumerate() {
                same(a, b, &format!("{name}, side rows {side:?}, step {}", k + 1));
            }
            assert_eq!(run.back_offs(), (0, 0), "{name}: the patches fit the pools");
            println!(
                "  {name} (pools {slots:?}), side rows {side:?}: {moved} patches moved in the plans of {steps} steps, {outside} rows waited outside the pool (at most {most} bytes), owned now {:?}: the bits of one device",
                run.owned_patches()
            );
            match side {
                None => assert_eq!(outside, 0, "{name}: rows outside the pool without bytes for them"),
                Some(_) => assert!(outside > 0, "{name}: no row waited outside the pool"),
            }
            moved_by[mode] = moved;
        }
        assert!(moved_by[0] > 0 && moved_by[1] > moved_by[0], "{name}: {moved_by:?} patches moved without and with rows outside the pool");
    }
}

/// Slots of the home's pool in P-T16.
const HOME_SLOTS_T16: u64 = 6500;
/// Slots of the buffer in P-T16: the fewer, the more chunks a window has and the more results
/// wait for the chunks after theirs.
const BUFFER_SLOTS_T16: u64 = 128;
// ==================== side rows: end

// ==================== own exchange peers: begin (amr_pool.md 14.45, C-D75)
/// P-T14 (C-D75): devices whose walls have no rows for each other pass no message at the
/// walls' exchange and do not wait for each other there, and the run is the one of one device.
/// A fast device with a small pool takes the levels above 0 with every table node of the
/// sphere and the other device level 0 (the layout of a GPU short of memory beside the CPU),
/// through regrids; two CPUs, and the GPU with the CPU.
#[test]
fn p_t14_devices_without_wall_rows_for_each_other_give_the_bits_of_one_device() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t14");
    let config = sphere_case(&dir, 2);
    let steps = 12usize;
    let mut one = one_device(&config, &dir);
    let mut want = Vec::new();
    advance(&mut one, &config, steps as u64, &mut want);
    assert!(one.regrids() >= 2, "regrids");
    println!("  one device: real patches per level {:?} after {steps} steps", one.real_patches());
    let mut sets = vec![("two CPUs".to_string(), vec![PoolDevice::Cpu; 2])];
    if gpu_present() {
        sets.push(("GPU + CPU".to_string(), vec![PoolDevice::Gpu(0), PoolDevice::Cpu]));
    }
    let slots_0: u64 = std::env::var("P_T14_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(4000);
    for (name, devices) in sets {
        let (speeds, slots) = ([50.0, 1.0], [slots_0, 2 * BUDGET_PATCHES]);
        let placing = Placing::Given {
            speeds: &speeds,
            slots: &slots,
        };
        let mut run = CompPoolRun::new_placed(&config, &devices, placing, Some(2), &dir).expect("devices");
        println!("  {name}: {}", run.devices_summary());
        println!("  {name}: {}", run.bodies_summary().unwrap_or_default());
        let mut got = Vec::new();
        let mut quiet = 0;
        for k in 0..steps {
            // the devices that wait for each other at the walls' exchange of this step
            if run.hook_peers().iter().flatten().all(|&b| !b) {
                quiet += 1;
            }
            advance(&mut run, &config, 1, &mut got);
            same(&got[k], &want[k], &format!("{name}, step {}", k + 1));
        }
        println!(
            "  {name} (speeds {speeds:?}, pools {slots:?}): {steps} steps with {} regrids, {quiet} of them without wall rows between the devices, owned now {:?}: the bits of one device",
            run.regrids(),
            run.owned_patches()
        );
        assert_eq!(quiet, steps, "{name}: a step in which the devices have wall rows for each other");
        assert_eq!(run.back_offs(), (0, 0), "{name}: the patches fit the pools");
    }
}
// ==================== own exchange peers: end

// ==================== fine levels by the pools: begin (amr_pool.md 14.48, C-D77)
/// P-T15 (C-D77): with `devices.fine_levels = "pools"` every patch above level 0 is on the
/// faster device while its pool holds them, whatever the speeds say of the work, through
/// regrids: no cut goes through these levels, the walls have no rows between the devices
/// (C-D75), and the run is the one of one device. By the speeds alone the same devices share
/// the levels above 0. The faster device first and last in the list; two CPUs, and the GPU
/// with the CPU.
#[test]
fn p_t15_by_the_pools_the_levels_above_0_stay_on_one_device_and_give_its_bits() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t15");
    let mut config = sphere_case(&dir, 2);
    let steps = 12usize;
    let mut one = one_device(&config, &dir);
    let mut want = Vec::new();
    advance(&mut one, &config, steps as u64, &mut want);
    assert!(one.regrids() >= 2, "regrids");
    let fine_all: u64 = one.owned_above_level_0()[0];
    println!("  one device: real patches per level {:?} after {steps} steps, {fine_all} patches above level 0", one.real_patches());
    let slots = [2 * BUDGET_PATCHES, 2 * BUDGET_PATCHES];
    let mut sets = vec![
        ("two CPUs, the first the faster".to_string(), vec![PoolDevice::Cpu; 2], [3.0, 2.0]),
        ("two CPUs, the last the faster".to_string(), vec![PoolDevice::Cpu; 2], [2.0, 3.0]),
    ];
    if gpu_present() {
        sets.push(("GPU + CPU".to_string(), vec![PoolDevice::Gpu(0), PoolDevice::Cpu], [3.0, 2.0]));
    }
    for (name, devices, speeds) in sets {
        let fast = usize::from(speeds[1] > speeds[0]);
        // by the speeds the slower device takes patches above level 0 too
        config.devices.fine_levels = lbm_io::config::FineLevels::Speed;
        let by_speed = CompPoolRun::new_placed(&config, &devices, Placing::Given { speeds: &speeds, slots: &slots }, Some(2), &dir).expect("devices");
        let shared = by_speed.owned_above_level_0();
        assert!(shared[1 - fast] > 0, "{name}: by the speeds the slower device has patches above level 0 ({shared:?})");
        drop(by_speed);
        config.devices.fine_levels = lbm_io::config::FineLevels::Pools;
        let mut run = CompPoolRun::new_placed(&config, &devices, Placing::Given { speeds: &speeds, slots: &slots }, Some(2), &dir).expect("devices");
        println!("  {name}: {}", run.devices_summary());
        let mut got = Vec::new();
        for k in 0..steps {
            let fine = run.owned_above_level_0();
            assert_eq!(fine[1 - fast], 0, "{name}, before step {}: the slower device owns patches above level 0 ({fine:?})", k + 1);
            assert!(run.hook_peers().iter().flatten().all(|&b| !b), "{name}, before step {}: wall rows between the devices", k + 1);
            advance(&mut run, &config, 1, &mut got);
            same(&got[k], &want[k], &format!("{name}, step {}", k + 1));
        }
        let fine = run.owned_above_level_0();
        println!(
            "  {name} (speeds {speeds:?}): by the speeds {shared:?} patches above level 0, by the pools {fine:?} after {steps} steps with {} regrids, owned {:?}: the bits of one device",
            run.regrids(),
            run.owned_patches()
        );
        assert_eq!(fine[fast], fine_all, "{name}: every patch above level 0 on the faster device");
        assert_eq!(run.back_offs(), (0, 0), "{name}: the patches fit the pools");
    }
    config.devices.fine_levels = lbm_io::config::FineLevels::Speed;
}
// ==================== fine levels by the pools: end

// ==================== speeds from the steps: begin (amr_pool.md 14.55, C-D87)
/// P-T17 (`amr_pool.md` 14.55, C-D87): two CPU devices placed by measured speeds whose speeds
/// follow the steps at every difference (`devices.balance.tolerance = 0`). The speeds leave
/// those of the box, the regrid after it places the patches again, and every step has the
/// bits of one device.
#[test]
fn p_t17_speeds_that_follow_the_steps_give_the_bits_of_one_device() {
    let _alone = alone();
    let dir = fresh_dir("comp_pool_devices_t17");
    let mut config = sphere_case(&dir, 2);
    config.devices.balance.enabled = true;
    config.devices.balance.tolerance = 0.0;
    let mut one = one_device(&config, &dir);
    let mut want = Vec::new();
    advance(&mut one, &config, 12, &mut want);
    assert!(one.regrids() >= 2, "regrids");

    let devices = [PoolDevice::Cpu, PoolDevice::Cpu];
    let mut run = CompPoolRun::new_on(&config, &devices, None, Some(2), &dir).expect("two devices");
    let on_the_box = run.speeds().to_vec();
    let mut got = Vec::new();
    let mut followed = 0;
    for _ in 0..3 {
        // three steps, the times of the steps, the fourth step with its regrid
        advance(&mut run, &config, 3, &mut got);
        let line = run.step_times().expect("the steps were timed");
        println!("    {line}");
        if line.contains("speeds from the steps") {
            followed += 1;
        }
        advance(&mut run, &config, 1, &mut got);
    }
    assert!(followed > 0, "the speeds followed the steps");
    assert_ne!(run.speeds(), &on_the_box[..], "the speeds are no longer those of the box");
    for (k, (a, b)) in got.iter().zip(&want).enumerate() {
        same(a, b, &format!("speeds from the steps, step {}", k + 1));
    }
    println!("  speeds from the steps: on the box {on_the_box:.3?}, now {:.3?}; 12 steps with the bits of one device", run.speeds());

    // switched off, the speeds stay those of the box
    config.devices.balance.enabled = false;
    let mut run = CompPoolRun::new_on(&config, &devices, None, Some(2), &dir).expect("two devices");
    let on_the_box = run.speeds().to_vec();
    let mut got = Vec::new();
    advance(&mut run, &config, 3, &mut got);
    let line = run.step_times().expect("the steps were timed");
    assert!(!line.contains("speeds from the steps"), "{line}");
    assert_eq!(run.speeds(), &on_the_box[..]);
}
// ==================== speeds from the steps: end

// ==================== every level by itself: begin (amr_pool.md 14.56, C-D88)
/// P-T18 (`amr_pool.md` 14.56, C-D88): with `devices.fine_levels = "levels"` every level is
/// split by itself, so a patch and the patch that covers it lie on different devices between
/// the cuts of two levels; every step has the bits of one device on every device set.
#[test]
fn p_t18_every_level_by_itself_gives_the_bits_of_one_device() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t18");
    let mut config = sphere_case(&dir, 2);
    config.devices.fine_levels = lbm_io::config::FineLevels::Levels;
    against_one(&config, &dir, 12, 0x18, "every level by itself");
}
// ==================== every level by itself: end

// ==================== the levels of the walls first: begin (amr_pool.md 14.63, C-D95)
/// What the devices own per level, `[device][level]`, in a run of [`walls_first_against_one`].
struct OwnedByLevel {
    /// With the levels of the walls first, at the start and after the last step.
    start: Vec<Vec<u64>>,
    end: Vec<Vec<u64>>,
    /// By the pools alone on the same pools, at the start.
    by_pools: Vec<Vec<u64>>,
}

/// The sphere with the flow held to level 1 on two devices with `devices.fine_levels =
/// "walls_first"` against one device: the faster device, with a pool of `slots_0` slots, takes
/// the levels above 1 before level 1.
fn walls_first_against_one(
    config: &mut Config,
    dir: &Path,
    want: &[Record],
    name: &str,
    devices: &[PoolDevice],
    fast: usize,
    slots_0: u64,
) -> OwnedByLevel {
    let steps = want.len();
    let mut speeds = [1.0, 1.0];
    speeds[fast] = 50.0;
    let mut slots = [2 * BUDGET_PATCHES, 2 * BUDGET_PATCHES];
    slots[fast] = slots_0;
    let what = format!("{name}, the faster device with {slots_0} slots");
    let placed = |config: &Config| {
        let placing = Placing::Given {
            speeds: &speeds,
            slots: &slots,
        };
        CompPoolRun::new_placed(config, devices, placing, Some(2), dir).expect("devices")
    };
    config.devices.fine_levels = lbm_io::config::FineLevels::Pools;
    let by_pools = placed(config).owned_by_level();
    config.devices.fine_levels = lbm_io::config::FineLevels::WallsFirst;
    let mut run = placed(config);
    config.devices.fine_levels = lbm_io::config::FineLevels::Speed;
    println!("  {what}: {}", run.devices_summary());
    let start = run.owned_by_level();
    let mut got = Vec::new();
    for k in 0..steps {
        advance(&mut run, config, 1, &mut got);
        same(&got[k], &want[k], &format!("{what}, step {}", k + 1));
    }
    let end = run.owned_by_level();
    println!(
        "  {what}: {steps} steps with {} regrids of which {} moved the cuts; owned per level at the start {start:?}, now {end:?}, \
         by the pools alone at the start {by_pools:?}: the bits of one device",
        run.regrids(),
        run.recuts(),
    );
    assert_eq!(run.back_offs(), (0, 0), "{what}: the patches fit the pools");
    OwnedByLevel { start, end, by_pools }
}

/// P-T21 (`amr_pool.md` 14.63, C-D95): with `devices.fine_levels = "walls_first"` and the flow
/// held to level 1 the faster device takes the levels of the walls before level 1, through
/// regrids, and the run is the one of one device. With the walls on level 2 and on levels 2 and
/// 3. A pool that holds the levels of the walls: the slower device owns none of their patches,
/// and with the walls on level 2 it owns patches of level 1 (the cut of the flow goes through
/// that level). A pool that does not hold the levels of the walls: the cut goes through them
/// and the faster device owns no patch of level 1, where by the pools alone it owns some. The
/// faster device first and last in the list; two CPUs, and the GPU with the CPU.
#[test]
fn p_t21_the_levels_of_the_walls_first_give_the_bits_of_one_device() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t21");
    // the pools of the faster device: one that holds the levels of the walls, one that does not
    let pools = |key: &str, default: [u64; 2]| -> [u64; 2] {
        let given = std::env::var(key).unwrap_or_default();
        let given: Vec<u64> = given.split(',').filter_map(|x| x.parse().ok()).collect();
        if given.len() == 2 { [given[0], given[1]] } else { default }
    };
    let cases = [(2u8, 12usize, pools("P_T21_SLOTS_2", [2200, 1500])), (3, 8, pools("P_T21_SLOTS_3", [6200, 3000]))];
    for (max_level, steps, slots) in cases {
        let mut config = sphere_case(&dir, max_level);
        config.compressible.as_mut().expect("a compressible case").amr.flow_max_level = Some(1);
        let mut one = one_device(&config, &dir);
        let mut want = Vec::new();
        advance(&mut one, &config, steps as u64, &mut want);
        assert!(one.regrids() >= 2, "max_level {max_level}: regrids");
        println!(
            "  max_level {max_level}, one device: real patches per level {:?}, patches per level {:?} after {steps} steps",
            one.real_patches(),
            one.owned_by_level()[0]
        );
        let mut sets = vec![
            ("two CPUs, the first the faster".to_string(), vec![PoolDevice::Cpu; 2], 0usize),
            ("two CPUs, the last the faster".to_string(), vec![PoolDevice::Cpu; 2], 1),
        ];
        if gpu_present() {
            sets.push(("GPU + CPU".to_string(), vec![PoolDevice::Gpu(0), PoolDevice::Cpu], 0));
        }
        for (name, devices, fast) in sets {
            let name = format!("max_level {max_level}, {name}");
            let slow = 1 - fast;
            // the levels of the walls fit the faster device
            let o = walls_first_against_one(&mut config, &dir, &want, &name, &devices, fast, slots[0]);
            assert!(o.end[slow][2..].iter().all(|&n| n == 0), "{name}: the slower device owns patches of the levels of the walls");
            assert!(max_level > 2 || o.end[slow][1] > 0, "{name}: the faster device holds all of level 1");
            // they do not fit: the cut goes through them and level 1 is on the slower device
            let o = walls_first_against_one(&mut config, &dir, &want, &name, &devices, fast, slots[1]);
            assert!(o.end[slow][2..].iter().any(|&n| n > 0), "{name}: the faster device holds the levels of the walls");
            assert_eq!((o.start[fast][1], o.end[fast][1]), (0, 0), "{name}: the faster device owns patches of level 1");
            assert!(o.by_pools[fast][1] > 0, "{name}: by the pools alone the faster device owns no patch of level 1 either");
        }
    }
}
// ==================== the levels of the walls first: end

// ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
/// P-T22 (`amr_pool.md` 14.64, C-D96): with `devices.fine_levels = "walls_first"` and the flow
/// refined to the walls' level (no level above the flow's) the wall region of the finest level
/// is placed apart from the rest of it: the faster device takes it first, and the run is the
/// one of one device, through regrids. A pool of the faster device that holds the region and
/// half of the rest of the levels above 0: the slower device owns no patch of the region; one
/// that holds half of the region: the slower device owns some, and on the finest level the
/// faster one owns patches of the region alone. (How many the faster one owns then is the
/// rounds' matter, C-D52: with copies of more slots than its pool they leave it none, also by
/// the pools alone, an open finding of 14.64.) The faster device first and last in the list
/// (the region at the start and at the end of the curve); two CPUs, and the GPU with the CPU.
#[test]
fn p_t22_the_wall_region_first_gives_the_bits_of_one_device() {
    let _beside = beside();
    let dir = fresh_dir("comp_pool_devices_t22");
    let max_level = 2u8;
    let steps = 12usize;
    let mut config = sphere_case(&dir, max_level);
    config.compressible.as_mut().expect("a compressible case").amr.flow_max_level = Some(max_level);
    let mut one = one_device(&config, &dir);
    let mut want = Vec::new();
    advance(&mut one, &config, steps as u64, &mut want);
    assert!(one.regrids() >= 2, "regrids");
    let fine: u64 = one.owned_by_level()[0][1..].iter().sum();
    let mut sets = vec![
        ("two CPUs, the first the faster".to_string(), vec![PoolDevice::Cpu; 2], 0usize),
        ("two CPUs, the last the faster".to_string(), vec![PoolDevice::Cpu; 2], 1),
    ];
    if gpu_present() {
        sets.push(("GPU + CPU".to_string(), vec![PoolDevice::Gpu(0), PoolDevice::Cpu], 0));
    }
    for (name, devices, fast) in sets {
        let slow = 1 - fast;
        // the size of the region, from a run whose faster pool holds everything
        let mut speeds = [1.0, 1.0];
        speeds[fast] = 50.0;
        let region = {
            let placing = Placing::Given {
                speeds: &speeds,
                slots: &[2 * BUDGET_PATCHES, 2 * BUDGET_PATCHES],
            };
            config.devices.fine_levels = lbm_io::config::FineLevels::WallsFirst;
            let run = CompPoolRun::new_placed(&config, &devices, placing, Some(2), &dir).expect("devices");
            config.devices.fine_levels = lbm_io::config::FineLevels::Speed;
            run.owned_of_own_set().expect("an own set").1
        };
        assert!(region > 0 && region < fine, "{name}: a region of {region} of {fine} patches above level 0");
        for (what, slots_0) in [("the region and more", (region + fine) / 2), ("half of the region", region / 2)] {
            let what = format!("{name}, a faster pool for {what} ({slots_0} slots)");
            let mut slots = [2 * BUDGET_PATCHES, 2 * BUDGET_PATCHES];
            slots[fast] = slots_0;
            let placed = |config: &Config| {
                let placing = Placing::Given {
                    speeds: &speeds,
                    slots: &slots,
                };
                CompPoolRun::new_placed(config, &devices, placing, Some(2), &dir).expect("devices")
            };
            config.devices.fine_levels = lbm_io::config::FineLevels::Pools;
            let by_pools = placed(&config).owned_by_level();
            config.devices.fine_levels = lbm_io::config::FineLevels::WallsFirst;
            let mut run = placed(&config);
            config.devices.fine_levels = lbm_io::config::FineLevels::Speed;
            println!("  {what}: {}", run.devices_summary());
            let (start, _) = run.owned_of_own_set().expect("an own set");
            let at_start = run.owned_by_level();
            let mut got = Vec::new();
            for k in 0..steps {
                advance(&mut run, &config, 1, &mut got);
                same(&got[k], &want[k], &format!("{what}, step {}", k + 1));
            }
            let (end, _) = run.owned_of_own_set().expect("an own set");
            println!(
                "  {what}: {steps} steps with {} regrids of which {} moved the cuts; the region of {region} patches owned \
                 {start:?} at the start, {end:?} now; owned per level {:?}, by the pools alone at the start {by_pools:?}: \
                 the bits of one device",
                run.regrids(),
                run.recuts(),
                run.owned_by_level()
            );
            // the region first: of the finest level the faster device owns patches of the rest only
            // when the slower one owns no patch of the region
            let lw = usize::from(max_level);
            for (when, own, by_level) in [("start", &start, &at_start), ("end", &end, &run.owned_by_level())] {
                let rest_fast = by_level[fast][lw] - own[fast];
                assert!(
                    own[slow] == 0 || rest_fast == 0,
                    "{what}, {when}: the faster device owns {rest_fast} patches of the rest, the slower {} of the region",
                    own[slow]
                );
            }
            if slots_0 > region {
                assert_eq!((start[slow], end[slow]), (0, 0), "{what}: the slower device owns patches of the region");
            } else {
                assert!(start[slow] > 0 && end[slow] > 0, "{what}: the faster device holds the whole region");
            }
        }
    }
}
// ==================== own set of a level: end

// ==================== start benchmark: begin (docs/spec/load_queue.md, Q-D10)
/// P-T19 (`docs/spec/load_queue.md` Q-D10): a GPU whose memory ends before its time does, with
/// the CPU as the home of a lane of load movement. The run measures the speeds and the ways of
/// the buffer when it starts and prints them in the form of the case file; a run with that
/// text in its case file measures nothing, and refuses a list of the wrong length. Both have
/// the bits of one device at every step.
#[test]
fn p_t19_the_start_benchmark_and_its_values_in_the_case_file() {
    let _alone = alone();
    if !gpu_present() {
        println!("  no GPU: skipped");
        return;
    }
    let dir = fresh_dir("comp_pool_devices_t19");
    // a GPU pool of a part of the patches
    let gb = std::env::var("P_T19_GB").unwrap_or_else(|_| "0.06".into());
    let memory = format!("[devices.balance]\nenabled = false\ngpu_memory_gb = {gb}\nhost_memory_gb = 8.0\n");
    let text = wave_text(&dir.join("o"), 1000, "") + &memory;
    let config = Config::from_toml_str(&text).expect("valid case");
    let steps = 12u64;
    let mut one = one_device(&config, &dir);
    let mut want = Vec::new();
    advance(&mut one, &config, steps, &mut want);
    let devices = [PoolDevice::Gpu(0), PoolDevice::Cpu];
    let mut run = CompPoolRun::new_on(&config, &devices, None, Some(4), &dir).expect("measured");
    let notes = run.take_notes().join("\n");
    println!("{notes}");
    assert!(notes.contains("transit buffer on a box of"), "no benchmark of the buffer");
    let at = notes.find("[devices.benchmark]").expect("the values in the form of the case file");
    let values: String = notes[at..].lines().take(13).map(|l| format!("{l}\n")).collect();
    let check = |run: &mut CompPoolRun, what: &str| {
        let (mut got, mut moved) = (Vec::new(), 0u64);
        advance_lane(run, &config, steps, &mut got, &mut moved);
        for (k, (a, b)) in got.iter().zip(&want).enumerate() {
            same(a, b, &format!("{what}, step {}", k + 1));
        }
        println!("  {what}: {moved} patches moved in the plans of {steps} steps, the bits of one device");
        moved
    };
    assert!(check(&mut run, "measured at the start") > 0, "no patch moved");
    drop(run);
    for key in ["buffer_start", "buffer_start_one_step", "beside_buffer", "beside_buffer_one_step", "fill_ghosts", "restrict"] {
        assert!(values.contains(&format!("\n{key} = ")), "{key} was not measured:\n{values}");
    }
    let given = Config::from_toml_str(&(text.clone() + &values)).expect("the printed values are a valid section");
    let mut run = CompPoolRun::new_on(&given, &devices, None, Some(4), &dir).expect("given");
    let notes = run.take_notes().join("\n");
    assert!(!notes.contains("transit buffer on a box of") && !notes.contains("speeds on a box of one level"), "measured again:\n{notes}");
    assert!(notes.contains(&values), "other values than those given:\n{notes}");
    assert!(check(&mut run, "given in the case file") > 0, "no patch moved");
    drop(run);
    let short = text + "[devices.benchmark]\nenabled = false\nspeeds = [50.0]\n";
    let short = Config::from_toml_str(&short).expect("valid");
    let error = CompPoolRun::new_on(&short, &devices, None, Some(4), &dir).err().expect("one speed for two devices").to_string();
    assert!(error.contains("devices.benchmark.speeds has 1 values for the 2 devices"), "{error}");
}
// ==================== start benchmark: end
