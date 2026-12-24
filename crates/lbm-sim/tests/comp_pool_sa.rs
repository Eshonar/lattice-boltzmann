//! The Spalart-Allmaras model in the compressible run with refinement (`lbm_sim::comp::pool`
//! with `[turbulence] model = "sa"`, `docs/spec/turbulence.md` 9.8): the run starts with `nu~`
//! at its free stream in every cell and table node; the CPU with any number of threads and
//! the GPU give the same bits through steps and regrids, the totals follow the face counters
//! (S1); the wall distance the devices hold is that of the cell centres from the bodies and
//! their copies beyond periodic faces, at the start and after every regrid (S2); several
//! devices give the bits of one (S3); a run continued from a checkpoint at an odd step is the
//! run in one piece (S4); a checkpoint written without the model starts the model at its free
//! stream on the flow of the file, and a run without the model reads a file written with it
//! (S5); `lbm run` takes the case, writes `nu_tilde` and the model's eddy viscosity and turns
//! the model on from a checkpoint without it (S6); and what the model cannot take is refused
//! (S7).
//!
//! `LBM_SA_MODEL=sa-ddes` runs every test with the DDES of the aligned shielding instead
//! (turbulence.md 3.2): the shielding reads the wall distance of the cell's own patch only, so
//! the bits must not depend on the device a patch is on or on its moves (S1, S3, S8).
//!
//! `LBM_SA_MODEL=sst` runs every test with the k-omega SST model (turbulence.md 14): what the
//! tests call `nu~` is then its `k`, and `omega` and `S F2` of the cells and of the table nodes
//! are compared beside it. `LBM_SA_MODEL=sst-ddes` runs them with that model as a DDES (14.7):
//! as with `sa-ddes` the shielding reads the cell's own patch only.
//!
//! `LBM_SA_COLUMNS=1` runs every test with the wall columns (`turbulence.wall_columns`,
//! `docs/spec/wall_column.md`): one solver for all devices, so the bits must not depend on the
//! devices either. Without it the tests that end in `with_wall_columns` run S1, S3, S4 and S8
//! with them; with it those are the tests above them, in the same folders, and return at once.
//! The body of the cases with the columns is a plate ([`PLATE`]): no column stands on the small
//! sphere, whose wall turns within their reach (`docs/spec/wall_column.md` 3.8).

mod common;

use std::path::{Path, PathBuf};

use lbm_core::PATCH_CELLS;
use lbm_geom::io::stl::write_stl_binary;
use lbm_geom::{shapes, vec3};
use lbm_io::{CheckpointStore, Config};
use lbm_kernels::comp_open::Counters;
use lbm_kernels::gpu_count;
use lbm_mesh::PatchKey;
use lbm_sim::Owner;
use lbm_sim::comp::pool::{CompPoolRun, PatchState, PoolDevice};
use lbm_sim::comp::run_pool;
use lbm_sim::comp_wall::WallState;

use common::{fresh_dir, run_options};

/// Cell of level 0, m.
const DX0: f64 = 0.0625;
/// Radius of the sphere, m.
const RADIUS: f64 = 0.09375;
/// Centre of the sphere, m: off the middle of the periodic y axis, so that the cells near the
/// upper y face are nearer to its copy beyond that face than to the sphere itself.
const CENTRE: [f64; 3] = [1.4, 0.35, 0.5];
/// Periods of the periodic axes y and z, m.
const PERIOD: f64 = 1.0;

/// The body of the cases with the wall columns: a plate through the periodic z axis, this long
/// and this thick (m), turned by [`PLATE_TURN`] degrees about z, its middle at [`PLATE_AT`]. No
/// column stands where the wall turns by a third of a radian within nine cells
/// (`docs/spec/wall_column.md` 3.8: the sphere of 3 or 6 cells), nor nearer to a sharp end than
/// eight cells (3.7): on the two long faces of the plate, 24 cells of level 1 and 48 of level
/// 2, the columns stand on the 8 and 32 cells in the middle.
const PLATE: [f64; 2] = [0.75, 0.125];
const PLATE_TURN: f64 = 6.0;
const PLATE_AT: [f64; 2] = [1.4, 0.5];
/// Period along z of the cases with the plate, m.
const PLATE_SPAN: f64 = 0.25;

/// The model's name in the case files: `sa`, or `LBM_SA_MODEL` (`sa`, `sa-ddes`, `sst` or
/// `sst-ddes`).
fn model() -> String {
    let m = std::env::var("LBM_SA_MODEL").unwrap_or_else(|_| "sa".into());
    assert!(["sa", "sa-ddes", "sst", "sst-ddes"].contains(&m.as_str()), "LBM_SA_MODEL=sa|sa-ddes|sst|sst-ddes, not {m}");
    m
}

/// Whether the model of the tests is the k-omega SST model, with or without the shielding.
fn sst() -> bool {
    model().starts_with("sst")
}

/// Whether the cases have the wall columns: `LBM_SA_COLUMNS=1`.
fn columns() -> bool {
    std::env::var("LBM_SA_COLUMNS").is_ok_and(|v| v == "1")
}

/// Whether a test that ends in `with_wall_columns` has a run of its own: with
/// `LBM_SA_COLUMNS=1` the test above it is the same run in the same folder.
fn columns_apart() -> bool {
    if columns() {
        println!("  (LBM_SA_COLUMNS=1: the test above this one is the same run)");
    }
    !columns()
}

fn gpu_present() -> bool {
    let present = gpu_count().is_ok_and(|n| n > 0);
    if !present {
        println!("  (no GPU: the GPU comparisons are skipped)");
    }
    present
}

/// A box of 3 x 1 x 1 m with cells of 1/16 m at level 0, free stream 60 m/s along x, far fields
/// at both x faces, y and z periodic; a sphere of radius [`RADIUS`] at [`CENTRE`] with the wall
/// model; refinement down to `max_level` (a regrid every 4 steps); the integer path. With `sa`
/// the Spalart-Allmaras model. `extra` goes before `[compressible]`. With the wall columns the
/// body is the plate ([`case_text_on`]).
fn case_text(out: &Path, max_level: u8, sa: bool, wall_columns: bool, extra: &str) -> String {
    case_text_on(out, max_level, sa, wall_columns, wall_columns, extra)
}

/// [`case_text`] with the sphere, or with the plate ([`PLATE`]) in a box of [`PLATE_SPAN`] along
/// z (`plate`).
fn case_text_on(out: &Path, max_level: u8, sa: bool, wall_columns: bool, plate: bool, extra: &str) -> String {
    let body = if plate {
        format!(
            "file = \"plate.stl\"\nscale = 1.0\nrotate = [0.0, 0.0, {PLATE_TURN:e}]\ntranslate = [{:e}, {:e}, {:e}]",
            PLATE_AT[0],
            PLATE_AT[1],
            0.5 * PLATE_SPAN
        )
    } else {
        format!(
            "file = \"sphere.stl\"\nscale = {RADIUS:e}\nrotate = [10.0, 20.0, 30.0]\ntranslate = [{:e}, {:e}, {:e}]",
            CENTRE[0], CENTRE[1], CENTRE[2]
        )
    };
    format!(
        r#"
[case]
name = "comp_pool_sa"
output_dir = "{out}"
[reference]
length = 0.2
velocity = 60.0
sound_speed = 340.0
[fluid]
viscosity = 0.02
[domain]
min = [0.0, 0.0, 0.0]
max = [3.0, 1.0, {span:e}]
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
{turbulence}{extra}
[compressible]
theta = 0.55
arithmetic = "int64"
[[geometry]]
{body}
surface = "wall_model"
"#,
        out = out.display().to_string().replace('\\', "/"),
        span = if plate { PLATE_SPAN } else { PERIOD },
        turbulence = if sa {
            let columns = if wall_columns { "wall_columns = true\n" } else { "" };
            format!("[turbulence]\nmodel = \"{}\"\n{columns}", model())
        } else {
            String::new()
        },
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
fn case(dir: &Path, max_level: u8, sa: bool, extra: &str, int: bool) -> (PathBuf, Config) {
    case_with(dir, max_level, sa, columns(), extra, int)
}

/// [`case`] with or without the wall columns.
fn case_with(dir: &Path, max_level: u8, sa: bool, wall_columns: bool, extra: &str, int: bool) -> (PathBuf, Config) {
    case_on(dir, max_level, sa, wall_columns, wall_columns, extra, int)
}

/// [`case_with`] with the sphere or with the plate ([`case_text_on`]); the surface files of both.
fn case_on(dir: &Path, max_level: u8, sa: bool, wall_columns: bool, plate: bool, extra: &str, int: bool) -> (PathBuf, Config) {
    let mesh = shapes::icosphere(vec3(0.0, 0.0, 0.0), 1.0, 4);
    write_stl_binary(&dir.join("sphere.stl"), &mesh).expect("sphere is written");
    // (the plate goes on beyond both periodic z faces)
    let half = [0.5 * PLATE[0], 0.5 * PLATE[1], 4.0 * PLATE_SPAN];
    let mesh = shapes::cuboid(vec3(-half[0], -half[1], -half[2]), vec3(half[0], half[1], half[2]));
    write_stl_binary(&dir.join("plate.stl"), &mesh).expect("plate is written");
    let path = dir.join("case.toml");
    let text = case_text_on(&dir.join("out"), max_level, sa, wall_columns, plate, extra);
    let text = if int { text } else { fp64(&text) };
    std::fs::write(&path, &text).expect("case is written");
    (path, Config::from_toml_str(&text).expect("valid case"))
}

fn built(config: &Config, dir: &Path, owner: Owner, threads: usize) -> CompPoolRun {
    CompPoolRun::new_in(config, owner, Some(threads), dir).expect("pool with bodies")
}

fn one_device(config: &Config, dir: &Path) -> CompPoolRun {
    CompPoolRun::new_on(config, &[PoolDevice::Cpu], None, Some(2), dir).expect("one device")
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

/// The wall distance of every real patch as bits ([`CompPoolRun::wall_distance_states`]).
type Distances = Vec<(u8, u64, Vec<u32>)>;
/// Makes a run.
type MakeRun<'a> = Box<dyn Fn() -> CompPoolRun + 'a>;

fn distances(pool: &mut CompPoolRun) -> Distances {
    let d = pool.wall_distance_states().expect("wall distances");
    d.into_iter()
        .map(|(l, k, v)| (l, k, v.iter().map(|x| x.to_bits()).collect()))
        .collect()
}

/// What a run gives after one step.
#[derive(Clone, Debug)]
struct Record {
    mesh: Vec<u64>,
    /// Patch states (with `nu~`) and wall distances after even steps.
    states: Option<(Vec<PatchState>, Distances)>,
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
    let states = pool
        .step_count()
        .is_multiple_of(2)
        .then(|| (pool.patch_states().expect("patch states"), distances(pool)));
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
        if pool.step_count().is_multiple_of(4) {
            let before = (pool.energy_units().unwrap(), pool.sample().unwrap().mass);
            let line = pool.regrid(config, None).expect("regrid with bodies");
            println!("    {line}");
            let after = (pool.energy_units().unwrap(), pool.sample().unwrap().mass);
            assert_eq!(
                before.0,
                after.0,
                "step {}: the regrid changed the total energy",
                pool.step_count()
            );
            assert!(
                (after.1 - before.1).abs() < 1e-11,
                "step {}: the regrid changed the mass by {:e}",
                pool.step_count(),
                after.1 - before.1
            );
        }
        out.push(record(pool));
    }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn same(a: &Record, b: &Record, what: &str) {
    assert_eq!(a.mesh, b.mesh, "{what}: patches per level");
    if let (Some((x, dx)), Some((y, dy))) = (&a.states, &b.states) {
        assert_eq!(x.len(), y.len(), "{what}: patches");
        let flow = x
            .iter()
            .zip(y)
            .filter(|(p, q)| (&p.f, &p.a, &p.e, &p.r) != (&q.f, &q.a, &q.e, &q.r))
            .count();
        let model = x.iter().zip(y).filter(|(p, q)| (&p.nt, &p.sst) != (&q.nt, &q.sst)).count();
        assert_eq!(
            (flow, model),
            (0, 0),
            "{what}: of {} patches {flow} differ in the flow and {model} in nu~",
            x.len()
        );
        assert!(
            x.iter()
                .zip(y)
                .all(|(p, q)| (p.level, p.key) == (q.level, q.key)),
            "{what}: the patches"
        );
        assert!(dx == dy, "{what}: the wall distances differ");
    }
    assert!(
        bits(&a.walls.f) == bits(&b.walls.f)
            && bits(&a.walls.a) == bits(&b.walls.a)
            && a.walls.e == b.walls.e,
        "{what}: table nodes differ"
    );
    let differ = bits(&a.walls.nt)
        .iter()
        .zip(bits(&b.walls.nt))
        .filter(|(p, q)| *p != q)
        .count();
    assert!(
        a.walls.nt.len() == b.walls.nt.len() && differ == 0,
        "{what}: nu~ of {differ} table nodes differs"
    );
    assert!(
        (0..2).all(|k| bits(&a.walls.sst[k]) == bits(&b.walls.sst[k])),
        "{what}: omega or S F2 of the table nodes differs"
    );
    let (p, q) = (&a.walls.columns, &b.walls.columns);
    assert!(
        p.started == q.started && bits(&p.rows) == bits(&q.rows),
        "{what}: the wall columns differ"
    );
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
        assert_eq!(
            e - e1,
            n0 * (r.counted.1 - ce1),
            "{what}: energy balance after step {}",
            k + 1
        );
        worst = worst.max(((r.mass - rs[0].mass) - (r.counted.0 - cm1)).abs());
    }
    worst
}

/// The stored `nu~` of the free stream: the value every cell and every table node of a new run
/// holds. Asserts that they all hold one value.
fn free_stream(pool: &mut CompPoolRun, what: &str) -> f64 {
    assert_eq!(pool.step_count(), 0);
    let states = pool.patch_states().expect("patch states");
    let far = states[0].nt[0];
    let v = f64::from_bits(far);
    assert!(
        v > 0.0 && v.is_finite(),
        "{what}: nu~ of the free stream is {v:e}"
    );
    for s in &states {
        assert_eq!(s.nt.len(), PATCH_CELLS, "{what}: nu~ in every cell");
        assert!(
            s.nt.iter().all(|&b| b == far),
            "{what}: level {} patch {}: not at the free stream at the start",
            s.level,
            s.key
        );
    }
    // with the k-omega SST model omega of every cell is one value above zero and S F2 is zero
    let omega = states[0].sst.first().copied();
    assert_eq!(omega.is_some(), sst(), "{what}: omega with the k-omega SST model only");
    for s in &states {
        assert_eq!(s.sst.len(), if sst() { 2 * PATCH_CELLS } else { 0 }, "{what}: omega and S F2 in every cell");
        if let Some(w) = omega {
            assert!(f64::from_bits(w) > 0.0, "{what}: omega of the free stream");
            assert!(
                s.sst[..PATCH_CELLS].iter().all(|&b| b == w) && s.sst[PATCH_CELLS..].iter().all(|&b| b == 0),
                "{what}: level {} patch {}: omega and S F2 are not at the free stream at the start",
                s.level,
                s.key
            );
        }
    }
    let walls = pool.wall_state().expect("wall state").expect("bodies");
    match omega {
        Some(w) => assert!(
            walls.sst[0].len() == walls.a.len()
                && walls.sst[0].iter().all(|x| x.to_bits() == w)
                && walls.sst[1].len() == walls.a.len()
                && walls.sst[1].iter().all(|x| x.to_bits() == 0),
            "{what}: omega and S F2 of the table nodes at the start"
        ),
        None => assert!(walls.sst.iter().all(|v| v.is_empty()), "{what}: no omega of the table nodes"),
    }
    assert_eq!(
        walls.nt.len(),
        walls.a.len(),
        "{what}: nu~ of every table node"
    );
    assert!(
        walls.nt.iter().all(|x| x.to_bits() == far),
        "{what}: the table nodes are not at the free stream at the start"
    );
    v
}

/// Smallest and largest `nu~` over the cells of `states` in units of `far`, and the cells that
/// are not at `far`.
fn spread(states: &[PatchState], far: f64) -> (f64, f64, usize) {
    let (mut lo, mut hi, mut moved) = (f64::INFINITY, f64::NEG_INFINITY, 0usize);
    for s in states {
        for &b in &s.nt {
            let v = f64::from_bits(b);
            assert!(v.is_finite(), "nu~ is not finite");
            lo = lo.min(v / far);
            hi = hi.max(v / far);
            moved += usize::from(b != far.to_bits());
        }
    }
    (lo, hi, moved)
}

/// S1: the model on the finest level (1 and 2) through 8 steps and two regrids, on the integer
/// path and in fp64: a new run holds the free stream everywhere; the CPU with 1 and 3 threads
/// and the GPU give the same mesh and bits after every step, `nu~` of the cells and of the
/// table nodes and the wall distance among them; the model moves `nu~`; the totals follow the
/// counters.
#[test]
fn s1_the_model_gives_the_same_bits_on_every_device_and_balances() {
    every_device_the_same_bits(columns());
}

/// S1 with the wall columns.
#[test]
fn s1_with_wall_columns() {
    if columns_apart() {
        every_device_the_same_bits(true);
    }
}

fn every_device_the_same_bits(wall_columns: bool) {
    const STEPS: u64 = 8;
    let gpu = gpu_present();
    for (int, max_level) in [(true, 1u8), (true, 2), (false, 1), (false, 2)] {
        let arith = if int { "int64" } else { "fp64" };
        let dir = fresh_dir(&format!("comp_pool_sa_s1_{arith}_{max_level}{}", if wall_columns { "_columns" } else { "" }));
        let (_, config) = case_with(&dir, max_level, true, wall_columns, "", int);
        let mut owners = vec![(Owner::Cpu, 1usize), (Owner::Cpu, 3)];
        if gpu {
            owners.push((Owner::Gpu, 1));
        }
        let mut runs = Vec::new();
        let mut far = 0.0;
        for (owner, threads) in owners {
            let mut pool = built(&config, &dir, owner, threads);
            let what = format!("{arith}, max_level {max_level}, {}", pool.device_name());
            let v = free_stream(&mut pool, &what);
            if runs.is_empty() {
                println!(
                    "{arith}, max_level {max_level}: {}",
                    pool.bodies_summary().expect("bodies")
                );
                println!(
                    "  start: real patches per level {:?}, stored nu~ of the free stream {v:e}",
                    pool.real_patches()
                );
                far = v;
            }
            assert_eq!(v.to_bits(), far.to_bits(), "{what}: the free stream");
            let mut rs = Vec::new();
            advance(&mut pool, &config, STEPS, &mut rs);
            runs.push((pool.device_name(), rs));
        }
        let (name0, r0) = &runs[0];
        assert!(
            r0[0].mesh.len() == usize::from(max_level) + 1,
            "levels down to {max_level}: {:?}",
            r0[0].mesh
        );
        let n0 = 1i128 << (3 * u32::from(max_level));
        let worst = balances(r0, n0, name0);
        for (name, rs) in &runs[1..] {
            for (k, (a, b)) in r0.iter().zip(rs).enumerate() {
                same(a, b, &format!("{name} and {name0} after step {}", k + 1));
            }
        }
        let last = r0.last().unwrap();
        let (lo, hi, moved) = spread(&last.states.as_ref().expect("an even step").0, far);
        let nodes = last
            .walls
            .nt
            .iter()
            .filter(|x| x.to_bits() != far.to_bits())
            .count();
        println!(
            "  {} runs ({}) give the same bits through {STEPS} steps and 2 regrids; meshes {:?} -> {:?}; energy exact, mass balance {worst:e}",
            runs.len(),
            runs.iter()
                .map(|(n, _)| n.as_str())
                .collect::<Vec<_>>()
                .join(", "),
            r0[0].mesh,
            last.mesh
        );
        println!(
            "  nu~ / free stream after {STEPS} steps: {lo:.4} .. {hi:.4}, changed in {moved} cells and {nodes} of {} table nodes",
            last.walls.nt.len()
        );
        assert!(moved > 0 && nodes > 0, "the model moved nu~");
        assert!(lo >= 0.0, "nu~ stays non-negative: {lo:e}");
        assert!(worst < 1e-10, "mass balance {worst:e}");
        // (a body on which no column stands would leave the columns untested)
        let rows = last.walls.columns.rows.len();
        assert_eq!(rows > 0, wall_columns, "{rows} numbers in the rows of the wall columns");
        if int {
            assert_eq!(last.range, 0, "inside the working range");
        }
    }
}

/// The distance of `p` from the sphere and its copies one period off along y and z, m, and
/// whether a copy is the nearest by more than a level-0 cell.
fn sphere_distance(p: [f64; 3]) -> (f64, bool) {
    let at = |sy: f64, sz: f64| {
        let c = [CENTRE[0], CENTRE[1] + sy * PERIOD, CENTRE[2] + sz * PERIOD];
        ((0..3).map(|a| (p[a] - c[a]).powi(2)).sum::<f64>().sqrt() - RADIUS).abs()
    };
    let own = at(0.0, 0.0);
    let mut best = own;
    for sy in [-1.0, 0.0, 1.0] {
        for sz in [-1.0, 0.0, 1.0] {
            best = best.min(at(sy, sz));
        }
    }
    (best, best < own - DX0)
}

/// The wall distance the devices hold against the sphere's: returns the cells looked at, those
/// nearest to a copy beyond a periodic face, and the largest difference in m.
fn check_distances(pool: &mut CompPoolRun, what: &str) -> (usize, usize, f64) {
    let states = pool.wall_distance_states().expect("wall distances");
    assert_eq!(
        states.len() as u64,
        pool.real_patches().iter().sum::<u64>() - boundary_patches(pool),
        "{what}: every real patch of the box"
    );
    let (mut cells, mut copies, mut worst) = (0usize, 0usize, 0f64);
    for (l, key, d) in &states {
        let dx = DX0 / f64::from(1u32 << l);
        // (the boundary layer of the open x faces is one patch of level 0 below x = 0)
        let pad = [4i64 << l, 0, 0];
        let c0 = PatchKey::from_morton(*l, *key).coords;
        for (c, &got) in d.iter().enumerate() {
            let p: [f64; 3] = std::array::from_fn(|a| {
                ((i64::from(c0[a]) * 4 + ((c >> (2 * a)) & 3) as i64 - pad[a]) as f64 + 0.5) * dx
            });
            let (want, copy) = sphere_distance(p);
            let err = (f64::from(got) * dx - want).abs();
            // the mesh of 5120 triangles lies up to 1e-3 radii inside the sphere
            assert!(
                err < 5e-3 * RADIUS + 1e-6 * want,
                "{what}: level {l}, cell centre {p:?}: wall distance {:e} m, the sphere's {want:e} m",
                f64::from(got) * dx
            );
            worst = worst.max(err);
            cells += 1;
            copies += usize::from(copy);
        }
    }
    (cells, copies, worst)
}

/// The real level-0 patches of the boundary layer, which the states leave out.
fn boundary_patches(pool: &mut CompPoolRun) -> u64 {
    let all = pool.real_patches()[0];
    let boxed = pool
        .patch_states()
        .expect("patch states")
        .iter()
        .filter(|s| s.level == 0)
        .count() as u64;
    all - boxed
}

/// S2: the wall distance of the model is that of the cell centres from the sphere and its
/// copies beyond the periodic faces, in cells of each patch's level: at the start and after
/// each of three regrids (a slot may hold another patch after a regrid, and the data move of a
/// regrid does not carry the distance), on one device and on two. Every patch a device holds,
/// its copies and ghosts too, has it to the bit, whether a regrid writes the distance only where
/// a patch came to another slot (C-D97, amr_pool.md 14.65) or everywhere, and the first writes
/// fewer.
#[test]
fn s2_the_wall_distance_is_that_of_the_cell_centres_after_every_regrid() {
    let dir = fresh_dir("comp_pool_sa_s2");
    // (the sphere and no columns: the distance does not know of them)
    let (_, config) = case_with(&dir, 2, true, false, "", true);
    let two = [PoolDevice::Cpu, PoolDevice::Cpu];
    let shares = [0.55, 0.45];
    let runs: Vec<(&str, MakeRun)> = vec![
        ("one device", Box::new(|| one_device(&config, &dir))),
        (
            "two devices",
            Box::new(|| {
                CompPoolRun::new_on(&config, &two, Some(&shares), Some(2), &dir)
                    .expect("two devices")
            }),
        ),
        (
            "two devices, every distance anew",
            Box::new(|| {
                let mut pool = CompPoolRun::new_on(&config, &two, Some(&shares), Some(2), &dir)
                    .expect("two devices");
                pool.set_keep_distances(false);
                pool
            }),
        ),
    ];
    let mut written: Vec<Vec<u64>> = Vec::new();
    for (name, make) in &runs {
        let mut pool = make();
        let mut wrote = Vec::new();
        assert_eq!(
            pool.wall_distance_faults().expect("the held distances"),
            0,
            "{name}, start: every held patch has the distance of its cell centres"
        );
        let (cells, copies, worst) = check_distances(&mut pool, &format!("{name}, start"));
        println!(
            "{name}, start: {cells} cells, {copies} nearest to a copy beyond a periodic face, largest difference {worst:e} m"
        );
        assert!(copies > 0, "{name}: cells that see a copy");
        let mut meshes = vec![pool.real_patches().to_vec()];
        for _ in 0..3 {
            for _ in 0..4 {
                pool.step().expect("step");
            }
            let line = pool.regrid(&config, None).expect("regrid");
            println!("    {line}");
            let what = format!("{name}, step {}", pool.step_count());
            wrote.push(pool.distance_patches());
            assert_eq!(
                pool.wall_distance_faults().expect("the held distances"),
                0,
                "{what}: every held patch has the distance of its cell centres"
            );
            let (cells, copies, worst) = check_distances(&mut pool, &what);
            println!(
                "{name}, step {}: {cells} cells, {copies} nearest to a copy, largest difference {worst:e} m",
                pool.step_count()
            );
            meshes.push(pool.real_patches().to_vec());
        }
        println!("{name}: real patches per level {meshes:?}");
        assert!(
            pool.regrid_stages()
                .iter()
                .any(|(stage, _)| *stage == "wall distance"),
            "{name}: the regrid has its wall distance stage"
        );
        println!("{name}: patches whose distance the regrids wrote {wrote:?}");
        written.push(wrote);
    }
    // (the two runs on two devices have the same patches in the same slots)
    let (kept, anew) = (&written[1], &written[2]);
    assert!(
        kept.iter().zip(anew).all(|(a, b)| a <= b) && kept.iter().sum::<u64>() < anew.iter().sum::<u64>(),
        "the regrids that keep the distances write fewer: {kept:?} against {anew:?}"
    );
}

/// The device sets of S3 and S4 besides one device.
fn device_sets() -> Vec<(&'static str, Vec<PoolDevice>, Vec<f64>)> {
    let mut sets = vec![("two CPUs", vec![PoolDevice::Cpu; 2], vec![0.55, 0.45])];
    if gpu_present() {
        sets.push((
            "GPU + CPU",
            vec![PoolDevice::Gpu(0), PoolDevice::Cpu],
            vec![0.62, 0.38],
        ));
        sets.push((
            "GPU + two CPUs",
            vec![PoolDevice::Gpu(0), PoolDevice::Cpu, PoolDevice::Cpu],
            vec![0.5, 0.3, 0.2],
        ));
    }
    sets
}

/// S3: several devices, each with a share of every level, give the bits of one device with
/// the model through 8 steps and two regrids: the flow, `nu~` of the cells and of the table
/// nodes, the wall distance; the integer path on two and three levels and fp64 on two.
#[test]
fn s3_several_devices_give_the_bits_of_one_with_the_model() {
    several_devices_the_bits_of_one(columns());
}

/// S3 with the wall columns.
#[test]
fn s3_with_wall_columns() {
    if columns_apart() {
        several_devices_the_bits_of_one(true);
    }
}

fn several_devices_the_bits_of_one(wall_columns: bool) {
    for (int, max_level) in [(true, 2u8), (true, 1), (false, 1)] {
        let arith = if int { "int64" } else { "fp64" };
        let dir = fresh_dir(&format!("comp_pool_sa_s3_{arith}_{max_level}{}", if wall_columns { "_columns" } else { "" }));
        let (_, config) = case_with(&dir, max_level, true, wall_columns, "", int);
        let mut one = one_device(&config, &dir);
        let mut want = Vec::new();
        advance(&mut one, &config, 8, &mut want);
        println!(
            "{arith}, max_level {max_level}, one device: real patches per level {:?} after 8 steps",
            one.real_patches()
        );
        for (name, devices, shares) in device_sets() {
            let mut run = CompPoolRun::new_on(&config, &devices, Some(&shares), Some(2), &dir)
                .expect("devices");
            let mut got = Vec::new();
            advance(&mut run, &config, 8, &mut got);
            for (k, (a, b)) in got.iter().zip(&want).enumerate() {
                same(
                    a,
                    b,
                    &format!("{arith}, max_level {max_level}, {name}, step {}", k + 1),
                );
            }
            println!(
                "  {name} (shares {shares:?}): 8 steps, {} regrids, the bits of one device",
                run.regrids()
            );
            if wall_columns {
                // (what every device solves of the columns at the end: amr_pool.md 14.65)
                println!("    {}", run.bodies_summary().expect("bodies"));
                // (and what of the hooks the columns took: the end of the line)
                let times = run.step_times().unwrap_or_default();
                println!("    {}", times.split("; by level").nth(1).unwrap_or(&times));
            }
        }
    }
}

/// S8 (turbulence.md 9.6, K5b): load movement with the model. On two devices with a lane
/// between them, each way round, 8 steps and two regrids give the bits of one device (the
/// flow, `nu~` of the cells and of the table nodes, the wall distance), and patches of the
/// finest level went through the buffer.
#[test]
fn s8_load_movement_carries_the_model() {
    load_movement(columns());
}

/// S8 with the wall columns.
#[test]
fn s8_with_wall_columns() {
    if columns_apart() {
        load_movement(true);
    }
}

fn load_movement(wall_columns: bool) {
    let mut all = 0u64;
    for (int, max_level) in [(true, 2u8), (true, 1), (false, 1)] {
        let arith = if int { "int64" } else { "fp64" };
        let dir = fresh_dir(&format!("comp_pool_sa_s8_{arith}_{max_level}{}", if wall_columns { "_columns" } else { "" }));
        let (_, config) = case_with(&dir, max_level, true, wall_columns, "", int);
        let mut one = one_device(&config, &dir);
        let mut want = Vec::new();
        advance(&mut one, &config, 8, &mut want);
        for (name, devices, shares) in device_sets().into_iter().filter(|s| s.1.len() == 2) {
            for (home, buffer) in [(1usize, 0usize), (0, 1)] {
                let mut run = CompPoolRun::new_on(&config, &devices, Some(&shares), Some(2), &dir)
                    .expect("devices");
                let line = run
                    .set_transit(home, buffer, 256, Some(u64::MAX))
                    .expect("lane");
                let (mut got, mut moved) = (Vec::new(), 0u64);
                for _ in 0..8 {
                    moved += run.transit_plan().map_or(0, |p| p[0]);
                    advance(&mut run, &config, 1, &mut got);
                }
                for (k, (a, b)) in got.iter().zip(&want).enumerate() {
                    same(
                        a,
                        b,
                        &format!(
                            "{arith}, max_level {max_level}, {name}, lane {home} to {buffer}, step {}",
                            k + 1
                        ),
                    );
                }
                println!(
                    "  {arith}, max_level {max_level}, {name}, lane {home} to {buffer} ({}): {moved} patches moved in the plans of 8 steps, the bits of one device",
                    line.as_deref().unwrap_or("nothing moves at the start")
                );
                all += moved;
            }
        }
    }
    assert!(all > 0, "no patch moved in any run with the model");
}

/// S4: a run with the model continued from a checkpoint at an odd step is the run in one
/// piece: written on one device and read on the CPU, on the GPU and on several devices, and
/// written on several devices and read on one.
#[test]
fn s4_a_checkpoint_continues_with_the_model() {
    checkpoint_continues(columns());
}

/// S4 with the wall columns.
#[test]
fn s4_with_wall_columns() {
    if columns_apart() {
        checkpoint_continues(true);
    }
}

fn checkpoint_continues(wall_columns: bool) {
    for (int, max_level) in [(true, 2u8), (false, 1)] {
        let arith = if int { "int64" } else { "fp64" };
        let dir = fresh_dir(&format!("comp_pool_sa_s4_{arith}{}", if wall_columns { "_columns" } else { "" }));
        let (_, config) = case_with(&dir, max_level, true, wall_columns, "", int);
        let mut straight = built(&config, &dir, Owner::Cpu, 2);
        let mut want = Vec::new();
        advance(&mut straight, &config, 10, &mut want);

        let mut first = built(&config, &dir, Owner::Cpu, 3);
        advance(&mut first, &config, 5, &mut Vec::new());
        let info = first
            .write_checkpoint(&CheckpointStore::new(dir.join("chk")), &config, false)
            .expect("checkpoint at step 5");
        let mut readers: Vec<(String, CompPoolRun)> =
            vec![("the CPU".into(), built(&config, &dir, Owner::Cpu, 1))];
        if gpu_present() {
            readers.push(("the GPU".into(), built(&config, &dir, Owner::Gpu, 1)));
        }
        for (name, devices, shares) in device_sets() {
            readers.push((
                name.into(),
                CompPoolRun::new_on(&config, &devices, Some(&shares), Some(2), &dir)
                    .expect("devices"),
            ));
        }
        for (name, mut resumed) in readers {
            resumed.restore(&info.path).expect("restore");
            assert_eq!(resumed.step_count(), 5);
            let mut got = Vec::new();
            advance(&mut resumed, &config, 5, &mut got);
            for (k, (a, b)) in want[5..].iter().zip(&got).enumerate() {
                same(
                    a,
                    b,
                    &format!("{arith}: one device to {name}, step {}", k + 6),
                );
            }
            println!(
                "{arith}: a checkpoint of one device at step 5 continued to step 10 on {name}: the same mesh and bits"
            );
        }
        // several devices write, one goes on
        let (name, devices, shares) = device_sets().remove(0);
        let mut first =
            CompPoolRun::new_on(&config, &devices, Some(&shares), Some(2), &dir).expect("devices");
        advance(&mut first, &config, 5, &mut Vec::new());
        let info = first
            .write_checkpoint(
                &CheckpointStore::new(dir.join("chk_several")),
                &config,
                false,
            )
            .expect("checkpoint of several devices");
        let mut resumed = one_device(&config, &dir);
        resumed.restore(&info.path).expect("restore on one device");
        let mut got = Vec::new();
        advance(&mut resumed, &config, 5, &mut got);
        for (k, (a, b)) in want[5..].iter().zip(&got).enumerate() {
            same(
                a,
                b,
                &format!("{arith}: {name} to one device, step {}", k + 6),
            );
        }
        println!(
            "{arith}: a checkpoint of {name} at step 5 continued to step 10 on one device: the same mesh and bits"
        );
    }
}

/// Checkpoints between runs with and without the wall columns (docs/spec/wall_column.md 5). A
/// file with them continues without. A file without them continues with columns that start anew
/// if its grid has the patches they read: after the first regrid the patches around the plate
/// reach beyond the tops of the columns. Before it the grid of the run without columns is the
/// band of its walls and lacks some, and the file is refused with the reason.
#[test]
fn s4_checkpoints_between_runs_with_and_without_wall_columns() {
    let dir = fresh_dir("comp_pool_sa_s4_between");
    // (the plate in both, for the same walls in the two files)
    let config = |on: bool| case_on(&dir, 2, true, on, true, "", true).1;
    let write = |on: bool, steps: u64| {
        let c = config(on);
        let mut run = built(&c, &dir, Owner::Cpu, 2);
        advance(&mut run, &c, steps, &mut Vec::new());
        let store = CheckpointStore::new(dir.join(format!("chk_{}_{steps}", if on { "on" } else { "off" })));
        run.write_checkpoint(&store, &c, false).expect("checkpoint").path
    };
    // (the first regrid is after step 4)
    let (with, narrow, wide) = (write(true, 5), write(false, 3), write(false, 5));
    let mut off = built(&config(false), &dir, Owner::Cpu, 2);
    off.restore(&with).expect("a file with the columns continues without them");
    advance(&mut off, &config(false), 3, &mut Vec::new());
    let mut on = built(&config(true), &dir, Owner::Cpu, 2);
    let e = on.restore(&narrow).expect_err("the grid lacks patches of the columns").to_string();
    println!("{e}");
    assert!(e.contains("turbulence.wall_columns"), "{e}");
    let mut on = built(&config(true), &dir, Owner::Cpu, 2);
    on.restore(&wide).expect("a file without the columns whose grid has the patches they read");
    let mut rs = Vec::new();
    advance(&mut on, &config(true), 3, &mut rs);
    let rows = rs.last().expect("steps").walls.columns.rows.len();
    assert!(rows > 0, "the columns start anew");
    println!("a file without the columns continues with {rows} numbers in the rows of columns that start anew");
}

/// S5: checkpoints across the models. A file written without the model read by a run with
/// it: the flow of the file bit for bit, `nu~` at its free stream in every cell and table
/// node, and the run goes on with the model. A file written with the model read by a run
/// without it: the flow of the file, and the run goes on. With the wall columns the file
/// without the model is one of step 4, after the first regrid: its grid has the patches the
/// columns read (`s4_checkpoints_between_runs_with_and_without_wall_columns` has the file from
/// before it, which is refused), and the columns start anew.
#[test]
fn s5_checkpoints_move_between_runs_with_and_without_the_model() {
    let dir = fresh_dir("comp_pool_sa_s5");
    let (_, off) = case(&dir, 2, false, "", true);
    let (_, on) = case(&dir, 2, true, "", true);
    let far = free_stream(&mut built(&on, &dir, Owner::Cpu, 2), "a new run");
    let flow = |s: &PatchState| {
        (
            s.level,
            s.key,
            s.f.clone(),
            s.a.clone(),
            s.e.clone(),
            s.r.clone(),
        )
    };

    // without the model -> with it
    let mut plain = built(&off, &dir, Owner::Cpu, 2);
    advance(&mut plain, &off, 4, &mut Vec::new());
    assert!(
        plain.wall_distance_states().expect("no model").is_empty()
            && plain
                .patch_states()
                .unwrap()
                .iter()
                .all(|s| s.nt.is_empty())
    );
    let want: Vec<_> = plain
        .patch_states()
        .expect("states")
        .iter()
        .map(flow)
        .collect();
    let want_walls = plain.wall_state().unwrap().expect("bodies");
    assert!(
        want_walls.nt.is_empty(),
        "no nu~ of the table nodes without the model"
    );
    let info = plain
        .write_checkpoint(&CheckpointStore::new(dir.join("chk_off")), &off, false)
        .expect("checkpoint without the model");
    let mut owners = vec![Owner::Cpu];
    if gpu_present() {
        owners.push(Owner::Gpu);
    }
    for owner in owners {
        let mut model = built(&on, &dir, owner, 2);
        model
            .restore(&info.path)
            .expect("a file without nu~ starts the model");
        assert_eq!(model.step_count(), 4);
        let got = model.patch_states().expect("states");
        assert!(
            got.iter().map(flow).eq(want.iter().cloned()),
            "{}: the flow of the file",
            model.device_name()
        );
        assert!(
            got.iter()
                .all(|s| s.nt.len() == PATCH_CELLS && s.nt.iter().all(|&b| b == far.to_bits())),
            "{}: nu~ at its free stream",
            model.device_name()
        );
        assert!(
            got.iter().all(|s| s.sst.len() == if sst() { 2 * PATCH_CELLS } else { 0 }),
            "{}: omega and S F2 of the k-omega SST model",
            model.device_name()
        );
        let walls = model.wall_state().unwrap().expect("bodies");
        assert!(
            bits(&walls.f) == bits(&want_walls.f)
                && bits(&walls.a) == bits(&want_walls.a)
                && walls.e == want_walls.e,
            "the table nodes of the file"
        );
        assert!(
            walls.nt.len() == walls.a.len()
                && walls.nt.iter().all(|x| x.to_bits() == far.to_bits()),
            "the table nodes at the free stream"
        );
        // (the distances are checked against the sphere's: not with the plate of the columns)
        if !columns() {
            check_distances(&mut model, "after the restore");
        }
        let mut rs = Vec::new();
        advance(&mut model, &on, 4, &mut rs);
        let (lo, hi, moved) = spread(&rs.last().unwrap().states.as_ref().unwrap().0, far);
        println!(
            "{}: a checkpoint without the model at step 4 starts the model at its free stream; after 4 more steps nu~ / free stream {lo:.4} .. {hi:.4}, changed in {moved} cells",
            model.device_name()
        );
        assert!(moved > 0, "the model moved nu~");
    }

    // with the model -> without it
    let mut model = built(&on, &dir, Owner::Cpu, 2);
    advance(&mut model, &on, 4, &mut Vec::new());
    let want: Vec<_> = model
        .patch_states()
        .expect("states")
        .iter()
        .map(flow)
        .collect();
    let info = model
        .write_checkpoint(&CheckpointStore::new(dir.join("chk_on")), &on, false)
        .expect("checkpoint with the model");
    let mut plain = built(&off, &dir, Owner::Cpu, 2);
    plain
        .restore(&info.path)
        .expect("a run without the model reads a file with nu~");
    let got = plain.patch_states().expect("states");
    assert!(
        got.iter().map(flow).eq(want.iter().cloned()),
        "the flow of the file"
    );
    assert!(got.iter().all(|s| s.nt.is_empty()));
    advance(&mut plain, &off, 4, &mut Vec::new());
    println!("a checkpoint with the model at step 4 continued without it to step 8");
}

/// S6: `lbm run` with the model. A case without the model runs to step 4 (its `nu_tilde`
/// output is left out, with a line in the log); the same case with `[turbulence] model = "sa"`
/// goes on from that checkpoint, says that the file holds no `nu~`, and writes `nu_tilde` and
/// the eddy viscosity into its volume files and a slice of `nu_tilde`; a third run goes on
/// from the checkpoint with `nu~` without that line.
#[test]
fn s6_lbm_run_turns_the_model_on_from_a_checkpoint_without_it() {
    let dir = fresh_dir("comp_pool_sa_s6");
    // the model's own field and what the log says of a file without it: nu~, or k and omega
    let (field, none) = if sst() { ("turbulent_kinetic_energy", "holds no k and omega") } else { ("nu_tilde", "holds no nu~") };
    let files = format!(
        "[output.vtk]\ninterval = 4\nfields = [\"density\", \"{field}\", \"eddy_viscosity\", \"level\"]\ncompress = false\n\
         [checkpoint]\ninterval = 4\n"
    );
    // (a slice of a field the run does not compute is an error: only the runs with the model
    // draw nu~)
    // (in the middle of the period along z: that of the plate with the wall columns)
    let middle = 0.5 * if columns() { PLATE_SPAN } else { PERIOD };
    let slice = format!("[[output.slice]]\nname = \"nt\"\nplane = \"z\"\nposition = {middle:e}\nfield = \"{field}\"\ninterval = 4\n");
    let (path, _) = case(&dir, 1, false, "", true);
    let out = dir.join("out");
    let text = |sa: bool, steps: u64| {
        let extra = format!("{files}{}", if sa { slice.as_str() } else { "" });
        case_text(&out, 1, sa, columns(), &extra).replace("max_steps = 1000", &format!("max_steps = {steps}"))
    };
    let run = |text: String| {
        std::fs::write(&path, text).unwrap();
        let mut lines = Vec::new();
        let outcome = run_pool(&path, run_options(Owner::Cpu), &mut |l| {
            println!("{l}");
            lines.push(l)
        })
        .expect("run");
        assert!(!outcome.diverged);
        ((outcome.first_step, outcome.last_step), lines)
    };
    let array = |step: u64, name: &str| {
        let file = std::fs::read_dir(out.join("vtk"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| {
                p.to_string_lossy().contains(&format!("{step:08}"))
                    || p.to_string_lossy().contains(&format!("_{step}."))
            })
            .unwrap_or_else(|| panic!("the volume file of step {step}"));
        // the arrays are appended raw, so the file is bytes, not text
        let bytes = std::fs::read(file).unwrap();
        let tag = format!("Name=\"{name}\"");
        bytes.windows(tag.len()).any(|w| w == tag.as_bytes())
    };

    let (steps, lines) = run(text(false, 4));
    assert_eq!(steps, (0, 4));
    assert!(
        lines
            .iter()
            .any(|l| l.contains(field) && l.contains("left out")),
        "the log says nu_tilde is left out without the model"
    );
    assert!(
        !array(4, field) && array(4, "eddy_viscosity"),
        "step 4: the subgrid eddy viscosity and no nu~"
    );

    let (steps, lines) = run(text(true, 8));
    assert_eq!(steps, (4, 8));
    assert!(
        lines.iter().any(|l| l.contains(none)),
        "the log says the model starts at its free stream"
    );
    assert!(
        array(8, field) && array(8, "eddy_viscosity"),
        "step 8: nu~ and the model's eddy viscosity"
    );
    assert!(
        std::fs::read_dir(out.join("slices")).unwrap().any(|e| e
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with("nt_")),
        "the slice of nu_tilde"
    );

    let (steps, lines) = run(text(true, 12));
    assert_eq!(steps, (8, 12));
    assert!(
        !lines.iter().any(|l| l.contains(none)),
        "the checkpoint of step 8 holds nu~"
    );
    assert!(array(12, field), "step 12: nu~");
}

/// S7: what the model cannot take is refused when the case is read: no compressible model, a
/// single level, bodies without the wall model.
#[test]
fn s7_refusals() {
    let out = Path::new("out");
    let good = case_text(out, 1, true, columns(), "");
    Config::from_toml_str(&good).expect("the case of the tests");
    let single = good.replace("max_level = 1\n", "max_level = 0\n");
    let e = Config::from_toml_str(&single).expect_err("a single level");
    println!("single level: {e}");
    assert!(e.to_string().contains("turbulence.model"), "{e}");
    let no_slip = good.replace("surface = \"wall_model\"", "surface = \"no_slip\"");
    let e = Config::from_toml_str(&no_slip).expect_err("bodies without the wall model");
    println!("no_slip: {e}");
    assert!(e.to_string().contains("turbulence.model"), "{e}");
    let named = format!("model = \"{}\"", model());
    let unknown = good.replace(&named, "model = \"k-omega\"");
    assert_ne!(unknown, good);
    let e = Config::from_toml_str(&unknown).expect_err("an unknown model");
    println!("unknown model: {e}");
    let columns = case_text(out, 1, true, true, "");
    Config::from_toml_str(&columns).expect("the case with the wall columns");
    let e = Config::from_toml_str(&columns.replace(&named, "model = \"subgrid\"")).expect_err("columns without nu~");
    println!("wall columns without the model: {e}");
    assert!(e.to_string().contains("turbulence.wall_columns"), "{e}");
    let good = case_text(out, 1, true, false, "");
    let subgrid = good.replace(&named, "model = \"subgrid\"");
    let config = Config::from_toml_str(&subgrid).expect("the subgrid model by name");
    assert_eq!(
        config.pool_bytes_per_cell() + if sst() { 44 } else { 12 },
        Config::from_toml_str(&good).unwrap().pool_bytes_per_cell(),
        "the model's fields: 12 B per cell, 44 B with the k-omega SST model"
    );
}

// ==================== k-omega SST: begin (docs/spec/turbulence.md 14.6)
/// S9: a checkpoint of the Spalart-Allmaras model continues with the k-omega SST model
/// (turbulence.md 14.6), with and without the wall columns. The flow is that of the file;
/// every cell holds `k` and `omega` at or above the free stream's and no `S F2`; where `k` is
/// above the free stream's the eddy viscosity `k / omega` is `nu~ f_v1` of the file, so not
/// above its `nu~`; `omega` is above the free stream's in the sheared cells; the table nodes
/// hold the free stream; the CPU with 1 and 3 threads and the GPU start from the same bits and
/// stay on them through 4 steps and a regrid. The other way a run with the Spalart-Allmaras
/// model starts its `nu~` at the free stream on a file of the k-omega SST model. With
/// `LBM_SA_MODEL=sst-ddes` the model that continues is the DDES.
#[test]
fn s9_a_checkpoint_of_the_spalart_allmaras_model_continues_with_sst() {
    for wall_columns in [false, true] {
        let dir = fresh_dir(&format!("comp_pool_sa_s9{}", if wall_columns { "_columns" } else { "" }));
        // (the surface file of the cases)
        let _ = case_with(&dir, 2, true, wall_columns, "", true);
        let text = case_text(&dir.join("out"), 2, true, wall_columns, "");
        let named = format!("model = \"{}\"", model());
        let of = |m: &str| Config::from_toml_str(&text.replace(&named, &format!("model = \"{m}\""))).expect("valid case");
        let (sa, two) = (of("sa"), of(if sst() { model() } else { "sst".into() }.as_str()));

        let mut first = built(&sa, &dir, Owner::Cpu, 2);
        advance(&mut first, &sa, 8, &mut Vec::new());
        let want = first.patch_states().expect("states");
        let info = first
            .write_checkpoint(&CheckpointStore::new(dir.join("chk_sa")), &sa, false)
            .expect("checkpoint of the Spalart-Allmaras model");
        let mut owners = vec![(Owner::Cpu, 1usize), (Owner::Cpu, 3)];
        if gpu_present() {
            owners.push((Owner::Gpu, 1));
        }
        let mut runs: Vec<(String, Vec<Record>)> = Vec::new();
        for (owner, threads) in owners {
            let mut pool = built(&two, &dir, owner, threads);
            let stream = pool.patch_states().expect("states of a new run");
            let (k_amb, w_amb) = (f64::from_bits(stream[0].nt[0]), f64::from_bits(stream[0].sst[0]));
            pool.restore(&info.path).expect("a file of the Spalart-Allmaras model");
            assert_eq!(pool.step_count(), 8);
            let name = pool.device_name();
            let got = pool.patch_states().expect("states");
            assert_eq!(got.len(), want.len(), "{name}: patches");
            let (mut above, mut turbulent, mut worst) = (0usize, 0usize, 0f64);
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g.level, g.key, &g.f, &g.a, &g.e, &g.r) == (w.level, w.key, &w.f, &w.a, &w.e, &w.r),
                    "{name}: the flow of the file"
                );
                assert_eq!(g.sst.len(), 2 * PATCH_CELLS, "{name}: omega and S F2 in every cell");
                for c in 0..PATCH_CELLS {
                    let (k, om, sf) = (f64::from_bits(g.nt[c]), f64::from_bits(g.sst[c]), g.sst[PATCH_CELLS + c]);
                    assert!(
                        k >= k_amb && om >= w_amb && k.is_finite() && om.is_finite() && sf == 0,
                        "{name}: level {} patch {} cell {c}: k {k:e}, omega {om:e}",
                        g.level,
                        g.key
                    );
                    above += usize::from(om > w_amb);
                    if k > k_amb {
                        turbulent += 1;
                        worst = worst.max(k / om / f64::from_bits(w.nt[c]));
                    }
                }
            }
            assert!(above > 0 && turbulent > 0, "{name}: {above} cells with omega and {turbulent} with k above the free stream");
            assert!(worst <= 1.0 + 1e-12, "{name}: k / omega is nu~ f_v1 of the file, {worst} of its nu~");
            let walls = pool.wall_state().unwrap().expect("bodies");
            assert!(
                walls.nt.len() == walls.a.len()
                    && walls.nt.iter().all(|x| *x == k_amb)
                    && walls.sst[0].iter().all(|x| *x == w_amb)
                    && walls.sst[1].iter().all(|x| *x == 0.0),
                "{name}: the table nodes at the free stream"
            );
            let mut rs = Vec::new();
            advance(&mut pool, &two, 4, &mut rs);
            if runs.is_empty() {
                println!(
                    "{}: a checkpoint of the Spalart-Allmaras model at step 8 continues with the k-omega SST model: \
                     omega above the free stream in {above} cells, k in {turbulent}; largest k / omega {worst:.4} of nu~",
                    if wall_columns { "with wall columns" } else { "without wall columns" }
                );
            }
            runs.push((name, rs));
        }
        let (name0, r0) = &runs[0];
        for (name, rs) in &runs[1..] {
            for (k, (a, b)) in r0.iter().zip(rs).enumerate() {
                same(a, b, &format!("{name} and {name0} after step {}", 9 + k));
            }
        }
        println!(
            "  {} runs ({}) give the same bits through 4 more steps and a regrid",
            runs.len(),
            runs.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(", ")
        );

        // the other way: nu~ starts at its free stream
        let mut model = built(&two, &dir, Owner::Cpu, 2);
        advance(&mut model, &two, 4, &mut Vec::new());
        let info = model
            .write_checkpoint(&CheckpointStore::new(dir.join("chk_sst")), &two, false)
            .expect("checkpoint of the k-omega SST model");
        let mut back = built(&sa, &dir, Owner::Cpu, 2);
        let far = back.patch_states().expect("states of a new run")[0].nt[0];
        back.restore(&info.path).expect("a file of the k-omega SST model");
        assert!(
            back.patch_states().unwrap().iter().all(|s| s.sst.is_empty() && s.nt.iter().all(|&b| b == far)),
            "nu~ at its free stream on a file of the k-omega SST model"
        );
        advance(&mut back, &sa, 4, &mut Vec::new());
        println!("  a checkpoint of the k-omega SST model at step 4 continued with the Spalart-Allmaras model to step 8");
    }
}
// ==================== k-omega SST: end

// ==================== SST as a DDES: begin (docs/spec/turbulence.md 14.7)
/// S11: `"sst"` and `"sst-ddes"` hold the same values (turbulence.md 14.7), so a checkpoint of
/// either continues with the other, with and without the wall columns: the run that reads the
/// file holds its flow, `k`, `omega`, `S F2`, table nodes and columns bit for bit, and goes on
/// through 4 steps and a regrid. The cells whose `k` then differs from the run that went on
/// with the file's own model are counted, beside the cells whose length of the model
/// `sqrt(k) / (beta* omega)` is above the shorter length of the grid (0.61 cell edges): the
/// shielding changes the destruction of `k` only there.
#[test]
fn s11_checkpoints_move_between_sst_and_its_ddes() {
    for wall_columns in [false, true] {
        let dir = fresh_dir(&format!("comp_pool_sa_s11{}", if wall_columns { "_columns" } else { "" }));
        // (the surface file of the cases)
        let _ = case_with(&dir, 2, true, wall_columns, "", true);
        let text = case_text(&dir.join("out"), 2, true, wall_columns, "");
        let named = format!("model = \"{}\"", model());
        let of = |m: &str| Config::from_toml_str(&text.replace(&named, &format!("model = \"{m}\""))).expect("valid case");
        let forms = [("sst", of("sst")), ("sst-ddes", of("sst-ddes"))];
        for (from, to) in [(0usize, 1usize), (1, 0)] {
            let ((name_a, a), (name_b, b)) = (&forms[from], &forms[to]);
            let mut first = built(a, &dir, Owner::Cpu, 2);
            advance(&mut first, a, 6, &mut Vec::new());
            let want = record(&mut first);
            let info = first
                .write_checkpoint(&CheckpointStore::new(dir.join(format!("chk_{name_a}"))), a, false)
                .expect("checkpoint of one form of the model");
            let mut next = built(b, &dir, Owner::Cpu, 2);
            next.restore(&info.path).expect("a file of the other form of the model");
            assert_eq!(next.step_count(), 6);
            let got = record(&mut next);
            let what = format!("{name_b} from a file of {name_a}");
            let (x, y) = (&want.states.as_ref().expect("an even step").0, &got.states.as_ref().expect("an even step").0);
            assert_eq!(x.len(), y.len(), "{what}: patches");
            assert!(
                x.iter().zip(y).all(|(p, q)| (p.level, p.key, &p.f, &p.a, &p.e, &p.r) == (q.level, q.key, &q.f, &q.a, &q.e, &q.r)),
                "{what}: the flow of the file"
            );
            assert!(
                x.iter().zip(y).all(|(p, q)| p.sst.len() == 2 * PATCH_CELLS && (&p.nt, &p.sst) == (&q.nt, &q.sst)),
                "{what}: k, omega and S F2 of the file"
            );
            let (p, q) = (&want.walls, &got.walls);
            assert!(
                bits(&p.f) == bits(&q.f) && bits(&p.a) == bits(&q.a) && p.e == q.e && bits(&p.nt) == bits(&q.nt),
                "{what}: the table nodes of the file"
            );
            assert!((0..2).all(|k| bits(&p.sst[k]) == bits(&q.sst[k])), "{what}: omega and S F2 of the table nodes");
            assert!(
                p.columns.started == q.columns.started && bits(&p.columns.rows) == bits(&q.columns.rows),
                "{what}: the wall columns of the file"
            );
            assert_eq!(p.columns.rows.is_empty(), !wall_columns, "{what}: rows of the columns");
            let (mut own, mut other) = (Vec::new(), Vec::new());
            advance(&mut first, a, 4, &mut own);
            advance(&mut next, b, 4, &mut other);
            let (x, y) = (&own[3].states.as_ref().expect("an even step").0, &other[3].states.as_ref().expect("an even step").0);
            let (mut cells, mut differ) = (0usize, 0usize);
            if own[3].mesh == other[3].mesh {
                for (p, q) in x.iter().zip(y) {
                    cells += p.nt.len();
                    differ += p.nt.iter().zip(&q.nt).filter(|(u, v)| u != v).count();
                }
            }
            // (omega is stored in the time units of level 0: 2^level times that of the level)
            let long: usize = x
                .iter()
                .map(|p| {
                    let s = f64::from(1u32 << p.level);
                    (0..PATCH_CELLS)
                        .filter(|&c| {
                            let (k, w) = (f64::from_bits(p.nt[c]), f64::from_bits(p.sst[c]));
                            k.sqrt() * s > lbm_wall::sst::C_DES_2 * lbm_wall::sst::BETA_STAR * w
                        })
                        .count()
                })
                .sum();
            println!(
                "{}: {what} at step 6: the values of the file; after 4 more steps and a regrid k differs from the run of {name_a} in \
                 {differ} of {cells} cells (the model's length is above 0.61 cell edges in {long} cells of that run)",
                if wall_columns { "with wall columns" } else { "without wall columns" }
            );
        }
    }
}
// ==================== SST as a DDES: end

// ==================== from rest: begin (turbulence.md 14.5, wall_column.md 4.2)
/// S10: a run that starts at rest (`[startup] ramp_time`) with the wall columns. A wall without
/// friction has `y+ < 2.5` on every row of its columns: the rows hold the viscous sublayer's
/// `omega` only where it is above the top's, and a cell whose distance from the bent wall lies
/// above the columns takes the values of their top. The integer path stays inside its working
/// range, and with the k-omega SST model no cell falls below half of the stream's `omega`.
#[test]
fn s10_a_run_from_rest_with_wall_columns_stays_in_range() {
    let dir = fresh_dir("comp_pool_sa_s10");
    let (_, config) = case_with(&dir, 2, true, true, "[startup]\nramp_time = 0.01\n", true);
    let mut pool = built(&config, &dir, Owner::Cpu, 2);
    free_stream(&mut pool, "from rest");
    let stream = pool.patch_states().expect("patch states")[0].sst.first().map(|&b| f64::from_bits(b));
    let mut rs = Vec::new();
    advance(&mut pool, &config, 12, &mut rs);
    let ranges: Vec<u32> = rs.iter().map(|r| r.range).collect();
    assert!(ranges.iter().all(|&r| r == 0), "outside the working range: {ranges:?}");
    let states = pool.patch_states().expect("patch states");
    if let Some(stream) = stream {
        let omega = || states.iter().flat_map(|s| &s.sst[..PATCH_CELLS]).map(|&b| f64::from_bits(b));
        let (least, most) = omega().fold((f64::INFINITY, 0.0f64), |(a, b), w| (a.min(w), b.max(w)));
        println!("  from rest, 12 steps: stored omega of the cells from {:.4} to {:.1} of the stream's", least / stream, most / stream);
        assert!(least > 0.5 * stream, "a cell with {} of the stream's omega", least / stream);
    }
    println!("  from rest, 12 steps with the wall columns: inside the working range");
}
// ==================== from rest: end
