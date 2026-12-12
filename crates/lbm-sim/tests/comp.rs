//! The compressible run (`lbm_sim::comp`, `docs/spec/compressible.md` 16.5 to 16.7): the
//! same bits on the CPU with any number of threads and on the GPU, the same bits after a
//! checkpoint, a uniform free stream that stays uniform, and the time loop with its files.
//! The integer path (spec 17.10): the default, the same bits, its distance from the fp64
//! arithmetic, the stop when it leaves its working range, the body-force limit of its ramp,
//! and every feature of the run (ramp, derived fields, slices, `[initial]`) on it.

mod common;

use std::path::Path;

use lbm_io::{CheckpointStore, Config};
use lbm_kernels::gpu_count;
use lbm_sim::comp::{CompRun, run};
use lbm_sim::{Owner, Simulation};

use common::{fresh_dir, run_options, sim_options};

/// A 16 x 8 x 8 box, Mach 0.75 free stream along x, y periodic: an inlet with a different
/// velocity and a pressure gradient, an outlet at another pressure with a velocity
/// gradient, a symmetry plane, and a far field with a matched layer.
fn case_text(output: &Path, storage: &str, max_steps: u64) -> String {
    format!(
        r#"
[case]
name = "comp"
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
[output.vtk]
interval = 15
fields = ["density", "velocity", "pressure", "temperature", "vorticity"]
[checkpoint]
interval = 10
keep = 10
[run]
max_steps = {max_steps}
[compressible]
theta = 0.55
"#,
        output.display().to_string().replace('\\', "/")
    )
}

const FP64: &str = "format = \"fp64\"";
/// fx64 slots with 60 bits and fp64 arithmetic on them (`compressible.arithmetic = "fp64"`:
/// these slots alone would take the integer path, spec 17.10).
const FX64: &str = "format = \"fx64\"\nfrac_bits = 60";
/// The integer path: fx64 slots with 60 bits and `compressible.arithmetic = "int64"`.
const INT64: &str = "int64";

/// The case of `case_text` with the storage, or the integer path, of `variant`.
fn variant_text(output: &Path, variant: &str, max_steps: u64) -> String {
    if variant == INT64 {
        case_text(output, FX64, max_steps)
            .replace("[compressible]\n", "[compressible]\narithmetic = \"int64\"\n")
    } else if variant == FX64 {
        case_text(output, FX64, max_steps)
            .replace("[compressible]\n", "[compressible]\narithmetic = \"fp64\"\n")
    } else {
        case_text(output, variant, max_steps)
    }
}

/// The case with neither `[storage]` nor `compressible.arithmetic`: the defaults.
fn default_text(output: &Path, max_steps: u64) -> String {
    let text = case_text(output, FP64, max_steps);
    assert!(text.contains("[storage]\nformat = \"fp64\"\n"));
    text.replace("[storage]\nformat = \"fp64\"\n", "")
}

fn config(output: &Path, variant: &str) -> Config {
    Config::from_toml_str(&variant_text(output, variant, 1000)).expect("valid case")
}

fn gpu_present() -> bool {
    let present = gpu_count().is_ok_and(|n| n > 0);
    if !present {
        println!("  (no GPU: the GPU comparisons are skipped)");
    }
    present
}

type State = (Vec<u64>, Vec<f64>, Vec<i64>, bool);

fn stepped(config: &Config, owner: Owner, threads: usize, steps: u64) -> CompRun {
    let mut sim = CompRun::new(config, owner, Some(threads)).expect("run is built");
    for _ in 0..steps {
        sim.step().expect("step");
    }
    sim
}

fn differing(a: &State, b: &State) -> usize {
    let f = a.0.iter().zip(&b.0).filter(|(x, y)| x != y).count();
    let av = a.1.iter().zip(&b.1).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    let e = a.2.iter().zip(&b.2).filter(|(x, y)| x != y).count();
    f + av + e + usize::from(a.3 != b.3)
}

#[test]
fn the_compressible_run_has_the_same_bits_on_every_device_and_after_a_checkpoint() {
    for storage in [FP64, FX64, INT64] {
        let dir = fresh_dir(match storage {
            FP64 => "comp_bits_fp64",
            FX64 => "comp_bits_fx64",
            _ => "comp_bits_int64",
        });
        let config = config(&dir.join("out"), storage);
        let mut straight = stepped(&config, Owner::Cpu, 4, 40);
        assert_eq!(straight.int_arithmetic(), storage == INT64);
        assert_eq!(straight.range_record().unwrap(), 0, "{storage}: inside the range");
        let want = straight.state().expect("state");
        let want_counters = straight.counters().expect("counters");
        let want_open = straight.open_snapshot().expect("snapshot");
        assert!(
            straight.sample().expect("sample").finite,
            "{storage}: the flow stays finite"
        );

        let mut one = stepped(&config, Owner::Cpu, 1, 40);
        assert_eq!(differing(&one.state().unwrap(), &want), 0, "{storage}: 1 thread");
        assert_eq!(one.counters().unwrap(), want_counters, "{storage}: 1 thread counters");

        // checkpoint at step 20, continued by a new run
        let store = CheckpointStore::new(dir.join("chk"));
        let mut first = stepped(&config, Owner::Cpu, 3, 20);
        let info = first.write_checkpoint(&store, &config, false).expect("checkpoint");
        let mut resumed = CompRun::new(&config, Owner::Cpu, Some(2)).expect("run");
        resumed.restore(&info.path).expect("restore");
        assert_eq!(resumed.step_count(), 20);
        for _ in 20..40 {
            resumed.step().unwrap();
        }
        assert_eq!(differing(&resumed.state().unwrap(), &want), 0, "{storage}: resumed");
        assert_eq!(resumed.counters().unwrap(), want_counters, "{storage}: resumed counters");
        assert_eq!(resumed.open_snapshot().unwrap(), want_open, "{storage}: resumed layers");
        println!("{storage}: 1, 2 + checkpoint, 3, 4 threads give the same bits");

        if gpu_present() {
            let mut gpu = stepped(&config, Owner::Gpu, 1, 40);
            assert!(gpu.on_gpu());
            assert_eq!(gpu.range_record().unwrap(), 0, "{storage}: GPU inside the range");
            assert_eq!(differing(&gpu.state().unwrap(), &want), 0, "{storage}: GPU");
            assert_eq!(gpu.counters().unwrap(), want_counters, "{storage}: GPU counters");
            assert_eq!(gpu.open_snapshot().unwrap(), want_open, "{storage}: GPU layers");
            // the CPU's checkpoint continued on the GPU
            let mut moved = CompRun::new(&config, Owner::Gpu, None).expect("GPU run");
            moved.restore(&info.path).expect("restore on the GPU");
            for _ in 20..40 {
                moved.step().unwrap();
            }
            assert_eq!(differing(&moved.state().unwrap(), &want), 0, "{storage}: CPU -> GPU");
            assert_eq!(moved.counters().unwrap(), want_counters);
            println!("{storage}: the GPU and the CPU checkpoint continued on the GPU give the same bits");
        }
    }
}

#[test]
fn a_uniform_free_stream_stays_uniform() {
    let dir = fresh_dir("comp_uniform");
    let text = case_text(&dir.join("out"), FP64, 1000)
        .replace(
            "type = \"velocity_inlet\"\nvelocity = [20.0, 0.0, 5.0]\npressure_gradient = 1000.0",
            "type = \"far_field\"",
        )
        .replace(
            "type = \"pressure_outlet\"\npressure = 500.0\nvelocity_gradient = [10.0, 0.0, 0.0]",
            "type = \"outflow\"",
        );
    let config = Config::from_toml_str(&text).expect("valid case");
    let mut sim = stepped(&config, Owner::Cpu, 4, 60);
    let s = sim.sample().expect("sample");
    let theta = 0.55;
    println!(
        "uniform stream after 60 steps: mass {:e}, theta {} .. {}, max Mach {}",
        s.mass, s.theta_min, s.theta_max, s.mach_max
    );
    assert!(s.mass.abs() < 1e-12, "mass {:e}", s.mass);
    assert!((s.theta_min - theta).abs() < 1e-13 && (s.theta_max - theta).abs() < 1e-13);
    assert!((s.mach_max - 0.75).abs() < 1e-12, "{}", s.mach_max);
    assert_eq!(s.cells_without_energy, 0);
    let c = sim.counters().unwrap();
    let absorbed = c.absorbed.mass.value();
    assert!(absorbed.abs() < 1e-12, "the layer put in {absorbed:e}");
}

#[test]
fn the_isothermal_solver_refuses_a_compressible_case() {
    let dir = fresh_dir("comp_refused");
    let config = config(&dir.join("out"), FP64);
    match Simulation::new(&config, &sim_options(Owner::Cpu)) {
        Ok(_) => panic!("the isothermal solver took a compressible case"),
        Err(e) => assert!(e.to_string().contains("compressible"), "{e}"),
    }
}

#[test]
fn the_run_writes_its_files_and_continues_from_its_checkpoint() {
    let dir = fresh_dir("comp_run");
    let output = dir.join("out");
    let path = dir.join("case.toml");
    std::fs::write(&path, case_text(&output, FP64, 30)).unwrap();
    assert!(lbm_sim::comp::is_compressible(&path));
    let outcome = run(&path, run_options(Owner::Cpu), &mut |l| println!("{l}")).expect("run");
    assert_eq!((outcome.first_step, outcome.last_step), (0, 30));
    assert!(!outcome.diverged);
    let history = std::fs::read_to_string(output.join("history.csv")).unwrap();
    let faces = std::fs::read_to_string(output.join("faces.csv")).unwrap();
    assert!(history.lines().count() >= 2, "{history}");
    assert!(faces.lines().count() >= 2, "{faces}");
    assert!(output.join("comp.pvd").exists());
    let vtk = std::fs::read_dir(output.join("vtk")).unwrap().count();
    assert_eq!(vtk, 2, "volume files at steps 15 and 30");

    // the same case to step 50: continues from the checkpoint of step 30
    std::fs::write(&path, case_text(&output, FP64, 50)).unwrap();
    let mut outcome = run(&path, run_options(Owner::Cpu), &mut |l| println!("{l}")).expect("run");
    assert_eq!((outcome.first_step, outcome.last_step), (30, 50));
    let config = Config::load(&path).unwrap();
    let mut straight = stepped(&config, Owner::Cpu, 4, 50);
    assert_eq!(
        differing(&outcome.run.state().unwrap(), &straight.state().unwrap()),
        0,
        "the continued run has the bits of the straight one"
    );
    let history = std::fs::read_to_string(output.join("history.csv")).unwrap();
    let steps: Vec<u64> = history
        .lines()
        .skip(1)
        .map(|l| l.split(',').next().unwrap().parse().unwrap())
        .collect();
    assert!(steps.windows(2).all(|w| w[0] < w[1]), "history steps {steps:?}");
}

#[test]
fn the_integer_path_follows_the_fp64_arithmetic() {
    let dir = fresh_dir("comp_int_vs_fp64");
    let mut fp = stepped(&config(&dir.join("fp"), FX64), Owner::Cpu, 4, 40);
    let mut int = stepped(&config(&dir.join("int"), INT64), Owner::Cpu, 4, 40);
    assert_eq!(int.range_record().unwrap(), 0);
    let (a, b) = (fp.state().unwrap(), int.state().unwrap());
    let ulp = (-60f64).exp2();
    let df = a.0.iter().zip(&b.0).map(|(x, y)| (*x as i64).abs_diff(*y as i64) as f64 * ulp).fold(0.0, f64::max);
    let da = a.1.iter().zip(&b.1).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    let de = a.2.iter().zip(&b.2).map(|(x, y)| x.abs_diff(*y) as f64 * ulp).fold(0.0, f64::max);
    println!(
        "integer path against fp64 arithmetic on the same slots, 40 steps: max |df| {df:.2e}, |A| {da:.2e}, |E| {de:.2e}"
    );
    assert!(df < 1e-11 && da < 1e-10 && de < 1e-10, "{df:e} {da:e} {de:e}");
    let (sf, si) = (fp.sample().unwrap(), int.sample().unwrap());
    assert!((sf.mass - si.mass).abs() < 1e-11, "{} {}", sf.mass, si.mass);
}

#[test]
fn the_integer_path_refuses_what_leaves_its_range() {
    let dir = fresh_dir("comp_int_range");
    // a hot free stream: its equilibrium is past R5 before the first step
    let hot = variant_text(&dir.join("hot"), INT64, 10).replace("theta = 0.55", "theta = 1.8");
    let config = Config::from_toml_str(&hot).expect("valid case");
    match CompRun::new(&config, Owner::Cpu, Some(2)) {
        Ok(_) => panic!("the integer path took a free stream outside R5"),
        Err(e) => assert!(e.to_string().contains("R5"), "{e}"),
    }
    assert!(lbm_sim::comp::describe_range(0x11).starts_with("R1"));

    // an inlet far faster than the free stream: the values its boundary cells send leave the
    // range in the first steps, and the run stops there with a marked checkpoint
    let output = dir.join("fast");
    let path = dir.join("fast.toml");
    let fast = variant_text(&output, INT64, 40)
        .replace("velocity = [20.0, 0.0, 5.0]", "velocity = [260.0, 0.0, 5.0]");
    std::fs::write(&path, fast).unwrap();
    let mut lines = Vec::new();
    let outcome = run(&path, run_options(Owner::Cpu), &mut |l| {
        println!("{l}");
        lines.push(l)
    })
    .expect("run");
    assert!(outcome.diverged, "the run stopped as diverged");
    assert!(outcome.last_step < 40, "stopped at step {}", outcome.last_step);
    assert!(
        lines.iter().any(|l| l.contains("left its working range")),
        "the log names the range"
    );
}

#[test]
fn the_integer_path_continues_an_fp64_checkpoint_only_inside_its_range() {
    let dir = fresh_dir("comp_int_restore");
    let store = CheckpointStore::new(dir.join("chk"));
    // a checkpoint of fp64 arithmetic on the same slots, inside the range: taken
    let fx = config(&dir.join("fx"), FX64);
    let mut fp = stepped(&fx, Owner::Cpu, 2, 20);
    let info = fp.write_checkpoint(&store, &fx, false).expect("checkpoint");
    let mut int = CompRun::new(&config(&dir.join("int"), INT64), Owner::Cpu, Some(2)).expect("run");
    int.restore(&info.path).expect("an fp64 checkpoint inside R5 is taken");
    for _ in 0..20 {
        int.step().unwrap();
    }
    assert_eq!(int.range_record().unwrap(), 0);
    println!("an fp64 checkpoint of step 20 continued on the integer path to step 40 inside the range");

    // the fast inlet in fp64 arithmetic: its stored values pass R5, the integer path refuses them
    let fast = |variant: &str| {
        Config::from_toml_str(
            &variant_text(&dir.join("fast"), variant, 1000)
                .replace("velocity = [20.0, 0.0, 5.0]", "velocity = [260.0, 0.0, 5.0]"),
        )
        .expect("valid case")
    };
    let fx = fast(FX64);
    let mut fp = stepped(&fx, Owner::Cpu, 2, 5);
    let store = CheckpointStore::new(dir.join("chk_fast"));
    let info = fp.write_checkpoint(&store, &fx, false).expect("checkpoint");
    let mut int = CompRun::new(&fast(INT64), Owner::Cpu, Some(2)).expect("the free stream is inside");
    let before = int.state().unwrap();
    match int.restore(&info.path) {
        Ok(()) => panic!("the integer path took stored values above R5"),
        Err(e) => {
            println!("refused: {e}");
            assert!(e.to_string().contains("R5"), "{e}");
        }
    }
    assert_eq!(differing(&int.state().unwrap(), &before), 0, "a refused checkpoint leaves the state");
}

#[test]
fn the_run_writes_derived_fields_and_draws_slices() {
    for variant in [FP64, INT64] {
        derived_fields_and_slices(variant);
    }
}

fn derived_fields_and_slices(variant: &str) {
    let dir = fresh_dir(if variant == FP64 { "comp_fields" } else { "comp_fields_int64" });
    let output = dir.join("out");
    let path = dir.join("case.toml");
    let text = variant_text(&output, variant, 20)
        .replace(
            "fields = [\"density\", \"velocity\", \"pressure\", \"temperature\", \"vorticity\"]",
            "fields = [\"density\", \"velocity\", \"vorticity\", \"vorticity_magnitude\", \"q_criterion\", \"eddy_viscosity\", \"sensor\", \"schlieren\", \"level\", \"flags\"]\ncompress = false",
        )
        .replace(
            "[checkpoint]",
            "[[output.slice]]\nname = \"vort\"\nplane = \"z\"\nposition = 0.04\nfield = \"vorticity_magnitude\"\ninterval = 10\n[[output.slice]]\nname = \"temp\"\nplane = \"y\"\nposition = 0.04\nfield = \"temperature\"\ninterval = 20\n[checkpoint]",
        );
    // the numerical schlieren picture (spec 16.9)
    let text = text.replace(
        "[checkpoint]",
        "[[output.slice]]\nname = \"schl\"\nplane = \"z\"\nposition = 0.04\nfield = \"schlieren\"\ncolormap = \"grey\"\ninterval = 10\n[checkpoint]",
    );
    // the values of the same plane as a data file (spec 16.10)
    let text = text.replace(
        "[checkpoint]",
        "[[output.slice_data]]\nname = \"mid\"\nplane = \"z\"\nposition = 0.04\nfields = [\"velocity\", \"pressure\", \"density\", \"vorticity_z\", \"eddy_viscosity\", \"schlieren\"]\ninterval = 10\n[checkpoint]",
    );
    std::fs::write(&path, text).unwrap();
    let mut lines = Vec::new();
    let outcome = run(&path, run_options(Owner::Cpu), &mut |l| {
        println!("{l}");
        lines.push(l)
    })
    .expect("run");
    assert_eq!(outcome.last_step, 20);
    assert_eq!(lines.iter().filter(|l| l.starts_with("slice data of step")).count(), 2, "a line for each of the steps 10 and 20");
    assert!(output.join("slice_data").join("mid_00000010.vti").exists());
    let data = lbm_io::read_slice_data(&output.join("slice_data").join("mid_00000020.vti")).expect("slice data file");
    assert_eq!((data.step, data.plane.position), (Some(20), 0.04));
    assert!(data.time.is_some_and(|t| t > 0.0));
    let names: Vec<&str> = data.arrays.iter().map(|a| a.name.as_str()).collect();
    assert_eq!(names, ["velocity", "pressure", "density", "vorticity_z", "eddy_viscosity", "schlieren"]);
    assert_eq!(data.array("velocity").expect("velocity").components, 3);
    assert_eq!(data.level.len(), data.width * data.height);
    let slices: Vec<String> = std::fs::read_dir(output.join("slices"))
        .expect("slice directory")
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    for name in ["vort_00000010.png", "vort_00000020.png", "temp_00000020.png", "vort_latest.png", "schl_00000020.png"] {
        assert!(slices.iter().any(|s| s == name), "{name} in {slices:?}");
    }
    let vtu = std::fs::read_dir(output.join("vtk"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.to_string_lossy().contains("15"))
        .expect("volume file of step 15");
    let head = String::from_utf8_lossy(&std::fs::read(&vtu).unwrap()[..20000.min(std::fs::metadata(&vtu).unwrap().len() as usize)]).into_owned();
    for name in ["vorticity", "vorticity_magnitude", "q_criterion", "eddy_viscosity", "sensor", "schlieren", "mach"] {
        assert!(head.contains(&format!("Name=\"{name}\"")), "{name} in the volume file");
    }
    // flags are left out and said so once
    assert_eq!(lines.iter().filter(|l| l.contains("are left out") && l.contains("flags")).count(), 1);
    // the derived fields of the flow: the inlet's velocity difference makes vorticity
    let mut sim = stepped(&Config::load(&path).unwrap(), Owner::Cpu, 2, 20);
    assert_eq!(sim.int_arithmetic(), variant == INT64);
    assert_eq!(sim.range_record().unwrap(), 0, "{variant}: inside the range");
    let slice = &Config::load(&path).unwrap().output.slice[0];
    let image = sim.render_slice(slice, &Config::load(&path).unwrap()).expect("slice");
    assert!(image.width > 0 && image.height > 0);
    // the density changes in this flow: the schlieren picture has a range above zero
    let config = Config::load(&path).unwrap();
    let schlieren = config.output.slice.iter().find(|s| s.name == "schl").expect("the schlieren slice");
    let image = sim.render_slice(schlieren, &config).expect("schlieren slice");
    let (low, high) = image.range;
    assert!(low >= 0.0 && high > low && high.is_finite(), "{variant}: schlieren from {low} to {high} 1/m");
    println!("{variant}: schlieren from {low:e} to {high:e} 1/m");
    // the data file of step 20 holds the values the slices of its plane draw at that step
    for (name, field) in [("pressure", lbm_io::config::Field::Pressure), ("schlieren", lbm_io::config::Field::Schlieren)] {
        let mut drawn = slice.clone();
        drawn.field = field;
        let image = sim.render_slice(&drawn, &config).expect("slice of a stored field");
        assert_eq!((data.width as u32, data.height as u32), (image.plot.width, image.plot.height), "{variant} {name}");
        let stored: Vec<f64> = data.scalar(name).expect("stored field").iter().filter(|v| v.is_finite()).map(|&v| f64::from(v)).collect();
        assert_eq!(stored.len(), image.cells, "{variant} {name}: a value for every fluid cell of the plane");
        let (min, max) = stored.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
        let (lo, hi) = image.data_range.expect("values");
        let near = |a: f64, b: f64| (a - b).abs() <= 1e-6 * lo.abs().max(hi.abs());
        assert!(near(min, lo) && near(max, hi), "{variant} {name}: stored {min:e} to {max:e}, drawn {lo:e} to {hi:e}");
    }
    println!("{variant}: the slice data file of step 20 holds the values of the slices of its plane");
    println!("{variant}: derived fields in the volume file, slices drawn");
}

// ------------------------------------------------------------------ the start-up ramp (spec 19)

/// `[startup]` with a ramp of `ramp` steps and, with `schedule`, a jump of the outlet pressure
/// at step 11 and a slower free stream from step 56 over 10 steps.
fn with_ramp(text: &str, ramp: f64, schedule: bool) -> String {
    let config = Config::from_toml_str(text).expect("valid case");
    let dt0 = config.compressible_units().expect("units").dt0;
    let mut extra = format!("[startup]\nramp_time = {:e}\n", ramp * dt0);
    if schedule {
        extra.push_str(&format!(
            "[[schedule]]\nkey = \"boundary.xmax.pressure\"\nstart = {:e}\nvalue = 800.0\nduration = 0.0\n[[schedule]]\nkey = \"frame.free_stream\"\nstart = {:e}\nvalue = [230.0, 0.0, 0.0]\nduration = {:e}\n",
            10.5 * dt0,
            56.0 * dt0,
            10.0 * dt0
        ));
    }
    text.replacen("[compressible]\n", &format!("{extra}[compressible]\n"), 1)
}

#[test]
fn a_ramped_free_stream_reaches_the_free_stream_and_stays_uniform() {
    // the integer path needs a ramp of at least 46 steps at this Mach number (spec 19.2)
    for (variant, ramp) in [(FP64, 30u64), (INT64, 60)] {
        ramped_uniform(variant, ramp);
    }
}

fn ramped_uniform(variant: &str, ramp: u64) {
    let dir = fresh_dir(if variant == FP64 { "comp_ramp_uniform" } else { "comp_ramp_uniform_int64" });
    let text = variant_text(&dir.join("out"), variant, 1000)
        .replace(
            "type = \"velocity_inlet\"\nvelocity = [20.0, 0.0, 5.0]\npressure_gradient = 1000.0",
            "type = \"far_field\"",
        )
        .replace(
            "type = \"pressure_outlet\"\npressure = 500.0\nvelocity_gradient = [10.0, 0.0, 0.0]",
            "type = \"outflow\"",
        );
    let config = Config::from_toml_str(&with_ramp(&text, ramp as f64, false)).expect("valid case");
    let mut sim = CompRun::new(&config, Owner::Cpu, Some(4)).expect("run");
    assert_eq!(sim.commands().ramp_steps(), ramp as f64);
    let (theta, mach) = (0.55, 0.75);
    // the sample shows the velocity at time n (force.md 3.1): the free stream of the ramp at
    // step n, not the velocity of M, which holds half the body force of the coming step
    let at = |n: u64| mach * lbm_sim::ramp::smooth_step(n as f64 / ramp as f64);
    let s0 = sim.sample().unwrap();
    assert!((s0.mach_max - at(0)).abs() < 1e-15, "the fluid starts at rest: {}", s0.mach_max);
    let mut last_energy = s0.energy;
    let mut worst = [0.0f64; 2];
    for step in 1..=ramp + 10 {
        sim.step().unwrap();
        let s = sim.sample().unwrap();
        // the frame accelerates every cell alike: the box stays uniform at the temperature
        // of the reference state, and the work of the force is the kinetic energy it gains
        let want = at(step);
        assert!((s.mach_max - want).abs() < 1e-12, "{variant} step {step}: Mach {} against {want}", s.mach_max);
        assert!((s.theta_min - theta).abs() < 1e-12 && (s.theta_max - theta).abs() < 1e-12, "{variant} step {step}: theta {} .. {}", s.theta_min, s.theta_max);
        assert!(s.mass.abs() < 1e-11, "{variant} step {step}: mass {:e}", s.mass);
        assert!(s.energy >= last_energy || step > ramp, "{variant} step {step}: the energy rises during the ramp");
        worst[0] = worst[0].max((s.mach_max - want).abs() / want.max(1e-300));
        worst[1] = worst[1].max((s.theta_min - theta).abs().max((s.theta_max - theta).abs()));
        last_energy = s.energy;
    }
    assert_eq!(sim.range_record().unwrap(), 0, "{variant}: inside the range");
    let s = sim.sample().unwrap();
    println!(
        "{variant}: ramp over {ramp} steps, {} steps: Mach {} (target {mach}, largest relative difference {:.1e}), theta {} .. {} (largest difference {:.1e}), mass {:e}, energy {:e} from {:e}",
        ramp + 10, s.mach_max, worst[0], s.theta_min, s.theta_max, worst[1], s.mass, s.energy, s0.energy
    );
    assert!(sim.commands().settled_at(ramp + 10));
}

/// Decision A-D1 (spec 17.10): a case that writes neither `[storage]` nor the arithmetic runs
/// on the integer path, with the bits of the case that writes both; the integer path refuses
/// a ramp or a schedule whose body force passes 1/64 per step (spec 19.2), fp64 takes it.
#[test]
fn the_integer_path_is_the_default_and_refuses_a_body_force_past_its_range() {
    let dir = fresh_dir("comp_default_int64");
    let output = dir.join("out");
    let config = Config::from_toml_str(&default_text(&output, 1000)).expect("valid case");
    assert_eq!(config.storage.frac_bits, Some(60));
    let mut by_default = stepped(&config, Owner::Cpu, 2, 10);
    assert!(by_default.int_arithmetic());
    let mut written = stepped(&self::config(&output, INT64), Owner::Cpu, 3, 10);
    assert_eq!(differing(&by_default.state().unwrap(), &written.state().unwrap()), 0, "the default is the written integer path");
    // the run says which arithmetic it uses
    let path = dir.join("case.toml");
    std::fs::write(&path, default_text(&output, 4)).unwrap();
    let mut lines = Vec::new();
    run(&path, run_options(Owner::Cpu), &mut |l| lines.push(l)).expect("run");
    assert!(lines.iter().any(|l| l.starts_with("arithmetic: the integer path")), "{lines:?}");

    // a ramp of 20 steps to Mach 0.75: 1.875 U / 20 = 0.036 per step, past 1/64
    let short = Config::from_toml_str(&with_ramp(&default_text(&output, 1000), 20.0, false)).unwrap();
    match CompRun::new(&short, Owner::Cpu, Some(1)) {
        Ok(_) => panic!("the integer path took a body force past 1/64"),
        Err(e) => {
            println!("refused: {e}");
            assert!(e.to_string().contains("1/64") && e.to_string().contains("times longer"), "{e}");
        }
    }
    let fp = Config::from_toml_str(&with_ramp(&case_text(&output, FP64, 1000), 20.0, false)).unwrap();
    assert!(CompRun::new(&fp, Owner::Cpu, Some(1)).is_ok(), "fp64 takes the short ramp");
    assert!(CompRun::new(&Config::from_toml_str(&with_ramp(&default_text(&output, 1000), 50.0, false)).unwrap(), Owner::Cpu, Some(1)).is_ok());
    // a new free stream without a ramp is one step's body force of 25 m/s
    let jump = default_text(&output, 1000).replacen(
        "[compressible]\n",
        "[[schedule]]\nkey = \"frame.free_stream\"\nstart = 1.0e-4\nvalue = [230.0, 0.0, 0.0]\nduration = 0.0\n[compressible]\n",
        1,
    );
    let e = CompRun::new(&Config::from_toml_str(&jump).unwrap(), Owner::Cpu, Some(1)).err().expect("refused");
    assert!(e.to_string().contains("1/64"), "{e}");
}

#[test]
fn the_ramp_and_the_schedule_give_the_same_bits_everywhere_and_after_a_checkpoint() {
    for storage in [FP64, INT64] {
        let dir = fresh_dir(if storage == FP64 { "comp_ramp_bits_fp64" } else { "comp_ramp_bits_int64" });
        let config = Config::from_toml_str(&with_ramp(&variant_text(&dir.join("out"), storage, 1000), 50.0, true))
            .expect("valid case");
        let mut straight = stepped(&config, Owner::Cpu, 4, 70);
        assert_eq!(straight.range_record().unwrap(), 0, "{storage}: inside the range");
        let want = straight.state().unwrap();
        let want_counters = straight.counters().unwrap();
        assert!(straight.sample().unwrap().finite);
        let mut one = stepped(&config, Owner::Cpu, 1, 70);
        assert_eq!(differing(&one.state().unwrap(), &want), 0, "{storage}: 1 thread");
        // a checkpoint at step 35 (odd, inside the ramp), continued by a new run
        let store = CheckpointStore::new(dir.join("chk"));
        let mut first = stepped(&config, Owner::Cpu, 3, 35);
        let info = first.write_checkpoint(&store, &config, false).expect("checkpoint");
        let mut resumed = CompRun::new(&config, Owner::Cpu, Some(2)).expect("run");
        resumed.restore(&info.path).expect("restore");
        for _ in 35..70 {
            resumed.step().unwrap();
        }
        assert_eq!(differing(&resumed.state().unwrap(), &want), 0, "{storage}: resumed");
        assert_eq!(resumed.counters().unwrap(), want_counters, "{storage}: resumed counters");
        if gpu_present() {
            let mut gpu = stepped(&config, Owner::Gpu, 1, 70);
            assert_eq!(differing(&gpu.state().unwrap(), &want), 0, "{storage}: GPU");
            assert_eq!(gpu.counters().unwrap(), want_counters, "{storage}: GPU counters");
        }
        // the ramp changes the flow: the run without it differs
        let plain = variant_text(&dir.join("out"), storage, 1000);
        let mut unramped = stepped(&Config::from_toml_str(&plain).unwrap(), Owner::Cpu, 4, 70);
        assert!(differing(&unramped.state().unwrap(), &want) > 0);
        println!("{storage}: ramp of 50 steps with a pressure jump and a new free stream: 1 and 4 threads, the checkpoint of step 35 and the GPU give the same bits");
    }
}

// ------------------------------------------------------------------ the start from a file (spec 20)

#[test]
fn a_start_from_the_runs_own_volume_file_has_its_density_velocity_and_temperature() {
    let dir = fresh_dir("comp_initial");
    let output = dir.join("out");
    let path = dir.join("case.toml");
    let text = case_text(&output, FP64, 20)
        .replace("[output.vtk]\ninterval = 15\n", "[output.vtk]\ninterval = 20\nprecision = \"float64\"\ncompress = false\n");
    std::fs::write(&path, &text).unwrap();
    let outcome = run(&path, run_options(Owner::Cpu), &mut |l| println!("{l}")).expect("run");
    assert_eq!(outcome.last_step, 20);
    let mut source = outcome.run;
    let want = source.sample().unwrap();
    let vtu = std::fs::read_dir(output.join("vtk"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.to_string_lossy().ends_with(".vtu"))
        .expect("the volume file of step 20");

    // a new case on the same grid that starts from the file: pressure, velocity, temperature
    let started = text.replacen(
        "[compressible]\n",
        &format!(
            "[initial]\nfile = \"{}\"\n[initial.columns]\ntemperature = \"temperature\"\n[compressible]\n",
            vtu.display().to_string().replace('\\', "/")
        ),
        1,
    );
    let config = Config::from_toml_str(&started).expect("valid start");
    let mut sim = CompRun::new(&config, Owner::Cpu, Some(4)).expect("run from the file");
    for line in sim.initial_summary() {
        println!("{line}");
    }
    let got = sim.sample().unwrap();
    println!(
        "from the file: mass {:e} (source {:e}), momentum {:?} ({:?}), theta {} .. {} ({} .. {}), Mach {} ({})",
        got.mass, want.mass, got.momentum, want.momentum, got.theta_min, got.theta_max, want.theta_min, want.theta_max, got.mach_max, want.mach_max
    );
    let close = |a: f64, b: f64, tol: f64| (a - b).abs() <= tol * b.abs().max(1.0);
    assert!(close(got.mass, want.mass, 1e-11), "mass");
    for c in 0..3 {
        assert!(close(got.momentum[c], want.momentum[c], 1e-11), "momentum {c}");
    }
    assert!(close(got.theta_min, want.theta_min, 1e-12) && close(got.theta_max, want.theta_max, 1e-12));
    assert!(close(got.mach_max, want.mach_max, 1e-12));
    assert!(sim.commands().settled_at(0), "no ramp from a file");
    for _ in 0..20 {
        sim.step().unwrap();
    }
    assert!(sim.sample().unwrap().finite, "the run from the file goes on");

    // the same start on the integer path (the default without [storage]): the values of the
    // file to the rounding of the slots, and the run goes on inside its range
    let int_text = started.replace("[storage]\nformat = \"fp64\"\n", "");
    let mut int = CompRun::new(&Config::from_toml_str(&int_text).expect("valid"), Owner::Cpu, Some(4)).expect("integer path from the file");
    assert!(int.int_arithmetic());
    let gi = int.sample().unwrap();
    println!(
        "integer path from the file: mass {:e}, theta {} .. {}, Mach {}",
        gi.mass, gi.theta_min, gi.theta_max, gi.mach_max
    );
    assert!(close(gi.mass, want.mass, 1e-11), "mass");
    for c in 0..3 {
        assert!(close(gi.momentum[c], want.momentum[c], 1e-11), "momentum {c}");
    }
    assert!(close(gi.theta_min, want.theta_min, 1e-12) && close(gi.theta_max, want.theta_max, 1e-12));
    assert!(close(gi.mach_max, want.mach_max, 1e-12));
    for _ in 0..20 {
        int.step().unwrap();
    }
    assert_eq!(int.range_record().unwrap(), 0, "the integer path from the file stays in its range");

    // equilibrium only: the same macroscopic state, other distributions
    let eq = Config::from_toml_str(&started.replace("[initial.columns]", "equilibrium_only = true\n[initial.columns]")).unwrap();
    let mut eq_sim = CompRun::new(&eq, Owner::Cpu, Some(4)).unwrap();
    let s = eq_sim.sample().unwrap();
    assert!(close(s.mass, want.mass, 1e-11));
    assert!(differing(&eq_sim.state().unwrap(), &CompRun::new(&config, Owner::Cpu, Some(4)).unwrap().state().unwrap()) > 0);

    // a file that is not there
    let missing = Config::from_toml_str(&started.replace(".vtu\"", "_missing.vtu\"")).unwrap();
    match CompRun::new(&missing, Owner::Cpu, Some(1)) {
        Ok(_) => panic!("a missing file was taken"),
        Err(e) => assert!(e.to_string().contains("[initial]"), "{e}"),
    }
}
