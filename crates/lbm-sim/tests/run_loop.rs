//! The time loop: output files, the final checkpoint, runtime changes and stop sources.

mod common;

use std::path::Path;

use common::{Case, advance, run_options, run_options_with_probe};
use lbm_ctl::StopReason;
use lbm_io::{CheckpointReader, OutputLayout};
use lbm_sim::{Owner, SimError, SimOptions, Simulation, history_path, run};

/// The value of an attribute like `NumberOfCells="512"` in the head of a VTK file.
fn attribute(path: &Path, name: &str) -> u64 {
    let bytes = std::fs::read(path).unwrap();
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(4096)]).into_owned();
    let start = head.find(&format!("{name}=\"")).expect("attribute") + name.len() + 2;
    let end = start + head[start..].find('"').unwrap();
    head[start..end].parse().unwrap()
}

#[test]
fn run_writes_output_history_and_a_final_checkpoint() {
    let mut case = Case::cube("output", 8);
    case.max_steps = 60;
    case.vtk_interval = 20;
    case.slice_interval = 30;
    case.checkpoint_interval = 25;
    let (path, output) = case.write("output");
    let mut options = run_options(Owner::Gpu);
    options.sample_interval = Some(15);
    let mut log = Vec::new();
    let mut outcome = run(&path, options, &mut |line| log.push(line)).unwrap();

    assert_eq!(
        outcome.finalised.reason,
        StopReason::StepLimit { max_steps: 60 }
    );
    assert_eq!(outcome.finalised.checkpoint.step, 60);
    assert_eq!((outcome.first_step, outcome.last_step), (0, 60));
    assert!(!outcome.steady && !outcome.diverged);
    let layout = OutputLayout::for_config(&case_config(&path));
    assert_eq!(layout.root(), output);

    // volume files: fluid cells only, one entry each in the .pvd index
    let fluid = outcome.sim.fluid_cells(0);
    for step in [20, 40, 60] {
        let vtu = layout.vtu_path(step);
        assert_eq!(attribute(&vtu, "NumberOfCells"), fluid, "{}", vtu.display());
    }
    assert!(!layout.vtu_path(0).exists());
    let pvd = std::fs::read_to_string(layout.pvd_path()).unwrap();
    assert_eq!(pvd.matches("<DataSet").count(), 3);
    // slices, numbered and latest
    assert!(layout.slice_path("speed", 30).exists());
    assert!(layout.slice_path("speed", 60).exists());
    assert!(layout.slice_latest_path("speed").exists());
    // checkpoints: 25, 50 and the final one, of which `keep = 2` remain
    let kept: Vec<String> = std::fs::read_dir(layout.checkpoint_dir())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".chk"))
        .collect();
    assert_eq!(kept.len(), 2, "{kept:?}");
    // history: step 0 and every 15 steps
    let history = std::fs::read_to_string(history_path(&layout)).unwrap();
    let steps: Vec<&str> = history
        .lines()
        .skip(1)
        .map(|l| l.split(',').next().unwrap())
        .collect();
    assert_eq!(steps, ["0", "15", "30", "45", "60"]);
    assert_eq!(outcome.history.len(), 5);

    // what the final checkpoint holds
    let mut reader = CheckpointReader::open(&outcome.finalised.checkpoint.path).unwrap();
    let sections: Vec<String> = reader
        .sections()
        .iter()
        .map(|s| {
            format!(
                "{} ({} x {} bytes)",
                s.name,
                s.count,
                s.bytes / s.count.max(1)
            )
        })
        .collect();
    println!(
        "final checkpoint of an 8^3 cavity: {} bytes",
        outcome.finalised.checkpoint.bytes
    );
    println!("  sections: {}", sections.join(", "));
    println!("  meta: {}", reader.meta());
    assert_eq!(
        reader.read_vec::<u8>("level0/flags").unwrap(),
        outcome.sim.flags(0)
    );
    outcome.sim.sync_distributions().unwrap();
    assert_eq!(
        reader.read_vec::<u64>("level0/f").unwrap(),
        outcome.sim.distribution_bits(0)
    );
    assert!(
        reader
            .read_text("config.toml")
            .unwrap()
            .contains("name = \"output\"")
    );
    reader.verify().unwrap();

    // the solid layer appears in a volume file only on request
    let mut with_solid = case.clone();
    with_solid.solid_cells = true;
    let config = with_solid.config();
    let written = outcome
        .sim
        .write_volume(&config, &output.join("with_solid.vtu"))
        .unwrap();
    println!(
        "volume file: {fluid} cells for {fluid} fluid cells; with output.vtk.solid_cells = true {} cells (fluid + the {} wall cells)",
        written.summary.cells,
        10 * 10 * 10 - 8 * 8 * 8
    );
    assert_eq!(written.summary.cells, 10 * 10 * 10);
    assert!(written.skipped.is_empty());
}

fn case_config(path: &Path) -> lbm_io::Config {
    lbm_io::Config::load(path).unwrap()
}

/// The configuration file is edited while the run is in progress: the lid speed, the
/// viscosity and an output interval change, then the `STOP` file ends the run.
#[test]
fn runtime_keys_are_applied_and_the_stop_file_ends_the_run() {
    let mut case = Case::cube("runtime", 8);
    case.max_steps = 50_000_000; // never reached: the test stops the run
    let (path, output) = case.write("runtime");
    let mut changed = case.clone();
    changed.lid = [0.5, 0.25, 0.0];
    changed.viscosity = 0.02;
    changed.vtk_interval = 7;
    let edited = changed.toml(&output);
    let stop_file = OutputLayout::for_config(&case.config_in(&output)).stop_file();

    // watched as in a real run: by the probe thread of the control
    let mut options = run_options_with_probe(Owner::Cpu);
    options.sample_interval = Some(200);
    let mut log: Vec<String> = Vec::new();
    let mut state = 0;
    let outcome = run(&path, options, &mut |line| {
        if state == 0 && line.starts_with("step ") {
            std::fs::write(&path, &edited).unwrap();
            state = 1;
        } else if state == 1 && line.starts_with("configuration changed") {
            state = 2;
        } else if state == 2 && line.starts_with("step ") {
            // at least one sample after the change, so volume files had time to appear
            std::fs::write(&stop_file, "").unwrap();
            state = 3;
        }
        log.push(line);
    })
    .unwrap();

    let change = log
        .iter()
        .find(|l| l.starts_with("configuration changed"))
        .expect("change logged");
    println!("{change}");
    println!(
        "stopped at step {}: {}",
        outcome.last_step, outcome.finalised.reason
    );
    assert_eq!(outcome.finalised.reason, StopReason::StopFile);
    assert_eq!(outcome.finalised.checkpoint.step, outcome.last_step);
    // the new lid velocity is in the wall table: 0.05 lattice units per m/s
    let lid_rows: Vec<[f64; 3]> = outcome
        .sim
        .wall_table(0)
        .iter()
        .copied()
        .filter(|u| *u != [0.0; 3])
        .collect();
    assert_eq!(lid_rows.len(), 9);
    assert!(
        lid_rows.iter().all(|u| *u == [0.025, 0.0125, 0.0]),
        "{lid_rows:?}"
    );
    // the new viscosity: 0.02 m^2/s * dt / dx^2 = 0.02 * 0.05 * 8
    let nu = outcome.sim.params(0).nu;
    println!(
        "lattice viscosity after the change: {nu} (expected {})",
        0.02 * 0.05 * 8.0
    );
    assert!((nu - 0.008).abs() < 1e-15);
    // the new output interval produced volume files
    let layout = OutputLayout::for_config(&case.config_in(&output));
    assert!(std::fs::read_dir(layout.vtk_dir()).unwrap().count() > 0);
    // the checkpoint carries the configuration that was in effect
    let mut reader = CheckpointReader::open(&outcome.finalised.checkpoint.path).unwrap();
    let stored = reader.read_text("config.toml").unwrap();
    assert!(stored.contains("0.25"), "{stored}");
}

/// Changing the runtime keys through `apply_runtime` at step n equals restarting at
/// step n with the changed configuration.
#[test]
fn a_runtime_change_equals_a_restart_with_the_new_configuration() {
    let case = Case::cube("apply", 8);
    let mut changed = case.clone();
    changed.lid = [0.0, -0.8, 0.0];
    changed.viscosity = 0.004;
    let store = lbm_io::CheckpointStore::new(common::fresh_dir("apply"));

    let mut live = case.simulation(Owner::Gpu);
    advance(&mut live, 40);
    let info = live
        .write_checkpoint(&store, &case.config(), false)
        .unwrap();
    live.apply_runtime(&changed.config()).unwrap();
    advance(&mut live, 60);

    let mut restarted = changed.simulation(Owner::Gpu);
    restarted.restore(&info.path).unwrap();
    advance(&mut restarted, 60);
    let different = common::differing(
        &common::distribution_bits(&mut live),
        &common::distribution_bits(&mut restarted),
    );
    println!(
        "lid and viscosity changed at step 40, 60 more steps: {different} distribution slots differ from a restart with the new values"
    );
    assert_eq!(different, 0);
}

#[test]
fn configurations_beyond_this_milestone_are_refused() {
    let case = Case::cube("unsupported", 8);
    let text = case.toml(Path::new("unused"));
    let refused = |extra: &str, named: &str| {
        let config = lbm_io::Config::from_toml_str(&format!("{text}\n{extra}"))
            .expect("valid configuration");
        match Simulation::new(&config, &SimOptions::default()) {
            Err(SimError::Unsupported(what)) => {
                println!("refused: {what}");
                assert!(what.contains(named), "`{what}` does not name `{named}`");
            }
            other => panic!("expected a refusal, got {:?}", other.err()),
        }
    };
    refused("[amr]\nmax_level = 1\n", "refinement");
    // open faces and the free stream run (tests/farfield.rs); the viscosity of an
    // absorbing layer does not
    refused(
        "[boundary.xmin]\ntype = \"far_field\"\n[boundary.xmin.layer]\nkind = \"sponge\"\nthickness = 0.25\nviscosity_added = 0.01\nviscosity_thickness = 0.25\n",
        "boundary.xmin.layer.viscosity_added",
    );
    // keys that load without error and that the solver does not implement
    refused(
        "[frame]\naxis = [0.0, 0.0, 1.0]\norigin = [0.5, 0.5, 0.5]\nomega = 0.1\n",
        "[frame]",
    );
    refused(
        "[[rotating_wall]]\nface = \"zmax\"\naxis = [0.0, 0.0, 1.0]\norigin = [0.5, 0.5, 1.0]\nomega = 0.1\n",
        "[[rotating_wall]]",
    );
    refused(
        "[[schedule]]\nkey = \"boundary.zmax.velocity\"\nstart = 1.0\nvalue = [0.5, 0.0, 0.0]\n",
        "[[schedule]]",
    );
    refused("[initial]\nfile = \"solution.csv\"\n", "[initial]");
}

/// The head of the array `name` in a volume file: its `<DataArray ...>` tag.
fn array_tag(path: &Path, name: &str) -> String {
    let bytes = std::fs::read(path).unwrap();
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(8192)]).into_owned();
    let at = head
        .find(&format!("Name=\"{name}\""))
        .unwrap_or_else(|| panic!("no array `{name}` in {}", path.display()));
    let start = head[..at].rfind('<').unwrap();
    let end = at + head[at..].find('>').unwrap();
    head[start..=end].to_string()
}

/// `run.steady_tolerance` ends the run without `--steady`, and `output.vtk.precision`
/// decides the number format of the volume files.
#[test]
fn the_steady_tolerance_and_the_volume_precision_of_the_configuration_are_honoured() {
    let mut case = Case::cube("steady_key", 8);
    case.max_steps = 40_000;
    case.vtk_interval = 400;
    let dir = common::fresh_dir("steady_key");
    let output = dir.join("out");
    let with_keys = |tolerance: Option<f64>, precision: &str| {
        let mut text = case.toml(&output).replace(
            "compress = true",
            &format!("compress = true\nprecision = \"{precision}\""),
        );
        // the file ends inside [run]
        if let Some(tolerance) = tolerance {
            text.push_str(&format!("steady_tolerance = {tolerance:e}\n"));
        }
        text
    };
    let path = dir.join("case.toml");
    std::fs::write(&path, with_keys(Some(1e-3), "float64")).unwrap();
    let mut options = run_options(Owner::Gpu);
    options.sample_interval = Some(80);
    assert!(options.steady.is_none());
    let mut log = Vec::new();
    let outcome = run(&path, options, &mut |line| log.push(line)).unwrap();
    let last = outcome.history.last().unwrap();
    println!(
        "8^3 cavity, run.steady_tolerance = 1e-3: stopped at step {} of at most 40000 ({:?}); change of the velocity per convective time in the last sample {:.3e}",
        outcome.last_step,
        outcome.finalised.reason,
        last.change_max.unwrap()
    );
    assert!(outcome.steady && !outcome.diverged);
    assert!(outcome.last_step < 40_000);
    assert!(last.change_max.unwrap() < 1e-3);

    let layout = OutputLayout::for_config(&case_config(&path));
    let double = array_tag(&layout.vtu_path(400), "density");
    let single_path = dir.join("single.vtu");
    let mut sim = outcome.sim;
    let single_config =
        lbm_io::Config::from_toml_str(&with_keys(None, "float32")).expect("valid configuration");
    sim.write_volume(&single_config, &single_path).unwrap();
    let single = array_tag(&single_path, "density");
    println!("density with output.vtk.precision = \"float64\": {double}");
    println!("density with output.vtk.precision = \"float32\": {single}");
    assert!(double.contains("Float64"), "{double}");
    assert!(single.contains("Float32"), "{single}");
}

/// A lid at Mach 0.7 with next to no viscosity blows up within a hundred steps. The run
/// must notice, stop through the one stop path, and leave a checkpoint that a restart
/// does not continue from.
#[test]
fn a_diverged_run_stops_and_marks_its_checkpoint() {
    let mut case = Case::cube("diverged", 16);
    case.lattice_velocity = 0.4;
    case.viscosity = 1e-5;
    case.max_steps = 5000;
    case.restart = "auto";
    let (path, _) = case.write("diverged");
    let mut options = run_options(Owner::Gpu);
    options.sample_interval = Some(50);
    let outcome = run(&path, options.clone(), &mut |_| {}).unwrap();
    println!(
        "stopped at step {}: {}",
        outcome.last_step, outcome.finalised.reason
    );
    assert!(outcome.diverged);
    assert!(outcome.last_step < 5000);
    assert!(matches!(
        outcome.finalised.reason,
        StopReason::Solver { .. }
    ));
    let reader = CheckpointReader::open(&outcome.finalised.checkpoint.path).unwrap();
    assert_eq!(reader.meta()["diverged"], true);
    drop(outcome);
    match run(&path, options, &mut |_| {}) {
        Err(SimError::CheckpointMismatch { reason, .. }) => println!("restart refused: {reason}"),
        other => panic!("expected a refusal, got {:?}", other.err()),
    }
}

/// A case is run again from the start in the output directory of a longer earlier run.
/// The checkpoints of the earlier run lie in this run's future; left in place, the
/// rotation would delete the new checkpoint in their favour. The history starts again
/// too.
#[test]
fn a_new_start_sets_the_checkpoints_of_an_earlier_run_aside() {
    let mut case = Case::cube("again", 8);
    case.max_steps = 100;
    let (path, output) = case.write("again");
    let first = run(&path, run_options(Owner::Cpu), &mut |_| {}).unwrap();
    assert_eq!(first.finalised.checkpoint.step, 100);
    drop(first);

    case.max_steps = 40;
    std::fs::write(&path, case.toml(&output)).unwrap();
    let mut log = Vec::new();
    let second = run(&path, run_options(Owner::Cpu), &mut |line| log.push(line)).unwrap();
    assert_eq!(second.finalised.checkpoint.step, 40);
    let layout = OutputLayout::for_config(&case.config_in(&output));
    let directory = layout.checkpoint_dir();
    assert!(directory.join("chk_0000000040.chk").exists());
    assert!(!directory.join("chk_0000000100.chk").exists());
    assert!(
        directory
            .join("replaced")
            .join("chk_0000000100.chk")
            .exists()
    );
    let note = log
        .iter()
        .find(|l| l.contains("was moved to"))
        .expect("the move is logged");
    println!("{note}");

    let history = std::fs::read_to_string(history_path(&layout)).unwrap();
    let steps: Vec<u64> = history
        .lines()
        .skip(1)
        .filter_map(|line| line.split(',').next()?.parse().ok())
        .collect();
    println!("history of the second run: steps {steps:?}");
    assert_eq!(steps.iter().filter(|step| **step == 0).count(), 1);
    assert!(steps.iter().all(|step| *step <= 40));
}

/// A run on both devices with the load balancing at work, restarted in the middle, ends
/// with the distributions of a run on the GPU alone, and writes the trace of the
/// controller.
#[test]
fn a_run_on_both_devices_equals_a_run_on_one_and_writes_the_balance_trace() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let mut case = Case::cube("both_run", 16);
    case.max_steps = 300;
    case.balance = "enabled = true\nwindow = 5\ntolerance = 0.02\nmax_patches = 40";
    let (path_one, _) = case.write("both_run_gpu");
    let one = run(&path_one, run_options(Owner::Gpu), &mut |_| {}).unwrap();
    let f_of = |outcome: &lbm_sim::RunOutcome| {
        CheckpointReader::open(&outcome.finalised.checkpoint.path)
            .unwrap()
            .read_vec::<u64>("level0/f")
            .unwrap()
    };
    let expected = f_of(&one);
    drop(one);

    // both devices from a cut far from where it belongs; the first run stops at 140
    let both_options = || {
        let mut options = run_options(Owner::Both);
        options.sim.balance = None;
        options.sim.gpu_share = Some(0.3);
        // on a grid this small a move never pays for itself by the clock
        options.sim.balance_tuning.horizon = 1e9;
        options
    };
    case.max_steps = 140;
    let (path, output) = case.write("both_run");
    let mut log = Vec::new();
    let first = run(&path, both_options(), &mut |line| log.push(line)).unwrap();
    let cut_at_140 = first.sim.split(0).unwrap();
    drop(first);
    case.max_steps = 300;
    case.restart = "auto";
    std::fs::write(&path, case.toml(&output)).unwrap();
    let second = run(&path, both_options(), &mut |line| log.push(line)).unwrap();
    assert_eq!((second.first_step, second.last_step), (140, 300));
    let got = f_of(&second);
    let different = common::differing(&expected, &got);

    let layout = OutputLayout::for_config(&case_config(&path));
    let trace = std::fs::read_to_string(lbm_sim::balance_path(&layout)).unwrap();
    let mut lines = trace.lines();
    assert_eq!(lines.next(), Some(lbm_sim::TRACE_HEADER));
    let decisions: Vec<&str> = lines.collect();
    let moves = decisions.iter().filter(|l| l.contains(",move,")).count();
    println!(
        "16^3 cavity, {} patches, 300 steps with a restart at 140: cut {} at the start, {cut_at_140} at step 140, {} at the end; {} decisions in balance.csv, {moves} of them moves; {different} of {} distribution slots differ from the run on the GPU alone",
        second.sim.level_patches(0),
        (0.3 * second.sim.level_patches(0) as f64).round(),
        second.sim.split(0).unwrap(),
        decisions.len(),
        expected.len()
    );
    assert_eq!(different, 0);
    assert!(moves > 0, "the controller never moved the cut");
    assert!(
        log.iter()
            .any(|line| line.contains("the GPU and the CPU share the grid")),
        "the log does not say what computes: {log:?}"
    );
    // the steps of the decisions go on over the restart
    let steps: Vec<u64> = decisions
        .iter()
        .filter_map(|l| l.split(',').next()?.parse().ok())
        .collect();
    assert!(steps.windows(2).all(|w| w[0] < w[1]), "{steps:?}");
    assert!(steps.iter().any(|s| *s < 140) && steps.iter().any(|s| *s > 140));
}
