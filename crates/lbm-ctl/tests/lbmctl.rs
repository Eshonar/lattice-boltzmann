//! The loop of `examples/fake_sim.rs`, driven for a few seconds with `tools/lbmctl.py`
//! the way a user drives a real run, then stopped and continued from its checkpoint.

mod common;
#[allow(dead_code)]
#[path = "../examples/fake_sim.rs"]
mod fake_sim;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::{config_text, python, repo, rewrite, scratch};
use lbm_ctl::{ControlOptions, Interrupt, StopReason};
use lbm_io::{CheckpointStore, PvdIndex};
use serde_json::Value;

/// Output of the case: a VTK file of the volume every 60 steps and of the wall every
/// 40, a slice every 30, a checkpoint every 50 of which two are kept.
const OUTPUT: &str = r#"[output.vtk]
interval = 60
fields = ["density", "velocity"]

[output.surface]
interval = 40
fields = ["pressure", "wall_shear_stress", "level", "element"]

[[output.slice]]
name = "mid_speed"
plane = "y"
position = 0.5
field = "velocity_magnitude"
interval = 30
outlines = true

[checkpoint]
interval = 50
keep = 2
"#;

struct Output {
    code: i32,
    stdout: String,
    stderr: String,
}

impl Output {
    fn json(&self) -> Value {
        serde_json::from_str(self.stdout.trim())
            .unwrap_or_else(|e| panic!("not JSON ({e}): {:?}", self.stdout))
    }
}

/// Runs `python tools/lbmctl.py --run-dir <run_dir> <args>` and prints what a user
/// would see.
fn lbmctl(run_dir: &Path, args: &[&str]) -> Output {
    let out = python()
        .arg(repo().join("tools").join("lbmctl.py"))
        .arg("--run-dir")
        .arg(run_dir)
        .args(["--timeout", "60"])
        .args(args)
        .output()
        .expect("run tools/lbmctl.py");
    let output = Output {
        code: out.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n"),
        stderr: String::from_utf8_lossy(&out.stderr).replace("\r\n", "\n"),
    };
    println!("$ lbmctl {}", args.join(" "));
    for line in output.stdout.lines().chain(output.stderr.lines()) {
        let short: String = line.chars().take(150).collect();
        println!("    {short}");
    }
    output
}

/// Runs lbmctl for a command that must succeed.
fn ok(run_dir: &Path, args: &[&str]) -> Output {
    let output = lbmctl(run_dir, args);
    assert_eq!(output.code, 0, "lbmctl {args:?} failed: {}", output.stderr);
    output
}

fn status(run_dir: &Path) -> Value {
    ok(run_dir, &["--json", "status"]).json()
}

fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "timed out waiting for {what}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Runs one of the checker scripts of lbm-io on a file the loop wrote.
fn check(script: &str, args: &[&str]) -> String {
    let script = repo()
        .join("crates")
        .join("lbm-io")
        .join("tests")
        .join(script);
    let out = python()
        .arg(&script)
        .args(args)
        .output()
        .expect("run the checker");
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(
        out.status.success(),
        "{} {args:?} failed: {stdout}",
        script.display()
    );
    stdout
}

/// Width and height from the header of a PNG file.
fn png_size(path: &Path) -> (u32, u32) {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(
        &bytes[..8],
        b"\x89PNG\r\n\x1a\n",
        "{} is not a PNG file",
        path.display()
    );
    assert_eq!(&bytes[12..16], b"IHDR");
    let word = |at: usize| u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap());
    (word(16), word(20))
}

fn quiet() -> ControlOptions {
    ControlOptions {
        interrupt: Interrupt::None,
        ..ControlOptions::default()
    }
}

type Log = Arc<Mutex<Vec<String>>>;

/// Starts the loop on its own thread, as the solver would run in its own process.
fn spawn_loop(
    case: &Path,
    step_delay: Duration,
) -> (
    std::thread::JoinHandle<Result<fake_sim::Outcome, String>>,
    Log,
) {
    let log: Log = Arc::default();
    let sink = Arc::clone(&log);
    let case = case.to_path_buf();
    let handle = std::thread::spawn(move || {
        let mut write = |line: String| sink.lock().unwrap().push(line);
        fake_sim::run(&case, quiet(), step_delay, &mut write).map_err(|e| e.to_string())
    });
    (handle, log)
}

fn logged(log: &Log, text: &str) -> bool {
    log.lock().unwrap().iter().any(|line| line.contains(text))
}

#[test]
fn a_running_loop_is_driven_with_lbmctl() {
    let dir = scratch("lbmctl");
    let case = dir.join("case.toml");
    let original = config_text(&dir, "", OUTPUT);
    std::fs::write(&case, &original).unwrap();
    let out = dir.join("out");
    let started = Instant::now();
    let (sim, log) = spawn_loop(&case, Duration::from_millis(10));
    wait_for("control.json", || out.join("control.json").is_file());

    // What can be asked.
    let list = ok(&out, &["list"]);
    for command in [
        "status",
        "get",
        "set",
        "keys",
        "pause",
        "resume",
        "stop",
        "checkpoint",
        "slice",
        "list",
    ] {
        assert!(
            list.stdout.lines().any(|l| l.starts_with(command)),
            "`{command}` is not listed"
        );
    }
    let keys = ok(&out, &["keys"]);
    for pattern in [
        "collision.sigma",
        "fluid.viscosity",
        "devices.balance.*",
        "amr.regrid_interval",
        "run.stop",
    ] {
        assert!(
            keys.stdout.lines().any(|l| l.starts_with(pattern)),
            "`{pattern}` is not a runtime key"
        );
    }
    assert!(!keys.stdout.contains("domain.dx0"));

    // status: the run is going.
    let shown = ok(&out, &["status"]);
    assert!(shown.stdout.contains("running"));
    let first = status(&out);
    assert_eq!(first["case"], "ctl");
    assert_eq!(first["cells"], 4096);
    wait_for("the step to advance", || {
        status(&out)["step"].as_u64() > first["step"].as_u64()
    });

    // get and set.
    assert_eq!(
        ok(&out, &["get", "collision.sigma"]).stdout.trim(),
        "collision.sigma = 0.98"
    );
    assert!(
        ok(&out, &["get", "domain.dx0"])
            .stdout
            .contains("fixed while running")
    );
    let set = ok(&out, &["set", "collision.sigma", "0.9"]);
    assert!(
        set.stdout.starts_with("collision.sigma: 0.98 -> 0.9"),
        "{}",
        set.stdout
    );
    assert_eq!(
        ok(&out, &["get", "collision.sigma"]).stdout.trim(),
        "collision.sigma = 0.9"
    );
    ok(&out, &["set", "fluid.viscosity", "2e-3"]);
    ok(&out, &["set", "devices.balance.tolerance", "0.2"]);
    ok(&out, &["set", "boundary.zmax.velocity", "[0.5, 0.0, 0.0]"]);
    ok(&out, &["set", "output.slice[0].interval", "20"]);
    ok(&out, &["set", "run.max_steps", "100000"]);
    assert!(
        ok(&out, &["unset", "run.max_steps"])
            .stdout
            .contains("100000 -> (not set)")
    );
    let whole = ok(&out, &["--json", "get"]).json();
    assert_eq!(whole["config"]["fluid"]["viscosity"], 2.0e-3);
    assert_eq!(whole["config"]["boundary"]["zmax"]["velocity"][0], 0.5);
    assert_eq!(whole["config"]["output"]["slice"][0]["interval"], 20);
    assert!(logged(&log, "applied: collision.sigma: 0.98 -> 0.9"));

    // What is refused: exit code 1 and the reason.
    let refused = lbmctl(&out, &["set", "domain.dx0", "0.5"]);
    assert_eq!(refused.code, 1);
    assert!(
        refused
            .stderr
            .contains("cannot be changed while the run is in progress")
    );
    let refused = lbmctl(&out, &["set", "collision.sigma", "7"]);
    assert_eq!(refused.code, 1);
    assert!(refused.stderr.contains("between 0 and 1"));
    let refused = lbmctl(&out, &["set", "collision.sigmma", "0.5"]);
    assert_eq!(refused.code, 1);
    assert!(refused.stderr.contains("bad_key"));
    let raw = lbmctl(&out, &["raw", "{\"cmd\": \"explode\"}"]);
    assert_eq!(raw.code, 1);
    assert_eq!(raw.json()["error"]["code"], "unknown_command");
    assert_eq!(lbmctl(&out, &["slice"]).code, 2);

    // pause: the step stands still, and checkpoints and slices still work.
    let paused = ok(&out, &["pause"]);
    assert!(paused.stdout.starts_with("paused at step"));
    let held = status(&out);
    assert_eq!(held["state"], "paused");
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(status(&out)["step"], held["step"], "a paused run went on");

    let written = ok(&out, &["--json", "checkpoint"]).json();
    assert_eq!(written["step"], held["step"]);
    let checkpoint = PathBuf::from(written["path"].as_str().unwrap());
    let checked: Value =
        serde_json::from_str(&check("check_chk.py", &[written["path"].as_str().unwrap()])).unwrap();
    assert_eq!(checked["ok"], true);
    assert_eq!(checked["step"], held["step"]);
    println!(
        "    checkpoint {} read back by check_chk.py: {} sections, {} bytes",
        checkpoint.file_name().unwrap().to_string_lossy(),
        checked["sections"].as_array().unwrap().len(),
        written["bytes"]
    );
    assert_eq!(status(&out)["last_checkpoint"]["path"], written["path"]);

    let drawn = ok(&out, &["--json", "slice", "--name", "mid_speed"]).json();
    let image = PathBuf::from(drawn["path"].as_str().unwrap());
    assert_eq!(
        png_size(&image),
        (
            drawn["width"].as_u64().unwrap() as u32,
            drawn["height"].as_u64().unwrap() as u32
        )
    );
    assert!(drawn["range"][1].as_f64().unwrap() > drawn["range"][0].as_f64().unwrap());
    let other = ok(
        &out,
        &[
            "--json",
            "slice",
            "--plane",
            "x",
            "--position",
            "0.3",
            "--field",
            "velocity_x",
            "--colormap",
            "diverging",
            "--range=-0.5,0.5",
            "--scale",
            "8",
            "--name",
            "probe",
        ],
    )
    .json();
    assert_eq!(other["range"], serde_json::json!([-0.5, 0.5]));
    let (width, height) = png_size(Path::new(other["path"].as_str().unwrap()));
    println!(
        "    slice probe: {width}x{height} px; slice mid_speed: {:?} px",
        png_size(&image)
    );
    assert!(width >= 16 * 8 && height >= 16 * 8, "16 cells at 8 px each");
    // A field this solver does not have is an error, not a crash.
    let missing = lbmctl(
        &out,
        &["slice", "--name", "mid_speed", "--field", "temperature"],
    );
    assert_eq!(missing.code, 1);
    assert!(missing.stderr.contains("no field `temperature`"));

    let resumed = ok(&out, &["resume"]);
    assert!(resumed.stdout.starts_with("running at step"));
    wait_for("the run to go on", || {
        status(&out)["step"].as_u64() > held["step"].as_u64()
    });

    // An edit of the configuration file is picked up; what was set with lbmctl stays.
    rewrite(&case, &original.replace("interval = 60", "interval = 45"));
    wait_for("the edit to be applied", || {
        logged(&log, "applied: output.vtk.interval: 60 -> 45")
    });
    assert_eq!(
        ok(&out, &["get", "output.vtk.interval"]).stdout.trim(),
        "output.vtk.interval = 45"
    );
    assert_eq!(
        ok(&out, &["get", "collision.sigma"]).stdout.trim(),
        "collision.sigma = 0.9"
    );
    // A file caught in the middle of being saved does not disturb the run.
    rewrite(&case, &original[..original.find("dx0").unwrap() + 6]);
    wait_for("the broken file to be reported", || {
        logged(&log, "is not used")
    });
    let before = status(&out);
    assert_eq!(before["state"], "running");
    wait_for("the run to go on", || {
        status(&out)["step"].as_u64() > before["step"].as_u64()
    });
    rewrite(&case, &original.replace("interval = 60", "interval = 45"));

    // Let it reach its first VTK file, then stop it.
    wait_for("step 45", || status(&out)["step"].as_u64() >= Some(45));
    let stopped = ok(&out, &["stop"]);
    assert!(
        stopped.stdout.starts_with("stopped (stop command received"),
        "{}",
        stopped.stdout
    );
    let outcome = sim.join().unwrap().unwrap();
    let seconds = started.elapsed().as_secs_f64();
    println!("--- log of the loop ---");
    for line in log.lock().unwrap().iter() {
        println!("    {}", line.replace('\n', "\n    "));
    }
    println!(
        "the loop ran {} steps in {seconds:.1} s and stopped: {}",
        outcome.last_step, outcome.finalised.reason
    );

    // The run ended for one reason, with the checkpoint of its last step on disk.
    assert_eq!(outcome.finalised.reason, StopReason::Command);
    assert_eq!(outcome.finalised.checkpoint.step, outcome.last_step);
    assert!(
        stopped
            .stdout
            .contains(&outcome.finalised.checkpoint.path.display().to_string())
    );
    let final_path = outcome.finalised.checkpoint.path.display().to_string();
    let checked: Value = serde_json::from_str(&check("check_chk.py", &[&final_path])).unwrap();
    assert_eq!(checked["step"], outcome.last_step);
    let store = CheckpointStore::new(out.join("checkpoints"));
    assert_eq!(store.latest().unwrap().unwrap().step, outcome.last_step);
    assert_eq!(store.pointer().unwrap().step, outcome.last_step);
    assert!(store.list().unwrap().len() <= 2, "checkpoint.keep = 2");

    // Nothing says "running" any more.
    assert!(!out.join("control.json").exists());
    let gone = lbmctl(&out, &["status"]);
    assert_eq!(gone.code, 2);
    assert!(gone.stderr.contains("no run is active"));

    // The output a user looks at afterwards.
    assert!(out.join("slices").join("mid_speed_latest.png").is_file());
    let pvd = PvdIndex::open(out.join("ctl.pvd")).unwrap();
    assert!(!pvd.entries().is_empty());
    let pvd_path = out.join("ctl.pvd").display().to_string();
    println!("    {}", check("check_vtu.py", &["pvd", &pvd_path]).trim());
    // The wall has its own series: 256 floor cells, two triangles each.
    let wall = PvdIndex::open(out.join("ctl_wall.pvd")).unwrap();
    assert!(!wall.entries().is_empty());
    assert_eq!(wall.entries()[0].file, "vtk/ctl_wall_00000040.vtp");
    let wall_path = out.join("ctl_wall.pvd").display().to_string();
    let listed: Value = serde_json::from_str(&check("check_vtu.py", &["pvd", &wall_path])).unwrap();
    assert!(
        listed["entries"]
            .as_array()
            .unwrap()
            .iter()
            .all(|e| e["exists"] == true)
    );
    let first = std::fs::read(out.join("vtk").join("ctl_wall_00000040.vtp")).unwrap();
    let header = String::from_utf8_lossy(&first[..600]);
    assert!(
        header.contains("NumberOfPoints=\"1536\"") && header.contains("NumberOfPolys=\"512\""),
        "{header}"
    );
    println!(
        "    wall surface: {} files of 512 triangles",
        wall.entries().len()
    );

    // Started again, the run continues from that checkpoint and ends at its limit.
    let limit = outcome.last_step + 10;
    rewrite(&case, &format!("{original}\n[run]\nmax_steps = {limit}\n"));
    let (again, log) = spawn_loop(&case, Duration::from_millis(1));
    let continued = again.join().unwrap().unwrap();
    for line in log.lock().unwrap().iter() {
        println!("    {line}");
    }
    assert!(logged(&log, "continuing from"));
    assert_eq!(continued.first_step, outcome.last_step);
    assert_eq!(continued.last_step, limit);
    assert_eq!(
        continued.finalised.reason,
        StopReason::StepLimit { max_steps: limit }
    );
}

#[test]
fn a_run_continued_from_its_checkpoint_matches_an_uninterrupted_one() {
    let run = |dir: &Path, max_steps: u64| {
        let extra = format!("{OUTPUT}\n[run]\nmax_steps = {max_steps}\n")
            .replace("interval = 60", "interval = 10");
        let case = dir.join("case.toml");
        std::fs::write(&case, config_text(dir, "tcp = false", &extra)).unwrap();
        let mut sink = |_: String| {};
        fake_sim::run(&case, quiet(), Duration::ZERO, &mut sink).unwrap()
    };

    let whole = run(&scratch("restart_whole"), 60);
    let dir = scratch("restart_split");
    let first = run(&dir, 25);
    let second = run(&dir, 47);
    let third = run(&dir, 60);
    println!(
        "uninterrupted: steps 0..{} state CRC {:08x}; in three parts ({}..{}, {}..{}, {}..{}): {:08x}",
        whole.last_step,
        whole.state_crc,
        first.first_step,
        first.last_step,
        second.first_step,
        second.last_step,
        third.first_step,
        third.last_step,
        third.state_crc
    );
    assert_eq!((first.first_step, first.last_step), (0, 25));
    assert_eq!((second.first_step, second.last_step), (25, 47));
    assert_eq!((third.first_step, third.last_step), (47, 60));
    assert_ne!(first.state_crc, whole.state_crc);
    assert_eq!(
        third.state_crc, whole.state_crc,
        "the continued run differs from the uninterrupted one"
    );
    assert_eq!(
        third.finalised.checkpoint.time.to_bits(),
        whole.finalised.checkpoint.time.to_bits()
    );

    // The time series of the two runs lists the same files at the same times.
    let series = |name: &str| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join("lbm-ctl")
            .join(name)
            .join("out");
        let entries: Vec<(u64, String)> = PvdIndex::open(dir.join("ctl.pvd"))
            .unwrap()
            .entries()
            .iter()
            .map(|e| (e.time.to_bits(), e.file.clone()))
            .collect();
        entries
    };
    let expected = series("restart_whole");
    assert_eq!(expected.len(), 6);
    assert_eq!(series("restart_split"), expected);
}

/// The real thing for the interrupt: the example binary as its own process, a console
/// control event sent to it, and the Ctrl+C handler of the `ctrlc` crate. The event is
/// Ctrl+Break because Windows delivers Ctrl+C only to a whole console; both arrive at
/// the same handler.
#[cfg(windows)]
#[test]
fn the_example_binary_writes_its_checkpoint_when_it_is_interrupted() {
    use std::os::windows::process::CommandExt;
    use std::process::{Command, Stdio};

    const CREATE_NEW_PROCESS_GROUP: u32 = 0x200;
    const CTRL_BREAK_EVENT: u32 = 1;
    unsafe extern "system" {
        fn GenerateConsoleCtrlEvent(event: u32, process_group: u32) -> i32;
    }

    // Cargo puts the examples in `examples` of the profile directory, which is some
    // levels above this test binary.
    let test_binary = std::env::current_exe().unwrap();
    let example = test_binary
        .ancestors()
        .map(|dir| dir.join("examples").join("fake_sim.exe"))
        .find(|path| path.is_file())
        .unwrap_or_else(|| {
            panic!(
                "examples/fake_sim.exe was not found above {}; `cargo test -p lbm-ctl --release` \
                 builds it, a run with `--test lbmctl` alone does not",
                test_binary.display()
            )
        });

    let dir = scratch("interrupt");
    let case = dir.join("case.toml");
    std::fs::write(&case, config_text(&dir, "", "")).unwrap();
    let out = dir.join("out");
    let mut child = Command::new(&example)
        .arg(&case)
        .args(["--step-ms", "10"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .creation_flags(CREATE_NEW_PROCESS_GROUP)
        .spawn()
        .unwrap();
    wait_for("control.json of the example", || {
        out.join("control.json").is_file()
    });
    wait_for("a few steps", || status(&out)["step"].as_u64() >= Some(20));

    let sent = Instant::now();
    // SAFETY: a plain Win32 call with two integers; the group is the child just made.
    let delivered = unsafe { GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, child.id()) };
    if delivered == 0 {
        child.kill().unwrap();
        child.wait().unwrap();
        println!("SKIPPED: this process has no console to send the event through");
        return;
    }
    let code = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status.code();
        }
        if sent.elapsed() > Duration::from_secs(20) {
            child.kill().unwrap();
            panic!("the example did not stop within 20 s of the interrupt");
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    let waited = sent.elapsed();
    let output = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    for line in stdout.lines() {
        println!("    {line}");
    }
    println!(
        "    exit code {code:?}, {:.0} ms after the event",
        waited.as_secs_f64() * 1e3
    );
    assert_eq!(
        code,
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(stdout.contains("interrupted from the keyboard"));
    let latest = CheckpointStore::new(out.join("checkpoints"))
        .latest()
        .unwrap()
        .unwrap();
    assert!(latest.step >= 20);
    assert!(stdout.contains(&format!("(step {})", latest.step)));
    assert!(!out.join("control.json").exists());
}
