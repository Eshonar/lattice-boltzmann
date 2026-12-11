//! `RunControl`: every stop source ends in one `StopReason`, a run cannot be finalised
//! without a checkpoint, and commands and file edits reach the solver as actions.

mod common;

use std::net::{Ipv4Addr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use common::{
    Client, config_text, error_code, modified, result, rewrite, rewrite_keeping_the_stamp, scratch,
};
use lbm_ctl::{
    Action, ChangeSource, ConfigWatcher, ControlError, ControlOptions, FinaliseError, Interrupt,
    Progress, RunControl, SliceDone, StopReason,
};
use lbm_io::config::FloatPrecision;
use lbm_io::{CheckpointError, CheckpointInfo, CheckpointStore, OutputLayout};
use serde_json::{Value, json};

/// No Ctrl+C handler, no file probe and no settle time: `poll` asks the file system
/// itself at every call, so a test sees the effect of what it did at the next poll.
/// The tests of the probe, at the end of this file, use `probed` instead. No confirming
/// read either (`stamp_resolution`): the tests count the reads their own edits cause.
fn options() -> ControlOptions {
    ControlOptions {
        interrupt: Interrupt::None,
        settle: Duration::ZERO,
        stamp_resolution: Duration::ZERO,
        file_check_interval: Duration::ZERO,
    }
}

fn progress(step: u64) -> Progress {
    Progress {
        step,
        time: step as f64 * 0.01,
        cells_per_level: vec![4096],
        mlups: 100.0,
        ..Progress::default()
    }
}

/// Writes the case file of a test and starts the control on it.
fn start(name: &str, control: &str, extra: &str) -> (RunControl, PathBuf, PathBuf) {
    let dir = scratch(name);
    let path = dir.join("case.toml");
    std::fs::write(&path, config_text(&dir, control, extra)).unwrap();
    let control = RunControl::start(&path, options()).unwrap();
    (control, path, dir)
}

/// A small checkpoint of `step`, written the way a solver writes one.
fn write_checkpoint(layout: &OutputLayout, step: u64) -> Result<CheckpointInfo, CheckpointError> {
    let store = CheckpointStore::new(layout.checkpoint_dir());
    let mut writer = store.begin(step, step as f64 * 0.01, json!({ "test": true }))?;
    writer.write("state", &[step as f64; 64])?;
    store.commit(writer, 3)
}

/// Polls until `done` holds, for at most ten seconds; returns the actions seen.
fn poll_until(
    control: &mut RunControl,
    progress: &Progress,
    mut done: impl FnMut(&RunControl, &[Action]) -> bool,
) -> Vec<Action> {
    let start = Instant::now();
    let mut actions = Vec::new();
    loop {
        actions.extend(control.poll(progress));
        if done(control, &actions) {
            return actions;
        }
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "nothing happened within 10 s; actions so far: {actions:?}"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Sends `request` and polls the control, handing every action to `on_action`, until
/// the answer is there.
fn ask(
    control: &mut RunControl,
    client: &mut Client,
    progress: &Progress,
    request: Value,
    mut on_action: impl FnMut(&mut RunControl, Action),
) -> Value {
    client.send(&request.to_string());
    std::thread::scope(|scope| {
        let answer = scope.spawn(|| client.recv());
        let start = Instant::now();
        while !answer.is_finished() {
            for action in control.poll(progress) {
                on_action(control, action);
            }
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "no answer to {request}"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        answer.join().unwrap()
    })
}

/// Finalises with a real checkpoint of the step in `progress`.
fn finalise(control: RunControl, progress: &Progress) -> lbm_ctl::Finalised {
    let layout = control.layout().clone();
    let step = progress.step;
    control
        .finalise(progress, |_reason| write_checkpoint(&layout, step))
        .unwrap()
}

#[test]
fn every_stop_source_ends_in_one_reason_and_a_checkpoint() {
    // The STOP file.
    let (mut control, _, _) = start("stop_file", "", "");
    assert!(
        control
            .poll(&progress(0))
            .iter()
            .all(|a| matches!(a, Action::Note(_)))
    );
    assert_eq!(control.should_stop(), None);
    let stop_file = control.layout().stop_file();
    std::fs::write(&stop_file, "").unwrap();
    control.poll(&progress(1));
    assert_eq!(control.should_stop(), Some(&StopReason::StopFile));
    let finished = finalise(control, &progress(1));
    assert_eq!(finished.reason, StopReason::StopFile);
    assert_eq!(finished.checkpoint.step, 1);
    assert!(finished.checkpoint.path.is_file());
    assert!(
        !stop_file.exists(),
        "the STOP file must not stop the next run"
    );
    println!("STOP file       -> {}", finished.reason);

    // `run.stop = true` written into the configuration file during the run.
    let (mut control, path, dir) = start("stop_flag", "", "");
    control.poll(&progress(0));
    assert_eq!(control.should_stop(), None);
    rewrite(&path, &config_text(&dir, "", "[run]\nstop = true\n"));
    let actions = control.poll(&progress(2));
    assert!(
        actions.iter().any(
            |a| matches!(a, Action::ConfigChanged { source: ChangeSource::File, diff }
            if diff.applied.iter().any(|c| c.key == "run.stop"))
        ),
        "{actions:?}"
    );
    assert_eq!(control.should_stop(), Some(&StopReason::ConfigFlag));
    let finished = finalise(control, &progress(2));
    println!("run.stop        -> {}", finished.reason);
    assert_eq!(finished.checkpoint.step, 2);

    // A run that is started with the flag still set says so, and stops at once.
    let mut control = RunControl::start(&path, options()).unwrap();
    let actions = control.poll(&progress(2));
    assert!(
        actions
            .iter()
            .any(|a| matches!(a, Action::Note(text) if text.contains("run.stop is true"))),
        "{actions:?}"
    );
    assert_eq!(control.should_stop(), Some(&StopReason::ConfigFlag));
    finalise(control, &progress(2));

    // Ctrl+C, through the flag a host can pass in.
    let flag = Arc::new(AtomicBool::new(false));
    let dir = scratch("stop_interrupt");
    let path = dir.join("case.toml");
    std::fs::write(&path, config_text(&dir, "", "")).unwrap();
    let interrupt = ControlOptions {
        interrupt: Interrupt::Flag(Arc::clone(&flag)),
        ..options()
    };
    let mut control = RunControl::start(&path, interrupt).unwrap();
    control.poll(&progress(0));
    assert_eq!(control.should_stop(), None);
    flag.store(true, Ordering::SeqCst);
    // The first reason is kept when a second one arrives.
    std::fs::write(control.layout().stop_file(), "").unwrap();
    control.poll(&progress(3));
    assert_eq!(control.should_stop(), Some(&StopReason::Interrupt));
    control.poll(&progress(4));
    assert_eq!(control.should_stop(), Some(&StopReason::Interrupt));
    let finished = finalise(control, &progress(4));
    println!("Ctrl+C          -> {}", finished.reason);

    // The run limits.
    let (mut control, _, _) = start("stop_steps", "", "[run]\nmax_steps = 5\n");
    for step in 0..5 {
        control.poll(&progress(step));
        assert_eq!(control.should_stop(), None, "stopped at step {step}");
    }
    control.poll(&progress(5));
    assert_eq!(
        control.should_stop(),
        Some(&StopReason::StepLimit { max_steps: 5 })
    );
    let finished = finalise(control, &progress(5));
    println!("run.max_steps   -> {}", finished.reason);

    let (mut control, _, _) = start("stop_time", "", "[run]\nmax_time = 0.03\n");
    control.poll(&progress(2));
    assert_eq!(control.should_stop(), None);
    control.poll(&progress(3));
    assert_eq!(
        control.should_stop(),
        Some(&StopReason::TimeLimit { max_time: 0.03 })
    );
    let finished = finalise(control, &progress(3));
    println!("run.max_time    -> {}", finished.reason);

    // 1e-5 h = 36 ms of wall-clock time.
    let (mut control, _, _) = start("stop_wall", "", "[run]\nmax_wall_hours = 1.0e-5\n");
    control.poll(&progress(0));
    assert_eq!(control.should_stop(), None);
    std::thread::sleep(Duration::from_millis(60));
    control.poll(&progress(1));
    assert_eq!(
        control.should_stop(),
        Some(&StopReason::WallClockLimit {
            max_wall_hours: 1.0e-5
        })
    );
    let finished = finalise(control, &progress(1));
    println!("max_wall_hours  -> {}", finished.reason);

    // The solver itself.
    let (mut control, _, _) = start("stop_solver", "", "");
    control.poll(&progress(7));
    control.request_stop("density is not finite in patch 12");
    let finished = finalise(control, &progress(7));
    println!("solver          -> {}", finished.reason);
    assert!(
        matches!(&finished.reason, StopReason::Solver { message } if message.contains("patch 12"))
    );

    // A loop that simply ends still writes its checkpoint.
    let (control, _, _) = start("stop_end", "", "");
    let finished = finalise(control, &progress(9));
    assert!(matches!(finished.reason, StopReason::Solver { .. }));
    assert_eq!(finished.checkpoint.step, 9);
}

#[test]
fn the_stop_command_is_answered_when_the_checkpoint_is_on_disk() {
    let (mut control, _, _) = start("stop_command", "", "");
    let port = control.port().unwrap();
    let control_file = control.layout().control_file();
    let described: Value =
        serde_json::from_str(&std::fs::read_to_string(&control_file).unwrap()).unwrap();
    assert_eq!(described["port"], port);
    assert_eq!(described["pid"], std::process::id());
    assert_eq!(described["case"], "ctl");

    let mut first = Client::connect(port);
    let mut second = Client::connect(port);
    first.send(&json!({"id": "a", "cmd": "stop"}).to_string());
    poll_until(&mut control, &progress(41), |control, _| {
        control.should_stop().is_some()
    });
    assert_eq!(control.should_stop(), Some(&StopReason::Command));
    // A second client asks too while the run is stopping; a status query still works.
    second.send(&json!({"id": "b", "cmd": "stop"}).to_string());
    let status = second.ask(json!({"id": "c", "cmd": "status"}));
    assert_eq!(result(&status)["state"], "stopping");
    assert_eq!(result(&status)["stop"]["reason"], "command");
    std::thread::sleep(Duration::from_millis(100));
    control.poll(&progress(42));

    let finished = finalise(control, &progress(42));
    assert_eq!(finished.reason, StopReason::Command);
    for (client, id) in [(&mut first, "a"), (&mut second, "b")] {
        let response = client.recv();
        assert_eq!(response["id"], id);
        let stopped = result(&response);
        assert_eq!(stopped["stopped"], true);
        assert_eq!(stopped["reason"], "command");
        assert_eq!(stopped["checkpoint"]["step"], 42);
        let path = stopped["checkpoint"]["path"].as_str().unwrap();
        assert_eq!(Path::new(path), finished.checkpoint.path);
        assert!(Path::new(path).is_file());
        assert_eq!(
            client.try_recv(),
            None,
            "the server closes after the last answer"
        );
    }
    println!("stop answered with {}", finished.checkpoint.path.display());
    assert!(!control_file.exists(), "control.json outlived the run");
    assert!(TcpStream::connect((Ipv4Addr::LOCALHOST, port)).is_err());
}

#[test]
fn a_run_is_not_finalised_without_a_usable_checkpoint() {
    // The writer fails.
    let (mut control, _, _) = start("finalise_fails", "", "");
    let port = control.port().unwrap();
    let control_file = control.layout().control_file();
    let mut client = Client::connect(port);
    client.send(&json!({"id": 1, "cmd": "stop"}).to_string());
    poll_until(&mut control, &progress(5), |control, _| {
        control.should_stop().is_some()
    });
    let error = control
        .finalise(&progress(5), |_| {
            Err::<CheckpointInfo, _>("the disk is full")
        })
        .unwrap_err();
    println!("writer fails -> {error}");
    assert!(matches!(
        error,
        FinaliseError::Checkpoint("the disk is full")
    ));
    let response = client.recv();
    assert_eq!(error_code(&response), "checkpoint_failed");
    assert!(
        response["error"]["message"]
            .as_str()
            .unwrap()
            .contains("the disk is full")
    );
    assert!(!control_file.exists());

    // The writer reports a file that is not there.
    let (control, _, dir) = start("finalise_missing", "", "");
    let bogus = CheckpointInfo {
        path: dir.join("nothing.chk"),
        step: 5,
        time: 0.05,
        bytes: 0,
    };
    let error = control
        .finalise(&progress(5), |_| Ok::<_, String>(bogus))
        .unwrap_err();
    println!("no file      -> {error}");
    assert!(matches!(error, FinaliseError::Invalid(_)));

    // The writer reports a file that was cut short.
    let (control, _, _) = start("finalise_truncated", "", "");
    let layout = control.layout().clone();
    let error = control
        .finalise(&progress(5), |_| {
            let info = write_checkpoint(&layout, 5)?;
            let file = std::fs::OpenOptions::new().write(true).open(&info.path)?;
            file.set_len(info.bytes - 100)?;
            Ok::<_, Box<dyn std::error::Error>>(info)
        })
        .unwrap_err();
    println!("truncated    -> {error}");
    assert!(
        matches!(
            error,
            FinaliseError::Invalid(CheckpointError::Truncated { .. })
        ),
        "{error:?}"
    );

    // The writer hands back the checkpoint of an earlier step.
    let (control, _, _) = start("finalise_stale", "", "");
    let layout = control.layout().clone();
    let old = write_checkpoint(&layout, 3).unwrap();
    let error = control
        .finalise(&progress(5), |_| Ok::<_, String>(old.clone()))
        .unwrap_err();
    println!("stale        -> {error}");
    assert!(
        matches!(&error, FinaliseError::Stale { checkpoint_step: 3, step: 5, path } if *path == old.path),
        "{error:?}"
    );

    // The reason for the stop is what the writer is told.
    let (mut control, _, _) = start("finalise_reason", "", "[run]\nmax_steps = 1\n");
    control.poll(&progress(1));
    let layout = control.layout().clone();
    let mut told = None;
    let finished = control
        .finalise(&progress(1), |reason| {
            told = Some(reason.clone());
            write_checkpoint(&layout, 1)
        })
        .unwrap();
    assert_eq!(told, Some(StopReason::StepLimit { max_steps: 1 }));
    assert_eq!(finished.reason, StopReason::StepLimit { max_steps: 1 });
}

#[test]
fn a_control_that_is_dropped_answers_its_clients() {
    let (mut control, _, _) = start("dropped", "", "");
    let port = control.port().unwrap();
    let control_file = control.layout().control_file();
    let mut stopper = Client::connect(port);
    let mut other = Client::connect(port);
    stopper.send(&json!({"id": 1, "cmd": "stop"}).to_string());
    poll_until(&mut control, &progress(1), |control, _| {
        control.should_stop().is_some()
    });
    // Arrives after the last poll and is never carried out.
    other.send(&json!({"id": 2, "cmd": "checkpoint"}).to_string());
    std::thread::sleep(Duration::from_millis(100));
    // The solver returns with an error, or panics: no `finalise`.
    drop(control);

    let response = stopper.recv();
    println!("stop without finalise -> {}", response["error"]["message"]);
    assert_eq!(error_code(&response), "no_checkpoint");
    assert_eq!(error_code(&other.recv()), "stopping");
    assert!(!control_file.exists());
    assert!(TcpStream::connect((Ipv4Addr::LOCALHOST, port)).is_err());
}

#[test]
fn commands_reach_the_solver_as_actions() {
    let (mut control, _, _) = start(
        "commands",
        "",
        "[[output.slice]]\nname = \"mid\"\nplane = \"z\"\nposition = 0.5\nfield = \"velocity_magnitude\"\ninterval = 100\n",
    );
    let port = control.port().unwrap();
    let mut client = Client::connect(port);
    let now = progress(10);
    let none = |_: &mut RunControl, action: Action| {
        assert!(
            matches!(action, Action::Note(_)),
            "unexpected action {action:?}"
        );
    };

    // status shows what the last poll was given.
    let response = ask(
        &mut control,
        &mut client,
        &now,
        json!({"id": 1, "cmd": "status"}),
        none,
    );
    let status = result(&response);
    assert_eq!(status["case"], "ctl");
    assert_eq!(status["state"], "running");

    // set: applied at the poll, visible in `config()` and to `get` afterwards.
    let mut changes = Vec::new();
    let response = ask(
        &mut control,
        &mut client,
        &now,
        json!({"id": 2, "cmd": "set", "key": "collision.sigma", "value": 0.9}),
        |_, action| match action {
            Action::ConfigChanged { source, diff } => changes.push((source, diff)),
            Action::Note(_) => {}
            other => panic!("unexpected action {other:?}"),
        },
    );
    let set = result(&response);
    assert_eq!(set["key"], "collision.sigma");
    assert_eq!(set["value"], 0.9);
    assert_eq!(set["step"], 10);
    assert_eq!(set["applied"][0]["old"], 0.98);
    assert_eq!(set["applied"][0]["new"], 0.9);
    assert_eq!(changes.len(), 1);
    assert_eq!(changes[0].0, ChangeSource::Command);
    assert_eq!(control.config().collision.sigma, 0.9);
    let response = client.ask(json!({"id": 3, "cmd": "get", "key": "collision.sigma"}));
    assert_eq!(result(&response)["value"], 0.9);

    // Setting the value it already has changes nothing and is not an action.
    let response = ask(
        &mut control,
        &mut client,
        &now,
        json!({"id": 4, "cmd": "set", "key": "collision.sigma", "value": 0.9}),
        none,
    );
    assert_eq!(result(&response)["applied"], json!([]));

    // A table of the device balance, one key at a time.
    for (key, value) in [
        ("devices.balance.enabled", json!(false)),
        ("devices.balance.window", json!(50)),
        ("devices.balance.tolerance", json!(0.25)),
        ("devices.balance.max_patches", json!(128)),
        ("devices.balance.gpu_memory_gb", json!(20.0)),
        ("fluid.viscosity", json!(2.0e-3)),
        ("fluid.bulk_viscosity_ratio", json!(0.7)),
        ("frame.free_stream", json!([30.0, 0.0, 0.0])),
        ("run.steady_tolerance", json!(1.0e-6)),
        ("output.vtk.precision", json!("float64")),
    ] {
        let response = ask(
            &mut control,
            &mut client,
            &now,
            json!({"id": key, "cmd": "set", "key": key, "value": value}),
            |_, _| {},
        );
        assert_eq!(result(&response)["value"], value, "{key}");
    }
    assert!(!control.config().devices.balance.enabled);
    assert_eq!(control.config().devices.balance.max_patches, 128);
    assert_eq!(control.config().fluid.viscosity, 2.0e-3);
    assert_eq!(control.config().frame.free_stream, [30.0, 0.0, 0.0]);
    assert_eq!(control.config().run.steady_tolerance, Some(1.0e-6));
    assert_eq!(
        control.config().output.vtk.precision,
        FloatPrecision::Float64
    );
    // null takes the steady tolerance away again: the run no longer stops by itself.
    let response = ask(
        &mut control,
        &mut client,
        &now,
        json!({"cmd": "set", "key": "run.steady_tolerance", "value": null}),
        |_, _| {},
    );
    assert_eq!(result(&response)["applied"][0]["old"], 1.0e-6);
    assert_eq!(control.config().run.steady_tolerance, None);

    // What cannot be set, and why.
    let refused = [
        (
            json!({"cmd": "set", "key": "domain.dx0", "value": 0.5}),
            "not_runtime",
        ),
        (
            json!({"cmd": "set", "key": "devices.gpus", "value": [0, 1]}),
            "not_runtime",
        ),
        (
            json!({"cmd": "set", "key": "collision.sigmma", "value": 0.5}),
            "bad_key",
        ),
        (
            json!({"cmd": "set", "key": "storage.frac_bits", "value": 40}),
            "not_runtime",
        ),
        (
            json!({"cmd": "set", "key": "collision", "value": 1}),
            "not_runtime",
        ),
        (
            json!({"cmd": "set", "key": "collision..sigma", "value": 0.5}),
            "bad_key",
        ),
        (
            json!({"cmd": "set", "key": "collision.sigma", "value": [0.5, null]}),
            "bad_value",
        ),
        (
            json!({"cmd": "set", "key": "collision.sigma", "value": "high"}),
            "invalid_value",
        ),
        (
            json!({"cmd": "set", "key": "collision.sigma", "value": 7.0}),
            "invalid_value",
        ),
        (
            json!({"cmd": "set", "key": "devices.balance.window", "value": 0}),
            "invalid_value",
        ),
        (
            json!({"cmd": "set", "key": "run.steady_tolerance", "value": 0.0}),
            "invalid_value",
        ),
        (
            json!({"cmd": "set", "key": "output.vtk.precision", "value": "double"}),
            "invalid_value",
        ),
        // The frame has no axis: it cannot be made to turn during the run.
        (
            json!({"cmd": "set", "key": "frame.omega", "value": 2.0}),
            "invalid_value",
        ),
        (
            json!({"cmd": "set", "key": "frame.axis", "value": [0, 0, 1]}),
            "not_runtime",
        ),
        (
            json!({"cmd": "set", "key": "schedule", "value": []}),
            "not_runtime",
        ),
    ];
    for (request, code) in refused {
        let response = ask(&mut control, &mut client, &now, request.clone(), none);
        println!(
            "{:62} -> {}: {}",
            request.to_string(),
            response["error"]["code"],
            response["error"]["message"]
        );
        assert_eq!(error_code(&response), code, "{request}");
    }
    assert_eq!(
        control.config().collision.sigma,
        0.9,
        "a refused set changed the configuration"
    );

    // pause and resume.
    let mut seen = Vec::new();
    let response = ask(
        &mut control,
        &mut client,
        &now,
        json!({"id": 5, "cmd": "pause"}),
        |_, a| seen.push(a.to_string()),
    );
    assert_eq!(*result(&response), json!({"state": "paused", "step": 10}));
    assert_eq!(seen, ["paused"]);
    assert!(control.is_paused());
    control.poll(&now);
    assert_eq!(
        result(&client.ask(json!({"cmd": "status"})))["state"],
        "paused"
    );
    // Pausing twice is not an error and not a second action.
    let response = ask(
        &mut control,
        &mut client,
        &now,
        json!({"id": 6, "cmd": "pause"}),
        none,
    );
    assert_eq!(result(&response)["state"], "paused");
    let mut seen = Vec::new();
    let response = ask(
        &mut control,
        &mut client,
        &now,
        json!({"id": 7, "cmd": "resume"}),
        |_, a| seen.push(a.to_string()),
    );
    assert_eq!(result(&response)["state"], "running");
    assert_eq!(seen, ["resumed"]);
    assert!(!control.is_paused());

    // checkpoint: the solver writes it and hands the result back.
    let layout = control.layout().clone();
    let response = ask(
        &mut control,
        &mut client,
        &now,
        json!({"id": 8, "cmd": "checkpoint"}),
        |control, action| {
            if let Action::Checkpoint(request) = action {
                let written = write_checkpoint(&layout, 10).map_err(|e| e.to_string());
                control.complete_checkpoint(request, written);
            }
        },
    );
    let written = result(&response);
    assert_eq!(written["step"], 10);
    assert!(Path::new(written["path"].as_str().unwrap()).is_file());
    control.poll(&now);
    let status = client.ask(json!({"cmd": "status"}));
    assert_eq!(result(&status)["last_checkpoint"]["step"], 10);
    assert_eq!(result(&status)["last_checkpoint"]["path"], written["path"]);
    // A checkpoint that fails is an error for the client, and the run goes on.
    let response = ask(
        &mut control,
        &mut client,
        &now,
        json!({"id": 9, "cmd": "checkpoint"}),
        |control, action| {
            if let Action::Checkpoint(request) = action {
                control.complete_checkpoint(request, Err("no space left".to_string()));
            }
        },
    );
    assert_eq!(error_code(&response), "failed");
    assert_eq!(control.should_stop(), None);

    // slice: a configured one, a configured one with changes, and a new one.
    let mut requested = Vec::new();
    let mut draw = |control: &mut RunControl, action: Action| {
        if let Action::Slice(request) = action {
            requested.push((request.slice.clone(), request.path.clone()));
            let done = SliceDone {
                path: request.path.clone(),
                width: 64,
                height: 48,
                range: (0.0, 1.5),
            };
            control.complete_slice(request, Ok(done));
        }
    };
    let response = ask(
        &mut control,
        &mut client,
        &now,
        json!({"id": 10, "cmd": "slice", "name": "mid"}),
        &mut draw,
    );
    let drawn = result(&response);
    assert_eq!(drawn["name"], "mid");
    assert_eq!(drawn["width"], 64);
    assert_eq!(drawn["range"], json!([0.0, 1.5]));
    assert_eq!(drawn["step"], 10);
    let response = ask(
        &mut control,
        &mut client,
        &now,
        json!({"id": 11, "cmd": "slice", "name": "mid", "position": 0.25, "range": [0.0, 2.0], "outlines": true}),
        &mut draw,
    );
    assert_eq!(result(&response)["name"], "mid");
    let response = ask(
        &mut control,
        &mut client,
        &now,
        json!({"id": 12, "cmd": "slice", "plane": "x", "position": 0.75, "field": "density", "colormap": "diverging"}),
        &mut draw,
    );
    assert_eq!(result(&response)["name"], "request");
    assert_eq!(requested.len(), 3);
    assert_eq!(requested[0].0.position, 0.5);
    assert_eq!(
        requested[0].0.interval, 0,
        "a slice on request is drawn once"
    );
    assert_eq!(requested[0].1, layout.slice_path("mid", 10));
    assert_eq!(requested[1].0.position, 0.25);
    assert!(requested[1].0.outlines);
    assert_eq!(requested[2].0.name, "request");
    assert_eq!(requested[2].1, layout.slice_path("request", 10));
    // Slices that cannot be drawn are refused before the solver sees them.
    let refused = [
        json!({"cmd": "slice", "name": "nowhere"}),
        json!({"cmd": "slice", "plane": "x", "field": "density"}),
        json!({"cmd": "slice", "name": "mid", "position": 9.0}),
        json!({"cmd": "slice", "name": "mid", "field": "vorticity_of_doom"}),
        json!({"cmd": "slice", "name": "mid", "range": [2.0, 1.0]}),
        json!({"cmd": "slice", "name": "../../evil", "plane": "x", "position": 0.5, "field": "density"}),
    ];
    for request in refused {
        let response = ask(&mut control, &mut client, &now, request.clone(), none);
        println!(
            "{:62} -> {}",
            request.to_string(),
            response["error"]["message"]
        );
        assert_eq!(error_code(&response), "bad_argument", "{request}");
    }

    finalise(control, &now);
}

#[test]
fn edits_of_the_file_reach_the_solver_and_bad_files_do_not_stop_it() {
    let (mut control, path, dir) = start("file_edits", "", "[collision]\nsigma = 0.98\n");
    let port = control.port().unwrap();
    control.poll(&progress(0));

    rewrite(
        &path,
        &config_text(&dir, "", "[collision]\nsigma = 0.95\n[domain.extra]\n"),
    );
    let actions = control.poll(&progress(1));
    println!(
        "{}",
        actions
            .iter()
            .map(Action::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert!(
        matches!(&actions[..], [Action::ConfigRejected { error }] if error.contains("domain.extra"))
    );
    assert_eq!(control.config().collision.sigma, 0.98);
    assert_eq!(control.should_stop(), None);

    let edited = "[collision]\nsigma = 0.95\n[storage]\nformat = \"fx64\"\nfrac_bits = 56\n";
    rewrite(&path, &config_text(&dir, "", edited));
    let actions = control.poll(&progress(2));
    println!(
        "{}",
        actions
            .iter()
            .map(Action::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    );
    let [
        Action::ConfigChanged {
            source: ChangeSource::File,
            diff,
        },
    ] = &actions[..]
    else {
        panic!("expected one change, got {actions:?}");
    };
    assert_eq!(diff.applied.len(), 1);
    assert_eq!(diff.ignored.len(), 2);
    assert_eq!(control.config().collision.sigma, 0.95);
    // The clients see the new value at once.
    let mut client = Client::connect(port);
    let response = client.ask(json!({"cmd": "get", "key": "collision.sigma"}));
    assert_eq!(result(&response)["value"], 0.95);

    // With control.poll_file = false the file is not looked at any more...
    rewrite(&path, &config_text(&dir, "poll_file = false", edited));
    let actions = control.poll(&progress(3));
    assert!(matches!(&actions[..], [Action::ConfigChanged { .. }]));
    assert!(!control.config().control.poll_file);
    rewrite(
        &path,
        &config_text(&dir, "poll_file = false", "[collision]\nsigma = 0.5\n"),
    );
    assert!(control.poll(&progress(4)).is_empty());
    assert_eq!(control.config().collision.sigma, 0.95);
    // ...until a client turns it on again.
    let response = ask(
        &mut control,
        &mut client,
        &progress(5),
        json!({"cmd": "set", "key": "control.poll_file", "value": true}),
        |_, _| {},
    );
    assert_eq!(result(&response)["value"], true);
    finalise(control, &progress(5));
}

#[test]
fn what_is_left_from_an_earlier_run_does_not_disturb_the_start() {
    // A STOP file from before the start is removed and reported.
    let dir = scratch("start_leftovers");
    let path = dir.join("case.toml");
    std::fs::write(&path, config_text(&dir, "", "")).unwrap();
    std::fs::create_dir_all(dir.join("out")).unwrap();
    std::fs::write(dir.join("out").join("STOP"), "").unwrap();
    let mut first = RunControl::start(&path, options()).unwrap();
    let notes: Vec<String> = first
        .poll(&progress(0))
        .iter()
        .map(Action::to_string)
        .collect();
    println!("{}", notes.join("\n"));
    assert!(
        notes
            .iter()
            .any(|n| n.contains("STOP") && n.contains("removed"))
    );
    assert!(notes.iter().any(|n| n.contains("listening on 127.0.0.1")));
    assert_eq!(first.should_stop(), None);
    assert!(
        first.poll(&progress(1)).is_empty(),
        "notes are reported once"
    );

    // A second run that asks for the port of the first gets another one and says so.
    let taken = first.port().unwrap();
    let dir2 = scratch("start_port_taken");
    let path2 = dir2.join("case.toml");
    std::fs::write(
        &path2,
        config_text(&dir2, "", "").replace("port = 0", &format!("port = {taken}")),
    )
    .unwrap();
    let mut second = RunControl::start(&path2, options()).unwrap();
    let notes: Vec<String> = second
        .poll(&progress(0))
        .iter()
        .map(Action::to_string)
        .collect();
    println!("{}", notes.join("\n"));
    assert!(
        notes
            .iter()
            .any(|n| n.contains(&format!("port {taken} is in use")))
    );
    let moved = second.port().unwrap();
    assert_ne!(moved, taken);
    let described: Value =
        serde_json::from_str(&std::fs::read_to_string(second.layout().control_file()).unwrap())
            .unwrap();
    assert_eq!(described["port"], moved);
    finalise(second, &progress(0));
    finalise(first, &progress(1));

    // Without the server there is no port and no control.json; the other stop sources
    // still work.
    let (mut quiet, _, _) = start("start_no_tcp", "tcp = false", "");
    assert_eq!(quiet.port(), None);
    assert!(!quiet.layout().control_file().exists());
    assert!(quiet.poll(&progress(0)).is_empty());
    std::fs::write(quiet.layout().stop_file(), "").unwrap();
    quiet.poll(&progress(1));
    assert_eq!(quiet.should_stop(), Some(&StopReason::StopFile));
    finalise(quiet, &progress(1));

    // A configuration file that cannot be used is an error at the start.
    let dir = scratch("start_bad_file");
    let path = dir.join("case.toml");
    std::fs::write(&path, "[case]\nname = ").unwrap();
    let error = RunControl::start(&path, options()).unwrap_err();
    println!("bad file at start -> {error}");
    assert!(matches!(error, ControlError::Config(_)));
}

#[test]
fn the_restart_checkpoint_follows_run_restart() {
    for (mode, with_checkpoint, expect) in [
        ("never", true, Ok(None)),
        ("auto", false, Ok(None)),
        ("auto", true, Ok(Some(30))),
        ("always", true, Ok(Some(30))),
        ("always", false, Err(())),
    ] {
        let name = format!("restart_{mode}_{with_checkpoint}");
        let (control, _, _) = start(&name, "", &format!("[run]\nrestart = \"{mode}\"\n"));
        if with_checkpoint {
            for step in [10, 20, 30] {
                write_checkpoint(control.layout(), step).unwrap();
            }
        }
        let found = control.restart_checkpoint();
        println!(
            "restart = {mode:8} checkpoints: {with_checkpoint:5} -> {}",
            match &found {
                Ok(Some(info)) => format!("continue from step {}", info.step),
                Ok(None) => "start from the beginning".to_string(),
                Err(error) => format!("error: {error}"),
            }
        );
        match expect {
            Ok(step) => assert_eq!(found.unwrap().map(|info| info.step), step),
            Err(()) => assert!(matches!(found, Err(ControlError::NoCheckpoint { .. }))),
        }
    }

    // A newest checkpoint that was cut short is passed over for the one before it.
    let (control, _, _) = start("restart_damaged", "", "");
    let mut last = None;
    for step in [10, 20, 30] {
        last = Some(write_checkpoint(control.layout(), step).unwrap());
    }
    let last = last.unwrap();
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(&last.path)
        .unwrap();
    file.set_len(last.bytes / 2).unwrap();
    drop(file);
    let found = control.restart_checkpoint().unwrap().unwrap();
    assert_eq!(found.step, 20);

    // The newest checkpoint is the one written last, not the one of the highest step:
    // a run that started over continues from its own checkpoint, although the files of
    // the run before it, which got further, are still in the directory.
    let (control, _, _) = start("restart_started_over", "", "");
    for step in [1000, 2000] {
        write_checkpoint(control.layout(), step).unwrap();
    }
    write_checkpoint(control.layout(), 50).unwrap();
    let found = control.restart_checkpoint().unwrap().unwrap();
    println!(
        "checkpoints of steps 1000, 2000, then 50 -> continue from step {}",
        found.step
    );
    assert_eq!(found.step, 50);
}

#[test]
fn a_paused_run_wakes_up_when_a_command_arrives() {
    let (mut control, _, _) = start("idle", "", "");
    let port = control.port().unwrap();
    let mut client = Client::connect(port);
    let now = progress(3);
    ask(
        &mut control,
        &mut client,
        &now,
        json!({"cmd": "pause"}),
        |_, _| {},
    );
    assert!(control.is_paused());

    // Nothing arrives: idle waits for the time it was given.
    let start = Instant::now();
    control.idle(Duration::from_millis(150));
    let waited = start.elapsed();
    assert!(
        waited >= Duration::from_millis(140),
        "idle returned after {waited:?}"
    );

    // A command arrives after 100 ms: idle returns then, not after its 5 s.
    let sender = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(100));
        client.send(&json!({"id": 1, "cmd": "resume"}).to_string());
        client.recv()
    });
    let start = Instant::now();
    control.idle(Duration::from_secs(5));
    let waited = start.elapsed();
    println!(
        "idle(5 s) returned after {:.0} ms when a command arrived at 100 ms",
        waited.as_secs_f64() * 1e3
    );
    assert!(
        waited < Duration::from_secs(2),
        "idle slept through a command: {waited:?}"
    );
    let actions = control.poll(&now);
    assert!(matches!(&actions[..], [Action::Resumed]));
    assert_eq!(result(&sender.join().unwrap())["state"], "running");
    assert!(!control.is_paused());
    finalise(control, &now);
}

/// The options of a run as a user starts it, except that Ctrl+C is not handled and
/// that no version of the file is read a second time to confirm it (the tests count
/// the reads their own edits cause): the file probe looks at the files every 20 ms, and
/// `poll` only reads what it saw.
fn probed(settle: Duration) -> ControlOptions {
    ControlOptions {
        interrupt: Interrupt::None,
        settle,
        stamp_resolution: Duration::ZERO,
        ..ControlOptions::default()
    }
}

/// Polls without a pause, as a solver with very short steps does, until `done` holds;
/// returns the actions seen and the time it took.
fn spin_until(
    control: &mut RunControl,
    progress: &Progress,
    mut done: impl FnMut(&RunControl, &[Action]) -> bool,
) -> (Vec<Action>, Duration) {
    let start = Instant::now();
    let mut actions = Vec::new();
    loop {
        actions.extend(control.poll(progress));
        if done(control, &actions) {
            return (actions, start.elapsed());
        }
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "nothing happened within 10 s; actions so far: {actions:?}"
        );
        std::thread::yield_now();
    }
}

/// Smallest, median and largest of `delays`, in milliseconds.
fn spread(delays: &mut [Duration]) -> (f64, f64, f64) {
    delays.sort();
    let ms = |d: Duration| d.as_secs_f64() * 1.0e3;
    (
        ms(delays[0]),
        ms(delays[delays.len() / 2]),
        ms(delays[delays.len() - 1]),
    )
}

/// Changes the modification time of `path` and nothing else.
fn touch(path: &Path) {
    std::thread::sleep(Duration::from_millis(30));
    let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    file.set_modified(std::time::SystemTime::now()).unwrap();
}

#[test]
fn a_poll_with_nothing_to_do_asks_the_file_system_nothing() {
    assert_eq!(
        ControlOptions::default().file_check_interval,
        Duration::from_millis(20),
        "the file probe is the default"
    );
    let now = progress(1);
    // Seconds per poll, metadata queries the watcher made during the polls, samples the
    // probe took meanwhile.
    let measure =
        |name: &str, control_keys: &str, options: ControlOptions, polls: u32| -> (f64, u64, u64) {
            let dir = scratch(name);
            let path = dir.join("case.toml");
            std::fs::write(&path, config_text(&dir, control_keys, "")).unwrap();
            let mut control = RunControl::start(&path, options).unwrap();
            // The first poll looks at the file once, whatever the probe says.
            control.poll(&now);
            let checks = control.config_watcher().unwrap().checks();
            let samples = control.file_probe().map_or(0, |probe| probe.samples());
            let clock = Instant::now();
            for _ in 0..polls {
                assert!(control.poll(&now).is_empty());
            }
            let seconds = clock.elapsed().as_secs_f64() / f64::from(polls);
            let watcher = control.config_watcher().unwrap();
            let checks = watcher.checks() - checks;
            assert_eq!(watcher.reads(), 0, "an unchanged file was read");
            let samples = control.file_probe().map_or(0, |probe| probe.samples()) - samples;
            finalise(control, &now);
            (seconds, checks, samples)
        };

    // Without the probe: `poll` asks the file system itself, twice per call.
    let (direct, direct_checks, _) = measure("poll_cost_direct", "", options(), 2000);
    let (direct_stop_only, _, _) = measure(
        "poll_cost_direct_stop",
        "tcp = false\npoll_file = false",
        options(),
        2000,
    );
    // With the probe, the default; and the same without the server, which leaves the
    // cost of the two files alone.
    let (probe, probe_checks, samples) = measure(
        "poll_cost_probe",
        "",
        probed(ConfigWatcher::DEFAULT_SETTLE),
        200_000,
    );
    let (probe_bare, bare_checks, _) = measure(
        "poll_cost_probe_bare",
        "tcp = false",
        probed(ConfigWatcher::DEFAULT_SETTLE),
        200_000,
    );
    println!(
        "one poll with nothing to do: {:.1} us without the probe (two metadata queries per poll), \
         of which {:.1} us for the STOP file; {:.2} us with the probe (the default), \
         {:.3} us with the probe and without the server",
        direct * 1.0e6,
        direct_stop_only * 1.0e6,
        probe * 1.0e6,
        probe_bare * 1.0e6,
    );
    println!(
        "metadata queries by the watcher: {direct_checks} in 2000 polls without the probe, \
         {probe_checks} in 200000 polls with it ({samples} samples by the probe meanwhile)"
    );
    assert_eq!(direct_checks, 2000);
    assert_eq!(probe_checks, 0, "poll asked for the file's stamp");
    assert_eq!(bare_checks, 0, "poll asked for the file's stamp");
    assert!(samples >= 1, "the probe took no sample meanwhile");
    // Generous bounds: one metadata query alone takes several times this.
    assert!(probe < 20.0e-6, "a poll took {probe} s with the probe");
    assert!(
        probe_bare < 5.0e-6,
        "a poll took {probe_bare} s with the probe and without the server"
    );
    assert!(direct < 5.0e-3, "a poll took {direct} s without the probe");
}

#[test]
fn an_edit_that_keeps_the_time_and_the_size_reaches_the_solver() {
    let resolution = Duration::from_millis(500);
    for (label, name, options) in [
        ("without the probe", "same_stamp_direct", options()),
        (
            "with the probe",
            "same_stamp_probed",
            probed(Duration::ZERO),
        ),
    ] {
        let dir = scratch(name);
        let path = dir.join("case.toml");
        let text = config_text(&dir, "", "[collision]\nsigma = 0.98\n");
        let options = ControlOptions {
            stamp_resolution: resolution,
            ..options
        };
        // The run starts right after the file is written, so that the version it read is
        // to be read once more. Starts over if the machine was held up for longer than
        // the resolution between the two.
        let mut control = (0..5)
            .find_map(|_| {
                std::fs::write(&path, &text).unwrap();
                let control = RunControl::start(&path, options.clone()).unwrap();
                let pending = control.config_watcher().unwrap().retry_at().is_some();
                pending.then_some(control)
            })
            .expect("a run started right after the file was written has a version to confirm");
        control.poll(&progress(0));

        // A second save of the same length within the clock tick of the first: neither
        // the probe nor the watcher's metadata query can tell it from the first.
        rewrite_keeping_the_stamp(&path, text.replace("sigma = 0.98", "sigma = 0.90"));
        let due = modified(&path) + resolution;
        let (actions, _) = spin_until(&mut control, &progress(1), |control, _| {
            control.config().collision.sigma == 0.9
        });
        let applied = std::time::SystemTime::now();
        assert!(
            actions.iter().any(|action| matches!(
                action,
                Action::ConfigChanged {
                    source: ChangeSource::File,
                    ..
                }
            )),
            "{actions:?}"
        );
        let watcher = control.config_watcher().unwrap();
        // Signed: after (+) or before (-) the time the second read was due, which is when
        // the modification time of the file is one resolution old.
        let late = match applied.duration_since(due) {
            Ok(late) => late.as_secs_f64(),
            Err(early) => -early.duration().as_secs_f64(),
        };
        println!(
            "{label}: an edit that keeps the time and the size was applied {:.2} ms after the \
             second read was due (resolution {} ms); {} read, {} of them the second read of a \
             version",
            late * 1.0e3,
            resolution.as_millis(),
            watcher.reads(),
            watcher.confirmations()
        );
        assert_eq!((watcher.reads(), watcher.confirmations()), (1, 1));
        // Nothing else brings the edit in, so it is not applied before that time.
        assert!(late >= -0.02, "{late} s");
        finalise(control, &progress(1));
    }
}

#[test]
fn an_edit_of_the_file_reaches_the_solver_through_the_probe() {
    for (label, settle, rounds) in [
        ("no settle time", Duration::ZERO, 20u32),
        (
            "the default settle time of 200 ms",
            ConfigWatcher::DEFAULT_SETTLE,
            6,
        ),
    ] {
        let dir = scratch(&format!("probe_edit_{}", settle.as_millis()));
        let path = dir.join("case.toml");
        std::fs::write(&path, config_text(&dir, "", "[collision]\nsigma = 0.98\n")).unwrap();
        let mut control = RunControl::start(&path, probed(settle)).unwrap();
        control.poll(&progress(0));

        let mut delays = Vec::new();
        for round in 0..rounds {
            let sigma = 0.5 + 0.01 * f64::from(round);
            // A different moment within the probe's interval each time.
            std::thread::sleep(Duration::from_millis(u64::from(round % 7) * 3));
            rewrite(
                &path,
                &config_text(&dir, "", &format!("[collision]\nsigma = {sigma}\n")),
            );
            let written = Instant::now();
            // A probe sample that falls into the middle of the write can show a file
            // that is not whole, which is then rejected; the whole file follows.
            let (actions, _) = spin_until(&mut control, &progress(1), |control, _| {
                control.config().collision.sigma == sigma
            });
            delays.push(written.elapsed());
            assert!(
                actions.iter().any(|action| matches!(
                    action,
                    Action::ConfigChanged {
                        source: ChangeSource::File,
                        ..
                    }
                )),
                "{actions:?}"
            );
        }
        let watcher = control.config_watcher().unwrap();
        let (checks, reads, parses) = (watcher.checks(), watcher.reads(), watcher.parses());
        let (least, median, most) = spread(&mut delays);
        println!(
            "edit -> ConfigChanged with {label}: {least:.1} / {median:.1} / {most:.1} ms \
             (least / median / most of {rounds}); for {rounds} edits the watcher was called \
             {checks} times (one or two metadata queries each) and made {reads} reads and \
             {parses} parses"
        );
        // Not earlier than the settle time allows (the clock starts when the write has
        // returned, a moment after the file's modification time)...
        assert!(
            least >= settle.as_secs_f64() * 1.0e3 * 0.75,
            "an edit was read {least} ms after it was written"
        );
        // ...and soon after it and the probe interval.
        assert!(most < settle.as_secs_f64() * 1.0e3 + 1000.0, "{most} ms");
        // The solver thread looks at the file a few times per edit, not once per poll.
        assert!(
            checks <= 6 * u64::from(rounds) + 2,
            "the watcher was called {checks} times for {rounds} edits"
        );
        finalise(control, &progress(1));
    }
}

#[test]
fn the_stop_file_reaches_the_solver_through_the_probe() {
    const ROUNDS: u32 = 12;
    let mut delays = Vec::new();
    for round in 0..ROUNDS {
        let (dir, path) = {
            let dir = scratch(&format!("probe_stop_{round}"));
            let path = dir.join("case.toml");
            std::fs::write(&path, config_text(&dir, "tcp = false", "")).unwrap();
            (dir, path)
        };
        let _ = dir;
        let mut control = RunControl::start(&path, probed(ConfigWatcher::DEFAULT_SETTLE)).unwrap();
        control.poll(&progress(0));
        // A different moment within the probe's interval each time.
        std::thread::sleep(Duration::from_millis(u64::from(round) * 3));
        assert_eq!(control.should_stop(), None);
        let stop_file = control.layout().stop_file();
        std::fs::write(&stop_file, "").unwrap();
        let created = Instant::now();
        spin_until(&mut control, &progress(1), |control, _| {
            control.should_stop().is_some()
        });
        delays.push(created.elapsed());
        assert_eq!(control.should_stop(), Some(&StopReason::StopFile));
        let finished = finalise(control, &progress(1));
        assert_eq!(finished.reason, StopReason::StopFile);
        assert!(!stop_file.exists(), "the STOP file was left behind");
    }
    let (least, median, most) = spread(&mut delays);
    println!(
        "STOP file -> should_stop with the probe at 20 ms: {least:.1} / {median:.1} / {most:.1} ms \
         (least / median / most of {ROUNDS})"
    );
    assert!(most < 1000.0, "{most} ms");
}

#[test]
fn a_file_saved_without_changes_causes_neither_a_parse_nor_an_event() {
    let dir = scratch("probe_checksum");
    let path = dir.join("case.toml");
    let text = config_text(&dir, "", "[collision]\nsigma = 0.98\n");
    std::fs::write(&path, &text).unwrap();
    let mut control = RunControl::start(&path, probed(Duration::ZERO)).unwrap();
    control.poll(&progress(0));
    let counters = |control: &RunControl| {
        let watcher = control.config_watcher().unwrap();
        (watcher.reads(), watcher.parses(), watcher.unchanged_saves())
    };
    assert_eq!(counters(&control), (0, 0, 0));

    // Saved again as it is: the time changes, the content does not.
    rewrite(&path, &text);
    let (actions, _) = spin_until(&mut control, &progress(1), |control, _| {
        control.config_watcher().unwrap().unchanged_saves() == 1
    });
    assert!(actions.is_empty(), "{actions:?}");
    // Touched: only the time changes.
    touch(&path);
    let (actions, _) = spin_until(&mut control, &progress(1), |control, _| {
        control.config_watcher().unwrap().unchanged_saves() == 2
    });
    assert!(actions.is_empty(), "{actions:?}");
    assert_eq!(
        counters(&control),
        (2, 0, 2),
        "(reads, parses, unchanged saves)"
    );

    // A comment is a change of the content: parsed, and nothing to report.
    rewrite(&path, &format!("{text}# a remark\n"));
    let (actions, _) = spin_until(&mut control, &progress(1), |control, _| {
        control.config_watcher().unwrap().parses() == 1
    });
    assert!(actions.is_empty(), "{actions:?}");

    // An edit is parsed and applied.
    let edited = config_text(&dir, "", "[collision]\nsigma = 0.9\n");
    rewrite(&path, &edited);
    let (actions, _) = spin_until(&mut control, &progress(1), |control, _| {
        control.config().collision.sigma == 0.9
    });
    assert!(
        actions
            .iter()
            .any(|action| matches!(action, Action::ConfigChanged { .. })),
        "{actions:?}"
    );

    // A value set over the control connection is not undone by saving the file again.
    let port = control.port().unwrap();
    let mut client = Client::connect(port);
    let response = ask(
        &mut control,
        &mut client,
        &progress(2),
        json!({"cmd": "set", "key": "collision.sigma", "value": 0.8}),
        |_, _| {},
    );
    assert_eq!(result(&response)["value"], 0.8);
    let saves = control.config_watcher().unwrap().unchanged_saves();
    rewrite(&path, &edited);
    let (actions, _) = spin_until(&mut control, &progress(2), |control, _| {
        control.config_watcher().unwrap().unchanged_saves() == saves + 1
    });
    assert!(actions.is_empty(), "{actions:?}");
    assert_eq!(control.config().collision.sigma, 0.8);

    // A file that cannot be used is reported once; saving it again says nothing more.
    let broken = config_text(&dir, "", "[collision]\nsigma = 7.0\n");
    rewrite(&path, &broken);
    let (actions, _) = spin_until(&mut control, &progress(3), |_, actions| {
        actions
            .iter()
            .any(|action| matches!(action, Action::ConfigRejected { .. }))
    });
    let rejections = actions
        .iter()
        .filter(|action| matches!(action, Action::ConfigRejected { error } if error.contains("collision.sigma")))
        .count();
    assert_eq!(rejections, 1, "{actions:?}");
    let (_, parses, saves) = counters(&control);
    rewrite(&path, &broken);
    let (actions, _) = spin_until(&mut control, &progress(3), |control, _| {
        control.config_watcher().unwrap().unchanged_saves() == saves + 1
    });
    assert!(actions.is_empty(), "{actions:?}");
    assert_eq!(control.config_watcher().unwrap().parses(), parses);
    assert_eq!(control.config().collision.sigma, 0.8);

    let watcher = control.config_watcher().unwrap();
    println!(
        "7 saves of the file: the watcher was called {} times and made {} reads and {} parses; {} saves without a change were skipped",
        watcher.checks(),
        watcher.reads(),
        watcher.parses(),
        watcher.unchanged_saves()
    );
    finalise(control, &progress(3));
}

#[test]
fn with_the_probe_edits_made_while_poll_file_is_false_wait_until_it_is_true() {
    let dir = scratch("probe_poll_file");
    let path = dir.join("case.toml");
    std::fs::write(
        &path,
        config_text(&dir, "poll_file = false", "[collision]\nsigma = 0.98\n"),
    )
    .unwrap();
    let mut control = RunControl::start(&path, probed(Duration::ZERO)).unwrap();
    let monitor = control.file_probe().unwrap();
    control.poll(&progress(0));

    rewrite(
        &path,
        &config_text(&dir, "poll_file = false", "[collision]\nsigma = 0.9\n"),
    );
    // Give the probe time to see the edit; the run must not.
    let samples = monitor.samples();
    while monitor.samples() < samples + 3 {
        assert!(control.poll(&progress(1)).is_empty());
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(control.config().collision.sigma, 0.98);
    assert_eq!(
        control.config_watcher().unwrap().checks(),
        0,
        "the file was looked at although control.poll_file is false"
    );

    // A client turns the watching on: the edit that was held back is applied.
    let port = control.port().unwrap();
    let mut client = Client::connect(port);
    let mut seen = Vec::new();
    let response = ask(
        &mut control,
        &mut client,
        &progress(2),
        json!({"cmd": "set", "key": "control.poll_file", "value": true}),
        |_, action| seen.push(action),
    );
    assert_eq!(result(&response)["value"], true);
    let (actions, _) = spin_until(&mut control, &progress(2), |control, _| {
        control.config().collision.sigma == 0.9
    });
    seen.extend(actions);
    assert!(
        seen.iter().any(|action| matches!(
            action,
            Action::ConfigChanged {
                source: ChangeSource::File,
                ..
            }
        )),
        "{seen:?}"
    );
    // The file still says false; the value set by the client stays.
    assert!(control.config().control.poll_file);
    finalise(control, &progress(2));
}

#[test]
fn commands_the_interrupt_flag_and_the_limits_do_not_wait_for_the_probe() {
    // A probe that samples once an hour: for the length of this test it sees nothing.
    let dir = scratch("probe_hourly");
    let path = dir.join("case.toml");
    std::fs::write(&path, config_text(&dir, "", "")).unwrap();
    let flag = Arc::new(AtomicBool::new(false));
    let hourly = ControlOptions {
        interrupt: Interrupt::Flag(Arc::clone(&flag)),
        settle: Duration::ZERO,
        stamp_resolution: Duration::ZERO,
        file_check_interval: Duration::from_secs(3600),
    };
    let mut control = RunControl::start(&path, hourly.clone()).unwrap();
    let monitor = control.file_probe().unwrap();
    assert_eq!(monitor.interval(), Duration::from_secs(3600));
    let port = control.port().unwrap();
    control.poll(&progress(0));

    // Neither an edit nor the STOP file is seen...
    rewrite(&path, &config_text(&dir, "", "[collision]\nsigma = 0.9\n"));
    std::fs::write(control.layout().stop_file(), "").unwrap();
    for step in 1..=50 {
        assert!(control.poll(&progress(step)).is_empty());
    }
    assert_eq!(control.should_stop(), None);
    assert_eq!(control.config().collision.sigma, 0.98);
    assert_eq!(monitor.samples(), 0);
    // ...but a command is carried out by the next poll.
    let mut client = Client::connect(port);
    let response = ask(
        &mut control,
        &mut client,
        &progress(50),
        json!({"cmd": "set", "key": "checkpoint.interval", "value": 7}),
        |_, _| {},
    );
    assert_eq!(result(&response)["value"], 7);
    assert_eq!(control.config().checkpoint.interval, 7);
    // Ending the run does not wait for the hour either.
    let clock = Instant::now();
    finalise(control, &progress(50));
    let waited = clock.elapsed();
    assert!(!monitor.is_running());
    assert!(waited < Duration::from_secs(2), "finalise took {waited:?}");

    // A step limit and the interrupt flag are seen at the poll at which they hold.
    std::fs::write(&path, config_text(&dir, "", "[run]\nmax_steps = 3\n")).unwrap();
    let mut control = RunControl::start(&path, hourly.clone()).unwrap();
    control.poll(&progress(0));
    control.poll(&progress(2));
    assert_eq!(control.should_stop(), None);
    control.poll(&progress(3));
    assert_eq!(
        control.should_stop(),
        Some(&StopReason::StepLimit { max_steps: 3 })
    );
    finalise(control, &progress(3));
    let mut control = RunControl::start(&path, hourly).unwrap();
    control.poll(&progress(0));
    flag.store(true, Ordering::SeqCst);
    control.poll(&progress(1));
    assert_eq!(control.should_stop(), Some(&StopReason::Interrupt));
    finalise(control, &progress(1));
}

#[test]
fn the_probe_thread_ends_with_the_control() {
    let begin = |name: &str| {
        let dir = scratch(name);
        let path = dir.join("case.toml");
        std::fs::write(&path, config_text(&dir, "tcp = false", "")).unwrap();
        let mut control = RunControl::start(&path, probed(ConfigWatcher::DEFAULT_SETTLE)).unwrap();
        let monitor = control.file_probe().expect("the probe runs by default");
        control.poll(&progress(0));
        // The thread is at work.
        let start = Instant::now();
        while monitor.samples() < 3 {
            assert!(start.elapsed() < Duration::from_secs(5), "no samples");
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(monitor.is_running());
        (control, monitor)
    };
    let ended = |monitor: &lbm_ctl::ProbeMonitor, how: &str| {
        assert!(
            !monitor.is_running(),
            "the probe thread outlived a control that was {how}"
        );
        let samples = monitor.samples();
        std::thread::sleep(Duration::from_millis(70));
        assert_eq!(
            monitor.samples(),
            samples,
            "samples after the control was {how}"
        );
    };

    // Finalised.
    let (control, monitor) = begin("probe_end_finalised");
    let clock = Instant::now();
    finalise(control, &progress(1));
    let finalise_took = clock.elapsed();
    ended(&monitor, "finalised");

    // Finalised without success: the checkpoint writer fails.
    let (control, monitor) = begin("probe_end_failed");
    let error = control
        .finalise(&progress(1), |_reason| {
            Err::<CheckpointInfo, String>("the disk is full".to_string())
        })
        .unwrap_err();
    assert!(matches!(error, FinaliseError::Checkpoint(_)));
    ended(&monitor, "finalised with an error");

    // Dropped, as after an error return or a panic in the solver.
    let (control, monitor) = begin("probe_end_dropped");
    let clock = Instant::now();
    drop(control);
    let drop_took = clock.elapsed();
    ended(&monitor, "dropped");

    // Dropped by a panic that unwinds through the solver.
    let (control, monitor) = begin("probe_end_panic");
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _control = control;
        std::panic::resume_unwind(Box::new("the solver failed"));
    }));
    assert!(unwound.is_err());
    ended(&monitor, "dropped by a panic");

    println!(
        "the probe thread had ended when finalise returned ({:.2} ms, with the checkpoint) and when drop returned ({:.2} ms)",
        finalise_took.as_secs_f64() * 1.0e3,
        drop_took.as_secs_f64() * 1.0e3
    );

    // With an interval of zero there is no thread at all.
    let (control, _, _) = start("probe_none", "tcp = false", "");
    assert!(control.file_probe().is_none());
    finalise(control, &progress(0));
}
