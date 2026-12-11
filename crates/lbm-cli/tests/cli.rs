//! The `lbm` binary from the outside: exit codes, the final checkpoint, and the cavity
//! validation of the smallest case under `cases/`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// A copy of a case file from `cases/` whose output goes to a fresh directory of this
/// test, with `edit` applied to its text.
fn case(test: &str, file: &str, edit: impl Fn(String) -> String) -> (PathBuf, PathBuf) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(test);
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
    std::fs::create_dir_all(&dir).unwrap();
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../cases")
        .join(file);
    let text = std::fs::read_to_string(&source).unwrap();
    let output = dir.join("out");
    let line = text
        .lines()
        .find(|l| l.starts_with("output_dir"))
        .expect("the case names its output directory")
        .to_string();
    let redirected = format!(
        "output_dir = \"{}\"",
        output.display().to_string().replace('\\', "/")
    );
    let path = dir.join(file);
    std::fs::write(&path, edit(text.replace(&line, &redirected))).unwrap();
    (path, output)
}

/// Runs the binary with the whole grid on one device: the GPU, or the CPU when the
/// kernels were built without CUDA.
fn lbm(args: &[&str]) -> Output {
    let owner = if lbm_kernels::gpu_built() {
        "gpu"
    } else {
        "cpu"
    };
    Command::new(env!("CARGO_BIN_EXE_lbm"))
        .args(args)
        .env("LBM_SIM_OWNER", owner)
        .output()
        .expect("lbm runs")
}

/// The number after `key` in `text`.
fn number_after(text: &str, key: &str) -> f64 {
    let rest = &text[text
        .find(key)
        .unwrap_or_else(|| panic!("`{key}` in the output"))
        + key.len()..];
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == 'e'))
        .unwrap_or(rest.len());
    rest[..end].trim_end_matches('.').parse().expect("a number")
}

#[test]
fn run_ends_with_a_checkpoint_and_wrong_arguments_are_refused() {
    let (path, output) = case("run", "cavity2d_re100_n32.toml", |text| {
        text.replace("max_steps = 64000", "max_steps = 300 ")
    });
    let done = lbm(&["run", path.to_str().unwrap()]);
    let stdout = String::from_utf8_lossy(&done.stdout);
    assert!(
        done.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&done.stderr)
    );
    assert!(stdout.contains("final checkpoint:"), "{stdout}");
    assert!(
        output
            .join("checkpoints")
            .join("chk_0000000300.chk")
            .exists()
    );
    assert!(output.join("history.csv").exists());

    assert_eq!(lbm(&[]).status.code(), Some(2));
    assert_eq!(lbm(&["run"]).status.code(), Some(2));
    assert_eq!(
        lbm(&["walk", path.to_str().unwrap()]).status.code(),
        Some(2)
    );
    assert_eq!(
        lbm(&["run", path.to_str().unwrap(), "--steady", "soon"])
            .status
            .code(),
        Some(2)
    );
    let missing = lbm(&["run", "no_such_case.toml"]);
    assert_eq!(missing.status.code(), Some(1));
    assert!(!missing.stderr.is_empty());
}

/// `lbm cavity` on the 32 x 32 case at Re = 100: steady, mass kept, and the centreline
/// velocities near the tables of Ghia, Ghia and Shin.
#[test]
fn smallest_cavity_case_agrees_with_the_reference() {
    let (path, output) = case("cavity", "cavity2d_re100_n32.toml", |text| text);
    let done = lbm(&["cavity", path.to_str().unwrap()]);
    let stdout = String::from_utf8_lossy(&done.stdout).into_owned();
    assert!(
        done.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&done.stderr)
    );
    assert!(stdout.contains("ended as steady"), "{stdout}");
    let report = std::fs::read_to_string(output.join("cavity_validation.txt")).unwrap();
    let (u_part, v_part) = report
        .split_once("v on the horizontal centreline")
        .expect("both comparisons");
    let u = number_after(u_part, "max |difference| = ");
    let v = number_after(v_part, "max |difference| = ");
    let mass = number_after(&report, "largest |value| in ");
    let _ = mass;
    let worst_mass = number_after(&report, " samples ");
    let tolerance = 0.015;
    println!(
        "Re = 100, 32 x 32 cells: max |u - u_ref| = {u:.5}, max |v - v_ref| = {v:.5} over the lid speed (tolerance {tolerance}); largest |mass| {worst_mass:.3e} (tolerance 1e-11)"
    );
    assert!(u < tolerance && v < tolerance);
    assert!(worst_mass < 1e-11);
    assert!(output.join("centrelines.csv").exists());
    assert!(output.join("slices").exists());
}

/// Without `LBM_SIM_OWNER` the binary steps the case on both devices, moves the cut
/// while it runs, and ends with the distributions of the run on the GPU alone.
#[test]
fn both_devices_are_the_default_and_give_the_result_of_one() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let edit = |text: String| text.replace("max_steps = 64000", "max_steps = 400 ");
    let (one, one_out) = case("default_gpu", "cavity2d_re100_n32.toml", edit);
    let (both, both_out) = case("default_both", "cavity2d_re100_n32.toml", edit);
    assert!(lbm(&["run", one.to_str().unwrap()]).status.success());
    let done = Command::new(env!("CARGO_BIN_EXE_lbm"))
        .args(["run", both.to_str().unwrap()])
        .env_remove("LBM_SIM_OWNER")
        .output()
        .expect("lbm runs");
    let stdout = String::from_utf8_lossy(&done.stdout).into_owned();
    assert!(
        done.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&done.stderr)
    );
    assert!(
        stdout.contains("the GPU and the CPU share the grid"),
        "{stdout}"
    );
    let f_of = |output: &Path| {
        let path = output.join("checkpoints").join("chk_0000000400.chk");
        lbm_io::CheckpointReader::open(&path)
            .unwrap()
            .read_vec::<u64>("level0/f")
            .unwrap()
    };
    let (expected, got) = (f_of(&one_out), f_of(&both_out));
    let different = expected.iter().zip(&got).filter(|(a, b)| a != b).count();
    let trace = std::fs::read_to_string(both_out.join("balance.csv")).unwrap();
    println!(
        "cavity2d_re100_n32, 400 steps: {different} of {} distribution slots differ between `lbm run` on both devices and on the GPU alone; {} decisions of the load balancing, {} of them moves",
        expected.len(),
        trace.lines().count() - 1,
        trace.lines().filter(|l| l.contains(",move,")).count()
    );
    assert_eq!(expected.len(), got.len());
    assert_eq!(different, 0);
}

/// Built with CUDA, `lbm run` that finds no CUDA device ends with an error before anything
/// of the run is started (user decision of 2026-12-11); the CPU alone, asked for by name,
/// runs. Built without CUDA the same command runs on the CPU and says so.
#[test]
fn a_run_without_a_cuda_device_is_refused_at_its_start() {
    let (path, output) = case("no_device", "cavity2d_re100_n32.toml", |text| {
        text.replace("max_steps = 64000", "max_steps = 40   ")
    });
    let hidden = |owner: Option<&str>| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_lbm"));
        command
            .args(["run", path.to_str().unwrap()])
            .env_remove("LBM_SIM_OWNER")
            .env("CUDA_VISIBLE_DEVICES", "-1");
        if let Some(owner) = owner {
            command.env("LBM_SIM_OWNER", owner);
        }
        let done = command.output().expect("lbm runs");
        (
            done.status.code(),
            String::from_utf8_lossy(&done.stdout).into_owned(),
            String::from_utf8_lossy(&done.stderr).into_owned(),
        )
    };
    let (code, stdout, stderr) = hidden(None);
    if !lbm_kernels::gpu_built() {
        assert_eq!(code, Some(0), "{stdout}\n{stderr}");
        assert!(
            stdout
                .contains("the kernels are built without CUDA: every patch is stepped by the CPU"),
            "{stdout}"
        );
        return;
    }
    assert_eq!(code, Some(1), "{stdout}\n{stderr}");
    assert!(stderr.contains("no CUDA device is visible"), "{stderr}");
    assert!(!output.exists(), "nothing of the run was started");
    println!("{}", stderr.trim());
    let (code, stdout, stderr) = hidden(Some("cpu"));
    assert_eq!(code, Some(0), "{stdout}\n{stderr}");
    assert!(
        output
            .join("checkpoints")
            .join("chk_0000000040.chk")
            .exists()
    );
}

/// `lbm devices` prints its tables on a small case and refuses wrong arguments.
#[test]
fn devices_measurements_run_on_a_small_case() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let (path, _) = case("devices", "cavity2d_re100_n32.toml", |text| text);
    let path = path.to_str().unwrap();
    let scan = lbm(&[
        "devices",
        "scan",
        path,
        "--shares",
        "50,70",
        "--seconds",
        "0.05",
        "--rounds",
        "1",
    ]);
    let stdout = String::from_utf8_lossy(&scan.stdout).into_owned();
    assert!(
        scan.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&scan.stderr)
    );
    for expected in ["single gpu:", "single cpu:", "share%", "GPU memory"] {
        assert!(stdout.contains(expected), "no `{expected}` in\n{stdout}");
    }
    let balance = lbm(&[
        "devices", "balance", path, "--from", "40", "--steps", "120", "--window", "5", "--report",
        "60",
    ]);
    let stdout = String::from_utf8_lossy(&balance.stdout).into_owned();
    assert!(
        balance.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&balance.stderr)
    );
    assert!(stdout.contains("120 steps in"), "{stdout}");
    assert!(
        stdout
            .lines()
            .filter(|l| l.starts_with("decision,"))
            .count()
            > 1
    );

    assert_eq!(lbm(&["devices"]).status.code(), Some(2));
    assert_eq!(lbm(&["devices", "walk", path]).status.code(), Some(2));
    assert_eq!(
        lbm(&["devices", "scan", path, "--shares", "many"])
            .status
            .code(),
        Some(2)
    );
    assert_eq!(
        lbm(&["devices", "scan", "no_such_case.toml"]).status.code(),
        Some(1)
    );
}
