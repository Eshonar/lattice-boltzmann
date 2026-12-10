//! Shared by the integration tests: scratch directories, the Python interpreter and a
//! small two-level patch set.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

use lbm_core::{FLAG_INACTIVE, PATCH_CELLS};
use lbm_io::PatchGeom;

/// A fresh, empty directory for one test, below the build directory.
pub fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("lbm-io")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create the scratch directory");
    dir
}

/// The Python 3 interpreter: `LBM_PYTHON` if set, else the first of `python`,
/// `python3` and `py` that runs.
pub fn python() -> Command {
    let mut candidates: Vec<String> = Vec::new();
    if let Ok(path) = std::env::var("LBM_PYTHON") {
        candidates.push(path);
    }
    candidates.extend(["python", "python3", "py"].map(String::from));
    for candidate in &candidates {
        let runs = Command::new(candidate)
            .arg("--version")
            .output()
            .is_ok_and(|out| out.status.success());
        if runs {
            return Command::new(candidate);
        }
    }
    panic!(
        "no Python 3 interpreter found (tried {candidates:?}); \
         run `source tools/env.sh` or set LBM_PYTHON"
    );
}

/// Runs a Python script of this crate's `tests` directory and returns its standard
/// output; panics with the script's output when it fails.
pub fn run_script(script: &str, args: &[&std::ffi::OsStr]) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(script);
    let output = python()
        .arg(&path)
        .args(args)
        .output()
        .expect("start the Python interpreter");
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(
        output.status.success(),
        "{script} failed:\n{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    stdout
}

/// A patch set with two refinement levels and the buffers of a solver.
pub struct Scene {
    pub patches: Vec<PatchGeom>,
    /// True for the coarse patch that is covered by finer ones.
    pub hidden: Vec<bool>,
    /// `flags[p * 64 + c]`.
    pub flags: Vec<u8>,
    /// The macroscopic buffer `M`: `macros[(p * 4 + k) * 64 + c]`, k = 0 the density
    /// deviation and k = 1..3 the velocity.
    pub macros: Vec<f64>,
}

/// Index of the level-0 patch at the origin, which is hidden.
pub const REFINED_PATCH: usize = 0;
/// A level-0 patch in which every seventh cell is inactive.
pub const SPARSE_PATCH: usize = 1;
/// A level-1 patch whose first layer of cells is solid.
pub const SOLID_PATCH: usize = 5;
/// A level-1 patch without any active cell.
pub const EMPTY_PATCH: usize = 6;

/// Level 0: 2 x 2 x 1 patches with cell size 0.25, covering 0..2 x 0..2 x 0..1. The
/// patch at the origin is refined into eight level-1 patches with cell size 0.125 and
/// hidden. Twelve patches in all.
pub fn two_level_scene() -> Scene {
    let mut patches = Vec::new();
    for j in 0..2 {
        for i in 0..2 {
            patches.push(PatchGeom {
                origin: [f64::from(i), f64::from(j), 0.0],
                dx: 0.25,
                level: 0,
            });
        }
    }
    for k in 0..2 {
        for j in 0..2 {
            for i in 0..2 {
                patches.push(PatchGeom {
                    origin: [0.5 * f64::from(i), 0.5 * f64::from(j), 0.5 * f64::from(k)],
                    dx: 0.125,
                    level: 1,
                });
            }
        }
    }
    let n = patches.len();
    let mut hidden = vec![false; n];
    hidden[REFINED_PATCH] = true;

    let mut flags = vec![0u8; n * PATCH_CELLS];
    for c in (0..PATCH_CELLS).step_by(7) {
        flags[SPARSE_PATCH * PATCH_CELLS + c] = FLAG_INACTIVE;
    }
    for c in 0..16 {
        flags[SOLID_PATCH * PATCH_CELLS + c] = 3;
    }
    for c in 0..PATCH_CELLS {
        flags[EMPTY_PATCH * PATCH_CELLS + c] = FLAG_INACTIVE;
    }

    let mut macros = vec![0.0f64; n * 4 * PATCH_CELLS];
    for p in 0..n {
        for c in 0..PATCH_CELLS {
            macros[(p * 4) * PATCH_CELLS + c] = 1.0e-3 * (p as f64 + 1.0) + 1.0e-5 * c as f64;
            for k in 0..3 {
                macros[(p * 4 + 1 + k) * PATCH_CELLS + c] =
                    0.01 * (k as f64 + 1.0) + 1.0e-4 * p as f64 - 1.0e-6 * c as f64;
            }
        }
    }
    Scene {
        patches,
        hidden,
        flags,
        macros,
    }
}

impl Scene {
    /// The cells a writer must emit, in order: every cell of every patch that is not
    /// hidden, except inactive cells.
    pub fn visible_cells(&self) -> Vec<(usize, usize)> {
        let mut cells = Vec::new();
        for p in 0..self.patches.len() {
            if self.hidden[p] {
                continue;
            }
            for c in 0..PATCH_CELLS {
                if self.flags[p * PATCH_CELLS + c] != FLAG_INACTIVE {
                    cells.push((p, c));
                }
            }
        }
        cells
    }
}
