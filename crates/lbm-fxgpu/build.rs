//! Builds the integer kernel twice from the same header, as `crates/lbm-kernels` does for the
//! fp64 kernel:
//!   * `fxk_cpu`: plain C++ compiled by MSVC;
//!   * `fxk_gpu`: CUDA C++ compiled by nvcc.
//!
//! Environment: `CUDA_PATH` (CUDA Toolkit root), `LBM_CUDA_ARCH` (nvcc -arch, default `sm_86`).

use std::env;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;

fn collect(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect(&p, ext, out);
        } else if p.extension().and_then(|e| e.to_str()) == Some(ext) {
            out.push(p);
        }
    }
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let target = env::var("TARGET").unwrap();
    let cxx = manifest.join("cxx");
    let include = cxx.join("include");

    println!("cargo:rerun-if-changed=cxx");
    println!("cargo:rerun-if-changed=build.rs");
    for v in ["CUDA_PATH", "LBM_CUDA_ARCH"] {
        println!("cargo:rerun-if-env-changed={v}");
    }

    // ---------------------------------------------------------------- CPU library (MSVC)
    let mut cpu_sources = Vec::new();
    collect(&cxx.join("src").join("cpu"), "cpp", &mut cpu_sources);
    let mut cpu = cc::Build::new();
    cpu.cpp(true)
        .std("c++20")
        .include(&include)
        .files(&cpu_sources)
        .warnings(true)
        .flag_if_supported("/arch:AVX2")
        .flag_if_supported("/fp:precise")
        .flag_if_supported("/EHsc")
        .flag_if_supported("/utf-8");
    cpu.opt_level(3);
    cpu.compile("fxk_cpu");

    // ---------------------------------------------------------------- GPU library (nvcc)
    let cuda_path = env::var("CUDA_PATH")
        .expect("CUDA_PATH is not set: install the CUDA Toolkit or set CUDA_PATH to its root");
    let cuda_root = PathBuf::from(&cuda_path);
    let nvcc = cuda_root.join("bin").join("nvcc.exe");
    assert!(nvcc.exists(), "nvcc not found at {}", nvcc.display());

    let cl = cc::windows_registry::find_tool(&target, "cl.exe")
        .expect("MSVC cl.exe not found: install Visual Studio Build Tools with the C++ workload");

    let mut gpu_sources = Vec::new();
    collect(&cxx.join("src").join("gpu"), "cu", &mut gpu_sources);
    assert!(!gpu_sources.is_empty(), "no .cu sources found");

    let arch = env::var("LBM_CUDA_ARCH").unwrap_or_else(|_| "sm_86".to_string());
    let gpu_lib = out_dir.join("fxk_gpu.lib");

    let mut cmd = Command::new(&nvcc);
    // nvcc drives cl.exe for the host half of each .cu file; hand it the MSVC environment.
    let mut path_var = OsString::new();
    for (k, v) in cl.get_envs() {
        if k.eq_ignore_ascii_case("PATH") {
            path_var = v.to_os_string();
        } else {
            cmd.env(k, v);
        }
    }
    let cl_dir = cl.path().parent().unwrap().to_path_buf();
    let mut paths = vec![cl_dir];
    paths.extend(env::split_paths(&path_var));
    if let Some(p) = env::var_os("PATH") {
        paths.extend(env::split_paths(&p));
    }
    cmd.env("PATH", env::join_paths(paths).unwrap());

    cmd.arg("--use-local-env")
        .arg("-lib")
        .arg("-o")
        .arg(&gpu_lib)
        .arg("-O3")
        .arg("-std=c++20")
        .arg(format!("-arch={arch}"))
        // No fused multiply-add: the fp64 part of the kernel must give the bits of the CPU.
        .arg("--fmad=false")
        .args(
            env::var("FXK_PTXAS_VERBOSE")
                .is_ok()
                .then_some(["-Xptxas", "-v"])
                .into_iter()
                .flatten(),
        )
        .arg("-I")
        .arg(&include)
        // Match Rust's CRT choice (dynamic, release) so the two halves link together.
        .arg("-Xcompiler")
        .arg("/MD,/EHsc,/utf-8,/fp:precise,/W3")
        .args(&gpu_sources);

    let status = cmd.status().expect("failed to launch nvcc");
    assert!(status.success(), "nvcc failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=fxk_gpu");
    println!(
        "cargo:rustc-link-search=native={}",
        cuda_root.join("lib").join("x64").display()
    );
    println!("cargo:rustc-link-lib=static=cudart_static");
}
