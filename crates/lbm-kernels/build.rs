//! Builds the C++ kernels twice from the same sources:
//!   * `lbm_kernels_cpu`  — plain C++ compiled by the host C++ compiler (reference +
//!     CPU-side computation)
//!   * `lbm_kernels_gpu`  — CUDA C++ compiled by nvcc (host wrappers + device kernels)
//!
//! Both expose the C ABI declared in `cxx/include/lbm_capi.h`.
//!
//! Two toolchains: MSVC on Windows (the one in use and tested), and GCC or Clang elsewhere.
//! The GCC/Clang branch was written from the compilers' documentation and has NOT been
//! built or run: expect to adjust it on the first Linux build. What it does: the CPU library
//! with `-ffp-contract=off` (no FMA contraction, as `/fp:precise` on MSVC), nvcc found as
//! `nvcc` with its default host compiler and `-Xcompiler -fPIC,-ffp-contract=off`, the
//! archive named `liblbm_kernels_gpu.a`, the CUDA libraries in `lib64`, and the static CUDA
//! runtime with the `dl`, `rt` and `pthread` libraries it needs.
//!
//! Environment knobs:
//!   CUDA_PATH       CUDA Toolkit root (set by the NVIDIA installer on Windows); elsewhere
//!                   CUDA_HOME, then /usr/local/cuda, are tried as well
//!   LBM_CUDA_ARCH   nvcc -arch value, default `sm_86` (RTX 30 series)
//!   LBM_FMAD        `1` lets nvcc contract a*b+c into FMA on the GPU. Default `0`, so that
//!                   GPU and CPU fp64 results are bit-identical.
//!   LBM_CXX_DEFINES extra preprocessor definitions for both libraries, separated by commas
//!                   (`NAME` or `NAME=VALUE`): for speed experiments only. Unset in every
//!                   build that is tested or measured for a report.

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

/// The definitions of LBM_CXX_DEFINES as `(name, value)`.
fn extra_defines() -> Vec<(String, Option<String>)> {
    let Ok(v) = env::var("LBM_CXX_DEFINES") else {
        return Vec::new();
    };
    v.split(',')
        .map(str::trim)
        .filter(|d| !d.is_empty())
        .map(|d| match d.split_once('=') {
            Some((n, val)) => (n.trim().to_string(), Some(val.trim().to_string())),
            None => (d.to_string(), None),
        })
        .collect()
}

/// The CUDA Toolkit root.
fn cuda_root(msvc: bool) -> PathBuf {
    if let Ok(p) = env::var("CUDA_PATH") {
        return PathBuf::from(p);
    }
    assert!(
        !msvc,
        "CUDA_PATH is not set: install the CUDA Toolkit or set CUDA_PATH to its root"
    );
    if let Ok(p) = env::var("CUDA_HOME") {
        return PathBuf::from(p);
    }
    PathBuf::from("/usr/local/cuda")
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let target = env::var("TARGET").unwrap();
    let msvc = target.contains("msvc");
    let cxx = manifest.join("cxx");
    let include = cxx.join("include");
    let defines = extra_defines();

    println!("cargo:rerun-if-changed=cxx");
    println!("cargo:rerun-if-changed=build.rs");
    for v in [
        "CUDA_PATH",
        "CUDA_HOME",
        "LBM_CUDA_ARCH",
        "LBM_FMAD",
        "LBM_CXX_DEFINES",
    ] {
        println!("cargo:rerun-if-env-changed={v}");
    }

    // ---------------------------------------------------------------- CPU library
    let mut cpu_sources = Vec::new();
    collect(&cxx.join("src").join("cpu"), "cpp", &mut cpu_sources);
    let mut cpu = cc::Build::new();
    cpu.cpp(true)
        .std("c++20")
        .include(&include)
        .files(&cpu_sources)
        .warnings(true);
    if msvc {
        cpu.flag_if_supported("/arch:AVX2")
            .flag_if_supported("/fp:precise")
            .flag_if_supported("/EHsc")
            .flag_if_supported("/utf-8");
    } else {
        // unverified: see the header of this file
        cpu.flag("-ffp-contract=off").flag_if_supported("-mavx2");
    }
    for (name, value) in &defines {
        cpu.define(name, value.as_deref());
    }
    // Kernels are numerics: always optimise them, even in a debug build of the Rust side.
    cpu.opt_level(3);
    cpu.compile("lbm_kernels_cpu");

    // ---------------------------------------------------------------- GPU library (nvcc)
    let cuda_root = cuda_root(msvc);
    let nvcc = cuda_root
        .join("bin")
        .join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" });
    assert!(nvcc.exists(), "nvcc not found at {}", nvcc.display());

    let mut gpu_sources = Vec::new();
    collect(&cxx.join("src").join("gpu"), "cu", &mut gpu_sources);
    assert!(!gpu_sources.is_empty(), "no .cu sources found");

    let arch = env::var("LBM_CUDA_ARCH").unwrap_or_else(|_| "sm_86".to_string());
    let fmad = env::var("LBM_FMAD").map(|v| v == "1").unwrap_or(false);
    let gpu_lib = out_dir.join(if msvc {
        "lbm_kernels_gpu.lib"
    } else {
        "liblbm_kernels_gpu.a"
    });

    let mut cmd = Command::new(&nvcc);
    if msvc {
        // nvcc drives cl.exe for the host half of each .cu file; hand it the MSVC environment.
        let cl = cc::windows_registry::find_tool(&target, "cl.exe").expect(
            "MSVC cl.exe not found: install Visual Studio Build Tools with the C++ workload",
        );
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
        cmd.arg("--use-local-env");
    }

    cmd.arg("-lib")
        .arg("-o")
        .arg(&gpu_lib)
        .arg("-O3")
        .arg("-std=c++20")
        .arg(format!("-arch={arch}"))
        .arg(format!("--fmad={}", if fmad { "true" } else { "false" }))
        // Lets lbm_gpu_fmad_enabled() report how this library was built.
        .arg(format!("-DLBM_GPU_FMAD={}", if fmad { 1 } else { 0 }))
        .arg("-I")
        .arg(&include);
    for (name, value) in &defines {
        cmd.arg(match value {
            Some(v) => format!("-D{name}={v}"),
            None => format!("-D{name}"),
        });
    }
    cmd.arg("-Xcompiler");
    if msvc {
        // Match Rust's CRT choice (dynamic, release) so the two halves link together.
        cmd.arg("/MD,/EHsc,/utf-8,/fp:precise,/W3");
    } else {
        // unverified: see the header of this file
        cmd.arg("-fPIC,-ffp-contract=off");
    }
    // ==================== patch pool of device-resident AMR: begin (docs/spec/amr_pool.md)
    // CUB and the rest of CCCL (pool_gpu.cu) need MSVC's standard-conforming preprocessor; it
    // changes macro expansion only, not code generation.
    if msvc {
        cmd.arg("-Xcompiler").arg("/Zc:preprocessor");
    }
    // ==================== patch pool of device-resident AMR: end
    cmd.args(&gpu_sources);

    let status = cmd.status().expect("failed to launch nvcc");
    assert!(status.success(), "nvcc failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=lbm_kernels_gpu");
    let cuda_lib = if msvc {
        cuda_root.join("lib").join("x64")
    } else {
        cuda_root.join("lib64")
    };
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    // Static CUDA runtime: the executable then needs only the GPU driver, no CUDA DLLs.
    println!("cargo:rustc-link-lib=static=cudart_static");
    if !msvc {
        // unverified: what the static runtime needs on Linux; the C++ library comes with
        // the CPU library (the cc crate asks for it)
        for lib in ["dl", "rt", "pthread"] {
            println!("cargo:rustc-link-lib={lib}");
        }
    }
}
