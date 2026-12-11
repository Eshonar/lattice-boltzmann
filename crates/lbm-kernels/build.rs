//! Builds the C++ kernels twice from the same sources:
//!   * `lbm_kernels_cpu`  — plain C++ compiled by the host C++ compiler (reference +
//!     CPU-side computation)
//!   * `lbm_kernels_gpu`  — CUDA C++ compiled by nvcc (host wrappers + device kernels)
//!
//! Both expose the C ABI declared in `cxx/include/lbm_capi.h`.
//!
//! Two toolchains: MSVC on Windows, and GCC or Clang elsewhere. With GCC or Clang the CPU
//! library is built with `-ffp-contract=off` (no FMA contraction, as `/fp:precise` on MSVC);
//! this is built and tested on Linux with GCC 13 and no CUDA toolkit (the image of
//! `docker/linux`). The CUDA branch for GCC and Clang has been built and linked (nvcc 13.5
//! with GCC 13, the image of `docker/windows`) but NOT run on a GPU: nvcc found as
//! `<root>/bin/nvcc` with its default host compiler and `-Xcompiler -fPIC,-ffp-contract=off`,
//! the archive named `liblbm_kernels_gpu.a`, the CUDA libraries in `lib64`, and the static
//! CUDA runtime with the `dl`, `rt` and `pthread` libraries it needs.
//!
//! Without CUDA (`LBM_GPU=0`, or no toolkit found where it is optional) `lbm_kernels_gpu` is
//! a CPU-only stand-in generated from the `.cu` sources: every C ABI function the CUDA library
//! defines gets a body that fails with `LBM_ERR_NO_DEVICE`, except `lbm_gpu_count` (no
//! device) and `lbm_gpu_fmad_enabled` (no FMA). The Rust side links and runs unchanged and
//! sees a machine without a GPU.
//!
//! Environment knobs:
//!   LBM_GPU         `1` builds the CUDA library and fails without a toolkit, `0` builds the
//!                   CPU-only stand-in. Unset: the CUDA library on Windows (MSVC), elsewhere
//!                   the CUDA library if nvcc is found and the stand-in otherwise.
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
use std::fmt::Write as _;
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

fn nvcc_path(cuda_root: &Path) -> PathBuf {
    cuda_root
        .join("bin")
        .join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" })
}

/// What `lbm_kernels_gpu` is built from.
enum GpuBuild {
    /// The CUDA sources, with the toolkit at this root.
    Cuda(PathBuf),
    /// The CPU-only stand-in, for the reason given.
    Stub(String),
}

fn gpu_build(msvc: bool) -> GpuBuild {
    match env::var("LBM_GPU").as_deref() {
        Ok("0") => GpuBuild::Stub("LBM_GPU=0".to_string()),
        Ok("1") => GpuBuild::Cuda(cuda_root(msvc)),
        Ok(v) if !v.is_empty() => panic!("LBM_GPU must be 0 or 1, not {v:?}"),
        _ if msvc => GpuBuild::Cuda(cuda_root(msvc)),
        _ => {
            let root = cuda_root(msvc);
            if nvcc_path(&root).exists() {
                GpuBuild::Cuda(root)
            } else {
                GpuBuild::Stub(format!(
                    "no nvcc at {} (set CUDA_PATH, or LBM_GPU=1 to require CUDA)",
                    nvcc_path(&root).display()
                ))
            }
        }
    }
}

/// The C ABI functions a CUDA source defines: `(name, parameter list)` of every
/// `[extern "C"] int32_t lbm_...(...) {` that starts a line.
fn cuda_entry_points(src: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (at, _) in src.match_indices("int32_t lbm_") {
        let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
        let lead = src[line_start..at].trim();
        if !lead.is_empty() && lead != "extern \"C\"" {
            continue;
        }
        let rest = &src[at + "int32_t ".len()..];
        let name_len = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        let name = &rest[..name_len];
        let after = rest[name_len..].trim_start();
        if !after.starts_with('(') {
            continue;
        }
        let mut depth = 0usize;
        let mut close = None;
        for (i, c) in after.char_indices() {
            match c {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        close = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(close) = close else { continue };
        // A definition, not a declaration or a call.
        if !after[close + 1..].trim_start().starts_with('{') {
            continue;
        }
        out.push((name.to_string(), after[1..close].to_string()));
    }
    out
}

/// Writes the CPU-only stand-in of the CUDA library: the same C ABI functions, failing with
/// `LBM_ERR_NO_DEVICE`. Returns the file and the number of functions.
fn write_gpu_stub(gpu_sources: &[PathBuf], include: &Path, out_dir: &Path) -> (PathBuf, usize) {
    let mut headers = Vec::new();
    collect(include, "h", &mut headers);
    headers.retain(|h| h.parent() == Some(include));

    let mut src = String::new();
    src.push_str(
        "// Generated by crates/lbm-kernels/build.rs: CPU-only stand-in of the CUDA library.\n\
         // Every entry point of the .cu sources fails with LBM_ERR_NO_DEVICE, except the\n\
         // queries that report a machine without a GPU.\n",
    );
    for h in &headers {
        let _ = writeln!(
            src,
            "#include \"{}\"",
            h.file_name().unwrap().to_string_lossy()
        );
    }
    src.push_str(
        "#include \"lbm/error.h\"\n\n\
         namespace {\n\
         int32_t no_gpu(const char* fn) {\n    \
             return lbm::set_error(LBM_ERR_NO_DEVICE, \"%s: built without CUDA (LBM_GPU)\", fn);\n\
         }\n\
         } // namespace\n\n\
         extern \"C\" {\n\n\
         int32_t lbm_gpu_count(int32_t* out_count) {\n    \
             if (!out_count) return lbm::set_error(LBM_ERR_INVALID_ARG, \"lbm_gpu_count: null argument\");\n    \
             *out_count = 0;\n    \
             return LBM_OK;\n\
         }\n\n\
         int32_t lbm_gpu_fmad_enabled(int32_t* out_enabled) {\n    \
             if (!out_enabled)\n        \
                 return lbm::set_error(LBM_ERR_INVALID_ARG, \"lbm_gpu_fmad_enabled: null argument\");\n    \
             *out_enabled = 0;\n    \
             return LBM_OK;\n\
         }\n",
    );
    let mut n = 2;
    for file in gpu_sources {
        let text = std::fs::read_to_string(file)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", file.display()));
        for (name, params) in cuda_entry_points(&text) {
            if name == "lbm_gpu_count" || name == "lbm_gpu_fmad_enabled" {
                continue;
            }
            let _ = write!(
                src,
                "\nint32_t {name}({params}) {{\n    return no_gpu(\"{name}\");\n}}\n"
            );
            n += 1;
        }
    }
    src.push_str("\n} // extern \"C\"\n");
    let path = out_dir.join("lbm_gpu_stub.cpp");
    std::fs::write(&path, src).expect("cannot write the GPU stand-in");
    (path, n)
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
    // Set for the CPU-only stand-in: lbm_kernels::gpu_built().
    println!("cargo:rustc-check-cfg=cfg(lbm_cpu_only)");
    for v in [
        "LBM_GPU",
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
        cpu.flag("-ffp-contract=off").flag_if_supported("-mavx2");
    }
    for (name, value) in &defines {
        cpu.define(name, value.as_deref());
    }
    // Kernels are numerics: always optimise them, even in a debug build of the Rust side.
    cpu.opt_level(3);
    cpu.compile("lbm_kernels_cpu");

    // ---------------------------------------------------------------- GPU library
    let mut gpu_sources = Vec::new();
    collect(&cxx.join("src").join("gpu"), "cu", &mut gpu_sources);
    assert!(!gpu_sources.is_empty(), "no .cu sources found");

    let cuda_root = match gpu_build(msvc) {
        GpuBuild::Cuda(root) => root,
        GpuBuild::Stub(why) => {
            let (stub, n) = write_gpu_stub(&gpu_sources, &include, &out_dir);
            println!("cargo:rustc-cfg=lbm_cpu_only");
            println!(
                "cargo:warning=lbm-kernels: CPU-only build ({why}): the {n} GPU entry points \
                 fail with LBM_ERR_NO_DEVICE"
            );
            let mut lib = cc::Build::new();
            lib.cpp(true)
                .std("c++20")
                .include(&include)
                .file(&stub)
                .warnings(false);
            if msvc {
                lib.flag_if_supported("/EHsc").flag_if_supported("/utf-8");
            }
            lib.compile("lbm_kernels_gpu");
            return;
        }
    };

    // ---------------------------------------------------------------- GPU library (nvcc)
    let nvcc = nvcc_path(&cuda_root);
    assert!(nvcc.exists(), "nvcc not found at {}", nvcc.display());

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
        // what the static runtime needs on Linux (linked, not run on a GPU); the C++ library
        // comes with the CPU library (the cc crate asks for it)
        for lib in ["dl", "rt", "pthread"] {
            println!("cargo:rustc-link-lib={lib}");
        }
    }
}
