//! Toolchain self test: the same C++ header code must give bit-identical results when
//! compiled for the CPU (MSVC), compiled for the GPU (nvcc), and when the fixed-point
//! multiply is recomputed in Rust with 128-bit integers.

use lbm_kernels::{check, ffi, gpu_info};

/// SplitMix64: small deterministic generator, so the test needs no dependency.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn fx_mul_ref(a: i64, b: i64, frac: i32) -> i64 {
    let p = (a as i128) * (b as i128) + (1i128 << (frac - 1));
    (p >> frac) as i64
}

#[test]
fn gpu_is_visible() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let info = gpu_info(0).unwrap();
    println!(
        "GPU0: {} sm_{}{} {} SMs, {:.1} GiB total, {:.1} GiB free",
        info.name,
        info.sm_major,
        info.sm_minor,
        info.multiprocessor_count,
        info.total_bytes as f64 / (1u64 << 30) as f64,
        info.free_bytes as f64 / (1u64 << 30) as f64
    );
    assert_eq!(info.warp_size, 32);
}

#[test]
fn cpu_gpu_rust_agree_bit_for_bit() {
    const N: usize = 1 << 16;
    let gpu_there = lbm_kernels::gpu_for_test();
    let mut rng = SplitMix64(0x1234_5678_9ABC_DEF0);
    for frac in [32, 48, 56, 60, 62, 63] {
        // Operands sized so the true product fits the format: |a|,|b| < 2^(31 + frac/2).
        let shift = 64 - (31 + frac / 2) as u32;
        let a: Vec<i64> = (0..N).map(|_| (rng.next() as i64) >> shift).collect();
        let b: Vec<i64> = (0..N).map(|_| (rng.next() as i64) >> shift).collect();
        let x: Vec<f64> = (0..N)
            .map(|_| ((rng.next() >> 11) as f64 / (1u64 << 53) as f64) * 4.0 - 2.0)
            .collect();
        let (mut cfx, mut gfx) = (vec![0i64; N], vec![0i64; N]);
        let (mut cfp, mut gfp) = (vec![0f64; N], vec![0f64; N]);
        // SAFETY: all slices hold N elements.
        unsafe {
            check(ffi::lbm_cpu_selftest_eval(
                a.as_ptr(),
                b.as_ptr(),
                x.as_ptr(),
                cfx.as_mut_ptr(),
                cfp.as_mut_ptr(),
                N as u32,
                frac,
            ))
            .unwrap();
            if gpu_there {
                check(ffi::lbm_gpu_selftest_eval(
                    0,
                    a.as_ptr(),
                    b.as_ptr(),
                    x.as_ptr(),
                    gfx.as_mut_ptr(),
                    gfp.as_mut_ptr(),
                    N as u32,
                    frac,
                ))
                .unwrap();
            }
        }
        let mut fx_cpu_bad = 0usize;
        let mut fx_gpu_bad = 0usize;
        let mut fp_bad = 0usize;
        for i in 0..N {
            let r = fx_mul_ref(a[i], b[i], frac);
            fx_cpu_bad += (cfx[i] != r) as usize;
            fx_gpu_bad += (gpu_there && gfx[i] != r) as usize;
            fp_bad += (gpu_there && cfp[i].to_bits() != gfp[i].to_bits()) as usize;
        }
        assert_eq!(
            fx_cpu_bad, 0,
            "frac={frac}: CPU fixed-point multiply differs from i128 reference"
        );
        assert_eq!(
            fx_gpu_bad, 0,
            "frac={frac}: GPU fixed-point multiply differs from i128 reference"
        );
        assert_eq!(fp_bad, 0, "frac={frac}: CPU and GPU fp64 results differ");
    }
}

#[test]
fn invalid_argument_reports_message() {
    // SAFETY: null pointers are rejected by the library before any access.
    let rc = unsafe {
        ffi::lbm_cpu_selftest_eval(
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
            32,
        )
    };
    let err = check(rc).unwrap_err();
    assert_eq!(err.code, -1);
    assert!(err.message.contains("invalid argument"));
}
