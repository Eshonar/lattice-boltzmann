//! Wall model kernels (`docs/spec/wall_kernel.md`).
//!
//! W0: the deterministic math (`cxx/include/lbm/wall.h`) gives the same bits on the CPU, on
//! the GPU, in its Rust version (`lbm_wall::detmath`) and in the reference's wall law
//! (`lbm_wall::Spalding`, decision D2), and stays within a few units in the last place of the
//! library `exp` and `ln`. The wall law against the library version: `lbm_wall::detmath` tests.

use lbm_kernels::check;
use lbm_kernels::wall_ffi::{
    LBM_WALL_MATH_EDDY_RATIO, LBM_WALL_MATH_EXP, LBM_WALL_MATH_LN, LBM_WALL_MATH_U_PLUS,
    LBM_WALL_MATH_U_TAU, lbm_cpu_wall_math_eval, lbm_gpu_wall_math_eval,
};
use lbm_wall::{Spalding, detmath};

/// SplitMix64: small deterministic generator.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Log-uniform in [lo, hi).
    fn log_uniform(&mut self, lo: f64, hi: f64) -> f64 {
        (lo.ln() + self.unit() * (hi.ln() - lo.ln())).exp()
    }
}

fn eval(fun: i32, s: &Spalding, input: &[f64], per: usize) -> (Vec<f64>, Vec<f64>) {
    let n = input.len() / per;
    let mut cpu = vec![0.0; n];
    let mut gpu = vec![0.0; n];
    unsafe {
        check(lbm_cpu_wall_math_eval(
            fun,
            s.kappa,
            s.b,
            input.as_ptr(),
            cpu.as_mut_ptr(),
            n as u32,
        ))
        .unwrap();
        check(lbm_gpu_wall_math_eval(
            0,
            fun,
            s.kappa,
            s.b,
            input.as_ptr(),
            gpu.as_mut_ptr(),
            n as u32,
        ))
        .unwrap();
    }
    (cpu, gpu)
}

/// Units in the last place between two finite doubles of the same sign.
fn ulps(a: f64, b: f64) -> u64 {
    (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs()
}

/// Same bits, or both NaN (the bits of a NaN carry no meaning here).
fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// Counts of values whose bits differ: CPU vs GPU and CPU vs Rust.
fn bit_differences(cpu: &[f64], gpu: &[f64], rust: &[f64]) -> (usize, usize) {
    let d = |a: &[f64], b: &[f64]| a.iter().zip(b).filter(|(x, y)| !same(**x, **y)).count();
    (d(cpu, gpu), d(cpu, rust))
}

#[test]
fn deterministic_exp_and_ln() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    let s = Spalding::default();
    let mut rng = SplitMix64(0x5EED_0001);
    // exp: the whole accepted range, near zero, near multiples of ln 2, and outside the range
    let mut xs: Vec<f64> = (0..200_000).map(|_| -708.0 + 1417.0 * rng.unit()).collect();
    xs.extend((0..50_000).map(|_| (rng.unit() - 0.5) * 1e-3));
    xs.extend((-40..=40).map(|k| f64::from(k) * std::f64::consts::LN_2));
    xs.extend((0..20_000).map(|_| -30.0 + 60.0 * rng.unit()));
    xs.extend([0.0, -0.0, 1.0, -1.0, 709.0, -708.0, 710.0, -709.0, f64::NAN]);
    let (cpu, gpu) = eval(LBM_WALL_MATH_EXP, &s, &xs, 1);
    let rust: Vec<f64> = xs.iter().map(|&x| detmath::det_exp(x)).collect();
    let (dg, dr) = bit_differences(&cpu, &gpu, &rust);
    let worst = xs
        .iter()
        .zip(&cpu)
        .filter(|(x, _)| x.abs() <= 708.0)
        .map(|(&x, &v)| ulps(v, x.exp()))
        .max()
        .unwrap();
    println!("exp: {} values, CPU != GPU {dg}, CPU != Rust {dr}, worst vs library {worst} ulp", xs.len());
    assert_eq!((dg, dr), (0, 0));
    assert!(worst <= 2);

    // ln: normal and subnormal arguments, around 1 and the split points
    let mut ys: Vec<f64> = (0..200_000).map(|_| rng.log_uniform(1e-300, 1e300)).collect();
    ys.extend((0..50_000).map(|_| 1.0 + (rng.unit() - 0.5) * 1e-6));
    ys.extend((0..20_000).map(|_| rng.log_uniform(0.5, 2.0)));
    ys.extend((0..1000).map(|_| rng.log_uniform(1e-320, 1e-308)));
    ys.extend([1.0, 0.5, 2.0, std::f64::consts::FRAC_1_SQRT_2, f64::MIN_POSITIVE, f64::MAX, 0.0, -1.0]);
    let (cpu, gpu) = eval(LBM_WALL_MATH_LN, &s, &ys, 1);
    let rust: Vec<f64> = ys.iter().map(|&y| detmath::det_ln(y)).collect();
    let (dg, dr) = bit_differences(&cpu, &gpu, &rust);
    let worst = ys
        .iter()
        .zip(&cpu)
        .filter(|(y, _)| **y >= f64::MIN_POSITIVE && (**y - 1.0).abs() > 1e-3)
        .map(|(&y, &v)| ulps(v, y.ln()))
        .max()
        .unwrap();
    // close to 1 the result is tiny: compare in absolute terms
    let worst_near_one = ys
        .iter()
        .zip(&cpu)
        .filter(|(y, _)| (**y - 1.0).abs() <= 1e-3)
        .map(|(&y, &v)| (v - y.ln()).abs() / f64::EPSILON)
        .fold(0.0, f64::max);
    println!(
        "ln: {} values, CPU != GPU {dg}, CPU != Rust {dr}, worst vs library {worst} ulp \
         (near 1: {worst_near_one:.2} eps absolute)",
        ys.len()
    );
    assert_eq!((dg, dr), (0, 0));
    // the logarithm only starts the Newton iterations of the wall law: a few ulp is enough
    assert!(worst <= 4);
    assert!(worst_near_one <= 2.0);
}

#[test]
fn deterministic_spalding() {
    if !lbm_kernels::gpu_for_test() {
        return;
    }
    // the reference's own law (`lbm_wall::Spalding`) uses the same functions (decision D2):
    // the kernel gives its bits
    let s = Spalding::default();
    let mut rng = SplitMix64(0x5EED_0002);
    // y+ from the sublayer to far beyond the log layer
    let mut yps: Vec<f64> = (0..100_000).map(|_| rng.log_uniform(1e-3, 1e6)).collect();
    yps.extend([0.0, -1.0, 1.0, 11.0, 30.0, 100.0]);
    for (fun, name) in [(LBM_WALL_MATH_U_PLUS, "u+"), (LBM_WALL_MATH_EDDY_RATIO, "dy+/du+ - 1")] {
        let (cpu, gpu) = eval(fun, &s, &yps, 1);
        let (rust, law): (Vec<f64>, Vec<f64>) = yps
            .iter()
            .map(|&yp| {
                if fun == LBM_WALL_MATH_U_PLUS {
                    (detmath::u_plus(&s, yp), s.u_plus(yp))
                } else {
                    (detmath::eddy_ratio(&s, yp), s.eddy_ratio(yp))
                }
            })
            .unzip();
        let (dg, dr) = bit_differences(&cpu, &gpu, &rust);
        let dl = bit_differences(&cpu, &cpu, &law).1;
        println!("{name}: {} values, CPU != GPU {dg}, CPU != Rust {dr}, CPU != lbm-wall {dl}", yps.len());
        assert_eq!((dg, dr, dl), (0, 0, 0));
    }
    // u_tau over the ranges of the runs: speeds up to Mach 1.4 at theta 0.55, the first
    // node's distance from a sliver to several cells, laminar to wall-modelled viscosities
    let mut input = Vec::new();
    for _ in 0..100_000 {
        input.push(rng.log_uniform(1e-6, 0.7));
        input.push(rng.log_uniform(0.05, 20.0));
        input.push(rng.log_uniform(1e-7, 0.05));
    }
    input.extend([0.0, 1.0, 1e-3, 0.1, 0.0, 1e-3, 0.08, 1.4, 1.6e-5]);
    let (cpu, gpu) = eval(LBM_WALL_MATH_U_TAU, &s, &input, 3);
    let rust: Vec<f64> =
        input.chunks(3).map(|c| detmath::u_tau(&s, c[0], c[1], c[2])).collect();
    let law: Vec<f64> = input.chunks(3).map(|c| s.u_tau(c[0], c[1], c[2])).collect();
    let (dg, dr) = bit_differences(&cpu, &gpu, &rust);
    let dl = bit_differences(&cpu, &cpu, &law).1;
    println!("u_tau: {} values, CPU != GPU {dg}, CPU != Rust {dr}, CPU != lbm-wall {dl}", cpu.len());
    assert_eq!((dg, dr, dl), (0, 0, 0));
}
