//! Helpers shared by the integration tests.
#![allow(dead_code)]

use lbm_core::{C, Q, W};
use lbm_ref::{Dd, Gradients, Real};

/// SplitMix64: small deterministic generator, so the tests need no dependency.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [-1, 1) on a 2^-31 grid, so the value is exact in every tested type with
    /// at least 31 fractional bits.
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 32) as i64 - (1 << 31)) as f64 / (1u64 << 31) as f64
    }
}

/// Random deviations of relative size `amp`, scaled like the weights.
pub fn random_df(rng: &mut Rng, amp: f64) -> [f64; Q] {
    let mut df = [0.0; Q];
    for (q, v) in df.iter_mut().enumerate() {
        // 27 w_q rounded to a power of two keeps the values on a binary grid
        let scale = match C[q].iter().filter(|&&c| c != 0).count() {
            0 => 8.0,
            1 => 2.0,
            2 => 0.5,
            _ => 0.125,
        };
        debug_assert!((27.0 * W[q] / scale - 1.0).abs() < 1e-12);
        *v = amp * scale * rng.uniform();
    }
    df
}

/// Random 3-vector with components in `[-amp, amp)`.
pub fn random_vec(rng: &mut Rng, amp: f64) -> [f64; 3] {
    [
        amp * rng.uniform(),
        amp * rng.uniform(),
        amp * rng.uniform(),
    ]
}

/// Random 3x3 matrix with entries in `[-amp, amp)`.
pub fn random_mat(rng: &mut Rng, amp: f64) -> [[f64; 3]; 3] {
    [
        random_vec(rng, amp),
        random_vec(rng, amp),
        random_vec(rng, amp),
    ]
}

/// Converts an array of `f64` into the number type `R`.
pub fn conv<R: Real, const N: usize>(a: &[f64; N]) -> [R; N] {
    a.map(R::from_f64)
}

/// Converts a matrix of `f64` into the number type `R`.
pub fn conv_mat<R: Real>(a: &[[f64; 3]; 3]) -> [[R; 3]; 3] {
    a.map(|row| row.map(R::from_f64))
}

/// Random velocity and density gradients with entries in `[-amp, amp)`, as `f64`.
pub fn random_gradients(rng: &mut Rng, amp: f64) -> Gradients<f64> {
    Gradients {
        u: random_mat(rng, amp),
        rho: random_vec(rng, amp),
    }
}

/// Converts gradients of `f64` into the number type `R`.
pub fn conv_grad<R: Real>(g: &Gradients<f64>) -> Gradients<R> {
    Gradients {
        u: conv_mat(&g.u),
        rho: conv(&g.rho),
    }
}

/// `|a - b|` evaluated in double-double.
pub fn diff<A: Real, B: Real>(a: A, b: B) -> f64 {
    (a.to_dd() - b.to_dd()).abs().to_f64()
}

/// Largest `|a[i] - b[i]|`, evaluated in double-double.
pub fn max_diff<A: Real, B: Real>(a: &[A], b: &[B]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| diff(x, y))
        .fold(0.0, f64::max)
}

/// Sum of the values and their first moments, in double-double.
pub fn mass_momentum_dd<R: Real>(f: &[R; Q]) -> (Dd, [Dd; 3]) {
    let mut mass = Dd::ZERO;
    let mut mom = [Dd::ZERO; 3];
    for q in 0..Q {
        let v = f[q].to_dd();
        mass = mass + v;
        for a in 0..3 {
            mom[a] = mom[a] + v * Dd::from_f64(f64::from(C[q][a]));
        }
    }
    (mass, mom)
}
