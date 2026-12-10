//! Helpers shared by the integration tests.
#![allow(dead_code)]

pub mod pulse;
pub mod reflect;

use std::sync::OnceLock;

use lbm_bc::{BoxSim, Condition, Prescribed, Source};
use lbm_ref::Params;

/// Lattice speed of sound.
pub const CS: f64 = 0.577_350_269_189_625_8;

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

    /// Uniform in [-1, 1).
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 32) as i64 - (1 << 31)) as f64 / (1u64 << 31) as f64
    }
}

/// The machine is shared with other jobs: the measurement runs use this pool instead of
/// one thread per core. `LBM_BC_THREADS` overrides the size.
pub fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::env::var("LBM_BC_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(12);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool")
    })
}

/// Collision parameters of the measurements: air-like bulk ratio, the default blend, no
/// subgrid model.
pub fn params(nu: f64) -> Params<f64> {
    Params {
        c_wale: 0.0,
        ..Params::new(nu, 0.6)
    }
}

/// Six periodic faces.
pub fn all_periodic() -> [Condition; 6] {
    std::array::from_fn(|_| Condition::Periodic)
}

/// A velocity face with a constant velocity.
pub fn velocity(u: [f64; 3]) -> Condition {
    Condition::Velocity(Source::constant(Prescribed::velocity(u)))
}

/// A pressure face with a constant density deviation.
pub fn pressure(drho: f64) -> Condition {
    Condition::Pressure(Source::constant(Prescribed::density(drho)))
}

/// A far-field face with a constant state.
pub fn far_field(drho: f64, u: [f64; 3]) -> Condition {
    Condition::FarField(Source::constant(Prescribed::state(drho, u)))
}

/// Largest `|drho|` and largest deviation of the velocity from `u0` over the fluid cells;
/// infinite when a value is not finite.
pub fn deviation_from(sim: &BoxSim, drho0: f64, u0: [f64; 3]) -> (f64, f64) {
    let mut worst = (0.0f64, 0.0f64);
    for (i, m) in sim.macroscopic().iter().enumerate() {
        if sim.flag(i) != 0 {
            continue;
        }
        if m.iter().any(|v| !v.is_finite()) {
            return (f64::INFINITY, f64::INFINITY);
        }
        worst.0 = worst.0.max((m[0] - drho0).abs());
        for a in 0..3 {
            worst.1 = worst.1.max((m[a + 1] - u0[a]).abs());
        }
    }
    worst
}

/// `10 tau^3 - 15 tau^4 + 6 tau^5` on `[0, 1]` (`docs/DESIGN.md` section 4.9).
pub fn smooth_step(tau: f64) -> f64 {
    if tau <= 0.0 {
        0.0
    } else if tau >= 1.0 {
        1.0
    } else {
        tau * tau * tau * (10.0 + tau * (6.0 * tau - 15.0))
    }
}
