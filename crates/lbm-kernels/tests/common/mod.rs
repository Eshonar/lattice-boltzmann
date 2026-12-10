//! Helpers shared by the integration tests.
#![allow(dead_code)]

use lbm_core::PATCH_CELLS;
use lbm_kernels::{HostLevel, UniformBox};

/// SplitMix64: small deterministic generator, so the tests need no dependency.
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in [lo, hi).
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
}

/// A complex number as (re, im); enough for single-mode projections.
#[derive(Clone, Copy, Debug)]
pub struct Cplx {
    pub re: f64,
    pub im: f64,
}

impl Cplx {
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }

    /// self / other
    pub fn div(self, o: Cplx) -> Cplx {
        let d = o.re * o.re + o.im * o.im;
        Cplx {
            re: (self.re * o.re + self.im * o.im) / d,
            im: (self.im * o.re - self.re * o.im) / d,
        }
    }
}

/// Sum over all fluid cells of `value(position, [drho, ux, uy, uz]) * exp(-i phase(position))`,
/// read from the M buffer.
pub fn project(
    grid: &UniformBox,
    level: &HostLevel,
    value: impl Fn([usize; 3], [f64; 4]) -> f64,
    phase: impl Fn([usize; 3]) -> f64,
) -> Cplx {
    let mut acc = Cplx { re: 0.0, im: 0.0 };
    for p in 0..level.n_patches() {
        for c in 0..PATCH_CELLS {
            if level.flags()[p * PATCH_CELLS + c] != 0 {
                continue;
            }
            let x = grid.position(p, c);
            let v = value(x, level.macro_at(p, c));
            let ph = phase(x);
            acc.re += v * ph.cos();
            acc.im -= v * ph.sin();
        }
    }
    acc
}

/// Bitwise comparison of two slices of raw slots; returns the number of differing entries
/// and the index of the first.
pub fn count_diff(a: &[u64], b: &[u64]) -> (usize, Option<usize>) {
    assert_eq!(a.len(), b.len());
    let mut n = 0;
    let mut first = None;
    for i in 0..a.len() {
        if a[i] != b[i] {
            n += 1;
            first.get_or_insert(i);
        }
    }
    (n, first)
}

pub fn bits_of(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A uniform box with its level, parameters and a CPU stepper.
pub struct BoxSim {
    pub grid: UniformBox,
    pub level: HostLevel,
    pub params: lbm_kernels::Params,
    pub stepper: lbm_kernels::CpuStepper,
}

impl BoxSim {
    /// A box of `np` patches in fp64 storage, Morton-ordered, stepped with `threads` threads.
    pub fn new(
        np: [usize; 3],
        bc: [lbm_kernels::AxisBc; 3],
        wall_u: Vec<[f64; 3]>,
        params: lbm_kernels::Params,
        threads: usize,
    ) -> Self {
        let grid = UniformBox::new(np, bc, true).unwrap();
        let level = grid.build(lbm_kernels::Storage::Fp64, wall_u).unwrap();
        BoxSim {
            grid,
            level,
            params,
            stepper: lbm_kernels::CpuStepper::new(threads).unwrap(),
        }
    }

    /// Equilibrium of the density and velocity `field` gives for each fluid cell.
    pub fn init(&mut self, field: impl Fn([usize; 3]) -> (f64, [f64; 3])) {
        self.grid.init_equilibrium(&mut self.level, field).unwrap();
    }

    /// Phase (a) only: brings M up to date with F_src.
    pub fn macros(&mut self) {
        self.stepper
            .macro_pass(&mut self.level, &self.params)
            .unwrap();
    }

    /// One full time step.
    pub fn step(&mut self) {
        self.stepper.step(&mut self.level, &self.params).unwrap();
    }

    /// Phase (b) and swap, for callers that ran phase (a) themselves to look at M.
    pub fn finish_step(&mut self) {
        self.stepper
            .collide_push(&mut self.level, &self.params)
            .unwrap();
        self.level.swap();
    }

    /// `[drho, ux, uy, uz]` at a box position, from M.
    pub fn macro_at(&self, x: [usize; 3]) -> [f64; 4] {
        let (p, c) = self.grid.locate(x);
        self.level.macro_at(p, c)
    }
}
