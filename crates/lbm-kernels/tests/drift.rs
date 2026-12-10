//! Mass and momentum drift of the fp64 step in periodic boxes without body force: the
//! required checks at the end of section 6 of `docs/spec/collision.md`.
//!
//! The line constants of the inverse transform are binary multiples of 1/3 and 1/9 and all
//! round to (1 - 2^-54) times their value, so the y and z pass return 2^-54 u less momentum
//! than they were given, every step. The correction after the collision (section 6.1)
//! removes that, and it must not open another leak: on a sound wave over a uniform flow the
//! rounding of the line sums has a preferred sign, which is where a closure inside the
//! transform failed.

mod common;

use common::BoxSim;
use lbm_core::{C, PATCH_CELLS};
use lbm_kernels::{AxisBc, Params};

/// A sum of doubles kept exactly, as a list of parts that do not overlap.
#[derive(Clone, Default)]
struct Exact(Vec<f64>);

impl Exact {
    fn add(&mut self, mut x: f64) {
        let mut kept = Vec::with_capacity(self.0.len() + 1);
        for &y in &self.0 {
            // two-sum: hi + lo == x + y exactly
            let hi = x + y;
            let bb = hi - x;
            let lo = (x - (hi - bb)) + (y - bb);
            if lo != 0.0 {
                kept.push(lo);
            }
            x = hi;
        }
        kept.push(x);
        self.0 = kept;
    }

    /// `self - other`, rounded once.
    fn minus(&self, other: &Exact) -> f64 {
        let mut d = self.clone();
        for &y in &other.0 {
            d.add(-y);
        }
        d.0.iter().sum()
    }
}

/// Exact mass and momentum of the stored deviations of all fluid cells:
/// `[sum df, sum cx df, sum cy df, sum cz df]`.
fn totals(sim: &BoxSim) -> [Exact; 4] {
    let mut t: [Exact; 4] = Default::default();
    for p in 0..sim.level.n_patches() {
        for c in 0..PATCH_CELLS {
            if sim.level.flags()[p * PATCH_CELLS + c] != 0 {
                continue;
            }
            let df = sim.level.cell_df(p, c);
            for (q, &v) in df.iter().enumerate() {
                t[0].add(v);
                for a in 0..3 {
                    if C[q][a] != 0 {
                        t[1 + a].add(C[q][a] as f64 * v);
                    }
                }
            }
        }
    }
    t
}

/// Change per cell and step of mass and momentum over `steps` steps.
fn drift(sim: &mut BoxSim, steps: usize) -> [f64; 4] {
    let cells = (sim.level.n_patches() * PATCH_CELLS) as f64;
    let start = totals(sim);
    for _ in 0..steps {
        sim.step();
    }
    let end = totals(sim);
    std::array::from_fn(|i| end[i].minus(&start[i]) / cells / steps as f64)
}

const BIAS: f64 = 1.0 / (1u64 << 54) as f64;
/// Limit of the specification, in units of 2^-54 (mass) and 2^-54 u (momentum).
const LIMIT: f64 = 0.05;

#[test]
fn momentum_drift_in_a_periodic_box_is_below_the_limit() {
    const STEPS: usize = 4000;
    let cs = (1.0f64 / 3.0).sqrt();
    let dir = [0.8, 0.48, 0.36];
    let u0 = [0.1 * cs * dir[0], 0.1 * cs * dir[1], 0.1 * cs * dir[2]];
    let mut params = Params::new(1.0 / 1024.0, 0.625);
    params.sigma = 63.0 / 64.0;
    params.c_wale = 0.0;
    let mut sim = BoxSim::new([2, 2, 2], [AxisBc::Periodic; 3], vec![], params, 1);
    let k = 2.0 * std::f64::consts::PI / 8.0;
    sim.init(|x| {
        let s = 1e-3 * (k * x[0] as f64).sin() * (k * x[1] as f64).cos();
        let t = 1e-3 * (k * x[2] as f64).sin();
        (1.0 + t, [u0[0] + s, u0[1] - s, u0[2] + t])
    });
    let d = drift(&mut sim, STEPS);
    println!("8^3 periodic box, Mach 0.1, {STEPS} steps: change per cell and step");
    println!("  quantity   u            measured       in 2^-54 (u)   limit");
    println!(
        "  mass                    {:+.4e}    {:+.4}        (reported)",
        d[0],
        d[0] / BIAS
    );
    let mut worst = 0.0f64;
    for a in 0..3 {
        let rel = d[1 + a] / (BIAS * u0[a]);
        println!(
            "  {}          {:.6e} {:+.4e}    {:+.4}        {LIMIT}",
            ["x", "y", "z"][a],
            u0[a],
            d[1 + a],
            rel
        );
        worst = worst.max(rel.abs());
    }
    println!(
        "  without the correction (2026-12-05): x +0.000, y -1.000, z -0.999; with the closure \
         inside the transform that section 6.1 had until 2026-12-06: -0.0020, -0.0011, -0.0015"
    );
    assert!(
        worst < LIMIT,
        "momentum drift of {worst} x 2^-54 u per step (limit {LIMIT})"
    );
}

#[test]
fn sound_wave_on_a_uniform_flow_keeps_mass_and_momentum() {
    // 32 x 1 x 1 of the specification; the box here is 32 x 4 x 4 cells with nothing varying
    // along y and z, which is the same computation in every cell of a line.
    const STEPS: usize = 512;
    const AMP: f64 = 1e-3;
    let cs = (1.0f64 / 3.0).sqrt();
    let u0 = [0.08 * cs, 0.06 * cs, 0.0];
    let mut params = Params::without_gradient(1e-3, 0.6);
    params.omega2 = Some(1.0);
    let mut sim = BoxSim::new([8, 1, 1], [AxisBc::Periodic; 3], vec![], params, 1);
    let k = 2.0 * std::f64::consts::PI / 32.0;
    sim.init(|x| {
        let e = AMP * (k * x[0] as f64).sin();
        (1.0 + e, [u0[0] + cs * e, u0[1], u0[2]])
    });
    let d = drift(&mut sim, STEPS);
    let rel = [d[0] / BIAS, d[1] / (BIAS * u0[0]), d[2] / (BIAS * u0[1])];
    println!(
        "sound wave (amplitude {AMP:e}) along x on a uniform flow of Mach 0.1 along (0.8, 0.6, 0), \
         32 cells, {STEPS} steps: change per cell and step"
    );
    println!("  quantity     measured       in 2^-54 (u)   limit");
    for (i, name) in ["mass", "x momentum", "y momentum"].iter().enumerate() {
        println!(
            "  {name:<11}  {:+.4e}    {:+.4}        {LIMIT}",
            d[i], rel[i]
        );
    }
    println!("  z momentum   {:+.4e}    (u_z = 0, reported)", d[3]);
    println!(
        "  Python copy of the specification: +0.0002, +0.000, -0.002 with the correction, \
         -0.0012, -0.172, -0.996 without"
    );
    for (i, v) in rel.iter().enumerate() {
        assert!(
            v.abs() < LIMIT,
            "{}: drift of {v} x 2^-54 per cell and step (limit {LIMIT})",
            ["mass", "x momentum", "y momentum"][i]
        );
    }
}
