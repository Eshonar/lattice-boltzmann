//! Helpers shared by the experiments.
#![allow(dead_code)]

use std::sync::OnceLock;

use std::f64::consts::PI;

use lbm_bc::{BoxSim, Condition, Prescribed, Source};
use lbm_stab::{AxisBc, C64, Col, Linearised, StabSim, linearise};

/// Lattice speed of sound.
pub const CS: f64 = 0.577_350_269_189_625_8;

/// The machine is shared: the long runs use this pool. `LBM_STAB_THREADS` overrides its size.
pub fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::env::var("LBM_STAB_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool")
    })
}

/// Plug flow: `nx x ny x nz` cells between two walls on the y faces that move with the
/// fluid at speed `speed` along x; x and z periodic. The exact solution is the uniform flow.
pub fn plug(n: [usize; 3], speed: f64, col: Col) -> StabSim {
    let w = [speed, 0.0, 0.0];
    let bc = [
        AxisBc::Periodic,
        AxisBc::Walls { lo: w, hi: w },
        AxisBc::Periodic,
    ];
    let mut sim = StabSim::new(n, bc, col);
    sim.set_equilibrium(|_, _, _| (1.0, w));
    sim
}

/// Largest deviation of density and velocity from the uniform state `(1, u0)`.
pub fn deviation(sim: &StabSim, u0: [f64; 3]) -> f64 {
    let mut worst = 0.0f64;
    for m in sim.macroscopic() {
        if m.iter().any(|v| !v.is_finite()) {
            return f64::INFINITY;
        }
        worst = worst.max(m[0].abs());
        for a in 0..3 {
            worst = worst.max((m[a + 1] - u0[a]).abs());
        }
    }
    worst
}

/// Values joined as `1.2e-3` with spaces.
pub fn line(values: &[f64]) -> String {
    values
        .iter()
        .map(|v| format!("{v:.1e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Largest growth rate over k in [0, pi] (coarse scan) for a plug strip.
pub fn max_rate(sim: &mut StabSim, nk: usize) -> (f64, f64, C64) {
    let lin = linearise(sim, &[0], 1e-6);
    assert!(lin.residual < 1e-12, "not a fixed point: {}", lin.residual);
    let mut best = (f64::NEG_INFINITY, 0.0, C64::ZERO);
    for m in 0..=nk {
        let k = PI * m as f64 / nk as f64;
        let l = lin.leading(&[k]);
        if l.abs().ln() > best.0 {
            best = (l.abs().ln(), k, l);
        }
    }
    best
}

/// Converged Couette flow between a lower wall at `u_lo` and an upper wall at `u_hi`
/// (both along x), on a strip of 5 x ny x 1 cells, built from a one-column run.
pub fn couette(ny: usize, u_lo: f64, u_hi: f64, col: Col, setup: impl Fn(&mut StabSim)) -> StabSim {
    let bc = [
        AxisBc::Periodic,
        AxisBc::Walls {
            lo: [u_lo, 0.0, 0.0],
            hi: [u_hi, 0.0, 0.0],
        },
        AxisBc::Periodic,
    ];
    let mut one = StabSim::new([1, ny, 1], bc, col);
    setup(&mut one);
    one.set_equilibrium(|_, y, _| {
        (
            1.0,
            [
                u_lo + (u_hi - u_lo) * (y as f64 + 0.5) / ny as f64,
                0.0,
                0.0,
            ],
        )
    });
    let steps = (20.0 * (ny * ny) as f64 / col.nu) as usize;
    one.run(steps.max(2000));
    let mut s = StabSim::new([5, ny, 1], bc, col);
    setup(&mut s);
    for y in 0..ny {
        for x in 0..5 {
            let i = s.index(x, y, 0);
            s.populations_mut()[i] = one.populations()[y];
        }
    }
    s
}

/// Steady plane Poiseuille flow driven by the body force `g` between walls at rest, `n` cells
/// across. Returns the velocity profile.
pub fn channel(n: usize, g: f64, col: Col, setup: impl Fn(&mut StabSim)) -> Vec<f64> {
    let rest = AxisBc::Walls {
        lo: [0.0; 3],
        hi: [0.0; 3],
    };
    let mut s = StabSim::new([1, n, 1], [AxisBc::Periodic, rest, AxisBc::Periodic], col);
    setup(&mut s);
    s.set_accel([g, 0.0, 0.0]);
    let a = g / (2.0 * col.nu);
    s.set_equilibrium(|_, y, _| {
        let eta = y as f64 + 0.5;
        (1.0, [a * eta * (n as f64 - eta), 0.0, 0.0])
    });
    let block = (0.25 * (n * n) as f64 / col.nu).ceil() as usize;
    let mut last = f64::NAN;
    for _ in 0..400 {
        s.run(block);
        let q: f64 = s.macroscopic().iter().map(|m| m[1]).sum();
        if ((q - last) / q).abs() < 1e-14 {
            break;
        }
        last = q;
    }
    s.macroscopic().iter().map(|m| m[1]).collect()
}

/// The same channel driven by a density drop `drop` per cell along x instead of a force.
pub fn channel_by_pressure(
    n: usize,
    drop: f64,
    col: Col,
    setup: impl Fn(&mut StabSim),
) -> Vec<f64> {
    let rest = AxisBc::Walls {
        lo: [0.0; 3],
        hi: [0.0; 3],
    };
    let mut s = StabSim::new([1, n, 1], [AxisBc::Periodic, rest, AxisBc::Periodic], col);
    setup(&mut s);
    s.set_density_drop([drop, 0.0, 0.0]);
    let a = drop / 3.0 / (2.0 * col.nu);
    s.set_equilibrium(|_, y, _| {
        let eta = y as f64 + 0.5;
        (1.0, [a * eta * (n as f64 - eta), 0.0, 0.0])
    });
    let block = (0.25 * (n * n) as f64 / col.nu).ceil() as usize;
    let mut last = f64::NAN;
    for _ in 0..400 {
        s.run(block);
        let q: f64 = s.macroscopic().iter().map(|m| (1.0 + m[0]) * m[1]).sum();
        if ((q - last) / q).abs() < 1e-14 {
            break;
        }
        last = q;
    }
    s.macroscopic()
        .iter()
        .map(|m| (1.0 + m[0]) * m[1])
        .collect()
}

/// (flow-rate error against the continuum value g n^3 / (12 nu), mean slip in units of
/// g / (2 nu), spread of the slip over the rows in the same units).
pub fn measure(n: usize, g: f64, nu: f64, u: &[f64]) -> (f64, f64, f64) {
    let a = g / (2.0 * nu);
    let nf = n as f64;
    let q: f64 = u.iter().sum();
    let exact = g * nf.powi(3) / (12.0 * nu);
    let slips: Vec<f64> = (0..n)
        .map(|y| {
            let eta = y as f64 + 0.5;
            (u[y] - a * eta * (nf - eta)) / a
        })
        .collect();
    let mean = slips.iter().sum::<f64>() / nf;
    let spread = slips.iter().map(|s| (s - mean).abs()).fold(0.0, f64::max);
    (q / exact - 1.0, mean, spread)
}

pub fn wrap(a: f64) -> f64 {
    let mut a = a % (2.0 * PI);
    if a > PI {
        a -= 2.0 * PI;
    }
    if a < -PI {
        a += 2.0 * PI;
    }
    a
}

/// The least damped amplification factor whose phase lies within `window` of `target`.
pub fn pick(spec: &[C64], target: f64, window: f64) -> Option<C64> {
    spec.iter()
        .copied()
        .filter(|l| l.abs() > 0.2 && wrap(l.arg() - target).abs() < window)
        .max_by(|a, b| a.abs().total_cmp(&b.abs()))
}

/// Sound running along the first Bloch axis with the flow `u` along it: (speed relative to
/// the fluid over the lattice sound speed minus 1, damping per step).
pub fn sound(lin: &Linearised, k: &[f64], u: f64) -> (f64, f64) {
    let kk = k[0];
    let spec = lin.spectrum(k);
    let l = pick(&spec, -kk * (CS + u), 0.3 * kk * CS).expect("an acoustic mode");
    ((-l.arg() / kk - u) / CS - 1.0, -l.abs().ln())
}

/// Shear wave carried by the flow: (phase drift per step minus the convective one, damping
/// per step).
pub fn shear(lin: &Linearised, k: &[f64], ku: f64) -> (f64, f64) {
    let spec = lin.spectrum(k);
    let kk = k.iter().map(|v| v * v).sum::<f64>().sqrt();
    let l = pick(&spec, -ku, 0.2 * kk * CS).expect("a shear mode");
    (wrap(l.arg() + ku), -l.abs().ln())
}

pub fn periodic(n: [usize; 3], u: [f64; 3], col: Col) -> StabSim {
    let mut s = StabSim::new(n, [AxisBc::Periodic; 3], col);
    s.set_equilibrium(|_, _, _| (1.0, u));
    s
}

/// Channel of `ny` cells between walls that move with the fluid at `u` along x.
pub fn channel_wave(
    ny: usize,
    u: f64,
    col: Col,
    setup: impl Fn(&mut StabSim),
    wl: f64,
) -> (f64, f64, f64) {
    let mut s = plug([5, ny, 1], u, col);
    setup(&mut s);
    let lin = linearise(&mut s, &[0], 1e-6);
    let k = 2.0 * PI / wl;
    let (c, d) = sound(&lin, &[k], u);
    (c, d, lin.residual)
}

pub fn duct(l: usize, u: f64, nu: f64, sigma: f64, bulk_ratio: f64) -> BoxSim {
    let par = lbm_ref::Params {
        c_wale: 0.0,
        sigma,
        ..lbm_ref::Params::new(nu, bulk_ratio)
    };
    let cond = [
        Condition::Velocity(Source::constant(Prescribed::velocity([u, 0.0, 0.0]))),
        Condition::Pressure(Source::constant(Prescribed::density(0.0))),
        Condition::Periodic,
        Condition::Periodic,
        Condition::Periodic,
        Condition::Periodic,
    ];
    let mut sim = BoxSim::new([l, 5, 1], cond, par).expect("box");
    sim.set_equilibrium(|_, _, _| (1.0, [u, 0.0, 0.0]));
    sim
}

/// Largest growth rate per step of a periodic box over a `m x m` grid of `(k_x, k_y)` in
/// `[0, pi]^2`, with the wavenumbers where it occurs.
pub fn bulk_rate(col: Col, u: [f64; 3], m: usize) -> (f64, [f64; 2]) {
    let mut s = periodic([5, 5, 1], u, col);
    let lin = linearise(&mut s, &[0, 1], 1e-6);
    assert!(lin.residual < 1e-12, "not a fixed point: {}", lin.residual);
    let mut best = (f64::NEG_INFINITY, [0.0; 2]);
    for i in 0..=m {
        for j in 0..=m {
            let k = [PI * i as f64 / m as f64, PI * j as f64 / m as f64];
            let r = lin.leading(&k).abs().ln();
            if r > best.0 {
                best = (r, k);
            }
        }
    }
    best
}
