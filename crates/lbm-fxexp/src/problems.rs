//! The test problems: exact initial states in periodic boxes.

use std::f64::consts::PI;

use lbm_core::Q;
use lbm_ref::{Dd, Lattice, Params, Real, equilibrium};

use crate::run::Problem;

/// Speed of sound, `1 / sqrt(3)`.
pub const CS: f64 = 0.577_350_269_189_625_8;

/// Parameters of every experiment. All are dyadic so that each number type holds the same
/// values: `nu = 2^-10` (`omega1 = 1.988`), `r_zeta = 5/8`, `sigma = 63/64`, no subgrid model.
pub fn base_params() -> Params<Dd> {
    Params {
        nu: Dd::from_ratio(1, 1024),
        bulk_ratio: Dd::from_ratio(5, 8),
        omega2: None,
        sigma: Dd::from_ratio(63, 64),
        c_wale: Dd::ZERO,
        galilean_correction: true,
        fd_defect: true,
        momentum_closure: false,
        rest_from_sum: false,
        post_correction: true,
    }
}

/// Equilibrium of the density deviation and velocity returned by `state(x, y, z)`, evaluated
/// in double-double.
fn equilibrium_state(
    n: [usize; 3],
    state: impl Fn(f64, f64, f64) -> (Dd, [Dd; 3]),
) -> Vec<[Dd; Q]> {
    let lat = Lattice::<Dd>::new();
    let mut init = Vec::with_capacity(n[0] * n[1] * n[2]);
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let (drho, u) = state(x as f64, y as f64, z as f64);
                init.push(equilibrium(&lat, Dd::ONE + drho, &u));
            }
        }
    }
    init
}

/// 1, 2, 3, 4, 6, 8, 12, ... up to `steps`, and `steps` itself.
fn sample_steps(steps: usize) -> Vec<usize> {
    let mut v = Vec::new();
    let mut p = 1;
    while p <= steps {
        v.push(p);
        if p >= 2 && p + p / 2 <= steps {
            v.push(p + p / 2);
        }
        p *= 2;
    }
    if v.last() != Some(&steps) {
        v.push(steps);
    }
    v
}

fn problem(name: String, n: [usize; 3], init: Vec<[Dd; Q]>, steps: usize, signal: f64) -> Problem {
    Problem {
        name,
        n,
        par: base_params(),
        init,
        steps,
        samples: sample_steps(steps),
        signal,
    }
}

/// Three-dimensional Taylor-Green vortex in an `n^3` box with peak velocity `mach / sqrt(3)`.
pub fn taylor_green(n: usize, mach: f64, steps: usize) -> Problem {
    let k = 2.0 * PI / n as f64;
    let u0 = mach * CS;
    let d = Dd::from_f64;
    let init = equilibrium_state([n, n, n], |x, y, z| {
        let (x, y, z) = (k * x, k * y, k * z);
        let p = u0 * u0 / 16.0 * ((2.0 * x).cos() + (2.0 * y).cos()) * ((2.0 * z).cos() + 2.0);
        let u = [
            u0 * x.sin() * y.cos() * z.cos(),
            -u0 * x.cos() * y.sin() * z.cos(),
            0.0,
        ];
        (d(3.0 * p), u.map(d))
    });
    problem(format!("tgv{n}-ma{mach}"), [n, n, n], init, steps, u0)
}

/// [`sound`] with the viscosity `nu` instead of that of [`base_params`]. A small viscosity
/// keeps the wave alive over the many steps of the growth measurement.
pub fn sound_with_viscosity(
    len: usize,
    amplitude: f64,
    mach: f64,
    steps: usize,
    nu: f64,
) -> Problem {
    let mut prob = sound(len, amplitude, mach, steps);
    prob.par.nu = Dd::from_f64(nu);
    prob.name = format!("{}-nu{nu:.1e}", prob.name);
    prob
}

/// Plane sound wave of relative density amplitude `amplitude` along x in a `len x 1 x 1`
/// box, over a uniform flow of Mach number `mach` in the direction (0.8, 0.6, 0).
pub fn sound(len: usize, amplitude: f64, mach: f64, steps: usize) -> Problem {
    let k = 2.0 * PI / len as f64;
    let flow = [0.8 * mach * CS, 0.6 * mach * CS, 0.0];
    let d = Dd::from_f64;
    let init = equilibrium_state([len, 1, 1], |x, _, _| {
        let s = amplitude * (k * x).sin();
        (d(s), [d(flow[0]) + d(CS * s), d(flow[1]), d(flow[2])])
    });
    problem(
        format!("sound-a{amplitude:.0e}-ma{mach}"),
        [len, 1, 1],
        init,
        steps,
        amplitude,
    )
}

/// Uniform flow of Mach number `mach` in the direction (0.8, 0.48, 0.36) in an `n^3` box,
/// with shear and density perturbations of relative size `perturb`.
pub fn drift(n: usize, mach: f64, perturb: f64, steps: usize) -> Problem {
    let k = 2.0 * PI / n as f64;
    let flow = [0.8, 0.48, 0.36].map(|c| c * mach * CS);
    let d = Dd::from_f64;
    let init = equilibrium_state([n, n, n], |x, y, z| {
        let u = [
            flow[0] + perturb * (k * y).sin(),
            flow[1] + perturb * (k * z).sin(),
            flow[2] + perturb * (k * x).sin(),
        ];
        (d(perturb * (k * (x + y + z)).cos()), u.map(d))
    });
    let mut p = problem(
        format!("drift{n}-ma{mach}-p{perturb:.0e}"),
        [n, n, n],
        init,
        steps,
        1.0,
    );
    // Decades are enough for a drift.
    p.samples = (0..=steps.ilog10()).map(|e| 10usize.pow(e)).collect();
    if p.samples.last() != Some(&steps) {
        p.samples.push(steps);
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_steps_are_increasing_and_end_at_the_last_step() {
        assert_eq!(sample_steps(16), [1, 2, 3, 4, 6, 8, 12, 16]);
        assert_eq!(sample_steps(20), [1, 2, 3, 4, 6, 8, 12, 16, 20]);
        assert_eq!(sample_steps(1), [1]);
    }
}
