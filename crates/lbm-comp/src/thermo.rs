//! Equation of state and transport properties (spec section 2).
//!
//! Lattice units: `p = rho theta / 3`, so `theta` is the temperature over the lattice
//! temperature `c_s^2 = 1/3`. The stored entropy variable is `A = theta / rho^(gamma - 1)`,
//! which is `exp((s - s_0) / c_v)`: constant along particle paths in smooth adiabatic flow.

use crate::params::{CompParams, ViscLaw};

/// Number of Newton steps of [`rho_pow`]. Six steps reach full fp64 precision for densities
/// from 0.1 to 10 when the exponent is 2/5.
pub const POW_NEWTON_STEPS: usize = 8;

/// `(p, q)` with `gamma - 1 = p / q` for small integers, so the power can be taken with the
/// four basic operations; `None` otherwise.
pub fn rational_exponent(gamma: f64) -> Option<(u32, u32)> {
    let e = gamma - 1.0;
    for q in 1..=8u32 {
        let p = (e * f64::from(q)).round();
        if (1.0..=16.0).contains(&p) && (p / f64::from(q) - e).abs() < 1e-12 {
            return Some((p as u32, q));
        }
    }
    None
}

/// `rho^(gamma - 1)`.
///
/// For `gamma == 1` this is exactly one. For `gamma - 1 = p / q` (air: 2/5) it is the root of
/// `y^q = rho^p` by a fixed number of Newton steps from the tangent `1 + (p/q)(rho - 1)`,
/// which lies above the root, so the steps decrease monotonically. Only `+ - * /`: the C++
/// kernels can reproduce it bit for bit. Other exponents fall back to `powf`.
pub fn rho_pow(rho: f64, gamma: f64) -> f64 {
    if gamma == 1.0 {
        return 1.0;
    }
    match rational_exponent(gamma) {
        Some((p, q)) => ratio_pow(rho, p, q),
        None => rho.powf(gamma - 1.0),
    }
}

/// `x^(m / n)` for `x > 0` and `1 <= m`, `1 <= n`: the root of `y^n = x^m` by
/// [`POW_NEWTON_STEPS`] Newton steps from the tangent `1 + (m/n)(x - 1)` (spec 2.1; the
/// operation order of [`rho_pow`], which is this with `(m, n) = (p, q)`). For `m < n` the
/// tangent lies above the root and the steps decrease monotonically. `x == 1` gives exactly 1.
pub fn ratio_pow(x: f64, m: u32, n: u32) -> f64 {
    let mut xm = 1.0;
    for _ in 0..m {
        xm *= x;
    }
    let (mf, nf) = (f64::from(m), f64::from(n));
    let mut y = 1.0 + mf / nf * (x - 1.0);
    if y <= 0.0 {
        y = x.powf(mf / nf);
    }
    for _ in 0..POW_NEWTON_STEPS {
        let mut yn1 = 1.0;
        for _ in 1..n {
            yn1 *= y;
        }
        y = ((nf - 1.0) * y + xm / yn1) / nf;
    }
    y
}

/// `(x^(1/gamma), x^((gamma - 1)/gamma))`: density and temperature ratios of an isentropic
/// change whose pressure ratio is `x` (open boundaries). With `gamma - 1 = p/q` the exponents
/// are `q/(p+q)` and `p/(p+q)` (air: 5/7 and 2/7), taken by [`ratio_pow`]; `gamma == 1` gives
/// `(x, 1)`; other exponents fall back to `powf`.
pub fn isentropic_ratios(x: f64, gamma: f64) -> (f64, f64) {
    if gamma == 1.0 {
        return (x, 1.0);
    }
    match rational_exponent(gamma) {
        Some((p, q)) => (ratio_pow(x, q, p + q), ratio_pow(x, p, p + q)),
        None => (x.powf(1.0 / gamma), x.powf((gamma - 1.0) / gamma)),
    }
}

/// Temperature ratio from density and entropy variable.
pub fn theta_of(rho: f64, a: f64, gamma: f64) -> f64 {
    if gamma == 1.0 {
        a
    } else {
        a * rho_pow(rho, gamma)
    }
}

/// Entropy variable from density and temperature ratio.
pub fn entropy_of(rho: f64, theta: f64, gamma: f64) -> f64 {
    if gamma == 1.0 {
        theta
    } else {
        theta / rho_pow(rho, gamma)
    }
}

/// Fraction bits of the stored total energy (spec 6.4): the grid of the `small` format of
/// `docs/spec/fixedpoint.md` (S = 60), range `-8 <= E < 8`.
pub const ENERGY_BITS: i32 = 60;

/// Marker in the stored total energy of a cell outside the energy zone: the next macroscopic
/// pass takes the temperature from the entropy variable and writes a valid energy.
pub const ENERGY_NONE: i64 = i64::MIN;

/// `to_fix(x, 60)` of `docs/spec/fixedpoint.md` section 10: the nearest integer to
/// `x 2^60`, ties to even. Panics outside the range (`|x| >= 8`) or on a non-finite value.
pub fn energy_to_fix(x: f64) -> i64 {
    let scaled = x * (2.0f64).powi(ENERGY_BITS);
    assert!(
        scaled.is_finite() && scaled.abs() < (2.0f64).powi(63),
        "total energy {x} outside the fixed-point range"
    );
    scaled.round_ties_even() as i64
}

/// [`energy_to_fix`], or `None` outside the range or for a non-finite value (a run that has
/// blown up): the cell then takes its temperature from the entropy variable.
pub fn energy_to_fix_checked(x: f64) -> Option<i64> {
    let scaled = x * (2.0f64).powi(ENERGY_BITS);
    if scaled.is_finite() && scaled.abs() < (2.0f64).powi(63) {
        Some(scaled.round_ties_even() as i64)
    } else {
        None
    }
}

/// `to_f64(v, 60)`: the nearest fp64 of `v`, times `2^-60`.
pub fn energy_to_f64(v: i64) -> f64 {
    v as f64 * (2.0f64).powi(-ENERGY_BITS)
}

/// Internal energy per volume `rho e = rho theta / (3 (gamma - 1))`.
pub fn internal_energy(rho: f64, theta: f64, gamma: f64) -> f64 {
    rho * theta / (3.0 * (gamma - 1.0))
}

/// Kinetic energy per volume `rho |u|^2 / 2`.
pub fn kinetic_energy(rho: f64, u: &[f64; 3]) -> f64 {
    rho * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) * 0.5
}

/// Temperature ratio from the internal energy per volume: `3 (gamma - 1) rho e / rho`.
pub fn theta_from_internal(rho: f64, rho_e: f64, gamma: f64) -> f64 {
    rho_e * (3.0 * (gamma - 1.0)) / rho
}

/// Adiabatic sound speed `sqrt(gamma theta / 3)`. For `gamma == 1` the isothermal one.
pub fn sound_speed(theta: f64, gamma: f64) -> f64 {
    (gamma * theta * (1.0 / 3.0)).sqrt()
}

/// Molecular dynamic viscosity `rho nu` of a cell.
pub fn dynamic_viscosity(par: &CompParams, rho: f64, theta: f64) -> f64 {
    match par.visc {
        ViscLaw::Kinematic => par.base.nu * rho,
        ViscLaw::Dynamic => par.base.nu,
        ViscLaw::Sutherland { theta_ref, s } => {
            let t = theta / theta_ref;
            par.base.nu * t * t.sqrt() * (1.0 + s) / (t + s)
        }
    }
}

/// Molecular kinematic viscosity of a cell.
pub fn kinematic_viscosity(par: &CompParams, rho: f64, theta: f64) -> f64 {
    match par.visc {
        ViscLaw::Kinematic => par.base.nu,
        _ => dynamic_viscosity(par, rho, theta) / rho,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newton_power_matches_powf() {
        assert_eq!(rational_exponent(1.4), Some((2, 5)));
        assert_eq!(rational_exponent(5.0 / 3.0), Some((2, 3)));
        let mut worst = 0.0f64;
        for i in 0..=1000 {
            let rho = 0.1 + 9.9 * f64::from(i) / 1000.0;
            let a = rho_pow(rho, 1.4);
            let b = rho.powf(0.4);
            worst = worst.max((a / b - 1.0).abs());
        }
        println!(
            "rho^0.4 by Newton vs powf, rho in [0.1, 10]: max rel diff {worst:.2e} (tol 4e-16)"
        );
        assert!(worst < 4e-16);
        assert_eq!(rho_pow(1.0, 1.4), 1.0);
        assert_eq!(rho_pow(0.7, 1.0), 1.0);
    }

    #[test]
    fn isentropic_ratios_match_powf() {
        let mut worst = 0.0f64;
        for i in 0..=1000 {
            let x = 0.2 + 4.8 * f64::from(i) / 1000.0;
            let (r, t) = isentropic_ratios(x, 1.4);
            worst = worst
                .max((r / x.powf(5.0 / 7.0) - 1.0).abs())
                .max((t / x.powf(2.0 / 7.0) - 1.0).abs());
        }
        println!(
            "x^(5/7), x^(2/7) by Newton vs powf, x in [0.2, 5]: max rel diff {worst:.2e} (tol 4e-16)"
        );
        assert!(worst < 4e-16);
        assert_eq!(isentropic_ratios(1.0, 1.4), (1.0, 1.0));
    }
}
