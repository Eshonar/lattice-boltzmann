//! The integer path of the compressible model (`docs/spec/compressible.md` 17): the
//! macroscopic values, the collision and the carried part of the energy flux of a cell in
//! 64-bit integer arithmetic, the reference of `lbm/comp_int.h`.
//!
//! The formats and the basic operations are those of `docs/spec/fixedpoint.md` (sections 1,
//! 2 and 4.2): every quantity is an `i64` with 60 fractional bits, every product goes through
//! a 128-bit intermediate and is rounded to nearest, `1 / rho` is the seven-factor series.
//! The integer collision is the operator of `fixedpoint.md` section 5 with the compressible
//! changes of `crate::collide` (spec 3 to 5): the theta equilibrium, the defect source and
//! the relaxation rates of the cell.
//!
//! The temperature, the entropy variable and `rho^(gamma - 1)` of a cell are integers too (spec
//! 17.3), and so is the interpolation of the entropy variable and of `nu~` at the departure
//! point of a cell (spec 17.7); the M buffer holds their fp64 values.
//!
//! What stays fp64 (spec 17.2): the other scalars of a cell or a face that are not sums over
//! the 27 directions (viscosity, subgrid viscosity, sensor, blend factor, defect source,
//! relaxation rates, the Gibbs coefficients and the heat flux of a face). They are
//! computed with correctly rounded operations in a fixed order and converted once to the
//! integer coefficients of [`IntCoef`]; every implementation then gets the same bits.
//!
//! Only `cubic_fd` (the default of [`CompParams::air`]) is supported: the kinetic Galilean
//! correction and the finite-difference correction of the third moments are then off, and
//! the defect source carries the cubic part (spec 4).

#![allow(clippy::assign_op_pattern)] // `x = x + y` as in the spec, line by line

use lbm_core::{C, Q};
use lbm_ref::fx::raise_overflow;
use lbm_ref::{Dd, LINES, Lattice, Real, mi};

use crate::force::{ForceStep, forced};
use crate::params::CompParams;
use crate::thermo::{ENERGY_NONE, rational_exponent};

/// Fractional bits of every integer of this path (`fixedpoint.md` section 1, S = W = 60).
pub const BITS: u32 = 60;

/// Range-record bits (spec 17.5; R5 as `fixedpoint.md` section 9). The first five have the
/// numbers of the isothermal integer kernel.
pub mod range {
    /// R1: `drho` outside `-15/16 ..= 5/8` (spec 17.5).
    pub const DENSITY: u8 = 1;
    /// R2: a component of the collision velocity above 3/4 or of the stored velocity above
    /// 13/16 (`docs/spec/force.md` 2.4), or of the momentum above the density.
    pub const VELOCITY: u8 = 2;
    /// R3: a non-equilibrium second moment above `min(1/4, 2 rho / 3)`, before or after
    /// blending.
    pub const STRESS: u8 = 4;
    /// R4: a coefficient of the cell outside its bound (viscosity, bulk stress, source,
    /// blend factor, body force) or not finite; a source above `min(1/4, 2 rho / 3)`.
    pub const VISCOSITY: u8 = 8;
    /// R5: a stored value above the limit of its direction.
    pub const STORED: u8 = 16;
    /// R6: the temperature ratio not in `(0, 2]`, the entropy variable above 3, or one of them
    /// not finite.
    pub const THERMAL: u8 = 32;
}

/// `x 2^60` rounded to the nearest integer, ties to even; `None` outside the range or for a
/// value that is not finite (`fixedpoint.md` section 10).
pub fn fix(x: f64) -> Option<i64> {
    let s = x * (2.0f64).powi(BITS as i32);
    (s.is_finite() && s.abs() < (2.0f64).powi(63)).then(|| s.round_ties_even() as i64)
}

/// The nearest fp64 of `v`, times `2^-60`.
pub fn to_f64(v: i64) -> f64 {
    v as f64 * (2.0f64).powi(-(BITS as i32))
}

/// `round(x 2^60)` of an exact value.
fn fix_dd(x: Dd) -> i64 {
    x.scale2(BITS as i32)
        .round_to_i64()
        .expect("constant inside the range")
}

/// `mul(a, b, 60)` of `fixedpoint.md` section 2: the 128-bit product rounded to nearest, ties
/// towards plus infinity. Raises the overflow flag when the result leaves 64 bits.
pub fn mul(a: i64, b: i64) -> i64 {
    let p = (i128::from(a) * i128::from(b) + (1i128 << (BITS - 1))) >> BITS;
    if p != i128::from(p as i64) {
        raise_overflow();
    }
    p as i64
}

/// `v / rho` from the quarter inverse `1 / (4 rho)` of [`density`]: a product with two bits
/// less in the shift. `1 / rho` itself leaves the unit format (below 8) at `rho = 1 / 8`; its
/// quarter holds down to `rho = 1 / 32`, twice below the `1 / 16` that R1 lets through (spec
/// 17.5).
pub fn over_rho(v: i64, qinv: i64) -> i64 {
    let shift = BITS - INV_SHIFT;
    let p = (i128::from(v) * i128::from(qinv) + (1i128 << (shift - 1))) >> shift;
    if p != i128::from(p as i64) {
        raise_overflow();
    }
    p as i64
}

/// The inverse density is carried as `1 / (2^INV_SHIFT rho)`.
pub const INV_SHIFT: u32 = 2;

/// The bound of a non-equilibrium second moment and of a source of the cell (R3, R4; spec
/// 17.5): 1/4, and `2 rho / 3` where that is less (`rho < 3/8`).
pub fn second_limit(rho: i64, k: &IntConsts) -> u64 {
    mul(rho, k.two_thirds).clamp(0, 1i64 << (BITS - 2)) as u64
}

/// R1 (spec 17.5): `-15/16 <= drho <= 5/8`, the density between 1/16 and 13/8.
pub const R1_LOW: i64 = 15i64 << (BITS - 4);
/// The upper side of R1.
pub const R1_HIGH: i64 = 5i64 << (BITS - 3);

/// Nearest of `v / 2`, ties to even.
pub fn half(v: i64) -> i64 {
    (v >> 1) + (v & (v >> 1) & 1)
}

fn add(a: i64, b: i64) -> i64 {
    a.checked_add(b).unwrap_or_else(|| {
        raise_overflow();
        a.wrapping_add(b)
    })
}

fn sub(a: i64, b: i64) -> i64 {
    a.checked_sub(b).unwrap_or_else(|| {
        raise_overflow();
        a.wrapping_sub(b)
    })
}

/// `n v` for a small `n`, by additions.
fn times(v: i64, n: i64) -> i64 {
    v.checked_mul(n).unwrap_or_else(|| {
        raise_overflow();
        v.wrapping_mul(n)
    })
}

/// Factors of the `1 / rho` series (`fixedpoint.md` 4.2).
pub const SERIES_FACTORS: u32 = 10;

/// `(rho, 1 / (4 rho))` of a density deviation: the series of `fixedpoint.md` 4.2 with every
/// term quartered (its error `drho^1024` is `2^-95` at `drho = -15/16`).
pub fn density(drho: i64, k: &IntConsts) -> (i64, i64) {
    let rho = add(k.one, drho);
    let mut x = half(half(sub(k.one, drho)));
    let mut p = mul(drho, drho);
    x = add(x, mul(x, p));
    for _ in 0..SERIES_FACTORS - 2 {
        p = mul(p, p);
        x = add(x, mul(x, p));
    }
    (rho, x)
}

/// The constants of the integer path: exact rationals rounded to 60 bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntConsts {
    pub one: i64,
    pub third: i64,
    pub sixth: i64,
    pub ninth: i64,
    pub two_ninths: i64,
    pub two_thirds: i64,
    pub four_thirds: i64,
    pub inv27: i64,
    /// `1 / q` for `q` = 1 to 8 (index `q`; 0 at index 0).
    pub inverse: [i64; 9],
    /// `1 / 23` and `1 / 33` of the start of [`rho_powers`].
    pub inv23: i64,
    pub inv33: i64,
    /// `K[axis][line]` of `collision.md` section 6.
    pub k: [[i64; 9]; 3],
    /// Lattice weights `w_q`.
    pub w: [i64; Q],
}

impl IntConsts {
    pub fn new() -> Self {
        let r = |n: i64, d: i64| fix_dd(Dd::from_ratio(n, d));
        let lat = Lattice::<Dd>::new();
        IntConsts {
            one: r(1, 1),
            third: r(1, 3),
            sixth: r(1, 6),
            ninth: r(1, 9),
            two_ninths: r(2, 9),
            two_thirds: r(2, 3),
            four_thirds: r(4, 3),
            inv27: r(1, 27),
            inverse: std::array::from_fn(|q| if q == 0 { 0 } else { r(1, q as i64) }),
            inv23: r(1, 23),
            inv33: r(1, 33),
            k: lat.k.map(|row| row.map(fix_dd)),
            w: lat.w.map(fix_dd),
        }
    }
}

impl Default for IntConsts {
    fn default() -> Self {
        Self::new()
    }
}

/// The body force of one cell on the integer path (`docs/spec/force.md` 2.4, `ci::CellForce`):
/// the force values `c_prev`, `c_now` of the cell computed in fp64 and converted (a value
/// that cannot be represented is zero and sets R4), and the step whose matrices the maps take
/// in 60 bits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntForce {
    /// The step carries a force (`comp::forced`).
    pub on: bool,
    pub cp: [i64; 3],
    pub cn: [i64; 3],
    pub step: ForceStep,
    /// R4 when a force value could not be represented.
    pub range: u8,
}

impl IntForce {
    /// No force.
    pub const NONE: IntForce = IntForce {
        on: false,
        cp: [0; 3],
        cn: [0; 3],
        step: ForceStep::NONE,
        range: 0,
    };

    /// The force of the cell at `x` (level-0 cells, read only with `LBM_FORCE_FIELD`).
    pub fn of(step: &ForceStep, x: [f64; 3]) -> Self {
        if !forced(step) {
            return IntForce { step: *step, ..IntForce::NONE };
        }
        let (cp, cn) = step.fields(x);
        let mut range = 0u8;
        let mut conv = |v: f64| {
            fix(v).unwrap_or_else(|| {
                range |= range::VISCOSITY;
                0
            })
        };
        let cp = cp.map(&mut conv);
        let cn = cn.map(&mut conv);
        IntForce { on: true, cp, cn, step: *step, range }
    }
}

/// The macroscopic pass of one cell (spec 17.3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntMacro {
    /// Density deviation and collision velocity `u = kick(w)`, 60 bits.
    pub drho: i64,
    pub u: [i64; 3],
    /// The same as fp64, for the M buffer: `to_f64` of the integers.
    pub drho_f: f64,
    pub u_f: [f64; 3],
    pub theta: f64,
    /// Entropy variable, rewritten from the energy where the energy holds.
    pub a: f64,
    /// Total energy after the pass (`ENERGY_NONE` if it cannot be represented).
    pub e: i64,
    /// `rho^(gamma - 1)`, `to_f64` of the integer.
    pub rpow: f64,
    /// Range bits R1, R2, R4 (of the force), R6.
    pub range: u8,
}

/// Exact integer sums: `(drho, j)`.
pub fn mass_and_momentum(df: &[i64; Q]) -> (i64, [i64; 3]) {
    let mut m0 = 0i64;
    let mut j = [0i64; 3];
    for (q, &v) in df.iter().enumerate() {
        m0 = add(m0, v);
        for (a, ja) in j.iter_mut().enumerate() {
            match C[q][a] {
                1 => *ja = add(*ja, v),
                -1 => *ja = sub(*ja, v),
                _ => {}
            }
        }
    }
    (m0, j)
}

/// The stored velocity `W = j / rho`, the collision velocity `U = kick(W)` (force.md 2.4) and
/// the range bits R1, R2 of `fixedpoint.md` section 9: `U` within 3/4, `W` within 13/16 (the
/// bound 0.81 of force.md 2.4 rounded up to a binary fraction). Without a force `U = W`.
fn velocity(m0: i64, j: &[i64; 3], qinv: i64, f: &IntForce) -> ([i64; 3], [i64; 3], u8) {
    let w = [0, 1, 2].map(|a| over_rho(j[a], qinv));
    let u = if f.on { f.step.kick_fix(BITS, f.cp, f.cn, w) } else { w };
    let mut range = 0;
    if !(-R1_LOW..=R1_HIGH).contains(&m0) {
        range |= range::DENSITY;
    }
    // |j| <= rho on the values before the division: the quotient of a larger momentum may
    // leave the format (1 / rho reaches 16, and R5 lets |j| up to 9/4) and come back inside R2
    let rho = (1i64 << BITS).wrapping_add(m0);
    let lim_j = if rho > 0 { rho as u64 } else { 0 };
    if j.iter().any(|v| v.unsigned_abs() > lim_j) {
        range |= range::VELOCITY;
    }
    if u.iter().any(|v| v.unsigned_abs() > 3u64 << (BITS - 2))
        || w.iter().any(|v| v.unsigned_abs() > 13u64 << (BITS - 4))
    {
        range |= range::VELOCITY;
    }
    (w, u, range)
}

/// `rho |u|^2 / 2` in the integers.
pub fn kinetic(rho: i64, u: &[i64; 3]) -> i64 {
    let u2 = add(add(mul(u[0], u[0]), mul(u[1], u[1])), mul(u[2], u[2]));
    half(mul(u2, rho))
}

/// `rho^(p / q)` and its inverse by Newton's iteration on `z = rho^(-p / q)` without a division,
/// `z <- z + z (1 - rho^p z^q) / q`, `rho^(p / q) = rho^p z^(q - 1)` (spec 17.3;
/// `0 < p / q < 2 / 3`). The products `z^i rho^ceil(p i / q)`, which are
/// `rho^(ceil(p i / q) - p i / q)`, stay below 2 for every density R1 lets through.
pub fn rho_powers(rho: i64, p: u32, q: u32, k: &IntConsts) -> (i64, i64) {
    let (p, q) = (i64::from(p), i64::from(q));
    let part = k.inverse[q as usize];
    // the start: log2 rho = e + (m - 1) and 2^t = 2^floor(t) (1 + frac(t)), each with half its
    // largest error taken off (1 / 23, one part in 33); five steps bring the 5 % left below 2^-60
    let e = (0..4).filter(|&i| rho < k.one >> i).count() as i64;
    let m = rho.wrapping_shl(e as u32);
    let log2 = m.wrapping_sub(k.one).wrapping_sub(e * k.one).wrapping_add(k.inv23);
    let t = mul(log2, p * part).wrapping_neg();
    let whole = t >> BITS;
    let one_frac = (t & (k.one - 1)) + k.one;
    let start = one_frac - mul(one_frac, k.inv33);
    let mut z = if whole >= 0 { start.wrapping_shl(whole as u32) } else { start >> -whole };
    let mut step = 0;
    loop {
        let zr = mul(z, rho);
        // up to z^(q - 1) rho^p: the exponent of rho grows where ceil(p i / q) does
        let mut y = zr;
        let mut left = q - p;
        for _ in 2..q {
            left -= p;
            y = mul(y, if left < 0 { zr } else { z });
            if left < 0 {
                left += q;
            }
        }
        if step == 5 {
            return (y, z);
        }
        z = add(z, mul(mul(z, sub(k.one, mul(y, z))), part));
        step += 1;
    }
}

/// The macroscopic pass of a cell (spec 17.3): density and velocity from the integers, the
/// temperature from the total energy `e` where `e - rho |w|^2 / 2 > 0` and from the entropy
/// variable `a` elsewhere. `E` pairs with the stored velocity `w` (force.md 2.3); M takes
/// `u = kick(w)` of the cell's force `force`.
pub fn macros(
    df: &[i64; Q],
    force: &IntForce,
    e: i64,
    a: f64,
    par: &CompParams,
    k: &IntConsts,
) -> IntMacro {
    let gamma = par.gamma;
    let (m0, j) = mass_and_momentum(df);
    let (rho, qinv) = density(m0, k);
    let (v, u, range_v) = velocity(m0, &j, qinv, force);
    let mut range = force.range | range_v;
    let ke = kinetic(rho, &v);
    let (p, q) = rational_exponent(gamma).expect("gamma - 1 = p / q");
    let (power, inverse) = rho_powers(rho, p, q, k);
    let rpow = to_f64(power);
    // a wrapped difference means an energy far outside the range: no internal energy
    let internal = if e == ENERGY_NONE { None } else { e.checked_sub(ke) };
    let (theta, a_new, e_new) = match internal.filter(|&d| d > 0) {
        Some(d) => {
            // theta = 3 (gamma - 1) rho e / rho, A = theta / rho^(gamma - 1)
            let g3 = i64::from(3 * p) * k.inverse[q as usize];
            let theta = over_rho(mul(d, g3), qinv);
            // the temperature up to 2, and the entropy variable that the face sums carry up to
            // 3; compared before the products that may leave the format, the first on quarters
            let quarter = mul(d >> 2, g3);
            let three = power.wrapping_add(power).wrapping_add(power);
            if theta <= 0 || quarter > rho >> 1 || theta > three {
                range |= range::THERMAL;
            }
            (to_f64(theta), to_f64(mul(theta, inverse)), e)
        }
        None => {
            let theta = a * rpow;
            let inner = to_f64(rho) * theta / (3.0 * (gamma - 1.0));
            let e_new = fix(inner)
                .and_then(|v| v.checked_add(ke))
                .unwrap_or(ENERGY_NONE);
            if !(theta > 0.0 && theta <= 2.0 && a <= 3.0) {
                range |= range::THERMAL;
            }
            (theta, a, e_new)
        }
    };
    IntMacro {
        drho: m0,
        u,
        drho_f: to_f64(m0),
        u_f: u.map(to_f64),
        theta,
        a: a_new,
        e: e_new,
        rpow,
        range,
    }
}

/// The fp64 inputs of the collision of a cell besides its populations: what the stepper
/// computes from the M buffer with the code of the fp64 kernel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellScalars {
    pub theta: f64,
    /// Molecular kinematic viscosity.
    pub nu: f64,
    /// Subgrid viscosity (0 without WALE).
    pub nu_t: f64,
    /// Bulk viscosity of the shock sensor.
    pub zeta_a: f64,
    /// Blend factor.
    pub sigma: f64,
    /// Defect source `S_a`.
    pub source: [f64; 3],
    /// Trace of the velocity gradient (0 without gradients).
    pub trace: f64,
}

/// Integer coefficients of the collision of one cell (spec 17.4), unit format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntCoef {
    /// `(theta - 1) / 3`: `e_theta = rho TH3`.
    pub th3: i64,
    /// `theta / (3 omega1)`: the finite-difference shear stress is `-rho CS (G + G^T)`.
    pub cs: i64,
    /// `(2/9) theta g_b / omega2`: the finite-difference bulk stress is `-rho CB tr G`.
    pub cb: i64,
    /// `1 - sigma`.
    pub sigc: i64,
    /// `1 - omega1`, `1 - omega1 / 2`, `1 - omega2`, `1 - omega2 / 2`.
    pub omw1: i64,
    pub omhw1: i64,
    pub omw2: i64,
    pub omhw2: i64,
    /// Defect source, small format.
    pub source: [i64; 3],
}

/// R4 of `nu + nu_t` (spec 17.5): the viscosity enters the integers in the stress coefficient
/// `theta / 6 + nu` alone, whose largest product stays below 2 of the 8 the format holds.
pub const NU_MAX: f64 = 3.0 / 16.0;

/// The fp64 coefficients of a cell and their integers (spec 17.4), with the range bit R4 when
/// one of them is outside its bound or not finite. With `omega1 = 1 / (3 nu / theta + 1/2)` and
/// `omega2 = 1 / ((9/2) zeta / (theta g_b) + 1/2)` the stress coefficients are
/// `theta / (3 omega1) = nu + theta / 6` and `(2/9) theta g_b / omega2 = zeta + theta g_b / 9`:
/// a division is left only in each rate.
pub fn coefficients(par: &CompParams, s: &CellScalars, k: &IntConsts) -> (IntCoef, u8) {
    let nu_eff = s.nu + s.nu_t;
    let tg = s.theta * par.bulk_factor();
    let hw1 = s.theta / (nu_eff * 6.0 + s.theta);
    let cs = nu_eff + s.theta * (1.0 / 6.0);
    let (hw2, cb) = match par.base.omega2 {
        Some(w) => (0.5 * w, tg / w * (2.0 / 9.0)),
        None => {
            let zeta = par.base.bulk_ratio * nu_eff + s.zeta_a;
            (tg / (zeta * 9.0 + tg), zeta + tg * (1.0 / 9.0))
        }
    };
    let th3 = (s.theta - 1.0) * (1.0 / 3.0);
    let mut ok = nu_eff <= NU_MAX
        && cb <= 2.0
        && (cb * s.trace).abs() <= 0.5
        && (0.0..=1.0).contains(&s.sigma)
        && s.source.iter().all(|v| v.abs() <= 0.25)
        && hw1 > 0.0
        && hw1 <= 1.0
        && hw2 > 0.0
        && hw2 <= 1.0;
    let mut conv = |x: f64| {
        fix(x).unwrap_or_else(|| {
            ok = false;
            0
        })
    };
    let (hw1_i, hw2_i) = (conv(hw1), conv(hw2));
    let c = IntCoef {
        th3: conv(th3),
        cs: conv(cs),
        cb: conv(cb),
        sigc: k.one - conv(s.sigma),
        omhw1: k.one - hw1_i,
        omw1: k.one - hw1_i - hw1_i,
        omhw2: k.one - hw2_i,
        omw2: k.one - hw2_i - hw2_i,
        source: s.source.map(&mut conv),
    };
    if ok {
        (c, 0)
    } else {
        (IntCoef::default(), range::VISCOSITY)
    }
}

/// Velocity and density gradients in the small format: `u[a][b] = d u_b / d x_a`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntGrad {
    pub u: [[i64; 3]; 3],
    pub rho: [i64; 3],
}

impl IntGrad {
    /// The gradient as fp64, `G[a][b] = d u_b / d x_a`.
    pub fn to_f64(&self) -> [[f64; 3]; 3] {
        self.u.map(|row| row.map(to_f64))
    }
}

/// Result of one integer collision.
#[derive(Clone, Copy, Debug)]
pub struct IntCollided {
    /// Post-collision deviations.
    pub f: [i64; Q],
    pub rho: i64,
    /// Collision velocity `U = kick(W)` and stored velocity `W = j / rho`.
    pub u: [i64; 3],
    pub w: [i64; 3],
    /// The work of the body force in the units of `E`, `KE(U) - KE(W)` (force.md 2.3, F-D1);
    /// 0 without a force.
    pub work_e: i64,
    /// Range bits R3, R4 (a source above its bound) and R5 of this collision.
    pub range: u8,
}

/// The largest magnitude of a stored value of direction `q` (R5): 1/2, 1/2, 1/8, 1/32 (the
/// faces 1/4 until 2026-12-11; `fixedpoint.md` section 9).
pub fn stored_limit(q: usize) -> u64 {
    let n = C[q].iter().filter(|&&c| c != 0).count();
    1u64 << (BITS - [1, 1, 3, 5][n])
}

/// One collision of the compressible operator in the integers (spec 17.4, force.md 2.4).
/// `grad` is the gradient of the cell (`None` without gradients: no blending), `force` the
/// body force of the cell. The second central moments about the stored velocity `W`, the
/// first ones after the collision zero, the momentum closed on `j + rho K` with the impulse
/// `K = U - W`, the inverse transform about `U`.
pub fn collide(
    df: &[i64; Q],
    force: &IntForce,
    grad: Option<&IntGrad>,
    c: &IntCoef,
    k: &IntConsts,
) -> IntCollided {
    // fixedpoint.md 5.1: moments before collision, exact
    let (m0, j) = mass_and_momentum(df);
    const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
    let mut p2 = [0i64; 6];
    for (q, &v) in df.iter().enumerate() {
        for (slot, &(a, b)) in p2.iter_mut().zip(&PAIRS) {
            match C[q][a] * C[q][b] {
                1 => *slot = add(*slot, v),
                -1 => *slot = sub(*slot, v),
                _ => {}
            }
        }
    }
    let (rho, qinv) = density(m0, k);
    let (w, u, _) = velocity(m0, &j, qinv, force);
    let rk = [0, 1, 2].map(|a| if force.on { mul(sub(u[a], w[a]), rho) } else { 0 });
    let work_e = if force.on { sub(kinetic(rho, &u), kinetic(rho, &w)) } else { 0 };
    let momentum = [0, 1, 2].map(|a| add(j[a], rk[a]));
    let rw = w.map(|v| mul(v, rho));
    let mut n = [0i64; 6];
    for (i, &(a, b)) in PAIRS.iter().enumerate() {
        n[i] = if a == b {
            sub(p2[i], mul(w[a], sub(times(j[a], 2), rw[a])))
        } else {
            sub(sub(p2[i], mul(w[a], j[b])), mul(w[b], sub(j[a], rw[a])))
        };
    }
    let mut range = 0u8;
    // R3 and the bound of the source (spec 17.5): 1/4, and 2 rho / 3 below rho = 3/8, the
    // ratio to the density that 1/4 is at rho = 3/8. The closure divides by rho twice in a row.
    let stress_limit = second_limit(rho, k);

    // spec 3.2, 4.1: non-equilibrium part about the theta equilibrium,
    // rho theta / 3 = rho / 3 + rho (theta - 1) / 3 = (1 + drho) / 3 + e_theta
    let dr3 = mul(m0, k.third);
    let eth = mul(rho, c.th3);
    let [mut nxx, mut nyy, mut nzz, mut nxy, mut nxz, mut nyz] = n;
    nxx = sub(sub(nxx, dr3), eth);
    nyy = sub(sub(nyy, dr3), eth);
    nzz = sub(sub(nzz, dr3), eth);
    if [nxx, nyy, nzz, nxy, nxz, nyz]
        .iter()
        .any(|v| v.unsigned_abs() > stress_limit)
    {
        range |= range::STRESS;
    }
    let src = c.source;
    if src.iter().any(|v| v.unsigned_abs() > stress_limit) {
        range |= range::VISCOSITY;
    }

    // spec 5.1: finite-difference stress and blending
    if let Some(grad) = grad {
        let g = &grad.u;
        let tr = add(add(g[0][0], g[1][1]), g[2][2]);
        let cs = -mul(rho, c.cs);
        let cd = times(cs, 2);
        let cb = -mul(tr, mul(rho, c.cb));
        let tr3 = mul(tr, k.third);
        let fxy = mul(add(g[0][1], g[1][0]), cs);
        let fxz = mul(add(g[0][2], g[2][0]), cs);
        let fyz = mul(add(g[1][2], g[2][1]), cs);
        // the kinetic stress carries -S/2 in steady state (spec 4.3)
        let fd = [0, 1, 2].map(|a| sub(add(mul(sub(g[a][a], tr3), cd), cb), half(src[a])));
        // sigma N + (1 - sigma) N_FD = N + (1 - sigma) (N_FD - N)
        let t = c.sigc;
        nxx = add(nxx, mul(sub(fd[0], nxx), t));
        nyy = add(nyy, mul(sub(fd[1], nyy), t));
        nzz = add(nzz, mul(sub(fd[2], nzz), t));
        nxy = add(nxy, mul(sub(fxy, nxy), t));
        nxz = add(nxz, mul(sub(fxz, nxz), t));
        nyz = add(nyz, mul(sub(fyz, nyz), t));
        if [nxx, nyy, nzz, nxy, nxz, nyz]
            .iter()
            .any(|v| v.unsigned_abs() > stress_limit)
        {
            range |= range::STRESS;
        }
    }

    // spec 4.4: relaxation and defect source (cubic_fd: no kinetic Galilean correction)
    let a = sub(nxx, nyy);
    let b = sub(nxx, nzz);
    let t = add(add(nxx, nyy), nzz);
    let a_star = add(mul(a, c.omw1), mul(sub(src[0], src[1]), c.omhw1));
    let b_star = add(mul(b, c.omw1), mul(sub(src[0], src[2]), c.omhw1));
    let t_star = add(
        mul(t, c.omw2),
        mul(add(add(src[0], src[1]), src[2]), c.omhw2),
    );

    // spec 4.5: post-collision second moments
    let back = |v: i64| add(add(v, dr3), eth);
    let a2 = back(mul(add(add(a_star, b_star), t_star), k.third));
    let b2 = back(mul(add(sub(t_star, times(a_star, 2)), b_star), k.third));
    let c2 = back(mul(sub(add(t_star, a_star), times(b_star, 2)), k.third));
    let p = mul(nxy, c.omw1);
    let q = mul(nxz, c.omw1);
    let r = mul(nyz, c.omw1);

    let f = closure_and_back(m0, momentum, [a2, b2, c2, p, q, r], &u, qinv, k);
    for (q, &v) in f.iter().enumerate() {
        if v.unsigned_abs() > stored_limit(q) {
            range |= range::STORED;
        }
    }
    IntCollided { f, rho, u, w, work_e, range }
}

/// `fixedpoint.md` 5.6 and 5.7: the moments with every cumulant of order three and more
/// zero, the first central moments zero (force.md 2.2), and the inverse transform about `u`
/// whose closing lines carry the momentum `momentum` exactly.
fn closure_and_back(
    m0: i64,
    momentum: [i64; 3],
    second: [i64; 6],
    u: &[i64; 3],
    qinv: i64,
    k: &IntConsts,
) -> [i64; Q] {
    let [a, b, c, p, q, r] = second;
    let mut m = [0i64; Q];
    m[mi(0, 0, 0)] = m0;
    m[mi(2, 0, 0)] = a;
    m[mi(0, 2, 0)] = b;
    m[mi(0, 0, 2)] = c;
    m[mi(1, 1, 0)] = p;
    m[mi(1, 0, 1)] = q;
    m[mi(0, 1, 1)] = r;
    let third = k.third;
    let dr9 = mul(m0, k.ninth);
    let (ab, ac, bc) = (mul(a, b), mul(a, c), mul(b, c));
    let (pp, qq, rr) = (mul(p, p), mul(q, q), mul(r, r));
    let (pq, pr, qr) = (mul(p, q), mul(p, r), mul(q, r));
    let a2 = over_rho(
        sub(add(add(ab, times(pp, 2)), mul(add(a, b), third)), dr9),
        qinv,
    );
    let b2 = over_rho(
        sub(add(add(ac, times(qq, 2)), mul(add(a, c), third)), dr9),
        qinv,
    );
    let c2 = over_rho(
        sub(add(add(bc, times(rr, 2)), mul(add(b, c), third)), dr9),
        qinv,
    );
    let d1 = over_rho(add(add(mul(a, r), mul(r, third)), times(pq, 2)), qinv);
    let d2 = over_rho(add(add(mul(b, q), mul(q, third)), times(pr, 2)), qinv);
    let d3 = over_rho(add(add(mul(c, p), mul(p, third)), times(qr, 2)), qinv);
    m[mi(2, 2, 0)] = a2;
    m[mi(2, 0, 2)] = b2;
    m[mi(0, 2, 2)] = c2;
    m[mi(2, 1, 1)] = d1;
    m[mi(1, 2, 1)] = d2;
    m[mi(1, 1, 2)] = d3;
    let t1 = {
        let v = add(
            add(
                add(add(add(mul(a, c2), mul(b, b2)), mul(c, a2)), mul(add(add(a, b), c), k.ninth)),
                mul(add(add(a2, b2), c2), third),
            ),
            times(add(add(mul(r, d1), mul(q, d2)), mul(p, d3)), 4),
        );
        over_rho(v, qinv)
    };
    // The two terms over rho^2 of `fixedpoint.md` 5.6 (t2, t3) each grow as 2 / (27 rho^2)
    // and cancel; their numerators are subtracted first and the difference, of the order of
    // rho, is divided twice (spec 17.4): nothing larger than 1 / (9 rho) is formed.
    let n2 = {
        add(
            add(
                add(
                    add(
                        add(
                            times(mul(pq, r), 16),
                            times(add(add(mul(qq, b), mul(rr, a)), mul(pp, c)), 4),
                        ),
                        mul(add(add(pp, qq), rr), k.four_thirds),
                    ),
                    times(mul(ab, c), 2),
                ),
                mul(add(add(ab, bc), ac), k.two_thirds),
            ),
            mul(add(add(a, b), c), k.two_ninths),
        )
    };
    let n3 = mul(sub(m0, mul(m0, m0)), k.inv27);
    m[mi(2, 2, 2)] = add(t1, over_rho(over_rho(sub(n3, n2), qinv), qinv));

    // 5.7: inverse transform, the closing line of each axis set from the momentum
    let mut f = m;
    for axis in 0..3 {
        let ua = u[axis];
        let mut diff_sum = 0i64;
        let (order, closing): (&[usize; 9], usize) = match axis {
            0 => (&[1, 2, 3, 4, 5, 6, 7, 8, 0], 1),
            1 => (&[0, 2, 3, 4, 5, 6, 7, 8, 1], 3),
            _ => (&[0, 1, 2, 3, 5, 6, 7, 8, 4], 9),
        };
        for &line in order {
            let [i0, i1, i2] = LINES[axis][line];
            let (l0, l1, l2) = (f[i0], f[i1], f[i2]);
            let kk = k.k[axis][line];
            let e = if kk == 0 {
                mul(l0, ua)
            } else {
                add(mul(l0, ua), mul(ua, kk))
            };
            let sum = add(add(mul(e, ua), mul(times(ua, 2), l1)), l2);
            let mut diff = add(e, l1);
            if line == order[8] {
                diff = sub(momentum[axis], diff_sum);
            } else if line < closing {
                diff_sum = add(diff_sum, diff);
            }
            let fp = half(add(sum, diff));
            let fm = sub(fp, diff);
            f[i0] = fm;
            f[i1] = sub(sub(l0, fp), fm);
            f[i2] = fp;
        }
    }
    f
}

/// Weights of the paths of a population that changes `k + 1` coordinates, in sixths: the
/// share `s! (k - s)! / (k + 1)!` of the orders that cross this face after `s` others.
const PATH6: [[i64; 3]; 3] = [[6, 0, 0], [3, 3, 0], [2, 1, 2]];

/// Interpolation stencil of one axis (spec 17.7): the nodes `i0 - 1 .. i0 + 2` with cubic
/// Lagrange weights, the departure clipped to the bracket `[-1, 1]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntStencil {
    pub i0: i32,
    pub w: [i64; 4],
}

/// The stencil of a departure coordinate `d` relative to the cell.
pub fn stencil(d: i64, k: &IntConsts) -> IntStencil {
    let (mut i0, mut t) = (d >> BITS, d & (k.one - 1));
    if i0 < -1 {
        (i0, t) = (-1, 0);
    } else if i0 > 0 {
        (i0, t) = (0, k.one);
    }
    let (m1, p1) = (t - k.one, t + k.one);
    let m2 = m1 - k.one;
    let (a, b) = (mul(t, m1), mul(p1, m2));
    let w = [
        -mul(mul(a, m2), k.sixth),
        half(mul(b, m1)),
        -half(mul(b, t)),
        mul(mul(a, p1), k.sixth),
    ];
    IntStencil { i0: i0 as i32, w }
}

/// The departure point `-u + (u . grad) u / 2` of a cell relative to it; without a gradient
/// `-u`.
pub fn departure(u: &[i64; 3], grad: Option<&IntGrad>) -> [i64; 3] {
    [0, 1, 2].map(|b| match grad {
        Some(g) => {
            let turn = add(add(mul(u[0], g.u[0][b]), mul(u[1], g.u[1][b])), mul(u[2], g.u[2][b]));
            add(-u[b], half(turn))
        }
        None => -u[b],
    })
}

/// The value of a field at the departure point `d` of a cell (spec 17.7): cubic interpolation
/// over 4^3 nodes, one axis after the other, of the differences from the cell's own value;
/// with `clip` limited to the 2^3 nodes around the point. `node` gives the field at an offset
/// (-2 to 2) from the cell.
pub fn advect(d: &[i64; 3], clip: bool, k: &IntConsts, node: impl Fn([i32; 3]) -> i64) -> i64 {
    let [sx, sy, sz] = d.map(|v| stencil(v, k));
    let own = node([0; 3]);
    let (mut lo, mut hi) = (i64::MAX, i64::MIN);
    let mut sum = 0i64;
    for kz in 0..4 {
        let mut plane = 0i64;
        for ky in 0..4 {
            let mut line = 0i64;
            for kx in 0..4 {
                let at = |s: &IntStencil, n: usize| s.i0 - 1 + n as i32;
                let v = node([at(&sx, kx), at(&sy, ky), at(&sz, kz)]);
                line = add(line, mul(sx.w[kx], sub(v, own)));
                if [kx, ky, kz].iter().all(|n| (1..=2).contains(n)) {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            plane = add(plane, mul(sy.w[ky], line));
        }
        sum = add(sum, mul(sz.w[kz], plane));
    }
    let a = add(own, sum);
    if clip { a.clamp(lo, hi) } else { a }
}

/// The fp64 scalars of a face (spec 6.4) that the integer carried sum takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceScalars {
    /// `a_bar`, `c_bar` and `u_bar` of the face.
    pub a: f64,
    pub c: f64,
    pub u: [f64; 3],
}

/// The carried part of the energy flux through a face (spec 17.6), small format:
/// `sum_q s (P_q U_q) + C (sum_q s T_q)` with `U_q = a_bar + u_bar . c_q` and, over the
/// paths of `q`, `P_q = sum PATH (w_q + f*_q(X))`, `T_q = sum PATH (w_q + f*_q(X)) A_X`.
/// `post(q, back)` returns the post-collision value of direction `q` and the entropy
/// variable of the cell `base + back`, `base` being the cell on the face's side the population
/// leaves (`l` for `c_q,axis > 0`, `r` otherwise). `None` if a scalar is not representable.
pub fn carried(
    axis: usize,
    face: &FaceScalars,
    k: &IntConsts,
    mut post: impl FnMut(usize, [i32; 3]) -> (i64, f64),
) -> Option<i64> {
    let a_i = fix(face.a)?;
    let c_i = fix(face.c)?;
    let u_i = [fix(face.u[0])?, fix(face.u[1])?, fix(face.u[2])?];
    let mut unit_sum = 0i64;
    let mut a_sum = 0i64;
    for q in 0..Q {
        let c = C[q];
        if c[axis] == 0 {
            continue;
        }
        let positive = c[axis] > 0;
        let mut others = [0usize; 2];
        let mut n = 0;
        for (b, &cb) in c.iter().enumerate() {
            if b != axis && cb != 0 {
                others[n] = b;
                n += 1;
            }
        }
        let mut unit = a_i;
        for (b, &cb) in c.iter().enumerate() {
            match cb {
                1 => unit = add(unit, u_i[b]),
                -1 => unit = sub(unit, u_i[b]),
                _ => {}
            }
        }
        // the paths in the order of their subsets; weights in sixths
        let mut g = [0i64; 4];
        let mut t = [0i64; 4];
        for subset in 0..(1usize << n) {
            let mut back = [0i32; 3];
            for (i, &b) in others[..n].iter().enumerate() {
                if subset & (1 << i) != 0 {
                    back[b] = -c[b];
                }
            }
            let (f, a_x) = post(q, back);
            let gx = add(k.w[q], f);
            g[subset] = gx;
            t[subset] = mul(gx, fix(a_x)?);
        }
        let (p_q, t_q) = match n {
            0 => (g[0], t[0]),
            1 => (half(add(g[0], g[1])), half(add(t[0], t[1]))),
            _ => {
                let w = &PATH6[2];
                let comb = |v: &[i64; 4]| {
                    let s = add(
                        add(times(v[0], w[0]), times(add(v[1], v[2]), w[1])),
                        times(v[3], w[2]),
                    );
                    mul(s, k.sixth)
                };
                (comb(&g), comb(&t))
            }
        };
        let carried_q = mul(p_q, unit);
        if positive {
            unit_sum = add(unit_sum, carried_q);
            a_sum = add(a_sum, t_q);
        } else {
            unit_sum = sub(unit_sum, carried_q);
            a_sum = sub(a_sum, t_q);
        }
    }
    Some(add(unit_sum, mul(a_sum, c_i)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_are_the_nearest_integers() {
        let k = IntConsts::new();
        assert_eq!(k.one, 1 << 60);
        assert_eq!(k.third, ((1i128 << 60) / 3) as i64);
        // 2^60 / 6 = 192153584101141162.67: rounds up
        assert_eq!(k.sixth, ((1i128 << 60) / 6) as i64 + 1);
        let sum: i64 = k.w.iter().sum();
        assert!((sum - k.one).abs() <= 27, "weights sum to one within the rounding");
    }

    #[test]
    fn half_rounds_ties_to_even() {
        assert_eq!([1, 3, 5, -1, -3].map(half), [0, 2, 2, 0, -2]);
    }
}
