//! The constants of the integer kernel (`cxx/include/lbm/intk.h`): every one is the exact
//! rational value of its formula, rounded once to the binary point of its format. The
//! parameters are `f64`, which are rationals, so nothing here rounds before that last step.
//!
//! `crates/lbm-fxexp/src/intk.rs` computes the same constants in double-double arithmetic;
//! the two agree bit for bit unless a value lies within about `2^-100` of a rounding
//! boundary (`tests/integer.rs` compares them).

use std::cell::Cell;
use std::cmp::Ordering;

use crate::error::KernelError;
use crate::ffi;
use crate::params::{Arithmetic, Params, RangeCheck};

/// An unsigned integer of 512 bits, least significant word first. The product of two
/// parameters has a denominator of up to 2^252, and the constants are quotients of such
/// numbers: 128 bits are not enough for a viscosity below about 1e-5.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Wide([u64; 8]);

impl Wide {
    const BITS: u32 = 512;
    const ZERO: Wide = Wide([0; 8]);

    fn from_u128(v: u128) -> Wide {
        let mut w = [0; 8];
        w[0] = v as u64;
        w[1] = (v >> 64) as u64;
        Wide(w)
    }

    fn is_zero(&self) -> bool {
        self.0 == [0; 8]
    }

    /// Number of bits up to the highest one set.
    fn bit_len(&self) -> u32 {
        match self.0.iter().rposition(|&w| w != 0) {
            Some(i) => 64 * i as u32 + 64 - self.0[i].leading_zeros(),
            None => 0,
        }
    }

    fn trailing_zeros(&self) -> u32 {
        match self.0.iter().position(|&w| w != 0) {
            Some(i) => 64 * i as u32 + self.0[i].trailing_zeros(),
            None => Self::BITS,
        }
    }

    fn cmp(&self, o: &Wide) -> Ordering {
        self.0.iter().rev().cmp(o.0.iter().rev())
    }

    fn checked_add(self, o: Wide) -> Option<Wide> {
        let mut out = [0u64; 8];
        let mut carry = false;
        for i in 0..8 {
            let (s, c1) = self.0[i].overflowing_add(o.0[i]);
            let (s, c2) = s.overflowing_add(u64::from(carry));
            out[i] = s;
            carry = c1 || c2;
        }
        (!carry).then_some(Wide(out))
    }

    /// `self - o` for `self >= o`.
    fn sub(self, o: Wide) -> Wide {
        let mut out = [0u64; 8];
        let mut borrow = false;
        for i in 0..8 {
            let (d, b1) = self.0[i].overflowing_sub(o.0[i]);
            let (d, b2) = d.overflowing_sub(u64::from(borrow));
            out[i] = d;
            borrow = b1 || b2;
        }
        Wide(out)
    }

    fn checked_shl(self, n: u32) -> Option<Wide> {
        if self.is_zero() {
            return Some(self);
        }
        if self.bit_len() + n > Self::BITS {
            return None;
        }
        let (words, bits) = ((n / 64) as usize, n % 64);
        let mut out = [0u64; 8];
        for i in (words..8).rev() {
            let lo = self.0[i - words];
            out[i] = lo << bits;
            if bits != 0 && i > words {
                out[i] |= self.0[i - words - 1] >> (64 - bits);
            }
        }
        Some(Wide(out))
    }

    fn shr(self, n: u32) -> Wide {
        if n >= Self::BITS {
            return Wide::ZERO;
        }
        let (words, bits) = ((n / 64) as usize, n % 64);
        let mut out = [0u64; 8];
        for i in 0..8 - words {
            out[i] = self.0[i + words] >> bits;
            if bits != 0 && i + words + 1 < 8 {
                out[i] |= self.0[i + words + 1] << (64 - bits);
            }
        }
        Wide(out)
    }

    fn checked_mul(self, o: Wide) -> Option<Wide> {
        let mut out = [0u64; 8];
        for i in 0..8 {
            if self.0[i] == 0 {
                continue;
            }
            let mut carry = 0u128;
            for j in 0..8 {
                if i + j >= 8 {
                    if o.0[j] != 0 || carry != 0 {
                        return None;
                    }
                    continue;
                }
                let t = u128::from(self.0[i]) * u128::from(o.0[j]) + u128::from(out[i + j]) + carry;
                out[i + j] = t as u64;
                carry = t >> 64;
            }
            if carry != 0 {
                return None;
            }
        }
        Some(Wide(out))
    }

    fn bit(&self, i: u32) -> bool {
        (self.0[(i / 64) as usize] >> (i % 64)) & 1 != 0
    }

    /// Quotient and remainder by `d`, which must not be zero and must leave the top bit
    /// free: one bit of the quotient per turn.
    fn div_rem(self, d: Wide) -> (Wide, Wide) {
        let mut q = [0u64; 8];
        let mut r = Wide::ZERO;
        for i in (0..self.bit_len()).rev() {
            // r < d, so 2 r + 1 fits
            r = r.checked_shl(1).unwrap_or(Wide::ZERO);
            r.0[0] |= u64::from(self.bit(i));
            if r.cmp(&d) != Ordering::Less {
                r = r.sub(d);
                q[(i / 64) as usize] |= 1 << (i % 64);
            }
        }
        (Wide(q), r)
    }

    fn to_u64(self) -> Option<u64> {
        self.0[1..].iter().all(|&w| w == 0).then_some(self.0[0])
    }
}

/// A rational number. Common powers of two are removed; other common factors stay, which
/// the width allows for. Operations return `None` when a result does not fit.
#[derive(Clone, Copy, Debug)]
struct Ratio {
    neg: bool,
    num: Wide,
    den: Wide,
}

impl Ratio {
    fn new(neg: bool, num: Wide, den: Wide) -> Option<Ratio> {
        if den.is_zero() {
            return None;
        }
        if num.is_zero() {
            return Some(Ratio {
                neg: false,
                num,
                den: Wide::from_u128(1),
            });
        }
        let shift = num.trailing_zeros().min(den.trailing_zeros());
        Some(Ratio {
            neg,
            num: num.shr(shift),
            den: den.shr(shift),
        })
    }

    fn frac(num: u128, den: u128) -> Ratio {
        Ratio::new(false, Wide::from_u128(num), Wide::from_u128(den))
            .expect("denominator of a constant is not zero")
    }

    /// The value of a finite `f64`, exactly.
    fn from_f64(v: f64) -> Option<Ratio> {
        if !v.is_finite() {
            return None;
        }
        let bits = v.to_bits();
        let neg = bits >> 63 != 0;
        let exp = ((bits >> 52) & 0x7ff) as i32;
        let frac = (bits & ((1u64 << 52) - 1)) as u128;
        let (mut m, mut e) = if exp == 0 {
            (frac, -1074)
        } else {
            (frac | (1u128 << 52), exp - 1075)
        };
        if m == 0 {
            return Some(Ratio::frac(0, 1));
        }
        let tz = m.trailing_zeros() as i32;
        m >>= tz;
        e += tz;
        if e >= 0 {
            if e > 70 {
                return None;
            }
            Ratio::new(neg, Wide::from_u128(m << e), Wide::from_u128(1))
        } else {
            if -e > 126 {
                return None;
            }
            Ratio::new(neg, Wide::from_u128(m), Wide::from_u128(1u128 << -e))
        }
    }

    fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    fn neg(self) -> Ratio {
        Ratio {
            neg: !self.neg && !self.is_zero(),
            ..self
        }
    }

    fn add(self, o: Ratio) -> Option<Ratio> {
        let den = self.den.checked_mul(o.den)?;
        let a = self.num.checked_mul(o.den)?;
        let b = o.num.checked_mul(self.den)?;
        if self.neg == o.neg {
            Ratio::new(self.neg, a.checked_add(b)?, den)
        } else if a.cmp(&b) != Ordering::Less {
            Ratio::new(self.neg, a.sub(b), den)
        } else {
            Ratio::new(o.neg, b.sub(a), den)
        }
    }

    fn sub(self, o: Ratio) -> Option<Ratio> {
        self.add(o.neg())
    }

    fn mul(self, o: Ratio) -> Option<Ratio> {
        Ratio::new(
            self.neg != o.neg,
            self.num.checked_mul(o.num)?,
            self.den.checked_mul(o.den)?,
        )
    }

    fn recip(self) -> Option<Ratio> {
        Ratio::new(self.neg, self.den, self.num)
    }

    fn lt(self, o: Ratio) -> Option<bool> {
        let d = self.sub(o)?;
        Some(d.neg)
    }

    /// `round(self * 2^bits)`, ties away from zero, if it fits an `i64`.
    fn round_scaled(self, bits: u32) -> Option<i64> {
        if self.den.bit_len() >= Wide::BITS - 1 {
            return None;
        }
        let (q, rem) = self.num.checked_shl(bits)?.div_rem(self.den);
        let mut q = i64::try_from(q.to_u64()?).ok()?;
        if rem.checked_shl(1)?.cmp(&self.den) != Ordering::Less {
            q = q.checked_add(1)?;
        }
        Some(if self.neg { -q } else { q })
    }
}

fn param(name: &str, v: f64) -> Result<Ratio, KernelError> {
    Ratio::from_f64(v).ok_or_else(|| {
        KernelError::invalid(format!(
            "integer kernel: {name} = {v:e} is not finite or has bits below 2^-126"
        ))
    })
}

fn wide(what: &str) -> KernelError {
    KernelError::invalid(format!(
        "integer kernel: {what} needs more than 512 bits as an exact fraction"
    ))
}

/// Line constants `K[axis][line]` of the inverse transform as fractions `(num, den)`
/// (`docs/spec/collision.md` section 6): `g_b g_c`, `W_i g_c`, `W_i W_j` with
/// `g = [1, 0, 1/3]` and `W = [1/6, 2/3, 1/6]`.
const LINE_K: [[(u128, u128); 9]; 3] = [
    [
        (1, 1),
        (0, 1),
        (1, 3),
        (0, 1),
        (0, 1),
        (0, 1),
        (1, 3),
        (0, 1),
        (1, 9),
    ],
    [
        (1, 6),
        (2, 3),
        (1, 6),
        (0, 1),
        (0, 1),
        (0, 1),
        (1, 18),
        (2, 9),
        (1, 18),
    ],
    [
        (1, 36),
        (1, 9),
        (1, 36),
        (1, 9),
        (4, 9),
        (1, 9),
        (1, 36),
        (1, 9),
        (1, 36),
    ],
];

/// `to_fix(x, n)` of the specification for `|x| < 1`: the nearest integer of `x 2^n`, ties
/// to even. The product is exact in `f64`.
pub(crate) fn to_fix(x: f64, n: u32) -> i64 {
    (x * (1u64 << n) as f64).round_ties_even() as i64
}

/// What a set of constants was computed for: the parameters, `s` and `w`.
type ConstsKey = (Params, u8, u8);

thread_local! {
    /// The constants this thread computed last, with what they were computed for. Every
    /// phase of every step asks for the same ones, and the exact division takes tens of
    /// microseconds.
    static LAST: Cell<Option<(ConstsKey, ffi::LbmIntConsts)>> = const { Cell::new(None) };
}

/// The constants for `params` with `s` fractional bits in the small format and `w` in the
/// unit format (`docs/spec/fixedpoint.md` section 3), after the checks of the parameters
/// the specification asks of the host (section 9).
pub(crate) fn int_consts(
    params: &Params,
    s: u8,
    w: u8,
    check: RangeCheck,
) -> Result<ffi::LbmIntConsts, KernelError> {
    let max_s = if check == RangeCheck::Off { 63 } else { 62 };
    if !(8..=max_s).contains(&s) || !(8..=62).contains(&w) {
        return Err(KernelError::invalid(format!(
            "integer kernel: binary points s = {s}, w = {w} outside 8..={max_s} and 8..=62"
        )));
    }
    // The body force may change from step to step and the checks do not change a constant:
    // neither is part of what is kept.
    let key = (
        Params {
            force: crate::force::ForceStep::NONE,
            arithmetic: Arithmetic::Fp64,
            ..*params
        },
        s,
        w,
    );
    let mut k = match LAST.get() {
        Some((cached, k)) if cached == key => k,
        _ => {
            let k = rate_consts(&key.0, s, w)?;
            LAST.set(Some((key, k)));
            k
        }
    };
    k.check = match check {
        RangeCheck::Off => ffi::LBM_CHECK_NONE,
        RangeCheck::On => ffi::LBM_CHECK_RANGE,
        RangeCheck::Full => ffi::LBM_CHECK_FULL,
    };
    // A = to_fix(a, S), A_prev = to_fix(a_prev, S), K = half2(A_prev, A) (force.md 2.4), with
    // a the uniform part a0 of this step's force: the descriptor is the one source of the
    // force, as in the fp64 kernels
    for (v, &a) in k.accel.iter_mut().zip(&params.force.now.a0) {
        if a.abs() > 1.0 / 64.0 || a.is_nan() {
            return Err(KernelError::invalid(
                "integer kernel: a component of the force is above 1/64 or not a number",
            ));
        }
        *v = to_fix(a, u32::from(s));
    }
    for (v, &a) in k.accel_prev.iter_mut().zip(&params.force.prev.a0) {
        if a.abs() > 1.0 / 64.0 || a.is_nan() {
            return Err(KernelError::invalid(
                "integer kernel: a component of the previous step's force is above 1/64 or not a number",
            ));
        }
        *v = to_fix(a, u32::from(s));
    }
    // half2(0, y) = half(y): without a previous force the kick of before
    k.kick = [0, 1, 2].map(|a| crate::force::half2(k.accel_prev[a], k.accel[a]));
    // The rest of the force (position and velocity parts) is converted in the cell. The
    // matrices enter the unit format: their components are checked here, the force values at
    // the cells by the host over the corners of the level (force.md 2.4).
    let f = &params.force;
    for m in [&f.now.m, &f.prev.m] {
        if m.iter().flatten().any(|v| v.abs() > 1.0 / 64.0 || v.is_nan()) {
            return Err(KernelError::invalid(
                "integer kernel: a component of the force's velocity matrix is above 1/64 or not a number",
            ));
        }
    }
    k.force = *f;
    Ok(k)
}

/// Everything of [`int_consts`] but the body force and the choice of checks.
fn rate_consts(params: &Params, s: u8, w: u8) -> Result<ffi::LbmIntConsts, KernelError> {
    let w = u32::from(w);
    let unit = |name: &str, v: Option<Ratio>| -> Result<i64, KernelError> {
        v.ok_or_else(|| wide(name))?.round_scaled(w).ok_or_else(|| {
            KernelError::invalid(format!(
                "integer kernel: {name} does not fit the unit format with {w} fractional bits"
            ))
        })
    };
    let r = Ratio::frac;
    let one = r(1, 1);
    let half_r = r(1, 2);
    let eighth = r(1, 8);
    let out_of_range = |what: &str| KernelError::invalid(format!("integer kernel: {what}"));

    let nu = param("nu", params.nu)?;
    let sigma = param("sigma", params.sigma)?;
    if nu.neg || nu.is_zero() || eighth.lt(nu) != Some(false) {
        return Err(out_of_range("nu must be above 0 and at most 1/8"));
    }
    if sigma.neg || one.lt(sigma) != Some(false) {
        return Err(out_of_range("sigma must be in 0..=1"));
    }
    // relaxation times T = 1 / omega
    let tau1 = nu.mul(r(3, 1)).and_then(|v| v.add(half_r));
    let tau2 = match params.omega2 {
        Some(omega2) => {
            let o2 = param("omega2", omega2)?;
            if o2.neg || o2.lt(r(16, 17)) != Some(false) || o2.lt(r(2, 1)) != Some(true) {
                return Err(out_of_range("omega2 must be at least 16/17 and below 2"));
            }
            o2.recip()
        }
        None => {
            let rz = param("r_zeta", params.r_zeta)?;
            let rn = rz.mul(nu).ok_or_else(|| wide("r_zeta nu"))?;
            if rz.neg || eighth.lt(rn) != Some(false) {
                return Err(out_of_range(
                    "r_zeta must not be negative and r_zeta nu must be at most 1/8",
                ));
            }
            rn.mul(r(9, 2)).and_then(|v| v.add(half_r))
        }
    };
    let (tau1, tau2) = (
        tau1.ok_or_else(|| wide("1 / omega1"))?,
        tau2.ok_or_else(|| wide("1 / omega2"))?,
    );
    let (w1, w2) = (
        tau1.recip().ok_or_else(|| wide("omega1"))?,
        tau2.recip().ok_or_else(|| wide("omega2"))?,
    );

    let mut k = [[0i64; 9]; 3];
    for (row, fracs) in k.iter_mut().zip(&LINE_K) {
        for (v, &(n, d)) in row.iter_mut().zip(fracs) {
            *v = unit("a line constant", Some(r(n, d)))?;
        }
    }

    if params.c_wale < 0.0 || !params.c_wale.is_finite() {
        return Err(out_of_range("c_wale must be a number and not negative"));
    }

    let has_grad = params.has_grad();
    Ok(ffi::LbmIntConsts {
        s: i32::from(s),
        w: w as i32,
        blend: (has_grad && params.sigma < 1.0) as i32,
        wale: (has_grad && params.c_wale != 0.0) as i32,
        use_grad: has_grad as i32,
        check: ffi::LBM_CHECK_NONE,
        omega2_given: params.omega2.is_some() as i32,
        reserved: 0,
        one: unit("1", Some(one))?,
        third: unit("1/3", Some(r(1, 3)))?,
        ninth: unit("1/9", Some(r(1, 9)))?,
        two_ninths: unit("2/9", Some(r(2, 9)))?,
        two_thirds: unit("2/3", Some(r(2, 3)))?,
        four_thirds: unit("4/3", Some(r(4, 3)))?,
        inv27: unit("1/27", Some(r(1, 27)))?,
        one_m_w1: unit("1 - omega1", one.sub(w1))?,
        one_m_w2: unit("1 - omega2", one.sub(w2))?,
        inv_w1: unit("1 / omega1", Some(tau1))?,
        inv_w2: unit("1 / omega2", Some(tau2))?,
        inv_3w1: unit("1 / (3 omega1)", tau1.mul(r(1, 3)))?,
        two_9w2: unit("2 / (9 omega2)", tau2.mul(r(2, 9)))?,
        half_w1: unit("omega1 / 2", w1.mul(half_r))?,
        half_w2: unit("omega2 / 2", w2.mul(half_r))?,
        one_m_hw1: unit("1 - omega1 / 2", w1.mul(half_r).and_then(|v| one.sub(v)))?,
        one_m_hw2: unit("1 - omega2 / 2", w2.mul(half_r).and_then(|v| one.sub(v)))?,
        sigma_c: unit("1 - sigma", one.sub(sigma))?,
        k,
        six_w: [
            unit("4/9", Some(r(4, 9)))?,
            unit("1/9", Some(r(1, 9)))?,
            unit("1/36", Some(r(1, 36)))?,
        ],
        accel: [0; 3],
        accel_prev: [0; 3],
        kick: [0; 3],
        nu: params.nu,
        r_zeta: params.r_zeta,
        c_wale: params.c_wale,
        force: crate::force::ForceStep::NONE,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether `r` is the positive or negative fraction `n / d`.
    fn same(r: Ratio, n: u128, d: u128) -> bool {
        r.num.checked_mul(Wide::from_u128(d)) == r.den.checked_mul(Wide::from_u128(n))
    }

    #[test]
    fn fractions_round_like_their_decimal_values() {
        let third = Ratio::frac(1, 3).round_scaled(62).unwrap();
        assert_eq!(third, 1_537_228_672_809_129_301);
        let x = Ratio::from_f64(0.1).unwrap();
        // 0.1 as an f64 is 3602879701896397 / 2^55
        assert!(same(x, 3_602_879_701_896_397, 1u128 << 55));
        assert_eq!(Ratio::from_f64(-0.75).unwrap().round_scaled(4), Some(-12));
        // ties go away from zero
        assert_eq!(Ratio::frac(5, 2).round_scaled(0), Some(3));
        assert_eq!(Ratio::frac(5, 2).neg().round_scaled(0), Some(-3));
        assert_eq!(Ratio::frac(1, 1).round_scaled(63), None);
    }

    #[test]
    fn conversions_round_ties_to_even() {
        assert_eq!(
            [1, 3, 5, 7, -1, -3, -5, 6, -6].map(|x| crate::force::half2(0, x)),
            [0, 2, 2, 4, 0, -2, -2, 3, -3]
        );
        assert_eq!(to_fix(0.5, 62), 1i64 << 61);
        // 2.5 and 3.5 units of 2^-8
        assert_eq!(to_fix(2.5 / 256.0, 8), 2);
        assert_eq!(to_fix(-3.5 / 256.0, 8), -4);
    }

    #[test]
    fn arithmetic_is_exact() {
        let a = Ratio::from_f64(1.0 / 1024.0).unwrap();
        let tau = a
            .mul(Ratio::frac(3, 1))
            .unwrap()
            .add(Ratio::frac(1, 2))
            .unwrap();
        assert!(same(tau, 515, 1024));
        let omega = tau.recip().unwrap();
        let c = Ratio::frac(1, 1).sub(omega).unwrap();
        assert!(c.neg);
        assert!(same(c, 509, 515));
    }

    #[test]
    fn wide_integers_divide_like_u128() {
        let mut x = 0x9E37_79B9_7F4A_7C15_u128;
        for _ in 0..200 {
            x = x.wrapping_mul(0x2545_F491_4F6C_DD1D).rotate_left(29) ^ (x >> 7);
            let a = x >> (x % 60) as u32;
            let b = (x.rotate_left(64) >> (64 + (x >> 5) % 60) as u32) | 1;
            let (q, r) = Wide::from_u128(a).div_rem(Wide::from_u128(b));
            assert_eq!((q, r), (Wide::from_u128(a / b), Wide::from_u128(a % b)));
            // a product above 128 bits, taken apart again
            let wide = Wide::from_u128(a).checked_mul(Wide::from_u128(b)).unwrap();
            let shifted = wide.checked_shl(200).unwrap();
            assert_eq!(shifted.shr(200), wide);
            let (q, r) = shifted.div_rem(Wide::from_u128(b));
            assert_eq!(
                (q, r),
                (Wide::from_u128(a).checked_shl(200).unwrap(), Wide::ZERO)
            );
            assert_eq!(wide.checked_add(wide).unwrap().sub(wide), wide);
        }
        assert_eq!(Wide::from_u128(1).checked_shl(512), None);
        let top = Wide::from_u128(1).checked_shl(511).unwrap();
        assert_eq!(top.checked_add(top), None);
        assert_eq!(top.checked_mul(Wide::from_u128(2)), None);
    }

    #[test]
    fn small_viscosities_have_constants() {
        // the products of these parameters need far more than 128 bits
        for nu in [1e-6, 1e-7, 3.3e-9, 1e-12] {
            let p = Params {
                arithmetic: crate::params::Arithmetic::INT64,
                ..Params::new(nu, 0.6)
            };
            let k = int_consts(&p, 62, 62, RangeCheck::On).unwrap();
            // 1 / omega1 = 3 nu + 1/2, to half a unit
            let want = (3.0 * nu + 0.5) * (1u64 << 62) as f64;
            assert!((k.inv_w1 as f64 - want).abs() <= 1024.0, "nu = {nu}");
            // each constant is rounded on its own
            assert!(
                (k.one_m_hw1 - k.half_w1 - k.one_m_w1).abs() <= 1,
                "nu = {nu}"
            );
        }
    }
}
