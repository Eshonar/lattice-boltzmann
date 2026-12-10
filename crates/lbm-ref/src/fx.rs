//! 64-bit binary fixed point with a compile-time binary point.
//!
//! A value `v` is stored as the integer `round(v * 2^FRAC)`. Addition and subtraction are the
//! integer operations and are exact. Multiplication goes through a 128-bit product and rounds
//! to nearest with ties toward +infinity, the convention of `fx_mul` in
//! `crates/lbm-kernels/cxx/include/lbm/fx64.h`, so the two give the same bits.
//!
//! Overflow does not panic. It wraps and raises a thread-local sticky flag that the caller
//! reads with [`take_overflow`]; the fixed-point experiment uses this to find the largest
//! usable `FRAC`.

use std::cell::Cell;
use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::dd::Dd;
use crate::real::Real;

thread_local! {
    static OVERFLOW: Cell<bool> = const { Cell::new(false) };
}

/// Clears the overflow flag of the current thread.
pub fn clear_overflow() {
    OVERFLOW.with(|f| f.set(false));
}

/// Returns the overflow flag of the current thread and clears it.
pub fn take_overflow() -> bool {
    OVERFLOW.with(|f| f.replace(false))
}

/// Raises the overflow flag of the current thread. Public so that other fixed-point code can
/// report through the same flag.
#[cold]
pub fn raise_overflow() {
    OVERFLOW.with(|f| f.set(true));
}

/// `n / d` rounded to nearest, ties away from zero. `d` must not be zero.
pub fn div_round(n: i128, d: i128) -> i128 {
    let q = n / d;
    let r = n % d;
    if 2 * r.unsigned_abs() >= d.unsigned_abs() {
        if (n < 0) == (d < 0) { q + 1 } else { q - 1 }
    } else {
        q
    }
}

/// Fixed-point number with `FRAC` fractional bits, `1 <= FRAC <= 62`. The representable
/// range is `[-2^(63-FRAC), 2^(63-FRAC))`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct Fx64<const FRAC: u32>(pub i64);

impl<const FRAC: u32> Fx64<FRAC> {
    const CHECK: () = assert!(FRAC >= 1 && FRAC <= 62, "Fx64 needs 1 <= FRAC <= 62");

    /// `2^FRAC` as `f64`.
    fn scale() -> f64 {
        let () = Self::CHECK;
        (1u64 << FRAC) as f64
    }

    fn narrow(v: i128) -> Self {
        let r = v as i64;
        if r as i128 != v {
            raise_overflow();
        }
        Fx64(r)
    }

    /// The stored integer.
    pub const fn raw(self) -> i64 {
        self.0
    }

    /// One unit in the last place, as `f64`.
    pub fn ulp() -> f64 {
        1.0 / Self::scale()
    }
}

impl<const FRAC: u32> Add for Fx64<FRAC> {
    type Output = Self;

    #[inline]
    fn add(self, b: Self) -> Self {
        let (v, o) = self.0.overflowing_add(b.0);
        if o {
            raise_overflow();
        }
        Fx64(v)
    }
}

impl<const FRAC: u32> Sub for Fx64<FRAC> {
    type Output = Self;

    #[inline]
    fn sub(self, b: Self) -> Self {
        let (v, o) = self.0.overflowing_sub(b.0);
        if o {
            raise_overflow();
        }
        Fx64(v)
    }
}

impl<const FRAC: u32> Neg for Fx64<FRAC> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        let (v, o) = self.0.overflowing_neg();
        if o {
            raise_overflow();
        }
        Fx64(v)
    }
}

impl<const FRAC: u32> Mul for Fx64<FRAC> {
    type Output = Self;

    #[inline]
    fn mul(self, b: Self) -> Self {
        let () = Self::CHECK;
        let p = self.0 as i128 * b.0 as i128 + (1i128 << (FRAC - 1));
        Self::narrow(p >> FRAC)
    }
}

impl<const FRAC: u32> Div for Fx64<FRAC> {
    type Output = Self;

    #[inline]
    fn div(self, b: Self) -> Self {
        if b.0 == 0 {
            raise_overflow();
            return Fx64(0);
        }
        Self::narrow(div_round((self.0 as i128) << FRAC, b.0 as i128))
    }
}

impl<const FRAC: u32> Real for Fx64<FRAC> {
    const WALE_IN_F64: bool = true;

    fn type_name() -> String {
        format!("fx64.{FRAC}")
    }

    fn from_f64(v: f64) -> Self {
        // Scaling by a power of two is exact, so this rounds once: to nearest, ties to even,
        // as `fx_from_f64` of `fx64.h` does.
        let r = (v * Self::scale()).round_ties_even();
        if r.is_nan() || r.abs() >= 9_223_372_036_854_775_808.0 {
            raise_overflow();
        }
        Fx64(r as i64)
    }

    fn to_f64(self) -> f64 {
        self.0 as f64 / Self::scale()
    }

    fn from_dd(v: Dd) -> Self {
        match v.scale2(FRAC as i32).round_to_i64() {
            Some(r) => Fx64(r),
            None => {
                raise_overflow();
                Fx64(0)
            }
        }
    }

    fn to_dd(self) -> Dd {
        Dd::from_i64(self.0).scale2(-(FRAC as i32))
    }

    fn from_ratio(num: i64, den: i64) -> Self {
        Self::narrow(div_round((num as i128) << FRAC, den as i128))
    }

    fn sqrt(self) -> Self {
        if self.0 < 0 {
            raise_overflow();
            return Fx64(0);
        }
        // floor(sqrt(v * 2^FRAC) * 2^FRAC) = isqrt(raw * 2^FRAC).
        Fx64(((self.0 as u128) << FRAC).isqrt() as i64)
    }

    fn mul_int(self, k: i32) -> Self {
        match self.0.checked_mul(i64::from(k)) {
            Some(v) => Fx64(v),
            None => {
                raise_overflow();
                Fx64(self.0.wrapping_mul(i64::from(k)))
            }
        }
    }

    fn half(self) -> Self {
        // Ties to even. Half of all odd values are ties, so rounding them all upward (as the
        // multiply does with its rare ties) would add a quarter of a unit on average to every
        // halved value: the inverse transform would then create mass in every step.
        let q = self.0 >> 1;
        Fx64(q + (self.0 & q & 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type F60 = Fx64<60>;
    type F32 = Fx64<32>;

    #[test]
    fn multiply_rounds_to_nearest_ties_up() {
        // raw 3 * raw 2^31 / 2^32 = 1.5 -> 2 ; raw -3 * raw 2^31 / 2^32 = -1.5 -> -1
        assert_eq!((F32::default() + Fx64(3)) * Fx64(1 << 31), Fx64(2));
        assert_eq!(Fx64::<32>(-3) * Fx64(1 << 31), Fx64(-1));
        // matches the reference used by the kernel self test
        let reference = |a: i64, b: i64, frac: u32| {
            ((a as i128 * b as i128 + (1i128 << (frac - 1))) >> frac) as i64
        };
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..10_000 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let a = (s as i64) >> 3;
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let b = (s as i64) >> 3;
            assert_eq!((Fx64::<60>(a) * Fx64::<60>(b)).0, reference(a, b, 60));
        }
        assert!(!take_overflow());
    }

    #[test]
    fn conversions_round_once() {
        assert_eq!(F60::from_ratio(1, 3).0, 384_307_168_202_282_325); // floor(2^60/3) = ...325.33
        assert_eq!(F60::from_ratio(2, 3).0, 768_614_336_404_564_651); // ...650.67 rounds up
        assert_eq!(F60::from_ratio(-2, 3).0, -768_614_336_404_564_651);
        assert_eq!(F60::from_f64(0.5).0, 1 << 59);
        assert_eq!(F60::from_f64(-0.25).to_f64(), -0.25);
        assert_eq!(F32::from_f64(1.5 / 4_294_967_296.0).0, 2); // ties to even
        assert_eq!(F32::from_f64(-1.5 / 4_294_967_296.0).0, -2);
        assert_eq!(F32::from_f64(2.5 / 4_294_967_296.0).0, 2);
        assert_eq!(F32::from_f64(-2.5 / 4_294_967_296.0).0, -2);
        let x = F60::from_ratio(1, 7);
        assert_eq!(F60::from_dd(x.to_dd()), x);
        let third = Dd::from_i64(1) / Dd::from_i64(3);
        assert_eq!(F60::from_dd(third), F60::from_ratio(1, 3));
        assert!(!take_overflow());
    }

    #[test]
    fn division_and_square_root() {
        let a = F60::from_ratio(1, 3);
        let b = F60::from_ratio(1, 7);
        // (1/3) / (1/7) = 7/3 within the rounding of the operands (a few ulp)
        let q = a / b;
        assert!((q.0 - F60::from_ratio(7, 3).0).abs() <= 16, "{}", q.0);
        let r = F60::from_ratio(1, 4).sqrt();
        assert_eq!(r, F60::from_ratio(1, 2));
        let two = Fx64::<50>::from_ratio(2, 1).sqrt();
        assert!((two.to_f64() - std::f64::consts::SQRT_2).abs() < 2.0 * Fx64::<50>::ulp());
        assert!(!take_overflow());
    }

    #[test]
    fn overflow_is_flagged() {
        clear_overflow();
        let big = F60::from_f64(7.0);
        let _ = big + big;
        assert!(take_overflow());
        let _ = big * big;
        assert!(take_overflow());
        let _ = F60::from_f64(9.0);
        assert!(take_overflow());
        let _ = big / Fx64(0);
        assert!(take_overflow());
        let _ = F60::from_ratio(1, 2).mul_int(64);
        assert!(take_overflow());
        assert!(!take_overflow());
    }
}
