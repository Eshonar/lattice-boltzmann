//! Double-double arithmetic: the ground-truth number type.
//!
//! A value is the unevaluated sum `hi + lo` of two `f64` with `|lo| <= ulp(hi) / 2`, which
//! gives a 106-bit significand (about 32 decimal digits) at every magnitude. The algorithms
//! are the classical error-free transformations (Dekker, Knuth) in the accurate variants of
//! the QD library. They rely on IEEE round-to-nearest without contraction, which Rust
//! guarantees for `f64`; no FMA is used so the results do not depend on the target CPU.

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::real::Real;

/// Double-double number.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Dd {
    hi: f64,
    lo: f64,
}

/// `a + b` and its rounding error, for any `a`, `b`.
#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// `a + b` and its rounding error, valid when `|a| >= |b|` or `a == 0`.
#[inline(always)]
fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let e = b - (s - a);
    (s, e)
}

/// Splits `a` into two 26-bit halves with `a == hi + lo` (Veltkamp).
#[inline(always)]
fn split(a: f64) -> (f64, f64) {
    const SPLITTER: f64 = 134_217_729.0; // 2^27 + 1
    let t = SPLITTER * a;
    let hi = t - (t - a);
    let lo = a - hi;
    (hi, lo)
}

/// `a * b` and its rounding error (Dekker).
#[inline(always)]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    let e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    (p, e)
}

/// `2^e` for `-1022 <= e <= 1023`.
#[inline]
fn pow2(e: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&e));
    f64::from_bits(((1023 + e) as u64) << 52)
}

impl Dd {
    /// Zero.
    pub const ZERO: Dd = Dd { hi: 0.0, lo: 0.0 };
    /// One.
    pub const ONE: Dd = Dd { hi: 1.0, lo: 0.0 };

    /// Exact conversion from `f64`.
    pub const fn from_f64(v: f64) -> Dd {
        Dd { hi: v, lo: 0.0 }
    }

    /// The exact sum of two `f64`.
    pub fn from_sum(a: f64, b: f64) -> Dd {
        let (hi, lo) = two_sum(a, b);
        Dd { hi, lo }
    }

    /// Builds a value from its two parts. `hi + lo` must already be normalised.
    pub const fn from_parts(hi: f64, lo: f64) -> Dd {
        Dd { hi, lo }
    }

    /// Exact conversion from `i64`.
    pub fn from_i64(v: i64) -> Dd {
        // Both halves are exactly representable, and so is their sum in 106 bits.
        let hi = (v >> 32) as f64 * 4_294_967_296.0;
        let lo = (v & 0xffff_ffff) as f64;
        Dd::from_sum(hi, lo)
    }

    /// Exact conversion from `i128` values of at most 106 significant bits; wider values
    /// are rounded.
    pub fn from_i128(v: i128) -> Dd {
        let top = (v >> 64) as i64;
        let bottom = v as u64;
        let b_hi = (bottom >> 32) as f64 * 4_294_967_296.0;
        let b_lo = (bottom & 0xffff_ffff) as f64;
        Dd::from_i64(top).scale2(64) + Dd::from_sum(b_hi, b_lo)
    }

    /// The leading part: the `f64` nearest to the value.
    pub const fn hi(self) -> f64 {
        self.hi
    }

    /// The trailing part.
    pub const fn lo(self) -> f64 {
        self.lo
    }

    /// Nearest `f64`.
    pub fn to_f64(self) -> f64 {
        self.hi + self.lo
    }

    /// Multiplies by `2^e`. Exact unless the result overflows or becomes subnormal.
    pub fn scale2(self, e: i32) -> Dd {
        // Two steps keep the factor representable for the whole exponent range.
        let e1 = e / 2;
        let e2 = e - e1;
        let (p1, p2) = (pow2(e1), pow2(e2));
        Dd {
            hi: self.hi * p1 * p2,
            lo: self.lo * p1 * p2,
        }
    }

    /// Square.
    pub fn sqr(self) -> Dd {
        self * self
    }

    /// Absolute value.
    pub fn abs(self) -> Dd {
        if self.hi < 0.0 || (self.hi == 0.0 && self.lo < 0.0) {
            -self
        } else {
            self
        }
    }

    /// Square root (Karp and Markstein). Returns zero for non-positive arguments.
    pub fn sqrt(self) -> Dd {
        if self.hi <= 0.0 {
            return Dd::ZERO;
        }
        let x = 1.0 / self.hi.sqrt();
        let ax = self.hi * x;
        let ax_dd = Dd::from_f64(ax);
        let residual = (self - ax_dd.sqr()).hi;
        ax_dd + Dd::from_f64(residual * (x * 0.5))
    }

    /// Nearest integer as `i64`, or `None` when it does not fit. A value within `2^-53` of a
    /// half-integer may round either way.
    pub fn round_to_i64(self) -> Option<i64> {
        const LIMIT: f64 = 18_446_744_073_709_551_616.0; // 2^64
        let r = self.hi.round();
        // `hi - r` is exact: it is either zero or a multiple of ulp(hi) below one.
        let adj = ((self.hi - r) + self.lo).round();
        if r.is_nan() || adj.is_nan() || r.abs() > LIMIT || adj.abs() > LIMIT {
            return None;
        }
        i64::try_from(r as i128 + adj as i128).ok()
    }
}

impl From<f64> for Dd {
    fn from(v: f64) -> Dd {
        Dd::from_f64(v)
    }
}

impl Add for Dd {
    type Output = Dd;

    #[inline]
    fn add(self, b: Dd) -> Dd {
        let (s1, s2) = two_sum(self.hi, b.hi);
        let (t1, t2) = two_sum(self.lo, b.lo);
        let s2 = s2 + t1;
        let (s1, s2) = quick_two_sum(s1, s2);
        let s2 = s2 + t2;
        let (hi, lo) = quick_two_sum(s1, s2);
        Dd { hi, lo }
    }
}

impl Neg for Dd {
    type Output = Dd;

    #[inline]
    fn neg(self) -> Dd {
        Dd {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

impl Sub for Dd {
    type Output = Dd;

    #[inline]
    fn sub(self, b: Dd) -> Dd {
        self + (-b)
    }
}

impl Mul for Dd {
    type Output = Dd;

    #[inline]
    fn mul(self, b: Dd) -> Dd {
        let (p1, p2) = two_prod(self.hi, b.hi);
        let p2 = p2 + (self.hi * b.lo + self.lo * b.hi);
        let (hi, lo) = quick_two_sum(p1, p2);
        Dd { hi, lo }
    }
}

impl Div for Dd {
    type Output = Dd;

    #[inline]
    fn div(self, b: Dd) -> Dd {
        // Long division with three quotient digits.
        let q1 = self.hi / b.hi;
        let r = self - b * Dd::from_f64(q1);
        let q2 = r.hi / b.hi;
        let r = r - b * Dd::from_f64(q2);
        let q3 = r.hi / b.hi;
        let (q1, q2) = quick_two_sum(q1, q2);
        Dd { hi: q1, lo: q2 } + Dd::from_f64(q3)
    }
}

impl Real for Dd {
    fn type_name() -> String {
        "dd".to_string()
    }

    fn from_f64(v: f64) -> Self {
        Dd::from_f64(v)
    }

    fn to_f64(self) -> f64 {
        Dd::to_f64(self)
    }

    fn from_dd(v: Dd) -> Self {
        v
    }

    fn to_dd(self) -> Dd {
        self
    }

    fn from_ratio(num: i64, den: i64) -> Self {
        Dd::from_i64(num) / Dd::from_i64(den)
    }

    fn sqrt(self) -> Self {
        Dd::sqrt(self)
    }

    fn mul_int(self, k: i32) -> Self {
        self * Dd::from_f64(f64::from(k))
    }

    fn half(self) -> Self {
        Dd {
            hi: self.hi * 0.5,
            lo: self.lo * 0.5,
        }
    }

    fn abs(self) -> Self {
        Dd::abs(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SplitMix64, as in the kernel self test.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    fn to_i128(x: Dd) -> i128 {
        x.hi as i128 + x.lo as i128
    }

    #[test]
    fn products_and_sums_of_integers_are_exact() {
        let mut rng = Rng(7);
        for _ in 0..20_000 {
            // 51-bit operands: the product has at most 102 bits and fits a double-double.
            let a = (rng.next() as i64) >> 13;
            let b = (rng.next() as i64) >> 13;
            let (da, db) = (Dd::from_i64(a), Dd::from_i64(b));
            assert_eq!(to_i128(da * db), a as i128 * b as i128, "{a} * {b}");
            assert_eq!(to_i128(da + db), a as i128 + b as i128);
            assert_eq!(to_i128(da - db), a as i128 - b as i128);
        }
    }

    #[test]
    fn from_i64_and_i128_are_exact() {
        let mut rng = Rng(11);
        for _ in 0..20_000 {
            let v = rng.next() as i64;
            assert_eq!(to_i128(Dd::from_i64(v)), v as i128);
            assert_eq!(Dd::from_i64(v).round_to_i64(), Some(v));
            let w = ((rng.next() as i128) << 40) ^ (rng.next() as i128); // about 104 bits
            let w = if rng.next() & 1 == 0 { w } else { -w };
            assert_eq!(to_i128(Dd::from_i128(w)), w);
        }
        assert_eq!(Dd::from_i64(i64::MIN).round_to_i64(), Some(i64::MIN));
        assert_eq!(Dd::from_i64(i64::MAX).round_to_i64(), Some(i64::MAX));
        assert_eq!(Dd::from_f64(9.3e18).round_to_i64(), None);
        assert_eq!(Dd::from_f64(f64::NAN).round_to_i64(), None);
    }

    #[test]
    fn division_and_square_root_reach_double_double_precision() {
        let mut rng = Rng(13);
        let mut worst_div = 0.0f64;
        let mut worst_sqrt = 0.0f64;
        for _ in 0..20_000 {
            let a = Dd::from_i64((rng.next() >> 12) as i64 + 1).scale2(-40);
            let b = Dd::from_i64((rng.next() >> 12) as i64 + 1).scale2(-45);
            let q = a / b;
            worst_div = worst_div.max(((q * b - a) / a).to_f64().abs());
            let s = a.sqrt();
            worst_sqrt = worst_sqrt.max(((s * s - a) / a).to_f64().abs());
        }
        let third = Dd::from_i64(1) / Dd::from_i64(3);
        let back = (third * Dd::from_i64(3) - Dd::ONE).to_f64().abs();
        println!(
            "dd: worst relative residual of a/b {worst_div:.2e}, of sqrt {worst_sqrt:.2e}, \
             3*(1/3)-1 = {back:.2e} (tolerance 1e-30)"
        );
        assert!(worst_div < 1e-30 && worst_sqrt < 1e-30 && back < 1e-30);
    }

    #[test]
    fn rounding_to_integer() {
        let cases = [
            (0.4, 0),
            (0.6, 1),
            (-0.4, 0),
            (-0.6, -1),
            (2.5e15 + 0.25, 2_500_000_000_000_000),
        ];
        for (v, want) in cases {
            assert_eq!(Dd::from_f64(v).round_to_i64(), Some(want), "{v}");
        }
        // The low word decides when the high word is an integer.
        let x = Dd::from_sum(4_611_686_018_427_387_904.0, 0.75); // 2^62 + 0.75
        assert_eq!(x.round_to_i64(), Some((1 << 62) + 1));
        let y = Dd::from_sum(4_611_686_018_427_387_904.0, -0.75);
        assert_eq!(y.round_to_i64(), Some((1 << 62) - 1));
    }
}
