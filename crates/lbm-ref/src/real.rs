//! The number type the reference operator is written against.

use std::fmt::Debug;
use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::dd::Dd;

/// Arithmetic needed by the collision operator of `docs/spec/collision.md`.
///
/// Implemented for `f32`, `f64`, the fixed-point type [`crate::Fx64`] and the double-double
/// ground-truth type [`Dd`]. Every operation rounds once, to the nearest representable value.
pub trait Real:
    Copy
    + Debug
    + Default
    + PartialEq
    + PartialOrd
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// True for types that cannot hold the sixth-order gradient products of WALE at a useful
    /// precision. For those, [`crate::wale`] evaluates the model in `f64` and converts.
    const WALE_IN_F64: bool = false;

    /// Name for logs and CSV files, for example `f64` or `fx64.60`.
    fn type_name() -> String;

    /// Nearest value to `v`.
    fn from_f64(v: f64) -> Self;

    /// Nearest `f64`.
    fn to_f64(self) -> f64;

    /// Nearest value to the double-double `v`.
    fn from_dd(v: Dd) -> Self;

    /// Exact conversion: every implementor has at most 106 significant bits.
    fn to_dd(self) -> Dd;

    /// The rational `num / den`, rounded once. Constants such as 1/3 are built with this so
    /// that each type gets its own correctly rounded value.
    fn from_ratio(num: i64, den: i64) -> Self;

    /// Square root.
    fn sqrt(self) -> Self;

    /// Product with a small integer. Exact for fixed point, and it does not need `k` itself
    /// to be representable.
    fn mul_int(self, k: i32) -> Self {
        self * Self::from_ratio(i64::from(k), 1)
    }

    /// Half of the value.
    fn half(self) -> Self {
        self * Self::from_ratio(1, 2)
    }

    /// Zero.
    fn zero() -> Self {
        Self::default()
    }

    /// One.
    fn one() -> Self {
        Self::from_ratio(1, 1)
    }

    /// Absolute value.
    fn abs(self) -> Self {
        if self < Self::zero() { -self } else { self }
    }
}

impl Real for f64 {
    fn type_name() -> String {
        "f64".to_string()
    }

    fn from_f64(v: f64) -> Self {
        v
    }

    fn to_f64(self) -> f64 {
        self
    }

    fn from_dd(v: Dd) -> Self {
        v.to_f64()
    }

    fn to_dd(self) -> Dd {
        Dd::from_f64(self)
    }

    fn from_ratio(num: i64, den: i64) -> Self {
        debug_assert!(num.unsigned_abs() < 1 << 53 && den.unsigned_abs() < 1 << 53);
        num as f64 / den as f64
    }

    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }

    fn mul_int(self, k: i32) -> Self {
        self * f64::from(k)
    }

    fn half(self) -> Self {
        self * 0.5
    }
}

impl Real for f32 {
    fn type_name() -> String {
        "f32".to_string()
    }

    fn from_f64(v: f64) -> Self {
        v as f32
    }

    fn to_f64(self) -> f64 {
        f64::from(self)
    }

    fn from_dd(v: Dd) -> Self {
        v.to_f64() as f32
    }

    fn to_dd(self) -> Dd {
        Dd::from_f64(f64::from(self))
    }

    fn from_ratio(num: i64, den: i64) -> Self {
        debug_assert!(num.unsigned_abs() < 1 << 24 && den.unsigned_abs() < 1 << 24);
        num as f32 / den as f32
    }

    fn sqrt(self) -> Self {
        f32::sqrt(self)
    }

    fn mul_int(self, k: i32) -> Self {
        self * k as f32
    }

    fn half(self) -> Self {
        self * 0.5
    }
}
