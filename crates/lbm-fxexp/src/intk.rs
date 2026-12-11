//! The collision operator of `docs/spec/collision.md` in 64-bit integer arithmetic: the
//! reference implementation of `docs/spec/fixedpoint.md`, whose section numbers the comments
//! below refer to.
//!
//! Two binary points are used:
//!
//! * the *small* format with `s` fractional bits holds everything that stays well below 1:
//!   the stored deviations, the moments, the velocity and the gradients;
//! * the *unit* format with `w` fractional bits holds the quantities of order one: the
//!   density, its reciprocal, the relaxation rates and the constants.
//!
//! Every product goes through a 128-bit intermediate and is rounded to nearest. A sum of a
//! small quantity and a constant of order one is never formed: `(m0 + K) u` is evaluated as
//! `m0 u + K u`, so the small format can use almost all 64 bits.
//!
//! It is the same operator as `lbm_ref::collide`, rearranged in four places:
//!
//! * `1 / rho` is computed once (by a division or by a division-free product series) and
//!   every division by `rho` becomes a product;
//! * the inverse transform computes `f+ + f-` and `f+ - f-` of each line, and takes
//!   `f0 = m0 - f+ - f-`, so the sum of a line is exactly its zeroth moment;
//! * on one line of each pass `f+ - f-` is not computed but set from the momentum: this
//!   closes the rounding of the velocity, and the collision changes the mass by nothing and
//!   the momentum by the integer `rho a`, to the last bit. The correction of section 6.1 of
//!   the collision spec would find nothing to correct and is not applied;
//! * the first central moments are set to `rho a / 2` instead of `j - rho u`.
//!
//! The subgrid viscosity and the relaxation rates that depend on it are computed in fp64
//! from the integer gradients with correctly rounded operations only, so every
//! implementation gets the same bits ([`wale_nu_t`]).

use std::ops::{Add, Neg, Sub};

use lbm_core::{C, Q};
use lbm_ref::fx::{div_round, raise_overflow};
use lbm_ref::{Dd, LINES, Lattice, Params, Real, mi};

/// The normative binary point of the small format (section 1).
pub const SMALL_BITS: u32 = 60;

/// The normative binary point of the unit format (section 1).
pub const UNIT_BITS: u32 = 60;

/// The working range of section 9: a limit `num 2^-k` as `(num, k)`.
pub mod limits {
    /// R1: `|drho| <= 5/8`.
    pub const DENSITY: (u64, u32) = (5, 3);
    /// R2: `|u_a| <= 3/4`.
    pub const VELOCITY: (u64, u32) = (3, 2);
    /// R2 on the stored velocity `w = j / rho`: `|w_a| <= 13/16` (`docs/spec/force.md` 2.4:
    /// 3/4 plus the largest kick 1/64, rounded up to a binary fraction).
    pub const STORED_VELOCITY: (u64, u32) = (13, 4);
    /// R3: `|N_ab| <= 1/4`, before and after blending.
    pub const STRESS: (u64, u32) = (1, 2);
    /// R5 by the number of nonzero velocity components of the direction: rest `1/2`, face
    /// `1/2` (`1/4` until 2026-12-11), edge `1/8`, corner `1/32`: 5.25 over the 27 directions.
    pub const STORED: [(u64, u32); 4] = [(1, 1), (1, 1), (1, 3), (1, 5)];
    /// Wall velocity, checked by the host: `|u_w| <= 1/4`.
    pub const WALL: (u64, u32) = (1, 2);
    /// Body-force acceleration, checked by the host: `|a| <= 1/64`.
    pub const ACCEL: (u64, u32) = (1, 6);
}

/// Bits of the out-of-range record (section 9).
pub mod range {
    /// R1: `|drho| <= 5/8`.
    pub const DENSITY: u8 = 1;
    /// R2: `|u| <= 3/4` in every component.
    pub const VELOCITY: u8 = 2;
    /// R3: the six non-equilibrium second moments are at most `1/4` in size, before and
    /// after blending.
    pub const STRESS: u8 = 4;
    /// R4: `nu + nu_t <= 1/8` and `r_zeta (nu + nu_t) <= 1/8`.
    pub const VISCOSITY: u8 = 8;
    /// R5: a value to be stored exceeds the limit of its weight class.
    pub const STORED: u8 = 16;
}

/// `x * 2^bits` rounded to the nearest integer, ties to even; `None` when it does not fit
/// (section 10).
pub fn to_fix(x: f64, bits: u32) -> Option<i64> {
    let r = (x * 2f64.powi(bits as i32)).round_ties_even();
    (r.abs() < 9_223_372_036_854_775_808.0).then_some(r as i64)
}

/// The fp64 value nearest to `v / 2^bits` (section 10).
pub fn to_f64(v: i64, bits: u32) -> f64 {
    v as f64 * 2f64.powi(-(bits as i32))
}

/// How `1 / rho` is obtained.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recip {
    /// One 128-by-64-bit division.
    Divide,
    /// `(1 - d)(1 + d^2)(1 + d^4) ... (1 + d^64)` with `d = rho - 1`: twelve products,
    /// truncation error `d^128` (section 4.2).
    Series,
}

/// Number of factors of the product series for `1 / rho`:
/// `(1 - d)(1 + d^2)(1 + d^4) ... (1 + d^(2^(n-1)))`.
pub const SERIES_FACTORS: u32 = 7;

/// Whether every addition and product checks its range. The feature `unchecked` removes the
/// checks; it exists to measure what they cost.
pub const CHECKED: bool = cfg!(not(feature = "unchecked"));

/// A raw fixed-point value. Addition and subtraction raise the overflow flag of
/// `lbm_ref::fx` when they wrap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct V(pub i64);

impl Add for V {
    type Output = V;
    #[inline]
    fn add(self, o: V) -> V {
        if !CHECKED {
            return V(self.0.wrapping_add(o.0));
        }
        let (r, wrapped) = self.0.overflowing_add(o.0);
        if wrapped {
            raise_overflow();
        }
        V(r)
    }
}

impl Sub for V {
    type Output = V;
    #[inline]
    fn sub(self, o: V) -> V {
        if !CHECKED {
            return V(self.0.wrapping_sub(o.0));
        }
        let (r, wrapped) = self.0.overflowing_sub(o.0);
        if wrapped {
            raise_overflow();
        }
        V(r)
    }
}

impl Neg for V {
    type Output = V;
    #[inline]
    fn neg(self) -> V {
        V(0) - self
    }
}

impl V {
    #[inline]
    fn x2(self) -> V {
        self + self
    }

    #[inline]
    fn x3(self) -> V {
        self + self + self
    }

    #[inline]
    fn x4(self) -> V {
        self.x2().x2()
    }

    /// Half, rounded to nearest with ties to even. Half of all odd values are ties, so any
    /// other tie rule would bias the result.
    #[inline]
    pub fn half(self) -> V {
        let q = self.0 >> 1;
        V(q + (self.0 & q & 1))
    }
}

/// The kick `K = half2(A_prev, A)` of a uniform force (`docs/spec/force.md` 2.4): `prev` the
/// acceleration of the previous step (zero for the first step of a run), `now` that of this
/// step, small format.
pub fn kick_of(prev: &[i64; 3], now: &[i64; 3]) -> [i64; 3] {
    [0, 1, 2].map(|a| lbm_core::force::half2(prev[a], now[a]))
}

/// Number of 64x64 -> 128-bit multiplications and of divisions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpCount {
    /// Multiplications.
    pub mul: u32,
    /// Divisions.
    pub div: u32,
}

/// The two shifts and the operation counter.
struct Ops {
    s: u32,
    w: u32,
    n: OpCount,
}

impl Ops {
    #[inline]
    fn narrow(p: i128, shift: u32) -> V {
        let r = (p + (1i128 << (shift - 1))) >> shift;
        if CHECKED && r != i128::from(r as i64) {
            raise_overflow();
        }
        V(r as i64)
    }

    /// `(a b + 2^(shift-1)) >> shift` without counting it.
    #[inline]
    fn mul(a: V, b: V, shift: u32) -> V {
        Self::narrow(i128::from(a.0) * i128::from(b.0), shift)
    }

    /// small x small -> small
    #[inline]
    fn ss(&mut self, a: V, b: V) -> V {
        self.n.mul += 1;
        Self::narrow(i128::from(a.0) * i128::from(b.0), self.s)
    }

    /// small x unit -> small
    #[inline]
    fn su(&mut self, a: V, u: V) -> V {
        self.n.mul += 1;
        Self::narrow(i128::from(a.0) * i128::from(u.0), self.w)
    }

    /// unit x unit -> unit
    #[inline]
    fn uu(&mut self, a: V, b: V) -> V {
        self.n.mul += 1;
        Self::narrow(i128::from(a.0) * i128::from(b.0), self.w)
    }
}

/// Velocity gradient and density gradient in the small format.
#[derive(Clone, Copy, Debug, Default)]
pub struct IntGrad {
    /// `G[a][b] = d u_b / d x_a`.
    pub u: [[V; 3]; 3],
    /// `d rho / d x_a`.
    pub rho: [V; 3],
}

/// What lies next to a cell along one axis (section 5.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntNb {
    /// A fluid cell with these macroscopic values `[drho, u_x, u_y, u_z]`.
    Fluid([i64; 4]),
    /// A solid cell with this wall velocity.
    Solid([i64; 3]),
    /// An inactive cell. A cell of a patch that is not in memory is `Solid([0; 3])`, a
    /// solid at rest (`docs/spec/layout.md` section 5).
    Missing,
}

/// The ten coefficients that depend on the relaxation rates, in the unit format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Coef {
    /// `1 - omega1`, `1 - omega2`
    omw1: V,
    omw2: V,
    /// `1 / omega1`, `1 / omega2`
    t1: V,
    t2: V,
    /// `1 / (3 omega1)`, `2 / (9 omega2)`
    t1_3: V,
    t2_29: V,
    /// `omega1 / 2`, `omega2 / 2`
    hw1: V,
    hw2: V,
    /// `1 - omega1 / 2`, `1 - omega2 / 2`
    omhw1: V,
    omhw2: V,
}

/// The fp64 inputs of the subgrid model (section 8).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaleInput {
    /// WALE constant `C_w`.
    pub c_w: f64,
    /// Molecular viscosity.
    pub nu: f64,
    /// Bulk-to-shear viscosity ratio.
    pub r_zeta: f64,
    /// True when the bulk relaxation rate was given directly: its coefficients then stay
    /// the constants.
    pub omega2_given: bool,
}

/// WALE subgrid viscosity in fp64 from the integer velocity gradient with `s` fractional
/// bits (section 8). Only `+ - * /`, `sqrt` and the integer-to-fp64 conversion are used, in
/// a fixed order and without fused multiply-add, so every implementation that follows the
/// same order gets the same bits.
pub fn wale_nu_t(grad_u: &[[V; 3]; 3], s: u32, c_w: f64) -> f64 {
    let scale = 2f64.powi(-(s as i32));
    // g_ij = d u_i / d x_j = G[j][i]
    let g = |i: usize, j: usize| grad_u[j][i].0 as f64 * scale;
    let (g00, g01, g02) = (g(0, 0), g(0, 1), g(0, 2));
    let (g10, g11, g12) = (g(1, 0), g(1, 1), g(1, 2));
    let (g20, g21, g22) = (g(2, 0), g(2, 1), g(2, 2));
    let s01 = 0.5 * (g01 + g10);
    let s02 = 0.5 * (g02 + g20);
    let s12 = 0.5 * (g12 + g21);
    let h00 = g00 * g00 + g01 * g10 + g02 * g20;
    let h01 = g00 * g01 + g01 * g11 + g02 * g21;
    let h02 = g00 * g02 + g01 * g12 + g02 * g22;
    let h10 = g10 * g00 + g11 * g10 + g12 * g20;
    let h11 = g10 * g01 + g11 * g11 + g12 * g21;
    let h12 = g10 * g02 + g11 * g12 + g12 * g22;
    let h20 = g20 * g00 + g21 * g10 + g22 * g20;
    let h21 = g20 * g01 + g21 * g11 + g22 * g21;
    let h22 = g20 * g02 + g21 * g12 + g22 * g22;
    let tr3 = (h00 + h11 + h22) / 3.0;
    let (d00, d11, d22) = (h00 - tr3, h11 - tr3, h22 - tr3);
    let d01 = 0.5 * (h01 + h10);
    let d02 = 0.5 * (h02 + h20);
    let d12 = 0.5 * (h12 + h21);
    let sdsd = (d00 * d00 + d11 * d11 + d22 * d22) + 2.0 * (d01 * d01 + d02 * d02 + d12 * d12);
    let ss = (g00 * g00 + g11 * g11 + g22 * g22) + 2.0 * (s01 * s01 + s02 * s02 + s12 * s12);
    let op1 = sdsd * sdsd.sqrt();
    let op2 = (ss * ss) * ss.sqrt() + sdsd * sdsd.sqrt().sqrt();
    ((c_w * c_w) * op1) / (op2 + 1e-30)
}

/// Why a kernel could not be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelError {
    /// The binary points must satisfy `1 <= s <= 110` and `1 <= w <= 62`.
    BadFormat,
    /// A constant of the operator does not fit the unit format.
    ConstantOutOfRange,
    /// The viscosity, the bulk ratio or the WALE constant is not a finite number that is
    /// zero or positive.
    BadParameter,
}

impl std::fmt::Display for KernelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KernelError::BadFormat => write!(f, "need 1 <= s <= 110 and 1 <= w <= 62"),
            KernelError::ConstantOutOfRange => write!(f, "a constant does not fit the unit format"),
            KernelError::BadParameter => {
                write!(f, "nu, r_zeta and C_w must be finite and not negative")
            }
        }
    }
}

impl std::error::Error for KernelError {}

/// The integer collision kernel for one set of parameters.
#[derive(Clone, Debug)]
pub struct IntKernel {
    s: u32,
    w: u32,
    recip: Recip,
    blend: bool,
    correction: bool,
    defect: bool,
    one: V,
    third: V,
    ninth: V,
    two_ninths: V,
    two_thirds: V,
    four_thirds: V,
    inv27: V,
    /// `4/9` and `1/36`: `6 w_q` of the face and of the corner directions (the edges take
    /// `ninth`).
    four_ninths: V,
    inv36: V,
    /// The coefficients for the molecular viscosity alone.
    coef: Coef,
    /// `1 - sigma`
    sigma_c: V,
    /// Line constants `K` of the inverse transform.
    k: [[V; 9]; 3],
    /// The subgrid model, when `C_w` is not zero.
    wale: Option<WaleInput>,
}

/// Result of [`IntKernel::collide_cell`].
#[derive(Clone, Copy, Debug)]
pub struct Collided {
    /// Post-collision deviations in the small format.
    pub f: [i64; Q],
    /// Density in the unit format, as the wall rule needs it.
    pub rho: i64,
    /// Checks of section 9 that the cell failed: a combination of the bits in [`range`].
    /// When it is not zero, `f` is void.
    pub range: u8,
    /// Multiplications and divisions used.
    pub ops: OpCount,
}

/// The numbers a kernel is made of, as raw integers: what an implementation in another
/// language needs to reproduce [`IntKernel::collide`] bit for bit. All values but the two
/// binary points are in the unit format.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Constants {
    /// Fractional bits of the small format.
    pub s: u32,
    /// Fractional bits of the unit format.
    pub w: u32,
    /// How `1 / rho` is obtained.
    pub recip: Recip,
    /// Whether the finite-difference stress is blended in (`sigma < 1`).
    pub blend: bool,
    /// Galilean correction of section 4.4.
    pub correction: bool,
    /// Lattice defect terms of the finite-difference stress.
    pub defect: bool,
    pub one: i64,
    pub third: i64,
    pub ninth: i64,
    pub two_ninths: i64,
    pub two_thirds: i64,
    pub four_thirds: i64,
    pub inv27: i64,
    pub four_ninths: i64,
    pub inv36: i64,
    /// `1 - omega1`, `1 - omega2`
    pub one_m_w1: i64,
    pub one_m_w2: i64,
    /// `1 / omega1`, `1 / omega2`
    pub inv_w1: i64,
    pub inv_w2: i64,
    /// `1 / (3 omega1)`, `2 / (9 omega2)`
    pub inv_3w1: i64,
    pub two_9w2: i64,
    /// `omega1 / 2`, `omega2 / 2`
    pub half_w1: i64,
    pub half_w2: i64,
    /// `1 - omega1 / 2`, `1 - omega2 / 2`
    pub one_m_hw1: i64,
    pub one_m_hw2: i64,
    /// `1 - sigma`
    pub sigma_c: i64,
    /// Line constants `K[axis][line]` of the inverse transform.
    pub k: [[i64; 9]; 3],
    /// The fp64 inputs of the subgrid model, when it is on.
    pub wale: Option<WaleInput>,
}

impl IntKernel {
    /// The constants of this kernel.
    pub fn constants(&self) -> Constants {
        Constants {
            s: self.s,
            w: self.w,
            recip: self.recip,
            blend: self.blend,
            correction: self.correction,
            defect: self.defect,
            one: self.one.0,
            third: self.third.0,
            ninth: self.ninth.0,
            two_ninths: self.two_ninths.0,
            two_thirds: self.two_thirds.0,
            four_thirds: self.four_thirds.0,
            inv27: self.inv27.0,
            four_ninths: self.four_ninths.0,
            inv36: self.inv36.0,
            one_m_w1: self.coef.omw1.0,
            one_m_w2: self.coef.omw2.0,
            inv_w1: self.coef.t1.0,
            inv_w2: self.coef.t2.0,
            inv_3w1: self.coef.t1_3.0,
            two_9w2: self.coef.t2_29.0,
            half_w1: self.coef.hw1.0,
            half_w2: self.coef.hw2.0,
            one_m_hw1: self.coef.omhw1.0,
            one_m_hw2: self.coef.omhw2.0,
            sigma_c: self.sigma_c.0,
            k: self.k.map(|row| row.map(|v| v.0)),
            wale: self.wale,
        }
    }

    /// Kernel with `s` fractional bits for small quantities and `w` for quantities of order
    /// one.
    pub fn new(par: &Params<Dd>, s: u32, w: u32, recip: Recip) -> Result<Self, KernelError> {
        if !(1..=110).contains(&s) || !(1..=62).contains(&w) {
            return Err(KernelError::BadFormat);
        }
        let (nu, r_zeta, c_w) = (
            par.nu.to_f64(),
            par.bulk_ratio.to_f64(),
            par.c_wale.to_f64(),
        );
        if ![nu, r_zeta, c_w].iter().all(|v| v.is_finite() && *v >= 0.0) {
            return Err(KernelError::BadParameter);
        }
        let wale = (c_w != 0.0).then_some(WaleInput {
            c_w,
            nu,
            r_zeta,
            omega2_given: par.omega2.is_some(),
        });
        let unit = |v: Dd| -> Result<V, KernelError> {
            v.scale2(w as i32)
                .round_to_i64()
                .map(V)
                .ok_or(KernelError::ConstantOutOfRange)
        };
        let r = |n: i64, d: i64| Dd::from_ratio(n, d);
        let one = Dd::ONE;
        let half = r(1, 2);
        let inv_w1 = par.nu.mul_int(3) + half;
        let inv_w2 = match par.omega2 {
            Some(w2) => one / w2,
            None => (par.bulk_ratio * par.nu).mul_int(9).half() + half,
        };
        let (w1, w2) = (one / inv_w1, one / inv_w2);
        let lat = Lattice::<Dd>::new();
        let mut k = [[V(0); 9]; 3];
        for (axis, row) in k.iter_mut().enumerate() {
            for (line, v) in row.iter_mut().enumerate() {
                *v = unit(lat.k[axis][line])?;
            }
        }
        Ok(IntKernel {
            s,
            w,
            recip,
            blend: par.sigma != one,
            correction: par.galilean_correction,
            defect: par.fd_defect,
            one: unit(one)?,
            third: unit(r(1, 3))?,
            ninth: unit(r(1, 9))?,
            two_ninths: unit(r(2, 9))?,
            two_thirds: unit(r(2, 3))?,
            four_thirds: unit(r(4, 3))?,
            inv27: unit(r(1, 27))?,
            four_ninths: unit(r(4, 9))?,
            inv36: unit(r(1, 36))?,
            coef: Coef {
                omw1: unit(one - w1)?,
                omw2: unit(one - w2)?,
                t1: unit(inv_w1)?,
                t2: unit(inv_w2)?,
                t1_3: unit(inv_w1 * r(1, 3))?,
                t2_29: unit(inv_w2 * r(2, 9))?,
                hw1: unit(w1.half())?,
                hw2: unit(w2.half())?,
                omhw1: unit(one - w1.half())?,
                omhw2: unit(one - w2.half())?,
            },
            sigma_c: unit(one - par.sigma)?,
            k,
            wale,
        })
    }

    /// Whether the parameters are inside the range of section 9: `nu <= 1/8`, bulk viscosity
    /// `<= 1/8` (that is `1 / omega2 <= 17/16`) and `0 <= sigma <= 1`.
    pub fn parameters_in_range(&self) -> bool {
        let one = i128::from(self.one.0);
        let t1 = i128::from(self.coef.t1.0);
        let t2 = i128::from(self.coef.t2.0);
        let sc = self.sigma_c.0;
        2 * t1 > one && 8 * t1 <= 7 * one && 16 * t2 <= 17 * one && sc >= 0 && sc <= self.one.0
    }

    /// The value `num 2^(s - k)`: a limit of `num 2^-k` in the small format. Formats that
    /// cannot hold it have no limit.
    fn limit(&self, (num, k): (u64, u32)) -> u64 {
        match self.s.checked_sub(k) {
            Some(e) if e <= 62 => num.checked_mul(1u64 << e).unwrap_or(u64::MAX),
            _ => u64::MAX,
        }
    }

    /// The check R2 on the stored velocity `w` (`docs/spec/force.md` 2.4): `|w_a| <= 13/16`.
    pub fn stored_velocity_range(&self, w: &[i64; 3]) -> u8 {
        let lim = self.limit(limits::STORED_VELOCITY);
        if w.iter().any(|v| v.unsigned_abs() > lim) {
            range::VELOCITY
        } else {
            0
        }
    }

    /// The checks R1 and R2 of section 9 on `[drho, u_x, u_y, u_z]`.
    pub fn macro_range(&self, m: &[i64; 4]) -> u8 {
        let mut bits = 0;
        if m[0].unsigned_abs() > self.limit(limits::DENSITY) {
            bits |= range::DENSITY;
        }
        let lim = self.limit(limits::VELOCITY);
        if m[1..].iter().any(|v| v.unsigned_abs() > lim) {
            bits |= range::VELOCITY;
        }
        bits
    }

    /// The largest magnitude a stored value of direction `q` may have (check R5 of section
    /// 9): `1/2` for the rest, `1/2` for the face directions, `1/8` for the edges, `1/32` for
    /// the corners.
    pub fn stored_limit(&self, q: usize) -> u64 {
        let nonzero = C[q].iter().filter(|c| **c != 0).count();
        self.limit(limits::STORED[nonzero])
    }

    /// The check R5 of section 9 on one value about to be stored in direction `q`.
    pub fn stored_range(&self, q: usize, value: i64) -> u8 {
        if value.unsigned_abs() > self.stored_limit(q) {
            range::STORED
        } else {
            0
        }
    }

    /// The coefficients of a cell of a run with the subgrid model (section 8), and the check
    /// R4. A cell outside the range gets the constants.
    fn wale_coef(&self, o: &mut Ops, wale: &WaleInput, grad: &IntGrad) -> (Coef, u8) {
        let nu_eff = wale.nu + wale_nu_t(&grad.u, self.s, wale.c_w);
        let in_range = nu_eff <= 0.125 && (wale.omega2_given || wale.r_zeta * nu_eff <= 0.125);
        if !in_range {
            return (self.coef, range::VISCOSITY);
        }
        let scale = 2f64.powi(self.w as i32);
        // For w = 62 the products with the scale are integers, so the conversion is exact.
        let fix = |v: f64| V((v * scale) as i64);
        let tau1 = 3.0 * nu_eff + 0.5;
        let t1 = fix(tau1);
        let hw1 = fix(0.5 / tau1);
        let omhw1 = self.one - hw1;
        let mut c = Coef {
            omw1: omhw1 - hw1,
            t1,
            t1_3: o.uu(t1, self.third),
            hw1,
            omhw1,
            ..self.coef
        };
        if !wale.omega2_given {
            let tau2 = 4.5 * (wale.r_zeta * nu_eff) + 0.5;
            let t2 = fix(tau2);
            let hw2 = fix(0.5 / tau2);
            let omhw2 = self.one - hw2;
            c.omw2 = omhw2 - hw2;
            c.t2 = t2;
            c.t2_29 = o.uu(t2, self.two_ninths);
            c.hw2 = hw2;
            c.omhw2 = omhw2;
        }
        (c, 0)
    }

    /// One axis of the gradients (section 5.2): `d u_b / d x_axis` for the three components
    /// and `d rho / d x_axis`, from the cell's own `[drho, u_x, u_y, u_z]` and its two
    /// neighbours along the axis.
    pub fn gradient_axis(&self, own: &[i64; 4], minus: &IntNb, plus: &IntNb) -> ([V; 3], V) {
        let third = |v: V| Ops::mul(v, self.third, self.w);
        let c = own.map(V);
        match (minus, plus) {
            (IntNb::Fluid(m), IntNb::Fluid(p)) => (
                [1, 2, 3].map(|k| (V(p[k]) - V(m[k])).half()),
                (V(p[0]) - V(m[0])).half(),
            ),
            (IntNb::Solid(w), IntNb::Fluid(p)) => (
                [0, 1, 2].map(|b| (c[1 + b] - V(w[b])) + third(V(p[1 + b]) - V(w[b]))),
                (V(p[0]) - c[0]).half(),
            ),
            (IntNb::Fluid(m), IntNb::Solid(w)) => (
                [0, 1, 2].map(|b| (V(w[b]) - c[1 + b]) + third(V(w[b]) - V(m[1 + b]))),
                (c[0] - V(m[0])).half(),
            ),
            (IntNb::Solid(wm), IntNb::Solid(wp)) => ([0, 1, 2].map(|b| V(wp[b]) - V(wm[b])), V(0)),
            _ => ([V(0); 3], V(0)),
        }
    }

    /// The value that returns to the sender when direction `q` points into a wall moving
    /// with `wall_u` (section 6): `value - sym(c_q . u_w, rho * 6 w_q)`. `rho` is the
    /// sender's density in the unit format.
    pub fn reflect(&self, value: i64, q: usize, rho: i64, wall_u: &[i64; 3]) -> i64 {
        let mut cu = V(0);
        for a in 0..3 {
            match C[q][a] {
                1 => cu = cu + V(wall_u[a]),
                -1 => cu = cu - V(wall_u[a]),
                _ => {}
            }
        }
        let nonzero = C[q].iter().filter(|c| **c != 0).count();
        let c6 = [V(0), self.four_ninths, self.ninth, self.inv36][nonzero];
        let r6 = Ops::mul(V(rho), c6, self.w);
        // The product is rounded on the magnitude, so that opposite `cu` give opposite terms.
        let magnitude = Ops::mul(V(cu.0.wrapping_abs()), r6, self.w);
        let term = if cu.0 < 0 { -magnitude } else { magnitude };
        (V(value) - term).0
    }

    /// Fractional bits of the small format.
    pub fn small_bits(&self) -> u32 {
        self.s
    }

    /// Fractional bits of the unit format.
    pub fn unit_bits(&self) -> u32 {
        self.w
    }

    /// Whether a step with this kernel needs the gradients (`has_grad` of the spec): with
    /// blending or with the subgrid model.
    pub fn needs_gradients(&self) -> bool {
        self.blend || self.wale.is_some()
    }

    /// Whether a wall velocity is inside the range of section 9: `|u_w| <= 1/4`.
    pub fn wall_velocity_in_range(&self, wall_u: &[i64; 3]) -> bool {
        wall_u
            .iter()
            .all(|v| v.unsigned_abs() <= self.limit(limits::WALL))
    }

    /// Whether a body-force acceleration is inside the range of section 9: `|a| <= 1/64`.
    pub fn accel_in_range(&self, accel: &[i64; 3]) -> bool {
        accel
            .iter()
            .all(|v| v.unsigned_abs() <= self.limit(limits::ACCEL))
    }

    /// The integer `rho K` that one collision adds to the momentum of a cell with the
    /// density deviation `drho`, `K` the kick (section 5.1, `docs/spec/force.md` 2.4). A zero
    /// component stays zero without a product.
    pub fn force_momentum(&self, drho: i64, kick: &[i64; 3]) -> [i64; 3] {
        let rho = self.one + self.to_unit(V(drho));
        kick.map(|k| if k == 0 { 0 } else { Ops::mul(V(k), rho, self.w).0 })
    }

    fn ops(&self) -> Ops {
        Ops {
            s: self.s,
            w: self.w,
            n: OpCount::default(),
        }
    }

    /// A small value in the unit format.
    fn to_unit(&self, v: V) -> V {
        if self.w >= self.s {
            let shift = self.w - self.s;
            let r = v.0 << shift;
            if CHECKED && r >> shift != v.0 {
                raise_overflow();
            }
            V(r)
        } else {
            let shift = self.s - self.w;
            V((v.0 + (1i64 << (shift - 1))) >> shift)
        }
    }

    /// `rho` and `1 / rho` in the unit format from the density deviation in the small format.
    fn density(&self, ops: &mut Ops, drho: V) -> (V, V) {
        let d = self.to_unit(drho);
        let rho = self.one + d;
        let inv = match self.recip {
            Recip::Divide => {
                ops.n.div += 1;
                if rho.0 <= 0 {
                    raise_overflow();
                    return (rho, self.one);
                }
                let q = div_round(1i128 << (2 * self.w), i128::from(rho.0));
                if CHECKED && q != i128::from(q as i64) {
                    raise_overflow();
                }
                V(q as i64)
            }
            Recip::Series => {
                let mut x = self.one - d;
                let mut p = ops.uu(d, d);
                x = x + ops.uu(x, p);
                for _ in 0..SERIES_FACTORS - 2 {
                    p = ops.uu(p, p);
                    x = x + ops.uu(x, p);
                }
                x
            }
        };
        (rho, inv)
    }

    /// Zeroth and first raw moments: exact integer sums.
    fn mass_and_momentum(df: &[i64; Q]) -> (V, [V; 3]) {
        let mut m0 = V(0);
        let mut j = [V(0); 3];
        for (q, &raw) in df.iter().enumerate() {
            let v = V(raw);
            m0 = m0 + v;
            for (a, ja) in j.iter_mut().enumerate() {
                match C[q][a] {
                    1 => *ja = *ja + v,
                    -1 => *ja = *ja - v,
                    _ => {}
                }
            }
        }
        (m0, j)
    }

    /// `[drho, u_x, u_y, u_z]` in the small format without body force.
    pub fn macros(&self, df: &[i64; Q]) -> [i64; 4] {
        self.macros_with(df, &[0; 3])
    }

    /// `[drho, u_x, u_y, u_z]` in the small format for the kick `kick` of the body force
    /// (small format, [`kick_of`] for a uniform force): `u = w + K` with `w = j / rho`, the
    /// arithmetic of [`Self::collide_cell`] (section 4, `docs/spec/force.md` 2.4).
    pub fn macros_with(&self, df: &[i64; Q], kick: &[i64; 3]) -> [i64; 4] {
        let mut ops = self.ops();
        let (m0, j) = Self::mass_and_momentum(df);
        let (_, inv_rho) = self.density(&mut ops, m0);
        [
            m0.0,
            (ops.su(j[0], inv_rho) + V(kick[0])).0,
            (ops.su(j[1], inv_rho) + V(kick[1])).0,
            (ops.su(j[2], inv_rho) + V(kick[2])).0,
        ]
    }

    /// One collision without body force. Returns the post-collision deviations and the
    /// number of multiplications and divisions used; the range checks are not reported.
    pub fn collide(&self, df: &[i64; Q], grad: Option<&IntGrad>) -> ([i64; Q], OpCount) {
        let out = self.collide_cell(df, grad, &[0; 3]);
        (out.f, out.ops)
    }

    /// One collision of the stored deviations `df` (small format) with the gradients `grad`
    /// (`None` when `has_grad` is false) and the kick `kick` of the body force (small format,
    /// [`kick_of`] for a uniform force): section 5 with `docs/spec/force.md` 2.2, the force
    /// enters only as the shift from `w = j / rho` to `u = w + K`.
    pub fn collide_cell(
        &self,
        df: &[i64; Q],
        grad: Option<&IntGrad>,
        kick: &[i64; 3],
    ) -> Collided {
        let o = &mut self.ops();

        // 4.1, 5.1 moments before collision: integer sums, exact
        let (m0, j) = Self::mass_and_momentum(df);
        const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
        let mut p2 = [V(0); 6];
        for (q, &raw) in df.iter().enumerate() {
            let v = V(raw);
            for (slot, &(a, b)) in p2.iter_mut().zip(&PAIRS) {
                match C[q][a] * C[q][b] {
                    1 => *slot = *slot + v,
                    -1 => *slot = *slot - v,
                    _ => {}
                }
            }
        }
        let (rho, inv_rho) = self.density(o, m0);
        let w = [
            o.su(j[0], inv_rho),
            o.su(j[1], inv_rho),
            o.su(j[2], inv_rho),
        ];
        let u = [0, 1, 2].map(|a| w[a] + V(kick[a]));
        let mut range = self.macro_range(&[m0.0, u[0].0, u[1].0, u[2].0])
            | self.stored_velocity_range(&w.map(|v| v.0));
        // rho u for the defect terms of 5.4, which stay about u; rho w and the central second
        // moments about the stored velocity, P - w_a j_b - w_b (j_a - rho w_a)
        // (`docs/spec/force.md` 2.2). Without a force w = u, the bits of before.
        let ru = [o.su(u[0], rho), o.su(u[1], rho), o.su(u[2], rho)];
        let rw = [o.su(w[0], rho), o.su(w[1], rho), o.su(w[2], rho)];
        let mut n = [V(0); 6];
        for (i, &(a, b)) in PAIRS.iter().enumerate() {
            n[i] = if a == b {
                p2[i] - o.ss(w[a], j[a].x2() - rw[a])
            } else {
                p2[i] - o.ss(w[a], j[b]) - o.ss(w[b], j[a] - rw[a])
            };
        }

        // 4.1 non-equilibrium part
        let dr3 = o.su(m0, self.third);
        let [mut nxx, mut nyy, mut nzz, mut nxy, mut nxz, mut nyz] = n;
        nxx = nxx - dr3;
        nyy = nyy - dr3;
        nzz = nzz - dr3;
        let stress_limit = self.limit(limits::STRESS);
        if [nxx, nyy, nzz, nxy, nxz, nyz]
            .iter()
            .any(|v| v.0.unsigned_abs() > stress_limit)
        {
            range |= range::STRESS;
        }
        let u2 = [o.ss(u[0], u[0]), o.ss(u[1], u[1]), o.ss(u[2], u[2])];

        // 5.3 coefficients of the relaxation rates
        let k = match (&self.wale, grad) {
            (Some(wale), Some(grad)) => {
                let (k, bit) = self.wale_coef(o, wale, grad);
                range |= bit;
                k
            }
            _ => self.coef,
        };

        // 5.4 finite-difference stress and blending
        if let (true, Some(grad)) = (self.blend, grad) {
            let g = &grad.u;
            let tr = g[0][0] + g[1][1] + g[2][2];
            let cs = -o.uu(rho, k.t1_3); // -rho / (3 omega1)
            let cd = cs.x2();
            let cb_coef = o.uu(rho, k.t2_29);
            let cb = -o.su(tr, cb_coef); // -(2 rho / (9 omega2)) trG
            let tr3 = o.su(tr, self.third);
            let fxy = o.su(g[0][1] + g[1][0], cs);
            let fxz = o.su(g[0][2] + g[2][0], cs);
            let fyz = o.su(g[1][2] + g[2][1], cs);
            let mut fd = [
                o.su(g[0][0] - tr3, cd) + cb,
                o.su(g[1][1] - tr3, cd) + cb,
                o.su(g[2][2] - tr3, cd) + cb,
            ];
            if self.correction && self.defect {
                let mut r = [V(0); 3];
                for a in 0..3 {
                    // (3 rho / 2) u_a^2 G[a][a]
                    let ru2 = o.ss(u[a], ru[a]);
                    fd[a] = fd[a] + o.ss(ru2, g[a][a]).x3().half();
                    // R_a = u_a^3 grho[a]
                    let u3 = o.ss(u2[a], u[a]);
                    r[a] = o.ss(u3, grad.rho[a]);
                }
                let rm = o.su(r[0] + r[1] + r[2], self.third);
                let rm2 = o.su(rm, k.t2);
                for a in 0..3 {
                    fd[a] = fd[a] + o.su(r[a] - rm, k.t1) + rm2;
                }
            }
            // sigma N + (1 - sigma) N_FD = N + (1 - sigma) (N_FD - N)
            let t = self.sigma_c;
            nxx = nxx + o.su(fd[0] - nxx, t);
            nyy = nyy + o.su(fd[1] - nyy, t);
            nzz = nzz + o.su(fd[2] - nzz, t);
            nxy = nxy + o.su(fxy - nxy, t);
            nxz = nxz + o.su(fxz - nxz, t);
            nyz = nyz + o.su(fyz - nyz, t);
            // R3 again on the blended values, which the products of 5.6 take
            if [nxx, nyy, nzz, nxy, nxz, nyz]
                .iter()
                .any(|v| v.0.unsigned_abs() > stress_limit)
            {
                range |= range::STRESS;
            }
        }

        // 5.5 relaxation and Galilean correction
        let a = nxx - nyy;
        let b = nxx - nzz;
        let t = nxx + nyy + nzz;
        let mut a_star = o.su(a, k.omw1);
        let mut b_star = o.su(b, k.omw1);
        let mut t_star = o.su(t, k.omw2);
        if self.correction {
            let h1 = o.uu(k.hw1, inv_rho); // omega1 / (2 rho)
            let h2 = o.uu(k.hw2, inv_rho);
            let dx = -o.su(a + b, h1) - o.su(t, h2);
            let dy = dx + o.su(a, h1).x3();
            let dz = dx + o.su(b, h1).x3();
            let g1 = o.uu(rho, k.omhw1); // rho (1 - omega1 / 2)
            let g2 = o.uu(rho, k.omhw2);
            let (ex, ey, ez) = (o.ss(u2[0], dx), o.ss(u2[1], dy), o.ss(u2[2], dz));
            a_star = a_star - o.su(ex - ey, g1).x3();
            b_star = b_star - o.su(ex - ez, g1).x3();
            t_star = t_star - o.su(ex + ey + ez, g2).x3();
        }

        // post-collision second moments
        let a = o.su(a_star + b_star + t_star, self.third) + dr3;
        let b = o.su(t_star - a_star.x2() + b_star, self.third) + dr3;
        let c = o.su(t_star + a_star - b_star.x2(), self.third) + dr3;
        let p = o.su(nxy, k.omw1);
        let q = o.su(nxz, k.omw1);
        let r = o.su(nyz, k.omw1);

        // 5.1 rho K with K = u - w, what the collision adds to the momentum. A zero component
        // skips its product; the product of zero is zero.
        let ra = [0, 1, 2].map(|i| {
            let ka = u[i] - w[i];
            if ka.0 == 0 { V(0) } else { o.su(ka, rho) }
        });
        let momentum = [j[0] + ra[0], j[1] + ra[1], j[2] + ra[2]];

        // 5.6 post-collision moments of every order. The first central moments are zero
        // (`docs/spec/force.md` 2.2).
        let mut m = [V(0); Q];
        m[mi(0, 0, 0)] = m0;
        m[mi(2, 0, 0)] = a;
        m[mi(0, 2, 0)] = b;
        m[mi(0, 0, 2)] = c;
        m[mi(1, 1, 0)] = p;
        m[mi(1, 0, 1)] = q;
        m[mi(0, 1, 1)] = r;
        let dr9 = o.su(m0, self.ninth);
        let (ab, ac, bc) = (o.ss(a, b), o.ss(a, c), o.ss(b, c));
        let (pp, qq, rr) = (o.ss(p, p), o.ss(q, q), o.ss(r, r));
        let (pq, pr, qr) = (o.ss(p, q), o.ss(p, r), o.ss(q, r));
        let third = self.third;
        let a2 = {
            let v = ab + pp.x2() + o.su(a + b, third) - dr9;
            o.su(v, inv_rho)
        };
        let b2 = {
            let v = ac + qq.x2() + o.su(a + c, third) - dr9;
            o.su(v, inv_rho)
        };
        let c2 = {
            let v = bc + rr.x2() + o.su(b + c, third) - dr9;
            o.su(v, inv_rho)
        };
        let d1 = {
            let v = o.ss(a, r) + o.su(r, third) + pq.x2();
            o.su(v, inv_rho)
        };
        let d2 = {
            let v = o.ss(b, q) + o.su(q, third) + pr.x2();
            o.su(v, inv_rho)
        };
        let d3 = {
            let v = o.ss(c, p) + o.su(p, third) + qr.x2();
            o.su(v, inv_rho)
        };
        m[mi(2, 2, 0)] = a2;
        m[mi(2, 0, 2)] = b2;
        m[mi(0, 2, 2)] = c2;
        m[mi(2, 1, 1)] = d1;
        m[mi(1, 2, 1)] = d2;
        m[mi(1, 1, 2)] = d3;
        let t1 = {
            let v = o.ss(a, c2)
                + o.ss(b, b2)
                + o.ss(c, a2)
                + o.su(a + b + c, self.ninth)
                + o.su(a2 + b2 + c2, third)
                + (o.ss(r, d1) + o.ss(q, d2) + o.ss(p, d3)).x4();
            o.su(v, inv_rho)
        };
        let inv_rho2 = o.uu(inv_rho, inv_rho);
        let t2 = {
            let v = o.ss(pq, r).x4().x4()
                + (o.ss(qq, b) + o.ss(rr, a) + o.ss(pp, c)).x4()
                + o.su(pp + qq + rr, self.four_thirds)
                + o.ss(ab, c).x2()
                + o.su(ab + bc + ac, self.two_thirds)
                + o.su(a + b + c, self.two_ninths);
            o.su(v, inv_rho2)
        };
        let t3 = {
            let sq = o.ss(m0, m0);
            let v = o.su(m0 - sq, self.inv27);
            o.su(v, inv_rho2)
        };
        m[mi(2, 2, 2)] = t1 - t2 + t3;

        // 5.7 inverse transform. `diff` is f+ - f- of a line; on the closing line of each
        // axis it is not computed but set, so that the three momentum sums are exact.
        let mut f = m;
        for axis in 0..3 {
            let ua = u[axis];
            let mut diff_sum = V(0);
            // The line whose difference closes the momentum of this axis comes last.
            let (order, closing): (&[usize; 9], usize) = match axis {
                0 => (&[1, 2, 3, 4, 5, 6, 7, 8, 0], 1),
                1 => (&[0, 2, 3, 4, 5, 6, 7, 8, 1], 3),
                _ => (&[0, 1, 2, 3, 5, 6, 7, 8, 4], 9),
            };
            // The lines below `closing` are those with index zero in the axes not yet
            // transformed: their differences add up to the momentum of this axis.
            for &line in order {
                let [i0, i1, i2] = LINES[axis][line];
                let (l0, l1, l2) = (f[i0], f[i1], f[i2]);
                let k = self.k[axis][line];
                // (m0 + K) u
                let e = if k.0 == 0 {
                    o.ss(l0, ua)
                } else {
                    o.ss(l0, ua) + o.su(ua, k)
                };
                let sum = o.ss(e, ua) + o.ss(ua.x2(), l1) + l2;
                let mut diff = e + l1;
                if line == order[8] {
                    diff = momentum[axis] - diff_sum;
                } else if line < closing {
                    diff_sum = diff_sum + diff;
                }
                let fp = (sum + diff).half();
                let fm = fp - diff;
                f[i0] = fm;
                f[i1] = l0 - fp - fm;
                f[i2] = fp;
            }
        }
        let f = f.map(|v| v.0);
        for (q, &v) in f.iter().enumerate() {
            range |= self.stored_range(q, v);
        }
        Collided {
            f,
            rho: rho.0,
            range,
            ops: o.n,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lbm_ref::fx::take_overflow;
    use lbm_ref::{CellForce, Gradients, Neighbor, collide, gradient_row};

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        /// Uniform in [-1, 1) on a 2^-31 grid.
        fn uniform(&mut self) -> f64 {
            ((self.next() >> 32) as i64 - (1 << 31)) as f64 / (1u64 << 31) as f64
        }
    }

    fn params(sigma: (i64, i64)) -> Params<Dd> {
        Params {
            nu: Dd::from_ratio(1, 1024),
            bulk_ratio: Dd::from_ratio(5, 8),
            omega2: None,
            sigma: Dd::from_ratio(sigma.0, sigma.1),
            c_wale: Dd::ZERO,
            galilean_correction: true,
            fd_defect: true,
            momentum_closure: false,
            rest_from_sum: false,
            post_correction: true,
        }
    }

    /// A value of size `scale` on a 2^-40 grid, so that it is exact for s >= 40.
    fn on_grid(rng: &mut Rng, scale: f64) -> f64 {
        (scale * rng.uniform() * (1u64 << 40) as f64).round() / (1u64 << 40) as f64
    }

    /// Random state near a Mach 0.1 flow with its gradients, on a 2^-40 grid.
    fn random_case(rng: &mut Rng) -> ([f64; Q], Gradients<f64>) {
        let lat = Lattice::<f64>::new();
        let u = [
            0.05 * rng.uniform(),
            0.05 * rng.uniform(),
            0.05 * rng.uniform(),
        ];
        let mut df = lbm_ref::equilibrium(&lat, 1.0 + 0.01 * rng.uniform(), &u);
        for (q, v) in df.iter_mut().enumerate() {
            *v += 1e-3 * lbm_core::W[q] * rng.uniform();
            *v = (*v * (1u64 << 40) as f64).round() / (1u64 << 40) as f64;
        }
        let mut g = Gradients::<f64>::zero();
        for a in 0..3 {
            for v in g.u[a].iter_mut() {
                *v = on_grid(rng, 1e-3);
            }
            g.rho[a] = on_grid(rng, 1e-3);
        }
        (df, g)
    }

    fn to_int(v: f64, s: u32) -> i64 {
        Dd::from_f64(v).scale2(s as i32).round_to_i64().unwrap()
    }

    fn int_grad(g: &Gradients<f64>, s: u32) -> IntGrad {
        IntGrad {
            u: g.u.map(|row| row.map(|v| V(to_int(v, s)))),
            rho: g.rho.map(|v| V(to_int(v, s))),
        }
    }

    /// Largest and root-mean-square error of the post-collision values in units of 2^-s.
    /// With `force` the cases have a body force, with `c_wale` the subgrid model.
    fn error_in_ulp(
        s: u32,
        w: u32,
        recip: Recip,
        sigma: (i64, i64),
        force: bool,
        c_wale: f64,
    ) -> (f64, f64, OpCount) {
        const CASES: usize = 200;
        let par = Params {
            c_wale: Dd::from_f64(c_wale),
            ..params(sigma)
        };
        let kernel = IntKernel::new(&par, s, w, recip).unwrap();
        let lat = Lattice::<Dd>::new();
        let mut rng = Rng(11);
        let mut worst = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut count = OpCount::default();
        for _ in 0..CASES {
            let (df, g) = random_case(&mut rng);
            let (prev, now) = if force {
                (
                    [0, 1, 2].map(|_| on_grid(&mut rng, 1e-4)),
                    [0, 1, 2].map(|_| on_grid(&mut rng, 1e-4)),
                )
            } else {
                ([0.0; 3], [0.0; 3])
            };
            let di = df.map(|v| to_int(v, s));
            let ki = kick_of(&prev.map(|v| to_int(v, s)), &now.map(|v| to_int(v, s)));
            let out = kernel.collide_cell(&di, Some(&int_grad(&g, s)), &ki);
            count = out.ops;
            assert_eq!(out.range, 0);
            let gd = Gradients {
                u: g.u.map(|row| row.map(Dd::from_f64)),
                rho: g.rho.map(Dd::from_f64),
            };
            let want = collide(
                &lat,
                &df.map(Dd::from_f64),
                Some(&gd),
                &CellForce::uniform(prev.map(Dd::from_f64), now.map(Dd::from_f64)),
                &par,
            )
            .f;
            for q in 0..Q {
                let got = Dd::from_i64(out.f[q]).scale2(-(s as i32));
                let e = (got - want[q]).scale2(s as i32).to_f64();
                worst = worst.max(e.abs());
                sum_sq += e * e;
            }
            // The mass is conserved and the momentum changes by the integer rho K, to the
            // last bit.
            let (m_in, j_in) = IntKernel::mass_and_momentum(&di);
            let (m_out, j_out) = IntKernel::mass_and_momentum(&out.f);
            let ra = ki.map(|a| if a == 0 { V(0) } else { Ops::mul(V(a), V(out.rho), w) });
            assert_eq!(m_in, m_out);
            assert_eq!([0, 1, 2].map(|a| j_in[a] + ra[a]), j_out);
        }
        assert!(!take_overflow(), "overflow at s={s} w={w}");
        (worst, (sum_sq / (CASES * Q) as f64).sqrt(), count)
    }

    #[test]
    fn integer_kernel_matches_the_reference_operator() {
        for (s, w, recip, sigma, force, c_wale) in [
            (48, 60, Recip::Divide, (63, 64), false, 0.0),
            (56, 60, Recip::Divide, (63, 64), false, 0.0),
            (60, 60, Recip::Divide, (63, 64), false, 0.0),
            (62, 61, Recip::Divide, (63, 64), false, 0.0),
            (62, 62, Recip::Divide, (63, 64), false, 0.0),
            (63, 62, Recip::Divide, (63, 64), false, 0.0),
            (65, 62, Recip::Divide, (63, 64), false, 0.0),
            (60, 60, Recip::Series, (63, 64), false, 0.0),
            (60, 60, Recip::Divide, (1, 1), false, 0.0),
            (60, 60, Recip::Series, (63, 64), true, 0.0),
            (60, 60, Recip::Series, (1, 1), true, 0.0),
            (60, 60, Recip::Series, (63, 64), false, 0.325),
            (60, 60, Recip::Series, (63, 64), true, 0.325),
            (60, 60, Recip::Series, (1, 1), true, 0.325),
            (56, 60, Recip::Series, (15, 16), true, 0.325),
        ] {
            let (ulp, rms, n) = error_in_ulp(s, w, recip, sigma, force, c_wale);
            println!(
                "integer kernel s={s} w={w} {recip:?} sigma={}/{} force={force} C_w={c_wale}: \
                 |f* - reference| max {ulp:.2}, rms {rms:.2} ulp of 2^-{s} (tolerance: max 32), \
                 {} multiplications, {} divisions; mass and momentum exact",
                sigma.0, sigma.1, n.mul, n.div
            );
            assert!(ulp < 32.0, "s={s} w={w}: {ulp} ulp");
        }
    }

    #[test]
    fn halving_rounds_to_nearest() {
        assert_eq!(
            [1, 3, 5, 7, -1, -3, -5].map(|v| V(v).half().0),
            [0, 2, 2, 4, 0, -2, -2]
        );
        assert_eq!(V(6).half(), V(3));
        assert_eq!(V(-6).half(), V(-3));
    }

    #[test]
    fn conversions_round_to_nearest_even() {
        assert_eq!(to_fix(0.25, 62), Some(1 << 60));
        assert_eq!(to_fix(-1.5, 2), Some(-6));
        assert_eq!(
            [0.5, 1.5, 2.5, -0.5, -1.5].map(|v| to_fix(v, 0)),
            [Some(0), Some(2), Some(2), Some(0), Some(-2)]
        );
        assert_eq!(to_fix(2.0, 62), None);
        assert_eq!(to_fix(-2.0, 62), None);
        assert_eq!(to_fix(f64::NAN, 62), None);
        assert_eq!(to_f64(3 << 60, 62), 0.75);
        // 62 bits do not fit fp64: the conversion rounds to 53
        assert_eq!(to_f64((1 << 61) + 1, 62), 0.5);
    }

    /// Worst case, to first order, of the rounding in the series of section 4.2 against the
    /// correctly rounded quotient, in ulp: every product rounds by at most 1/2 ulp, an error
    /// in `p` grows by `2 p` when `p` is squared, an error in `x` by `1 + p` in each later
    /// factor, and the quotient itself is 1/2 ulp from the exact value.
    fn series_rounding_bound(d: f64) -> f64 {
        let mut x = 1.0 - d;
        let mut p = d * d;
        let mut ep = 0.5;
        let mut ex = x * ep + 0.5;
        x += x * p;
        for _ in 0..SERIES_FACTORS - 2 {
            ep = 2.0 * p * ep + 0.5;
            p *= p;
            ex = ex * (1.0 + p) + x * ep + 0.5;
            x += x * p;
        }
        ex + 0.5
    }

    #[test]
    fn series_reciprocal_matches_division() {
        let par = params((63, 64));
        let a = IntKernel::new(&par, SMALL_BITS, UNIT_BITS, Recip::Divide).unwrap();
        let b = IntKernel::new(&par, SMALL_BITS, UNIT_BITS, Recip::Series).unwrap();
        println!("1/rho, series of {SERIES_FACTORS} factors - division, in ulp of 2^-{SMALL_BITS}:");
        for limit in [1.0 / 64.0, 1.0 / 16.0, 1.0 / 8.0, 0.25, 0.5, 0.625] {
            let mut worst = 0i64;
            let mut bound = 0f64;
            for i in -2000..=2000 {
                let value = limit * f64::from(i) / 2000.0;
                let drho = V(to_int(value, SMALL_BITS));
                let (_, x) = a.density(&mut a.ops(), drho);
                let (_, y) = b.density(&mut b.ops(), drho);
                worst = worst.max((x.0 - y.0).abs());
                bound = bound.max(series_rounding_bound(value));
            }
            let tolerance = bound.floor() as i64;
            println!("  |drho| <= {limit:<8}: {worst} (tolerance {tolerance}, the rounding bound)");
            assert!(worst <= tolerance);
        }
        assert!(!take_overflow());
    }

    /// Deviations for which the kernel finds the density deviation `drho`, the velocity `u`
    /// under the acceleration `accel`, and the non-equilibrium second moments `n` (xx, yy,
    /// zz, xy, xz, yz): second-order Hermite expansion.
    fn state_with_moments(drho: f64, u: [f64; 3], n: [f64; 6], kick: [f64; 3]) -> [f64; Q] {
        // the stored velocity w = u - K, and N about it (`docs/spec/force.md` 2.2)
        let rho = 1.0 + drho;
        let w = [0, 1, 2].map(|a| u[a] - kick[a]);
        let j = [0, 1, 2].map(|a| rho * w[a]);
        let idx = [[0, 3, 4], [3, 1, 5], [4, 5, 2]];
        let mut pi = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                pi[a][b] = n[idx[a][b]] + w[a] * j[b] + w[b] * j[a] - rho * w[a] * w[b];
            }
        }
        std::array::from_fn(|q| {
            let c = lbm_core::C[q].map(f64::from);
            let cj: f64 = (0..3).map(|a| c[a] * j[a]).sum();
            let mut h = 0.0;
            for a in 0..3 {
                for b in 0..3 {
                    let delta = if a == b { 1.0 / 3.0 } else { 0.0 };
                    h += (c[a] * c[b] - delta) * pi[a][b];
                }
            }
            lbm_core::W[q] * (drho + 3.0 * cj + 4.5 * h)
        })
    }

    /// The largest velocity gradient R2 and the wall velocity limit allow (section 9): next to
    /// a wall `(u - u_w) + (u_p - u_w) / 3` with `|u| <= 3/4`, `|u_w| <= 1/4`.
    const GRADIENT_BOUND: f64 = 4.0 / 3.0;

    /// One setup of the operating-range test.
    struct RangeSetup {
        name: &'static str,
        nu: f64,
        r_zeta: f64,
        omega2: Option<f64>,
        sigma: (i64, i64),
        c_wale: f64,
    }

    impl RangeSetup {
        fn kernel(&self) -> IntKernel {
            let par = Params {
                nu: Dd::from_f64(self.nu),
                bulk_ratio: Dd::from_f64(self.r_zeta),
                omega2: self.omega2.map(Dd::from_f64),
                c_wale: Dd::from_f64(self.c_wale),
                ..params(self.sigma)
            };
            IntKernel::new(&par, SMALL_BITS, UNIT_BITS, Recip::Series).unwrap()
        }
    }

    /// What [`probe_range`] counted.
    struct Probe {
        /// States that passed R1 to R4.
        passed: usize,
        /// States that passed R1 to R4 and overflowed somewhere.
        overflowed: usize,
        /// States that passed R1 to R4 and failed R5.
        stored: usize,
        /// States that overflowed, whatever the checks said.
        wrapped: usize,
        /// States that overflowed without any check reporting.
        silent: usize,
        /// Of `silent`, the states whose gradients stay within the bounds that R1, R2 and the
        /// wall velocity limit give them (|G| <= 4/3, |g_rho| <= 5/8, section 9).
        silent_bounded_gradients: usize,
        /// States not drawn because a value of them is outside the normative format.
        unrepresentable: usize,
    }

    /// Collides `cases` states drawn from the operating range of section 9 scaled by
    /// `stretch` in density, velocity, stress and kick of the body force (1 is the range
    /// itself; the kick has the limit of the acceleration).
    fn probe_range(setup: &RangeSetup, stretch: [f64; 4], cases: usize) -> Probe {
        let kernel = setup.kernel();
        // just inside the limits, so that rounding does not push a corner state out
        let inside = 1.0 - 1.0 / 1024.0;
        let [sd, su, sn, sa] = stretch.map(|v| v * inside);
        let mut rng = Rng(5);
        let mut probe = Probe {
            passed: 0,
            overflowed: 0,
            stored: 0,
            wrapped: 0,
            silent: 0,
            silent_bounded_gradients: 0,
            unrepresentable: 0,
        };
        // a stretched range can ask for values outside the format, which no stored integer holds
        let fits = |v: f64| Dd::from_f64(v).scale2(SMALL_BITS as i32).round_to_i64();
        let real = |(num, k): (u64, u32)| num as f64 * 2f64.powi(-(k as i32));
        let (lim_d, lim_u, lim_n, lim_a) = (
            real(limits::DENSITY),
            real(limits::VELOCITY),
            real(limits::STRESS),
            real(limits::ACCEL),
        );
        // the gradients that R1, R2 and the wall velocity allow (section 9)
        let (lim_gu, lim_grho) = (GRADIENT_BOUND, real(limits::DENSITY));
        for case in 0..cases {
            // one state in three sits on a corner of the range; one in three has small
            // gradients, as a resolved flow has
            let mut pick = |m: f64| {
                let v = rng.uniform();
                if case % 3 == 0 { m * v.signum() } else { m * v }
            };
            let drho = pick(lim_d * sd);
            let u = [pick(lim_u * su), pick(lim_u * su), pick(lim_u * su)];
            let n = [0; 6].map(|_| pick(lim_n * sn));
            let kick = [0; 3].map(|_| pick(lim_a * sa));
            let g_scale = if case % 3 == 2 { 1.0 / 64.0 } else { 1.0 };
            // drawn in the order u[a][0..3], rho[a] for each axis a
            let mut gu = [0.0; 9];
            let mut grho = [0.0; 3];
            for a in 0..3 {
                for b in 0..3 {
                    gu[3 * a + b] = pick(lim_gu * su * g_scale);
                }
                grho[a] = pick(lim_grho * sd * g_scale);
            }
            let (Some(kick), Some(gu), Some(grho)) = (
                kick.map(fits).into_iter().collect::<Option<Vec<_>>>(),
                gu.map(fits).into_iter().collect::<Option<Vec<_>>>(),
                grho.map(fits).into_iter().collect::<Option<Vec<_>>>(),
            ) else {
                probe.unrepresentable += 1;
                continue;
            };
            let kick = [kick[0], kick[1], kick[2]];
            let Some(df) = state_with_moments(drho, u, n, kick.map(|a| to_f64(a, SMALL_BITS)))
                .map(fits)
                .into_iter()
                .collect::<Option<Vec<_>>>()
            else {
                probe.unrepresentable += 1;
                continue;
            };
            let df: [i64; Q] = std::array::from_fn(|q| df[q]);
            let mut gi = IntGrad::default();
            for a in 0..3 {
                for (b, v) in gi.u[a].iter_mut().enumerate() {
                    *v = V(gu[3 * a + b]);
                }
                gi.rho[a] = V(grho[a]);
            }
            take_overflow();
            let out = kernel.collide_cell(&df, Some(&gi), &kick);
            let wrapped = take_overflow();
            probe.wrapped += usize::from(wrapped);
            probe.silent += usize::from(wrapped && out.range == 0);
            let bounded = gu
                .iter()
                .all(|g| 3 * u128::from(g.unsigned_abs()) <= 4 << SMALL_BITS)
                && grho
                    .iter()
                    .all(|g| g.unsigned_abs() <= 1 << (SMALL_BITS - 1));
            probe.silent_bounded_gradients += usize::from(wrapped && out.range == 0 && bounded);
            if out.range & !range::STORED == 0 {
                probe.passed += 1;
                probe.overflowed += usize::from(wrapped);
                probe.stored += usize::from(out.range != 0);
            }
        }
        probe
    }

    #[test]
    fn nothing_overflows_inside_the_operating_range() {
        if !CHECKED {
            println!("built without overflow checks: nothing to test");
            return;
        }
        let setups = [
            RangeSetup {
                name: "nu 1e-5, sigma 0",
                nu: 1e-5,
                r_zeta: 0.625,
                omega2: None,
                sigma: (0, 1),
                c_wale: 0.0,
            },
            RangeSetup {
                name: "nu 1e-5, sigma 63/64",
                nu: 1e-5,
                r_zeta: 0.625,
                omega2: None,
                sigma: (63, 64),
                c_wale: 0.0,
            },
            RangeSetup {
                name: "nu 1e-5, sigma 1",
                nu: 1e-5,
                r_zeta: 0.625,
                omega2: None,
                sigma: (1, 1),
                c_wale: 0.0,
            },
            RangeSetup {
                name: "nu 1/8, zeta 1/8, sigma 0",
                nu: 0.125,
                r_zeta: 1.0,
                omega2: None,
                sigma: (0, 1),
                c_wale: 0.0,
            },
            RangeSetup {
                name: "nu 1/8, zeta 1/8, sigma 63/64",
                nu: 0.125,
                r_zeta: 1.0,
                omega2: None,
                sigma: (63, 64),
                c_wale: 0.0,
            },
            RangeSetup {
                name: "nu 1/8, omega2 0.95, sigma 1/2",
                nu: 0.125,
                r_zeta: 0.0,
                omega2: Some(0.95),
                sigma: (1, 2),
                c_wale: 0.0,
            },
            RangeSetup {
                name: "nu 1e-5, WALE, sigma 63/64",
                nu: 1e-5,
                r_zeta: 0.625,
                omega2: None,
                sigma: (63, 64),
                c_wale: 0.325,
            },
            RangeSetup {
                name: "nu 1e-3, WALE, sigma 0",
                nu: 1e-3,
                r_zeta: 1.0,
                omega2: None,
                sigma: (0, 1),
                c_wale: 0.325,
            },
        ];
        let cases = 300_000;
        println!(
            "states inside the operating range (|drho| <= 5/8, |u| <= 3/4, |N| <= 1/4, \
             |gradient| <= 4/3, |a| <= 1/64), {cases} per setup:"
        );
        for setup in &setups {
            assert!(
                setup.kernel().parameters_in_range(),
                "{}: parameters out of range",
                setup.name
            );
            let probe = probe_range(setup, [1.0; 4], cases);
            println!(
                "  {:<32} {:>6} passed R1 to R4, {} of them overflowed (must be 0), {} failed R5",
                setup.name, probe.passed, probe.overflowed, probe.stored
            );
            assert_eq!(probe.overflowed, 0, "{}", setup.name);
            assert_eq!(probe.unrepresentable, 0, "{}", setup.name);
            assert!(
                probe.passed > cases / 4,
                "{}: too few states inside",
                setup.name
            );
        }
    }

    /// How far outside the range the first overflow appears, and whether the checks see it:
    /// informative. Run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn margin_of_the_operating_range() {
        let setups = [
            RangeSetup {
                name: "nu 1e-5, sigma 63/64",
                nu: 1e-5,
                r_zeta: 0.625,
                omega2: None,
                sigma: (63, 64),
                c_wale: 0.0,
            },
            RangeSetup {
                name: "nu 1/8, zeta 1/8, sigma 0",
                nu: 0.125,
                r_zeta: 1.0,
                omega2: None,
                sigma: (0, 1),
                c_wale: 0.0,
            },
        ];
        let cases = 100_000;
        for setup in &setups {
            println!(
                "{}: states that overflow / overflow unseen by R1 to R5 / unseen with |G| <= 4/3 \
                 and |g_rho| <= 5/8, of {cases} (in brackets: states left out because a value \
                 of them is outside the format)",
                setup.name
            );
            for (what, i) in [("drho", 0), ("u, gradients", 1), ("N", 2), ("a", 3)] {
                let mut line = format!("  {what:<13}");
                for factor in [1.0, 1.25, 1.5, 2.0, 4.0, 8.0] {
                    let mut stretch = [1.0; 4];
                    stretch[i] = factor;
                    let probe = probe_range(setup, stretch, cases);
                    line += &format!(
                        " x{factor}: {}/{}/{}",
                        probe.wrapped, probe.silent, probe.silent_bounded_gradients
                    );
                    if probe.unrepresentable > 0 {
                        line += &format!(" ({})", probe.unrepresentable);
                    }
                }
                println!("{line}");
            }
        }
    }

    #[test]
    fn each_range_check_reports_its_bit() {
        let par = Params {
            c_wale: Dd::from_f64(0.325),
            ..params((63, 64))
        };
        let kernel = IntKernel::new(&par, SMALL_BITS, UNIT_BITS, Recip::Series).unwrap();
        let fix = |v: f64| to_int(v, SMALL_BITS);
        let run = |kernel: &IntKernel, drho: f64, u: [f64; 3], n: [f64; 6], g: f64| {
            let df = state_with_moments(drho, u, n, [0.0; 3]).map(fix);
            let mut gi = IntGrad::default();
            gi.u[0][1] = V(fix(g));
            gi.u[1][2] = V(fix(-g));
            gi.u[2][0] = V(fix(0.5 * g));
            kernel.collide_cell(&df, Some(&gi), &[0; 3]).range
        };
        let quiet = run(&kernel, 0.01, [0.05, -0.02, 0.01], [1e-4; 6], 1e-3);
        let dense = run(&kernel, -0.64, [0.05, -0.02, 0.01], [1e-4; 6], 1e-3);
        let fast = run(&kernel, 0.01, [0.76, -0.02, 0.01], [1e-4; 6], 1e-3);
        let n_xy = [0.0, 0.0, 0.0, 0.26, 0.0, 0.0];
        let stressed = run(&kernel, 0.01, [0.05, -0.02, 0.01], n_xy, 1e-3);
        // a viscosity just below the limit, which the subgrid viscosity of a steep gradient
        // lifts above it
        let thick = IntKernel::new(
            &Params {
                nu: Dd::from_f64(0.12),
                ..par
            },
            SMALL_BITS,
            UNIT_BITS,
            Recip::Series,
        )
        .unwrap();
        let calm = run(&thick, 0.01, [0.05, -0.02, 0.01], [1e-4; 6], 1e-3);
        let viscous = run(&thick, 0.01, [0.05, -0.02, 0.01], [1e-4; 6], 0.3);
        println!(
            "range record of one cell: inside {quiet}, drho -0.64 -> {dense}, u 0.76 -> {fast}, \
             N 0.26 -> {stressed}, nu 0.12 with WALE and gradients 1e-3 -> {calm}, 0.3 -> \
             {viscous} (expected 0, 1, 2, 4, 0, 8 in the first failed check)"
        );
        assert_eq!(calm, 0);
        assert_eq!(quiet, 0);
        assert_eq!(dense & range::DENSITY, range::DENSITY);
        assert_eq!(fast & (range::DENSITY | range::VELOCITY), range::VELOCITY);
        assert_eq!(
            stressed & (range::DENSITY | range::VELOCITY | range::STRESS),
            range::STRESS
        );
        assert_eq!(viscous & 0x0f, range::VISCOSITY);
        // R5: a stored value one unit above the limit of its class
        for q in [0, 1, 4, 13] {
            let limit = kernel.stored_limit(q) as i64;
            assert_eq!(kernel.stored_range(q, limit), 0);
            assert_eq!(kernel.stored_range(q, -limit), 0);
            assert_eq!(kernel.stored_range(q, limit + 1), range::STORED);
            assert_eq!(kernel.stored_range(q, -limit - 1), range::STORED);
        }
        let sum: f64 = (0..Q)
            .map(|q| to_f64(kernel.stored_limit(q) as i64, SMALL_BITS))
            .sum();
        // the sums of the moments stay inside the format: below 2^(63 - S)
        let bound = 2f64.powi(63 - SMALL_BITS as i32);
        println!("sum of the stored limits over the 27 directions: {sum} (must be below {bound})");
        assert!(sum < bound);
    }

    #[test]
    fn stored_limits_leave_room_for_a_mach_0_3_flow() {
        let lat = Lattice::<f64>::new();
        let kernel = IntKernel::new(&params((63, 64)), SMALL_BITS, UNIT_BITS, Recip::Series).unwrap();
        let speed = 0.3 / 3f64.sqrt();
        let mut worst = [0.0f64; 4];
        for dir in [
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, -1.0, 1.0],
        ] {
            let norm = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
            let u = dir.map(|d: f64| speed * d / norm);
            for drho in [-0.05, 0.0, 0.05] {
                let df = lbm_ref::equilibrium(&lat, 1.0 + drho, &u);
                for (q, v) in df.iter().enumerate() {
                    let class = C[q].iter().filter(|c| **c != 0).count();
                    let share = v.abs() / to_f64(kernel.stored_limit(q) as i64, SMALL_BITS);
                    worst[class] = worst[class].max(share);
                }
            }
        }
        println!(
            "equilibrium at Mach 0.3 with drho = -0.05, 0, +0.05: largest |df| over the stored \
             limit, rest {:.3}, faces {:.3}, edges {:.3}, corners {:.3} (must be below 1)",
            worst[0], worst[1], worst[2], worst[3]
        );
        assert!(worst.iter().all(|v| *v < 1.0));
    }

    /// The theta equilibrium of the compressible model (`compressible.md` section 3.1),
    /// minus the weights: the product of `phi(c) = (u^2 + c u + theta/3) / 2` for `c = +-1` and
    /// `1 - u^2 - theta/3` for `c = 0`.
    fn theta_equilibrium(rho: f64, u: [f64; 3], theta: f64) -> [f64; Q] {
        let t = theta / 3.0;
        let phi = u.map(|v| [(v * v - v + t) * 0.5, 1.0 - v * v - t, (v * v + v + t) * 0.5]);
        std::array::from_fn(|q| {
            let c = C[q];
            rho * phi[0][(c[0] + 1) as usize]
                * phi[1][(c[1] + 1) as usize]
                * phi[2][(c[2] + 1) as usize]
                - lbm_core::W[q]
        })
    }

    #[test]
    fn stored_limits_hold_the_transonic_operating_point() {
        // the RAE 2822 point (free-stream Mach 0.75, free-stream density 1): the theta
        // equilibrium along the adiabatic curve up to local Mach 1.45 in every direction of
        // one octant, for free-stream theta 0.5 to 0.6 (compressible.md section 11)
        let kernel = IntKernel::new(&params((63, 64)), SMALL_BITS, UNIT_BITS, Recip::Series).unwrap();
        let real = |(num, k): (u64, u32)| num as f64 * 2f64.powi(-(k as i32));
        let (gamma, mach_inf) = (1.4f64, 0.75f64);
        let mut worst = [0.0f64; 4];
        let (mut drho_lo, mut drho_hi, mut u_max) = (0.0f64, 0.0f64, 0.0f64);
        for theta_inf in [0.5, 0.55, 0.6] {
            let theta0 = theta_inf * (1.0 + 0.2 * mach_inf * mach_inf);
            for i in 0..=145 {
                let m = f64::from(i) / 100.0;
                let theta = theta0 / (1.0 + 0.2 * m * m);
                let rho = (theta / theta_inf).powf(1.0 / (gamma - 1.0));
                let speed = m * (gamma * theta / 3.0).sqrt();
                drho_lo = drho_lo.min(rho - 1.0);
                drho_hi = drho_hi.max(rho - 1.0);
                for az in 0..=12 {
                    for el in 0..=12 {
                        let (a, e) = (
                            f64::from(az) * 7.5f64.to_radians(),
                            f64::from(el) * 7.5f64.to_radians(),
                        );
                        let u = [
                            speed * a.cos() * e.cos(),
                            speed * a.sin() * e.cos(),
                            speed * e.sin(),
                        ];
                        u_max = u.iter().fold(u_max, |s, v| s.max(v.abs()));
                        for (q, v) in theta_equilibrium(rho, u, theta).iter().enumerate() {
                            let class = C[q].iter().filter(|c| **c != 0).count();
                            let limit = to_f64(kernel.stored_limit(q) as i64, SMALL_BITS);
                            worst[class] = worst[class].max(v.abs() / limit);
                        }
                    }
                }
            }
        }
        println!(
            "theta equilibrium of the RAE point to local Mach 1.45 (theta_inf 0.5 .. 0.6): \
             drho {drho_lo:+.3} .. {drho_hi:+.3} (limit {}), |u_a| <= {u_max:.3} (limit {}); \
             largest |df| over the stored limit, rest {:.3}, faces {:.3}, edges {:.3}, corners \
             {:.3} (must be below 1)",
            real(limits::DENSITY),
            real(limits::VELOCITY),
            worst[0],
            worst[1],
            worst[2],
            worst[3]
        );
        assert!(worst.iter().all(|v| *v < 1.0));
        assert!(drho_lo.abs().max(drho_hi) < real(limits::DENSITY));
        assert!(u_max < real(limits::VELOCITY));
    }

    #[test]
    fn stored_limits_hold_a_fast_stream_at_the_density_of_the_free_stream() {
        // off the adiabatic curve (fixedpoint.md section 9, 2026-12-11): a stream as dense and
        // as warm as the free stream. The state that set R5 in the RAE 2822 run at step 197
        // was such a one (near wake: drho -0.0834, j (0.5078, -0.0190, 0.0455), theta 0.55)
        let kernel = IntKernel::new(&params((63, 64)), SMALL_BITS, UNIT_BITS, Recip::Series).unwrap();
        let real = |(num, k): (u64, u32)| num as f64 * 2f64.powi(-(k as i32));
        let ratios = |rho: f64, u: [f64; 3], theta: f64| {
            let mut worst = [0.0f64; 4];
            for (q, v) in theta_equilibrium(rho, u, theta).iter().enumerate() {
                let class = C[q].iter().filter(|c| **c != 0).count();
                let limit = to_f64(kernel.stored_limit(q) as i64, SMALL_BITS);
                worst[class] = worst[class].max(v.abs() / limit);
            }
            worst
        };
        let speed_limit = real(limits::VELOCITY);
        // along an axis, up to the velocity limit R2
        let mut along = [0.0f64; 4];
        for theta_inf in [0.5, 0.55, 0.6] {
            for i in 0..=150 {
                let s = speed_limit * f64::from(i) / 150.0;
                for axis in 0..3 {
                    let mut u = [0.0; 3];
                    u[axis] = s;
                    for (a, b) in along.iter_mut().zip(ratios(1.0, u, theta_inf)) {
                        *a = a.max(b);
                    }
                }
            }
        }
        // the state of the run
        let rho = 1.0 - 0.0834;
        let seen = ratios(rho, [0.5078 / rho, -0.0190 / rho, 0.0455 / rho], 0.55);
        // any direction of the x-y plane: the largest speed whose stored values are all inside
        let mut inside_to = f64::INFINITY;
        let mut binds = 0;
        for theta_inf in [0.5, 0.55, 0.6] {
            for az in 0..=12 {
                let a = f64::from(az) * 7.5f64.to_radians();
                let mut reached = 0.0;
                let mut class = 0;
                for i in 0..=1060 {
                    let s = 0.001 * f64::from(i);
                    let u = [s * a.cos(), s * a.sin(), 0.0];
                    let r = ratios(1.0, u, theta_inf);
                    if let Some(k) = r.iter().position(|v| *v >= 1.0) {
                        class = k;
                        break;
                    }
                    if u.iter().any(|v| v.abs() > speed_limit) {
                        class = 4;
                        break;
                    }
                    reached = s;
                }
                if reached < inside_to {
                    inside_to = reached;
                    binds = class;
                }
            }
        }
        println!(
            "theta equilibrium at the density of the free stream (theta_inf 0.5 .. 0.6): along an \
             axis to |u| = {speed_limit}, largest |df| over the stored limit, rest {:.3}, faces \
             {:.3}, edges {:.3}, corners {:.3}; the state of the run at step 197: rest {:.3}, faces \
             {:.3}, edges {:.3}, corners {:.3} (all must be below 1); in every direction of the \
             x-y plane the stored values are inside up to the speed {inside_to:.3} (class {binds} \
             binds: 1 faces, 2 edges, 4 the velocity limit)",
            along[0], along[1], along[2], along[3], seen[0], seen[1], seen[2], seen[3]
        );
        assert!(along.iter().all(|v| *v < 1.0));
        assert!(seen.iter().all(|v| *v < 1.0));
        assert!(inside_to >= 0.6);
    }

    #[test]
    fn wall_gradients_match_the_reference_stencil() {
        let kernel = IntKernel::new(&params((63, 64)), SMALL_BITS, UNIT_BITS, Recip::Series).unwrap();
        let lat = Lattice::<Dd>::new();
        let mut rng = Rng(3);
        let mut worst = 0.0f64;
        for _ in 0..2000 {
            let val = |rng: &mut Rng| to_int(0.2 * rng.uniform(), SMALL_BITS);
            let own = [val(&mut rng), val(&mut rng), val(&mut rng), val(&mut rng)];
            let m = [val(&mut rng), val(&mut rng), val(&mut rng), val(&mut rng)];
            let p = [val(&mut rng), val(&mut rng), val(&mut rng), val(&mut rng)];
            let (wm, wp) = ([m[1], m[2], m[3]], [p[1], p[2], p[3]]);
            let dd = |v: i64| Dd::from_i64(v).scale2(-(SMALL_BITS as i32));
            let fluid = |c: &[i64; 4]| Neighbor::Fluid {
                drho: dd(c[0]),
                u: [dd(c[1]), dd(c[2]), dd(c[3])],
            };
            let solid = |w: &[i64; 3]| Neighbor::Solid { u_wall: w.map(dd) };
            let center = [dd(own[1]), dd(own[2]), dd(own[3])];
            for (im, ip, rm, rp) in [
                (IntNb::Fluid(m), IntNb::Fluid(p), fluid(&m), fluid(&p)),
                (IntNb::Solid(wm), IntNb::Fluid(p), solid(&wm), fluid(&p)),
                (IntNb::Fluid(m), IntNb::Solid(wp), fluid(&m), solid(&wp)),
                (IntNb::Solid(wm), IntNb::Solid(wp), solid(&wm), solid(&wp)),
                (
                    IntNb::Missing,
                    IntNb::Fluid(p),
                    Neighbor::Missing,
                    fluid(&p),
                ),
                (
                    IntNb::Solid(wm),
                    IntNb::Missing,
                    solid(&wm),
                    Neighbor::Missing,
                ),
            ] {
                let (g, grho) = kernel.gradient_axis(&own, &im, &ip);
                let want = gradient_row(&lat, &center, &rm, &rp);
                let want_rho = lbm_ref::density_slope(dd(own[0]), &rm, &rp);
                for b in 0..3 {
                    let e = (dd(g[b].0) - want[b]).scale2(SMALL_BITS as i32).to_f64().abs();
                    worst = worst.max(e);
                }
                worst = worst.max((dd(grho.0) - want_rho).scale2(SMALL_BITS as i32).to_f64().abs());
            }
        }
        println!(
            "gradient stencils with walls and missing neighbours against lbm-ref in \
             double-double: largest difference {worst:.2} ulp of 2^-{SMALL_BITS} (tolerance 1)"
        );
        assert!(worst <= 1.0);

        // a fluid that moves with the wall has exactly no gradient
        let u = [to_int(0.1, SMALL_BITS) + 1, -to_int(0.07, SMALL_BITS), 5];
        let cell = [123, u[0], u[1], u[2]];
        for (minus, plus) in [
            (IntNb::Solid(u), IntNb::Fluid(cell)),
            (IntNb::Fluid(cell), IntNb::Solid(u)),
            (IntNb::Solid(u), IntNb::Solid(u)),
        ] {
            assert_eq!(
                kernel.gradient_axis(&cell, &minus, &plus),
                ([V(0); 3], V(0))
            );
        }
        assert!(!take_overflow());
    }

    #[test]
    fn reflected_values_follow_the_wall_rule_and_pair_off() {
        let kernel = IntKernel::new(&params((63, 64)), SMALL_BITS, UNIT_BITS, Recip::Series).unwrap();
        let mut rng = Rng(8);
        let mut worst = 0.0f64;
        let mut unpaired = 0u32;
        for round in 0..2000 {
            // every other wall velocity is a multiple of 2^-6, where products tie often
            let wall = [0, 1, 2].map(|_| {
                let v = 0.2 * rng.uniform();
                if round % 2 == 0 {
                    to_int((v * 64.0).round() / 64.0, SMALL_BITS)
                } else {
                    to_int(v, SMALL_BITS)
                }
            });
            let rho = to_int(1.0 + 0.1 * rng.uniform(), SMALL_BITS);
            let value = to_int(0.01 * rng.uniform(), SMALL_BITS);
            for (q, c) in C.iter().enumerate() {
                let got = kernel.reflect(value, q, rho, &wall);
                let dd = |v: i64| Dd::from_i64(v).scale2(-(SMALL_BITS as i32));
                let cu = (0..3).fold(Dd::ZERO, |s, a| s + dd(wall[a]).mul_int(c[a]));
                let want =
                    dd(value) - (Dd::from_f64(6.0) * Lattice::<Dd>::new().w[q]) * dd(rho) * cu;
                worst = worst.max((dd(got) - want).scale2(SMALL_BITS as i32).to_f64().abs());
                // the same link with the opposite wall velocity
                let opposite = kernel.reflect(value, q, rho, &wall.map(|v| -v));
                unpaired += u32::from((got - value) + (opposite - value) != 0);
            }
            assert_eq!(kernel.reflect(value, 13, rho, &wall), value);
            assert_eq!(kernel.reflect(value, 5, rho, &[0; 3]), value);
        }
        println!(
            "moving-wall term against 6 w rho (c . u_w) in double-double: largest difference \
             {worst:.2} ulp of 2^-{SMALL_BITS} (tolerance 1.5); terms of opposite wall velocities that do \
             not cancel: {unpaired} (must be 0)"
        );
        assert!(worst <= 1.5);
        assert_eq!(unpaired, 0);
        assert!(!take_overflow());
    }

    #[test]
    fn subgrid_coefficients_come_from_the_fp64_viscosity() {
        let par = Params {
            c_wale: Dd::from_f64(0.325),
            ..params((63, 64))
        };
        let kernel = IntKernel::new(&par, SMALL_BITS, UNIT_BITS, Recip::Series).unwrap();
        let wale = kernel.wale.unwrap();
        let mut rng = Rng(21);
        let (mut worst_nu, mut largest) = (0.0f64, 0.0f64);
        for _ in 0..2000 {
            let mut g = Gradients::<f64>::zero();
            for v in g.u.iter_mut().flatten() {
                *v = on_grid(&mut rng, 0.02);
            }
            let gi = int_grad(&g, SMALL_BITS);
            let nu_t = wale_nu_t(&gi.u, SMALL_BITS, 0.325);
            let reference = lbm_ref::wale(&g.u, 0.325);
            worst_nu = worst_nu.max((nu_t / reference - 1.0).abs());
            largest = largest.max(nu_t);
            let (c, bit) = kernel.wale_coef(&mut kernel.ops(), &wale, &gi);
            assert_eq!(bit, 0);
            // the coefficients are those of one viscosity: tau1 = 3 nu_eff + 1/2 and
            // omega1 / 2 = 1 / (2 tau1), each rounded once in fp64
            let nu_eff = wale.nu + nu_t;
            let tau1 = 3.0 * nu_eff + 0.5;
            assert_eq!(to_f64(c.t1.0, SMALL_BITS), tau1);
            assert_eq!(to_f64(c.hw1.0, SMALL_BITS), 0.5 / tau1);
            assert_eq!(c.omhw1, kernel.one - c.hw1);
            assert_eq!(c.omw1, kernel.one - c.hw1 - c.hw1);
            let tau2 = 4.5 * (wale.r_zeta * nu_eff) + 0.5;
            assert_eq!(to_f64(c.t2.0, SMALL_BITS), tau2);
            assert_eq!(to_f64(c.hw2.0, SMALL_BITS), 0.5 / tau2);
            assert_eq!(c.omw2, kernel.one - c.hw2 - c.hw2);
        }
        // without gradients the model gives nothing and the coefficients are the constants
        // to within the 53 bits of fp64
        let (c, _) = kernel.wale_coef(&mut kernel.ops(), &wale, &IntGrad::default());
        let apart = [
            c.omw1.0 - kernel.coef.omw1.0,
            c.t1.0 - kernel.coef.t1.0,
            c.t1_3.0 - kernel.coef.t1_3.0,
            c.hw1.0 - kernel.coef.hw1.0,
            c.omw2.0 - kernel.coef.omw2.0,
            c.t2_29.0 - kernel.coef.t2_29.0,
        ]
        .map(i64::abs)
        .into_iter()
        .max()
        .unwrap();
        println!(
            "WALE in fp64 from integer gradients against lbm_ref::wale: largest relative \
             difference {worst_nu:.2e} (tolerance 1e-12), largest nu_t {largest:.3e}; with zero \
             gradient the coefficients differ from the constants by at most {apart} units of \
             2^-{SMALL_BITS} (tolerance 2^11)"
        );
        assert!(worst_nu < 1e-12);
        assert!(apart <= 1 << 11);
        assert_eq!(wale_nu_t(&IntGrad::default().u, SMALL_BITS, 0.325), 0.0);
        assert!(!take_overflow());
    }
}
