//! Deterministic math of the wall model (`docs/spec/wall_kernel.md` section 5): `exp`, `ln`
//! and Spalding's law with `+ - * /` and exact operations only, the Rust version of
//! `crates/lbm-kernels/cxx/include/lbm/wall.h`. Every operation is in the same order as there,
//! so the C++ kernels on the CPU and the GPU and this code give the same bits.
//!
//! [`Spalding`]'s methods call these functions (decision D2 of the kernel spec, 2026-12-07).

use crate::wallmodel::Spalding;

/// `ln 2` split so that `k * LN2_HI` is exact for `|k| < 2^20`, and its rest.
const LN2_HI: f64 = 6.931_471_803_691_238_164_90e-1;
const LN2_LO: f64 = 1.908_214_929_270_587_700_02e-10;
const INV_LN2: f64 = 1.442_695_040_888_963_387_00e0;
const SQRT_HALF: f64 = 7.071_067_811_865_475_244_01e-1;

/// Below this the result would be subnormal: [`det_exp`] returns 0. Above
/// [`EXP_MAX_ARG`] it returns infinity.
pub const EXP_MIN_ARG: f64 = -708.0;
pub const EXP_MAX_ARG: f64 = 709.0;

/// `2^k` for `-1022 <= k <= 1023`, from its bits (exact).
fn pow2(k: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&k));
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// `e^x` (`wall.h` `det_exp`).
pub fn det_exp(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > EXP_MAX_ARG {
        return f64::INFINITY;
    }
    if x < EXP_MIN_ARG {
        return 0.0;
    }
    let kd = (x * INV_LN2 + 0.5).floor();
    let r = (x - kd * LN2_HI) - kd * LN2_LO;
    let mut p = 1.0 / 6227020800.0;
    p = p * r + 1.0 / 479001600.0;
    p = p * r + 1.0 / 39916800.0;
    p = p * r + 1.0 / 3628800.0;
    p = p * r + 1.0 / 362880.0;
    p = p * r + 1.0 / 40320.0;
    p = p * r + 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    // ldexp: p in [0.7, 1.42] and the result is normal on the accepted range, so the
    // product with 2^k is exact (k is split in two where 2^k alone would not be normal)
    let k = kd as i32;
    if k < -1022 {
        p * pow2(k + 60) * pow2(-60)
    } else {
        p * pow2(k)
    }
}

/// `y = m 2^e`, `m` in `[1/2, 1)` (C `frexp`), for finite `y > 0`.
fn frexp(y: f64) -> (f64, i32) {
    let bits = y.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    if exp == 0 {
        // subnormal: scale into the normal range first (exact)
        let (m, e) = frexp(y * pow2(54));
        return (m, e - 54);
    }
    let m = f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | (1022u64 << 52));
    (m, exp - 1022)
}

/// `ln y` (`wall.h` `det_ln`).
pub fn det_ln(y: f64) -> f64 {
    if y.is_nan() {
        return y;
    }
    if y <= 0.0 {
        return if y == 0.0 { f64::NEG_INFINITY } else { f64::NAN };
    }
    if y == f64::INFINITY {
        return y;
    }
    let (mut m, mut e) = frexp(y);
    if m < SQRT_HALF {
        m *= 2.0;
        e -= 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut p = 1.0 / 23.0;
    p = p * s2 + 1.0 / 21.0;
    p = p * s2 + 1.0 / 19.0;
    p = p * s2 + 1.0 / 17.0;
    p = p * s2 + 1.0 / 15.0;
    p = p * s2 + 1.0 / 13.0;
    p = p * s2 + 1.0 / 11.0;
    p = p * s2 + 1.0 / 9.0;
    p = p * s2 + 1.0 / 7.0;
    p = p * s2 + 1.0 / 5.0;
    p = p * s2 + 1.0 / 3.0;
    p = p * s2 + 1.0;
    let lnm = (2.0 * s) * p;
    let ed = f64::from(e);
    ed * LN2_HI + (ed * LN2_LO + lnm)
}

/// Largest argument of the series of [`det_asin`]; larger arguments are halved in angle.
const ASIN_SERIES_MAX: f64 = 0.2;

/// `asin x` for `|x| <= 1` (NaN outside), with `+ - * /` and `sqrt` only (spec 8.6, the van
/// Driest transformation of the compressible wall law), within 3 ulp of the library below 0.5
/// and 4 ulp above. The angle is halved,
/// `asin x = 2 asin(x / sqrt(2 (1 + sqrt((1 - x)(1 + x)))))`, until `|x| <= 0.2` (at most three
/// times), then the series `sum (2n)! / (4^n n!^2 (2n + 1)) x^(2n + 1)` to `n = 12` (the next
/// term is below `2^-60` of the result) gives the angle, doubled back exactly.
pub fn det_asin(x: f64) -> f64 {
    if x.is_nan() || x.abs() > 1.0 {
        return f64::NAN;
    }
    let neg = x.is_sign_negative();
    let mut z = x.abs();
    let mut scale = 1.0;
    while z > ASIN_SERIES_MAX {
        let c = ((1.0 - z) * (1.0 + z)).sqrt();
        z /= (2.0 * (1.0 + c)).sqrt();
        scale *= 2.0;
    }
    let z2 = z * z;
    let mut p = 676039.0 / 104857600.0;
    p = p * z2 + 88179.0 / 12058624.0;
    p = p * z2 + 46189.0 / 5505024.0;
    p = p * z2 + 12155.0 / 1245184.0;
    p = p * z2 + 6435.0 / 557056.0;
    p = p * z2 + 143.0 / 10240.0;
    p = p * z2 + 231.0 / 13312.0;
    p = p * z2 + 63.0 / 2816.0;
    p = p * z2 + 35.0 / 1152.0;
    p = p * z2 + 5.0 / 112.0;
    p = p * z2 + 3.0 / 40.0;
    p = p * z2 + 1.0 / 6.0;
    let r = (z + (z * z2) * p) * scale;
    if neg { -r } else { r }
}

fn min_of(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

fn max_of(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// `y+` at `u+` and `dy+/du+` ([`Spalding::y_plus`] with [`det_exp`]).
pub fn y_plus(s: &Spalding, up: f64) -> (f64, f64) {
    let k = s.kappa;
    let e = det_exp(-k * s.b);
    let x = k * up;
    let ex = det_exp(x);
    let y = up + e * (ex - 1.0 - x - 0.5 * x * x - x * x * x / 6.0);
    let dy = 1.0 + e * k * (ex - 1.0 - x - 0.5 * x * x);
    (y, dy)
}

/// `u+` at `y+` ([`Spalding::u_plus`] with [`det_exp`], [`det_ln`]).
pub fn u_plus(s: &Spalding, yp: f64) -> f64 {
    if yp <= 0.0 {
        return 0.0;
    }
    let mut up = min_of(yp, det_ln(max_of(yp, 1.0)) / s.kappa + s.b);
    for _ in 0..60 {
        let (y, dy) = y_plus(s, up);
        let mut next = up - (y - yp) / dy;
        if next <= 0.0 {
            next = 0.5 * up;
        }
        if (next - up).abs() <= 1e-14 * up {
            return next;
        }
        up = next;
    }
    up
}

/// `dy+/du+ - 1` at `y+`, computed directly as `kappa e^(-kappa B) (e^(kappa u+) - 1 -
/// kappa u+ - (kappa u+)^2 / 2)` (no `1 + ... - 1`, `wall_kernel.md` 5).
pub fn eddy_ratio(s: &Spalding, yp: f64) -> f64 {
    let up = u_plus(s, yp);
    let k = s.kappa;
    let e = det_exp(-k * s.b);
    let x = k * up;
    let ex = det_exp(x);
    e * k * (ex - 1.0 - x - 0.5 * x * x)
}

/// Friction velocity ([`Spalding::u_tau`] with [`det_exp`], [`det_ln`]).
pub fn u_tau(s: &Spalding, u: f64, y: f64, nu: f64) -> f64 {
    if u <= 0.0 || y <= 0.0 {
        return 0.0;
    }
    let lin = (u * nu / y).sqrt();
    let mut ut = max_of(
        lin,
        s.kappa * u / max_of(det_ln(max_of(y * lin / nu, 1.0)) + s.kappa * s.b, 1e-3),
    );
    for _ in 0..60 {
        let up = u / ut;
        let (yp, dyp) = y_plus(s, up);
        let f = yp - y * ut / nu;
        let df = -dyp * up / ut - y / nu;
        let step = f / df;
        let mut next = ut - step;
        if next <= 0.0 {
            next = 0.5 * ut;
        }
        if (next - ut).abs() <= 1e-14 * ut {
            ut = next;
            break;
        }
        ut = next;
    }
    ut
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Distance in units in the last place between two finite doubles of the same sign.
    fn ulps(a: f64, b: f64) -> u64 {
        (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs()
    }

    #[test]
    fn exp_and_ln_against_the_library() {
        let mut worst_exp = 0;
        let mut worst_ln = 0;
        let mut x = -700.0;
        while x <= 700.0 {
            for dx in [0.0, 1e-3, 0.123_456_789, 0.5, 0.693] {
                let v = x + dx;
                worst_exp = worst_exp.max(ulps(det_exp(v), v.exp()));
            }
            x += 0.37;
        }
        for i in 0..20_000 {
            let y = 1e-300 * 1.04f64.powi(i);
            if !y.is_finite() {
                break;
            }
            worst_ln = worst_ln.max(ulps(det_ln(y), y.ln()));
        }
        for y in [0.5, 0.7, 0.70710678, 0.9999999, 1.0, 1.0000001, 1.4142, 2.0, 10.0] {
            let d = det_ln(y);
            let l = y.ln();
            assert!((d - l).abs() <= 4.0 * f64::EPSILON * l.abs().max(1e-300), "ln({y})");
        }
        assert!(worst_exp <= 2, "exp: {worst_exp} ulp");
        assert!(worst_ln <= 2, "ln: {worst_ln} ulp");
        assert_eq!(det_exp(0.0), 1.0);
        assert_eq!(det_ln(1.0), 0.0);
    }

    #[test]
    fn asin_against_the_library() {
        // worst error for |x| < 0.5 (the range of the wall law: beta u_s = sqrt(1 - theta_s /
        // theta_w) < 0.5 up to wall temperatures a third above the sample's) and above
        let mut worst = [0; 2];
        let mut check = |v: f64| {
            let band = usize::from(v.abs() >= 0.5);
            worst[band] = worst[band].max(ulps(det_asin(v), v.asin()));
        };
        for i in 0..=200_000 {
            let x = f64::from(i) / 200_000.0;
            for v in [x, -x, x * x, 1.0 - x * 1e-6] {
                check(v);
            }
        }
        for v in [1e-300, 1e-20, 1e-8, 0.199_999_999, 0.2, 0.200_000_001, 0.5, 0.707, 0.999_999_999_9] {
            check(v);
        }
        println!("asin: worst {} ulp below 0.5, {} ulp above", worst[0], worst[1]);
        assert!(worst[0] <= 3 && worst[1] <= 4, "asin: {worst:?} ulp");
        assert_eq!(det_asin(0.0), 0.0);
        assert!(ulps(det_asin(1.0), std::f64::consts::FRAC_PI_2) <= 2);
        assert!(det_asin(1.000_000_1).is_nan() && det_asin(f64::NAN).is_nan());
    }

    /// The law with the library `exp` and `ln`, as `wallmodel.rs` had it before D2.
    mod library {
        use crate::wallmodel::Spalding;

        pub fn y_plus(s: &Spalding, up: f64) -> (f64, f64) {
            let k = s.kappa;
            let e = (-k * s.b).exp();
            let x = k * up;
            let ex = x.exp();
            let y = up + e * (ex - 1.0 - x - 0.5 * x * x - x * x * x / 6.0);
            let dy = 1.0 + e * k * (ex - 1.0 - x - 0.5 * x * x);
            (y, dy)
        }

        pub fn u_plus(s: &Spalding, yp: f64) -> f64 {
            if yp <= 0.0 {
                return 0.0;
            }
            let mut up = yp.min(yp.max(1.0).ln() / s.kappa + s.b);
            for _ in 0..60 {
                let (y, dy) = y_plus(s, up);
                let mut next = up - (y - yp) / dy;
                if next <= 0.0 {
                    next = 0.5 * up;
                }
                if (next - up).abs() <= 1e-14 * up {
                    return next;
                }
                up = next;
            }
            up
        }

        pub fn u_tau(s: &Spalding, u: f64, y: f64, nu: f64) -> f64 {
            if u <= 0.0 || y <= 0.0 {
                return 0.0;
            }
            let lin = (u * nu / y).sqrt();
            let mut ut = lin
                .max(s.kappa * u / ((y * lin / nu).max(1.0).ln() + s.kappa * s.b).max(1e-3));
            for _ in 0..60 {
                let up = u / ut;
                let (yp, dyp) = y_plus(s, up);
                let f = yp - y * ut / nu;
                let df = -dyp * up / ut - y / nu;
                let mut next = ut - f / df;
                if next <= 0.0 {
                    next = 0.5 * ut;
                }
                if (next - ut).abs() <= 1e-14 * ut {
                    ut = next;
                    break;
                }
                ut = next;
            }
            ut
        }
    }

    #[test]
    fn spalding_matches_the_library_version() {
        let s = Spalding::default();
        for i in 0..400 {
            let yp = 1e-3 * 1.05f64.powi(i);
            let a = u_plus(&s, yp);
            let b = library::u_plus(&s, yp);
            assert!((a - b).abs() <= 1e-12 * b, "u+ at y+ {yp}: {a} vs {b}");
            // the library form (1 + ...) - 1 has an absolute error of a few eps
            let a = eddy_ratio(&s, yp);
            let b = library::y_plus(&s, library::u_plus(&s, yp)).1 - 1.0;
            assert!((a - b).abs() <= 1e-9 * b.abs() + 1e-15, "eddy at y+ {yp}: {a} vs {b}");
        }
        for (u, y, nu) in [(0.05, 0.6, 1e-3), (0.08, 1.4, 1.6e-5), (0.3, 0.75, 2e-6), (1e-4, 3.0, 0.008)]
        {
            let a = u_tau(&s, u, y, nu);
            let b = library::u_tau(&s, u, y, nu);
            assert!((a - b).abs() <= 1e-12 * b, "u_tau({u}, {y}, {nu}): {a} vs {b}");
        }
    }
}
