// Deterministic math of the wall model (docs/spec/wall_kernel.md section 5): exp, ln and
// Spalding's law of the wall, written with + - * / only and exact operations (comparisons,
// floor, ldexp, frexp, integer <-> double conversion). The CPU math library and CUDA give
// different bits for exp and log; these functions give the same bits on both devices.
//
// The Rust version of the same operations is crates/lbm-wall/src/detmath.rs; the order of
// every operation is the same, so the two agree bit for bit as well. Spalding follows
// crates/lbm-wall/src/wallmodel.rs operation by operation (same Newton iterations, same
// stopping rule), with exp and ln replaced by det_exp and det_ln.
#pragma once

#include "platform.h"

namespace lbm {
namespace wall {

// ln 2 split so that k * LN2_HI is exact for |k| < 2^20 (the low 32 bits of LN2_HI are
// zero), and its rest.
constexpr double LN2_HI = 6.93147180369123816490e-01;
constexpr double LN2_LO = 1.90821492927058770002e-10;
constexpr double INV_LN2 = 1.44269504088896338700e+00;
constexpr double SQRT_HALF = 7.07106781186547524401e-01;

// Below this the result would be subnormal (rounded by ldexp): return 0. Above, infinity.
constexpr double EXP_MIN_ARG = -708.0;
constexpr double EXP_MAX_ARG = 709.0;

LBM_HD LBM_INLINE double det_exp(double x) {
    if (x != x) return x;
    if (x > EXP_MAX_ARG) return HUGE_VAL;
    if (x < EXP_MIN_ARG) return 0.0;
    // x = k ln 2 + r, |r| <= ln(2) / 2 (plus rounding)
    const double kd = floor(x * INV_LN2 + 0.5);
    const double r = (x - kd * LN2_HI) - kd * LN2_LO;
    // Taylor polynomial of degree 13, Horner form: truncation below 2^-58 relative
    double p = 1.0 / 6227020800.0;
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
    return ldexp(p, (int)kd);
}

// Natural logarithm of y > 0 (finite). y <= 0 gives -infinity or NaN.
LBM_HD LBM_INLINE double det_ln(double y) {
    if (y != y) return y;
    if (y <= 0.0) return y == 0.0 ? -HUGE_VAL : (y - y) / (y - y);
    if (y == HUGE_VAL) return y;
    int e = 0;
    double m = frexp(y, &e); // y = m 2^e, m in [1/2, 1)
    if (m < SQRT_HALF) {
        m = m * 2.0;
        e = e - 1;
    }
    // ln m = 2 atanh(s) = 2 (s + s^3/3 + ... + s^23/23), |s| <= 0.1716
    const double s = (m - 1.0) / (m + 1.0);
    const double s2 = s * s;
    double p = 1.0 / 23.0;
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
    const double lnm = (2.0 * s) * p;
    const double ed = (double)e;
    return ed * LN2_HI + (ed * LN2_LO + lnm);
}

// Arcsine of |x| <= 1 (lbm_wall::detmath::det_asin, for the van Driest transformation of the
// compressible wall law, wall_kernel.md 8.6): the angle halved until |x| <= 0.2, then the
// series to n = 12, doubled back. NaN outside [-1, 1].
LBM_HD LBM_INLINE double det_asin(double x) {
    if (x != x || fabs(x) > 1.0) return (x - x) / (x - x); // NaN, as Rust
    const bool neg = copysign(1.0, x) < 0.0; // sign bit, -0.0 included
    double z = fabs(x);
    double scale = 1.0;
    while (z > 0.2) {
        const double c = sqrt((1.0 - z) * (1.0 + z));
        z = z / sqrt(2.0 * (1.0 + c));
        scale = scale * 2.0;
    }
    const double z2 = z * z;
    double p = 676039.0 / 104857600.0;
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
    const double r = (z + (z * z2) * p) * scale;
    return neg ? -r : r;
}

// Rust's f64::min and f64::max for the non-NaN arguments used here.
LBM_HD LBM_INLINE double min_of(double a, double b) { return b < a ? b : a; }
LBM_HD LBM_INLINE double max_of(double a, double b) { return b > a ? b : a; }

// Spalding's law: y+ = u+ + e^(-kappa B) [e^(kappa u+) - 1 - kappa u+ - (kappa u+)^2 / 2
// - (kappa u+)^3 / 6] (docs/spec/wall.md 5.3).
struct Spalding {
    double kappa;
    double b;
};

// y+ at u+ and dy+/du+.
LBM_HD LBM_INLINE void y_plus(const Spalding& s, double up, double* y, double* dy) {
    const double k = s.kappa;
    const double e = det_exp(-k * s.b);
    const double x = k * up;
    const double ex = det_exp(x);
    *y = up + e * (ex - 1.0 - x - 0.5 * x * x - x * x * x / 6.0);
    *dy = 1.0 + e * k * (ex - 1.0 - x - 0.5 * x * x);
}

// u+ at y+ (Newton on the convex, increasing y+(u+)).
LBM_HD LBM_INLINE double u_plus(const Spalding& s, double yp) {
    if (yp <= 0.0) return 0.0;
    double up = min_of(yp, det_ln(max_of(yp, 1.0)) / s.kappa + s.b);
    for (int it = 0; it < 60; ++it) {
        double y, dy;
        y_plus(s, up, &y, &dy);
        double next = up - (y - yp) / dy;
        if (next <= 0.0) next = 0.5 * up;
        if (fabs(next - up) <= 1e-14 * up) return next;
        up = next;
    }
    return up;
}

// Eddy viscosity over nu that the law implies at y+: dy+/du+ - 1, computed directly as
// kappa e^(-kappa B) (e^(kappa u+) - 1 - kappa u+ - (kappa u+)^2 / 2) (wall_kernel.md 5).
LBM_HD LBM_INLINE double eddy_ratio(const Spalding& s, double yp) {
    const double up = u_plus(s, yp);
    const double k = s.kappa;
    const double e = det_exp(-k * s.b);
    const double x = k * up;
    const double ex = det_exp(x);
    return e * k * (ex - 1.0 - x - 0.5 * x * x);
}

// Friction velocity for speed u >= 0 at wall distance y > 0 and viscosity nu.
LBM_HD LBM_INLINE double u_tau(const Spalding& s, double u, double y, double nu) {
    if (u <= 0.0 || y <= 0.0) return 0.0;
    const double lin = sqrt(u * nu / y);
    double ut =
        max_of(lin, s.kappa * u / max_of(det_ln(max_of(y * lin / nu, 1.0)) + s.kappa * s.b, 1e-3));
    for (int it = 0; it < 60; ++it) {
        const double up = u / ut;
        double yp, dyp;
        y_plus(s, up, &yp, &dyp);
        const double f = yp - y * ut / nu;
        const double df = -dyp * up / ut - y / nu;
        const double step = f / df;
        double next = ut - step;
        if (next <= 0.0) next = 0.5 * ut;
        if (fabs(next - ut) <= 1e-14 * ut) {
            ut = next;
            break;
        }
        ut = next;
    }
    return ut;
}

// Function numbers of the test entry points (lbm_wall.h).
enum MathFn : int32_t {
    MATH_EXP = 0,
    MATH_LN = 1,
    MATH_U_PLUS = 2,
    MATH_EDDY_RATIO = 3,
    MATH_U_TAU = 4, // three inputs per value: u, y, nu
    MATH_ASIN = 5,
};

LBM_HD LBM_INLINE int32_t math_inputs(int32_t fn) { return fn == MATH_U_TAU ? 3 : 1; }

LBM_HD LBM_INLINE double math_eval(int32_t fn, const Spalding& s, const double* in) {
    switch (fn) {
    case MATH_EXP: return det_exp(in[0]);
    case MATH_LN: return det_ln(in[0]);
    case MATH_U_PLUS: return u_plus(s, in[0]);
    case MATH_EDDY_RATIO: return eddy_ratio(s, in[0]);
    case MATH_U_TAU: return u_tau(s, in[0], in[1], in[2]);
    case MATH_ASIN: return det_asin(in[0]);
    default: return 0.0;
    }
}

} // namespace wall
} // namespace lbm
