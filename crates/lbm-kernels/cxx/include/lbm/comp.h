// Cell-level operators of the compressible model (docs/spec/compressible.md): equation of
// state, transport properties, shock sensor, blend schedule and the collision with the theta
// equilibrium, the defect source and the sensor's bulk viscosity.
//
// The code follows the Rust reference (crates/lbm-comp/src/collide.rs, thermo.rs, sim.rs and
// the lbm_ref helpers they call) operation by operation and in the same order, so the fp64
// results are the same bits. That is why the raw moments are summed per weight class as
// lbm_ref does, not in the pairwise order of collision.h, and why the divisions the
// reference writes are kept. From collision.h only inv_line() and post_correction() are
// used: they perform the same operations as lbm_ref's inverse_line and post_correction.
#pragma once

#include "collision.h"
#include "force.h"
#include "fx64.h"
#include "lbm_comp.h"

#if defined(__CUDACC__)
#define LBM_COMP_UNROLL _Pragma("unroll")
#else
#define LBM_COMP_UNROLL
#endif

namespace lbm {
namespace comp {

// Stored macroscopic values per cell in the M buffer: drho, ux, uy, uz, theta, A,
// rho^(gamma - 1) (computed once by the macroscopic pass, read by the flux pass) and nu~ of
// the Spalart-Allmaras model (docs/spec/turbulence.md 9.1; not written without the model).
constexpr int M_COMP = 8;
constexpr int MC_DRHO = 0;
constexpr int MC_THETA = 4;
constexpr int MC_A = 5;
constexpr int MC_RPOW = 6; // rho^(gamma - 1), 1 when gamma == 1
constexpr int MC_NT = 7;   // nu~ (k with the k-omega SST model) before the step, lattice
                           // units of level 0
constexpr int64_t FLUX_NONE = LBM_COMP_FLUX_NONE;
constexpr size_t MC_PER_PATCH = (size_t)M_COMP * PATCH_CELLS;

constexpr int64_t ENERGY_NONE = LBM_COMP_ENERGY_NONE;
// 2^60 and 2^-60: the grid of the stored total energy; 2^63: the limit of its range.
constexpr double ENERGY_SCALE = 1152921504606846976.0;
constexpr double ENERGY_ULP = 1.0 / 1152921504606846976.0;
constexpr double TWO_63 = 9223372036854775808.0;

LBM_HD LBM_INLINE bool has(const lbm_comp_params& prm, int flag) { return (prm.flags & flag) != 0; }

// The Spalart-Allmaras model is on (docs/spec/turbulence.md 9.2).
LBM_HD LBM_INLINE bool sa_on(const lbm_comp_params& prm) {
    return prm.sa == LBM_COMP_SA_RANS || prm.sa == LBM_COMP_SA_DDES;
}

// ==================== k-omega SST: begin (turbulence.md 14.8)
// The k-omega SST model is on: nt holds k, sst omega and S F2, mt the copies of the step.
// LBM_COMP_SST_DDES is the same model with the shielding of DDES in its cell step (14.7).
LBM_HD LBM_INLINE bool sst_on(const lbm_comp_params& prm) {
    return prm.sa == LBM_COMP_SST || prm.sa == LBM_COMP_SST_DDES;
}

// A turbulence model is on: nt and dist of the level are read.
LBM_HD LBM_INLINE bool model_on(const lbm_comp_params& prm) { return prm.sa != LBM_COMP_SA_OFF; }

// Rows of a cell in sst and in mt.
constexpr int SST_OMEGA = 0; // omega, the state between steps
constexpr int SST_SF = 1;    // S F2 of the last step
constexpr int MT_OMEGA = 0;  // omega before the step
constexpr int MT_NUT = 1;    // eddy viscosity of the step
constexpr int MT = 2;
constexpr size_t MT_PER_PATCH = (size_t)MT * PATCH_CELLS;
// ==================== k-omega SST: end

// The cell leaves nu~ (k, omega and S F2) as it is and collides with the eddy viscosity of that
// value (turbulence.md 9.5): a ghost or covered cell of the pool whose stencil of the step is not
// valid. Set by the pool's passes in their own copy of the parameters.
LBM_HD LBM_INLINE bool sa_hold(const lbm_comp_params& prm) { return prm.reserved != 0; }

// The entropy/energy pair is kept: total energy and gamma != 1.
LBM_HD LBM_INLINE bool dual(const lbm_comp_params& prm) {
    return prm.energy == LBM_COMP_ENERGY_TOTAL && prm.gamma != 1.0;
}

// True when the step carries a body force (docs/spec/force.md 2.4): a position or velocity
// part, or a uniform part of this step or of the previous one. Without one the kernels take
// the paths of a run without a force, operation for operation.
LBM_HD LBM_INLINE bool forced(const lbm_comp_params& prm) {
    const lbm_force_step& s = prm.force;
    if (s.kind != 0) return true;
    for (int a = 0; a < 3; ++a) {
        if (s.now.a0[a] != 0.0 || s.prev.a0[a] != 0.0) return true;
    }
    return false;
}

// True when the stored distributions of the level carry a half step of the previous force
// (force.md 2.1): pend(w) differs from w only then.
LBM_HD LBM_INLINE bool owes(const lbm_comp_params& prm) {
    const lbm_force_step& s = prm.force;
    if ((s.kind & (LBM_FORCE_FIELD | LBM_FORCE_SPIN_PREV)) != 0) return true;
    return s.prev.a0[0] != 0.0 || s.prev.a0[1] != 0.0 || s.prev.a0[2] != 0.0;
}

// ------------------------------------------------------------------ moments (lbm_ref)

// Coefficient of direction q in a moment: 1 for AXIS < 0, else the velocity component.
template <int AXIS>
LBM_HD constexpr int coef_of(int q) {
    return AXIS < 0 ? 1 : AXIS == 0 ? dir_cx(q) : AXIS == 1 ? dir_cy(q) : dir_cz(q);
}

// sum_q c_A(q) c_B(q) f[q], summed per weight class as lbm_ref::class_sum: corners, edges,
// faces, rest, each class in increasing direction number from zero, the class sums added in
// that order from zero.
template <int A, int B>
LBM_HD LBM_INLINE double class_sum(const double* f) {
    double total = 0.0;
    LBM_COMP_UNROLL
    for (int cls = 3; cls >= 0; --cls) {
        double s = 0.0;
        LBM_COMP_UNROLL
        for (int q = 0; q < Q; ++q) {
            const int nz = (dir_cx(q) != 0) + (dir_cy(q) != 0) + (dir_cz(q) != 0);
            if (nz != cls) continue;
            const int k = coef_of<A>(q) * coef_of<B>(q);
            if (k == 1) {
                s = s + f[q];
            } else if (k == -1) {
                s = s - f[q];
            }
        }
        total = total + s;
    }
    return total;
}

struct Moments {
    double m0;
    double j[3];
    double p[6]; // xx, yy, zz, xy, xz, yz
};

LBM_HD LBM_INLINE void mass_and_momentum(const double* f, double& m0, double* j) {
    m0 = class_sum<-1, -1>(f);
    j[0] = class_sum<0, -1>(f);
    j[1] = class_sum<1, -1>(f);
    j[2] = class_sum<2, -1>(f);
}

LBM_HD LBM_INLINE Moments raw_moments_ref(const double* f) {
    Moments m;
    mass_and_momentum(f, m.m0, m.j);
    m.p[0] = class_sum<0, 0>(f);
    m.p[1] = class_sum<1, 1>(f);
    m.p[2] = class_sum<2, 2>(f);
    m.p[3] = class_sum<0, 1>(f);
    m.p[4] = class_sum<0, 2>(f);
    m.p[5] = class_sum<1, 2>(f);
    return m;
}

// w = j / rho, the velocity of the stored distribution: the one the total energy pairs with,
// E = rho e + rho |w|^2 / 2 (spec 6.4, docs/spec/force.md 2.3).
LBM_HD LBM_INLINE void raw_velocity(const double* j, double rho, double* v) {
    for (int a = 0; a < 3; ++a) v[a] = j[a] / rho;
}

// The force values c_prev, c_now of the cell at x (force.md 2.4); x may be null without
// LBM_FORCE_FIELD.
LBM_HD LBM_INLINE void force_fields(const lbm_comp_params& prm, const double* x, double* cp,
                                    double* cn) {
    force::fields(prm.force, x, cp, cn);
}

// u = kick(w): the velocity of the collision and of M of the cell at x (force.md 2.1, 2.4).
// Without a force u = w + 0, the bits of the former j / rho + 0 / 2.
LBM_HD LBM_INLINE void kick_velocity(const lbm_comp_params& prm, const double* x,
                                     const double* w, double* u) {
    double cp[3], cn[3];
    force_fields(prm, x, cp, cn);
    force::kick(prm.force, cp, cn, w, u);
}

// w = unkick(u): the stored velocity of a cell at x whose collision velocity is u (force.md
// 2.3: the places that have only u).
LBM_HD LBM_INLINE void stored_velocity(const lbm_comp_params& prm, const double* u,
                                       const double* x, double* w) {
    double cp[3], cn[3];
    force_fields(prm, x, cp, cn);
    force::unkick(prm.force, cp, cn, u, w);
}

// Inverse transform of lbm_ref::backward (no closure, no rest_from_sum): every line through
// inv_line with its constant, the zero constants included.
LBM_HD LBM_INLINE void backward_ref(double* m, double ux, double uy, double uz) {
    // x pass, line (b, c): K = g_b g_c, g = [1, 0, 1/3]
    inv_line(m[0], m[1], m[2], ux, 1.0);
    inv_line(m[3], m[4], m[5], ux, 0.0);
    inv_line(m[6], m[7], m[8], ux, 1.0 / 3.0);
    inv_line(m[9], m[10], m[11], ux, 0.0);
    inv_line(m[12], m[13], m[14], ux, 0.0);
    inv_line(m[15], m[16], m[17], ux, 0.0);
    inv_line(m[18], m[19], m[20], ux, 1.0 / 3.0);
    inv_line(m[21], m[22], m[23], ux, 0.0);
    inv_line(m[24], m[25], m[26], ux, 1.0 / 9.0);
    // y pass, line (i, c): K = W_i g_c, W = [1/6, 2/3, 1/6]
    inv_line(m[0], m[3], m[6], uy, 1.0 / 6.0);
    inv_line(m[1], m[4], m[7], uy, 2.0 / 3.0);
    inv_line(m[2], m[5], m[8], uy, 1.0 / 6.0);
    inv_line(m[9], m[12], m[15], uy, 0.0);
    inv_line(m[10], m[13], m[16], uy, 0.0);
    inv_line(m[11], m[14], m[17], uy, 0.0);
    inv_line(m[18], m[21], m[24], uy, 1.0 / 18.0);
    inv_line(m[19], m[22], m[25], uy, 2.0 / 9.0);
    inv_line(m[20], m[23], m[26], uy, 1.0 / 18.0);
    // z pass, line (i, j): K = W_i W_j
    inv_line(m[0], m[9], m[18], uz, 1.0 / 36.0);
    inv_line(m[1], m[10], m[19], uz, 1.0 / 9.0);
    inv_line(m[2], m[11], m[20], uz, 1.0 / 36.0);
    inv_line(m[3], m[12], m[21], uz, 1.0 / 9.0);
    inv_line(m[4], m[13], m[22], uz, 4.0 / 9.0);
    inv_line(m[5], m[14], m[23], uz, 1.0 / 9.0);
    inv_line(m[6], m[15], m[24], uz, 1.0 / 36.0);
    inv_line(m[7], m[16], m[25], uz, 1.0 / 9.0);
    inv_line(m[8], m[17], m[26], uz, 1.0 / 36.0);
}

// WALE of lbm_ref::wale: G[3 a + b] = d u_b / d x_a, g(i, j) = d u_i / d x_j = G[3 j + i].
LBM_HD LBM_INLINE double wale_ref(const double* G, double c_w) {
    double g2[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            g2[i][j] = G[i] * G[3 * j] + G[3 + i] * G[3 * j + 1] + G[6 + i] * G[3 * j + 2];
        }
    }
    const double trace_third = (g2[0][0] + g2[1][1] + g2[2][2]) * (1.0 / 3.0);
    double ss = 0.0;
    double sdsd = 0.0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double s = (G[3 * j + i] + G[3 * i + j]) * 0.5;
            double sd = (g2[i][j] + g2[j][i]) * 0.5;
            if (i == j) sd = sd - trace_third;
            ss = ss + s * s;
            sdsd = sdsd + sd * sd;
        }
    }
    const double op1 = sdsd * sqrt(sdsd);
    const double op2 = ss * ss * sqrt(ss) + sdsd * sqrt(sqrt(sdsd));
    return c_w * c_w * op1 / (op2 + 1e-30);
}

// ------------------------------------------------------------------ thermodynamics

// rho^(gamma - 1) (lbm_comp::thermo::rho_pow): the root of y^q = rho^p by eight Newton steps
// from the tangent 1 + (p/q)(rho - 1). The reference falls back to powf where the tangent
// is not positive, which happens only for negative densities and gives NaN there.
LBM_HD LBM_INLINE double rho_pow(double rho, const lbm_comp_params& prm) {
    if (prm.gamma == 1.0) return 1.0;
    double rp = 1.0;
    for (int i = 0; i < prm.pow_p; ++i) rp *= rho;
    const double pf = (double)prm.pow_p, qf = (double)prm.pow_q;
    double y = 1.0 + pf / qf * (rho - 1.0);
    if (y <= 0.0) {
        y = rho >= 0.0 ? pow(rho, pf / qf) : (y - y) / (y - y); // NaN, as powf of rho < 0
    }
    for (int step = 0; step < 8; ++step) {
        double yq1 = 1.0;
        for (int i = 1; i < prm.pow_q; ++i) yq1 *= y;
        y = ((qf - 1.0) * y + rp / yq1) / qf;
    }
    return y;
}

LBM_HD LBM_INLINE double theta_of(double rho, double a, const lbm_comp_params& prm) {
    return prm.gamma == 1.0 ? a : a * rho_pow(rho, prm);
}

LBM_HD LBM_INLINE double entropy_of(double rho, double theta, const lbm_comp_params& prm) {
    return prm.gamma == 1.0 ? theta : theta / rho_pow(rho, prm);
}

// rho e = rho theta / (3 (gamma - 1)).
LBM_HD LBM_INLINE double internal_energy(double rho, double theta, double gamma) {
    return rho * theta / (3.0 * (gamma - 1.0));
}

// rho |u|^2 / 2.
LBM_HD LBM_INLINE double kinetic_energy(double rho, const double* u) {
    return rho * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) * 0.5;
}

LBM_HD LBM_INLINE double theta_from_internal(double rho, double rho_e, double gamma) {
    return rho_e * (3.0 * (gamma - 1.0)) / rho;
}

LBM_HD LBM_INLINE double sound_speed(double theta, double gamma) {
    return sqrt(gamma * theta * (1.0 / 3.0));
}

// Molecular dynamic viscosity rho nu of a cell.
LBM_HD LBM_INLINE double dynamic_viscosity(const lbm_comp_params& prm, double rho,
                                           double theta) {
    if (prm.visc == LBM_COMP_VISC_KINEMATIC) return prm.nu * rho;
    if (prm.visc == LBM_COMP_VISC_DYNAMIC) return prm.nu;
    const double t = theta / prm.theta_ref;
    return prm.nu * t * sqrt(t) * (1.0 + prm.suth_s) / (t + prm.suth_s);
}

// Molecular kinematic viscosity of a cell.
LBM_HD LBM_INLINE double kinematic_viscosity(const lbm_comp_params& prm, double rho,
                                             double theta) {
    if (prm.visc == LBM_COMP_VISC_KINEMATIC) return prm.nu;
    return dynamic_viscosity(prm, rho, theta) / rho;
}

// to_fix(x, 60) from the bits of x: integer operations alone. `bits` are those of x.
LBM_HD LBM_INLINE bool energy_to_fix_bits(uint64_t bits, int64_t& out, int up = 0) {
    // |x| = m 2^(e - 1075) with 2^52 <= m < 2^53 (e = 0: below 2^-1021, which rounds to 0)
    const int e = ((int)(bits >> 52) & 0x7ff) + up;
    if (e >= 1023 + 3) return false; // |x| >= 2^3, infinite or not a number
    const uint64_t m = (bits & 0xfffffffffffffull) | 0x10000000000000ull;
    const int right = 1075 - 60 - e;
    uint64_t v;
    if (right <= 0) {
        v = m << -right;
    } else if (right >= 54) {
        v = 0; // below 2^-61
    } else {
        // half a unit less one carries what lies above the tie; the last bit kept, the tie
        v = (m + (((uint64_t)1 << (right - 1)) - 1) + ((m >> right) & 1)) >> right;
    }
    out = (bits >> 63) != 0 ? (int64_t)(0 - v) : (int64_t)v;
    return true;
}

// to_fix(x, 60), ties to even; false outside the range or for a value that is not finite.
LBM_HD LBM_INLINE bool energy_to_fix(double x, int64_t& out) {
    const double scaled = x * ENERGY_SCALE;
    if (!(fabs(scaled) < TWO_63)) return false;
    out = round_to_i64(scaled);
    return true;
}

// energy_to_fix where a pass converts so many values that they fill the few fp64 units of a
// GPU: the integer form there, with the same result (docs/spec/load_queue.md Q-D17).
LBM_HD LBM_INLINE bool energy_to_fix_many(double x, int64_t& out) {
#if LBM_ON_DEVICE
    return energy_to_fix_bits((uint64_t)__double_as_longlong(x), out);
#else
    return energy_to_fix(x, out);
#endif
}

// energy_to_fix of `factor` x for a factor that is a power of two, without the multiplication
// on a GPU.
LBM_HD LBM_INLINE bool scaled_to_fix(double x, double factor, int64_t& out) {
#if LBM_ON_DEVICE
    const int up = (int)((uint64_t)__double_as_longlong(factor) >> 52) - 1023;
    return energy_to_fix_bits((uint64_t)__double_as_longlong(x), out, up);
#else
    return energy_to_fix(x * factor, out);
#endif
}

LBM_HD LBM_INLINE double energy_to_f64(int64_t v) { return (double)v * ENERGY_ULP; }

// Wrapping integer arithmetic of the energy update.
LBM_HD LBM_INLINE int64_t wrap_add(int64_t a, int64_t b) {
    return (int64_t)((uint64_t)a + (uint64_t)b);
}
LBM_HD LBM_INLINE int64_t wrap_sub(int64_t a, int64_t b) {
    return (int64_t)((uint64_t)a - (uint64_t)b);
}

// The work of the body force on a cell (docs/spec/force.md 2.3, F-D1): W = KE(rho, u) -
// KE(rho, w) with the kinetic energy of E, and W in the units of E (ENERGY_NONE if not
// representable). The impulse and its work belong to the same cell, so E - KE(rho, w) does
// not change by the force.
LBM_HD LBM_INLINE void work_of(double rho, const double* w, const double* u, double& work,
                               int64_t& work_e) {
    work = kinetic_energy(rho, u) - kinetic_energy(rho, w);
    if (!energy_to_fix(work, work_e)) work_e = ENERGY_NONE;
}

// E of a cell plus the work of its collision (F-D1): E without total energy stays so, a work
// that is not representable leaves the cell without total energy. The collision passes call
// it only for a step with a force (`forced`), so without one E is neither read nor written.
LBM_HD LBM_INLINE void add_work(int64_t* e, int64_t work_e) {
    if (*e == ENERGY_NONE) return;
    *e = work_e == ENERGY_NONE ? ENERGY_NONE : wrap_add(*e, work_e);
}

// ------------------------------------------------------------------ sensor and blend

LBM_HD LBM_INLINE double clamp01(double x) {
    if (x < 0.0) x = 0.0;
    if (x > 1.0) x = 1.0;
    return x;
}

// Sensor value psi and added bulk viscosity zeta_a of the velocity gradient G (spec 7).
LBM_HD LBM_INLINE void sensor_of(const double* G, double theta, const lbm_comp_params& prm,
                                 double& psi, double& zeta_a) {
    psi = 0.0;
    zeta_a = 0.0;
    if (!has(prm, LBM_COMP_SENSOR)) return;
    const double div = G[0] + G[4] + G[8];
    if (div >= 0.0) return;
    const double c = sound_speed(theta, prm.gamma);
    const double strength = -div / c;
    const double ramp = clamp01((strength - prm.sensor_s0) / (prm.sensor_s1 - prm.sensor_s0));
    if (ramp == 0.0) return;
    double p = ramp;
    if (has(prm, LBM_COMP_DUCROS)) {
        const double wx = G[5] - G[7];
        const double wy = G[6] - G[2];
        const double wz = G[1] - G[3];
        const double w2 = wx * wx + wy * wy + wz * wz;
        p = p * (div * div / (div * div + w2 + 1e-30));
    }
    psi = p;
    zeta_a = prm.c_beta * p * (-div);
}

// Blend factor of the schedule at Mach number m (lbm_comp::SigmaSchedule::at).
LBM_HD LBM_INLINE double schedule_at(const lbm_comp_params& prm, double m) {
    if (m <= 0.0) return prm.sched_s0;
    if (m < prm.sched_m1) return prm.sched_s0 + (prm.sched_s1 - prm.sched_s0) * m / prm.sched_m1;
    if (m <= prm.sched_m2) return prm.sched_s1;
    if (m < prm.sched_m3) {
        return prm.sched_s1 * (prm.sched_m3 - m) / (prm.sched_m3 - prm.sched_m2);
    }
    return 0.0;
}

// ------------------------------------------------------------------ collision

// g_b = 1 - (3/2)(gamma - 1).
LBM_HD LBM_INLINE double bulk_factor(const lbm_comp_params& prm) {
    return 1.0 - 1.5 * (prm.gamma - 1.0);
}

// Relaxation rates (lbm_comp::rates): omega1, omega2 and the total kinematic bulk viscosity.
LBM_HD LBM_INLINE void rates(const lbm_comp_params& prm, double theta, double nu_eff,
                             double zeta_a, double& omega1, double& omega2, double& zeta) {
    const double gb = bulk_factor(prm);
    omega1 = 1.0 / (nu_eff * 3.0 / theta + 0.5);
    if (prm.omega2 > 0.0) {
        omega2 = prm.omega2;
        zeta = (1.0 / prm.omega2 - 0.5) * theta * gb * (2.0 / 9.0) + zeta_a;
    } else {
        double z = prm.r_zeta * nu_eff;
        if (zeta_a != 0.0) z = z + zeta_a;
        omega2 = 1.0 / (z * 9.0 * 0.5 / (theta * gb) + 0.5);
        zeta = z;
    }
}

// One collision of the compressible operator (lbm_comp::collide): df[27] -> out[27].
// G[3 a + b] = d u_b / d x_a and grho[a] are read only when has_grad.
// Central moments with every cumulant of order three and more zero (collision.md section 5)
// from the density, the first central moments (k_x, k_y, k_z) and the second central moments
// A, B, Cc (xx, yy, zz as stored deviations), p, q, r (xy, xz, yz), then the inverse
// transform about u (section 6) into m[27] (lbm_comp::collide::closure). The collision
// writes minus the first central moments about the stored velocity w (zero up to rounding,
// docs/spec/force.md 2.2), the rebuild of a stored state zero about w.
LBM_HD LBM_INLINE void closure(double drho, double rho, double k_x, double k_y, double k_z,
                               double A, double B, double Cc, double p, double q, double r,
                               const double* u, double* m) {
    const double third = 1.0 / 3.0;
    const double ninth = 1.0 / 9.0;
    for (int i = 0; i < Q; ++i) m[i] = 0.0;
    m[0] = drho;
    m[1] = k_x;
    m[3] = k_y;
    m[9] = k_z;
    m[2] = A;
    m[6] = B;
    m[18] = Cc;
    m[4] = p;
    m[10] = q;
    m[12] = r;
    const double a2 = (A * B + (p * p) * 2.0 + (A + B) * third - drho * ninth) / rho;
    const double b2 = (A * Cc + (q * q) * 2.0 + (A + Cc) * third - drho * ninth) / rho;
    const double c2 = (B * Cc + (r * r) * 2.0 + (B + Cc) * third - drho * ninth) / rho;
    const double d1 = ((A + third) * r + (p * q) * 2.0) / rho;
    const double d2 = ((B + third) * q + (p * r) * 2.0) / rho;
    const double d3 = ((Cc + third) * p + (q * r) * 2.0) / rho;
    m[8] = a2;
    m[20] = b2;
    m[24] = c2;
    m[14] = d1;
    m[16] = d2;
    m[22] = d3;
    const double t1 = (A * c2 + B * b2 + Cc * a2 + (A + B + Cc) * ninth + (a2 + b2 + c2) * third +
                       (r * d1 + q * d2 + p * d3) * 4.0) /
                      rho;
    const double t2 = ((p * q * r) * 16.0 + (q * q * B + r * r * A + p * p * Cc) * 4.0 +
                       (4.0 / 3.0) * (p * p + q * q + r * r) + (A * B * Cc) * 2.0 +
                       (2.0 / 3.0) * (A * B + B * Cc + Cc * A) + (2.0 / 9.0) * (A + B + Cc)) /
                      (rho * rho);
    const double t3 = (drho - drho * drho) * (1.0 / 27.0) / (rho * rho);
    m[26] = t1 - t2 + t3;

    // inverse transform
    backward_ref(m, u[0], u[1], u[2]);
}

// x is the centre of the cell (docs/spec/force.md 2.4), read only with LBM_FORCE_FIELD. The
// body force enters as the shift w -> u = kick(w) of the velocity (force.md 2.2): second
// central moments about the stored velocity w, the first ones about w reflected (zero up to
// rounding), relaxation and inverse transform about u, the correction after the collision
// aimed at the momentum change rho (u - w), and the work W = KE(u) - KE(w) in `info`.
// `wale` false leaves WALE out: ex.nu then holds the whole viscosity of the cell (the wall
// law's or the Spalart-Allmaras model's eddy viscosity included), as the reference does with
// c_wale = 0.
LBM_HD LBM_INLINE void collide_with(const lbm_comp_params& prm, const double* df,
                                    const lbm_comp_extras& ex, const double* G,
                                    const double* grho, bool has_grad, const double* x,
                                    double* out, lbm_comp_collision& info, bool wale) {
    const double third = 1.0 / 3.0;
    const double one = 1.0;
    const double theta = ex.theta;
    const double gb = bulk_factor(prm);
    const bool thermal = theta != 1.0;
    const double* src = ex.source;
    const bool has_src = src[0] != 0.0 || src[1] != 0.0 || src[2] != 0.0;
    const bool galilean = has(prm, LBM_COMP_GALILEAN);
    const bool cubic_fd = has(prm, LBM_COMP_CUBIC_FD);

    // moments before collision
    const Moments rm = raw_moments_ref(df);
    const double drho = rm.m0;
    const double* j = rm.j;
    const double rho = one + drho;
    double w[3], u[3];
    raw_velocity(j, rho, w);
    kick_velocity(prm, x, w, u);
    const double mxx = rm.p[0] - w[0] * 2.0 * j[0] + rho * w[0] * w[0];
    const double myy = rm.p[1] - w[1] * 2.0 * j[1] + rho * w[1] * w[1];
    const double mzz = rm.p[2] - w[2] * 2.0 * j[2] + rho * w[2] * w[2];
    const double mxy = rm.p[3] - w[0] * j[1] - w[1] * j[0] + rho * w[0] * w[1];
    const double mxz = rm.p[4] - w[0] * j[2] - w[2] * j[0] + rho * w[0] * w[2];
    const double myz = rm.p[5] - w[1] * j[2] - w[2] * j[1] + rho * w[1] * w[2];
    const double k1[3] = {j[0] - rho * w[0], j[1] - rho * w[1], j[2] - rho * w[2]};

    // excess of the equilibrium normal moments over the isothermal ones
    const double e_theta = thermal ? rho * (theta - one) * third : 0.0;

    // non-equilibrium part about the theta equilibrium
    double nxx = mxx - drho * third;
    double nyy = myy - drho * third;
    double nzz = mzz - drho * third;
    if (thermal) {
        nxx = nxx - e_theta;
        nyy = nyy - e_theta;
        nzz = nzz - e_theta;
    }
    double nxy = mxy, nxz = mxz, nyz = myz;
    const double ux2 = u[0] * u[0], uy2 = u[1] * u[1], uz2 = u[2] * u[2];

    // relaxation rates
    const double nu_t = (wale && has_grad && prm.c_wale != 0.0) ? wale_ref(G, prm.c_wale) : 0.0;
    const double nu_eff = ex.nu + nu_t;
    double omega1, omega2, zeta;
    rates(prm, theta, nu_eff, ex.zeta_a, omega1, omega2, zeta);

    const double rt = rho * theta;
    const double rtg = rt * gb;

    // finite-difference stress and blending
    if (has_grad) {
        const double tr = G[0] + G[4] + G[8];
        const double cs = -(rt / omega1 * third);
        const double cd = cs * 2.0;
        const double cb = -(rtg / omega2 * (2.0 / 9.0)) * tr;
        const double fxy = cs * (G[1] + G[3]);
        const double fxz = cs * (G[2] + G[6]);
        const double fyz = cs * (G[5] + G[7]);
        double fxx = cd * (G[0] - tr * third) + cb;
        double fyy = cd * (G[4] - tr * third) + cb;
        double fzz = cd * (G[8] - tr * third) + cb;
        if (galilean && has(prm, LBM_COMP_FD_DEFECT) && !cubic_fd) {
            fxx = fxx + (rho * ux2 * G[0]) * 3.0 * 0.5;
            fyy = fyy + (rho * uy2 * G[4]) * 3.0 * 0.5;
            fzz = fzz + (rho * uz2 * G[8]) * 3.0 * 0.5;
            const double rx = ux2 * u[0] * grho[0];
            const double ry = uy2 * u[1] * grho[1];
            const double rz = uz2 * u[2] * grho[2];
            const double rmean = (rx + ry + rz) * third;
            fxx = fxx + (rx - rmean) / omega1 + rmean / omega2;
            fyy = fyy + (ry - rmean) / omega1 + rmean / omega2;
            fzz = fzz + (rz - rmean) / omega1 + rmean / omega2;
        }
        if (has_src) {
            fxx = fxx - src[0] * 0.5;
            fyy = fyy - src[1] * 0.5;
            fzz = fzz - src[2] * 0.5;
        }
        const double s = ex.sigma;
        const double t = one - s;
        nxx = s * nxx + t * fxx;
        nyy = s * nyy + t * fyy;
        nzz = s * nzz + t * fzz;
        nxy = s * nxy + t * fxy;
        nxz = s * nxz + t * fxz;
        nyz = s * nyz + t * fyz;
    }

    // relaxation, Galilean correction and defect source
    const double a = nxx - nyy;
    const double b = nxx - nzz;
    const double t = nxx + nyy + nzz;
    const double h1 = omega1 / rt * 0.5;
    const double h2 = omega2 / rtg * 0.5;
    double ad = a, bd = b, td = t;
    if (has_src) {
        ad = a + (src[0] - src[1]) * 0.5;
        bd = b + (src[0] - src[2]) * 0.5;
        td = t + (src[0] + src[1] + src[2]) * 0.5;
    }
    const double dx = -(h1 * (ad + bd)) - h2 * td;
    const double dy = dx + h1 * ad * 3.0;
    const double dz = dx + h1 * bd * 3.0;
    double a_star = (one - omega1) * a;
    double b_star = (one - omega1) * b;
    double t_star = (one - omega2) * t;
    if (galilean && !cubic_fd) {
        const double g1 = rho * (one - omega1 * 0.5);
        const double g2 = rho * (one - omega2 * 0.5);
        a_star = a_star - (g1 * (ux2 * dx - uy2 * dy)) * 3.0;
        b_star = b_star - (g1 * (ux2 * dx - uz2 * dz)) * 3.0;
        t_star = t_star - (g2 * (ux2 * dx + uy2 * dy + uz2 * dz)) * 3.0;
    }
    if (has_src) {
        const double s1 = one - omega1 * 0.5;
        const double s2 = one - omega2 * 0.5;
        a_star = a_star + s1 * (src[0] - src[1]);
        b_star = b_star + s1 * (src[0] - src[2]);
        t_star = t_star + s2 * (src[0] + src[1] + src[2]);
    }
    double n0 = (a_star + b_star + t_star) * third;
    double n1 = (t_star - a_star * 2.0 + b_star) * third;
    double n2 = (t_star + a_star - b_star * 2.0) * third;
    const double p = (one - omega1) * nxy;
    const double q = (one - omega1) * nxz;
    const double r = (one - omega1) * nyz;

    // post-collision second moments
    double A = n0 + drho * third;
    double B = n1 + drho * third;
    double Cc = n2 + drho * third;
    if (thermal) {
        A = A + e_theta;
        B = B + e_theta;
        Cc = Cc + e_theta;
    }

    // higher moments, cumulants of order three and more zero, and the inverse transform
    double m[Q];
    closure(drho, rho, -k1[0], -k1[1], -k1[2], A, B, Cc, p, q, r, u, m);
    if (has(prm, LBM_COMP_POST_CORRECTION)) {
        const double kick[3] = {u[0] - w[0], u[1] - w[1], u[2] - w[2]};
        post_correction(df, rho, kick, m);
    }
    for (int i = 0; i < Q; ++i) out[i] = m[i];

    info.drho = drho;
    info.u[0] = u[0];
    info.u[1] = u[1];
    info.u[2] = u[2];
    info.omega1 = omega1;
    info.omega2 = omega2;
    info.nu_t = nu_t;
    info.zeta = zeta;
    info.work = 0.0;
    info.work_e = 0;
    if (forced(prm)) work_of(rho, w, u, info.work, info.work_e);
}

LBM_HD LBM_INLINE void collide(const lbm_comp_params& prm, const double* df,
                               const lbm_comp_extras& ex, const double* G, const double* grho,
                               bool has_grad, const double* x, double* out,
                               lbm_comp_collision& info) {
    collide_with(prm, df, ex, G, grho, has_grad, x, out, info, true);
}

} // namespace comp
} // namespace lbm
