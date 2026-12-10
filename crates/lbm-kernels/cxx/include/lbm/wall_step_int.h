// The wall-node stages in integer arithmetic (LBM_STORAGE_INT64, docs/spec/wall_kernel.md
// section 9): the counterpart of wall_step.h for a level whose F slots, M buffer and the
// wall level's secondary buffers hold int64 of the small format (fixedpoint.md, s = k.s).
//
//   K1 macroscopic values: ik::macro_of, as phase (a) of a fluid cell, with R1 and R2.
//   K2 wall function, K4 reflection, K5 mass exchange: the fp64 stages of wall_step.h,
//      reading M and the post-collision values through StorageFx64(s) (to_f64).
//   K3 collision: the integer collision (ik::collide) of the node's own distribution, with
//      the gradients of section 5.2 of fixedpoint.md from the table's neighbours (the
//      one-sided rule of wall-model nodes in the same integer operations) and, in wall-law
//      nodes, the eddy viscosity of wall.md 5.3 in fp64. The post-collision values are
//      int64; those sent to regular cells are copied exactly.
//   K6 gather: values received from one sender (IN_COPY) or from a regular cell
//      (IN_REGULAR) are exact integers; a sum over links or a reflected value (IN_SUM,
//      IN_REFLECT) is one fp64 sum and one to_fix. The mass-exchange increment dr w_q is
//      added to the fp64 sum, or as one to_fix of its own to the exact integers.
//
// Every stage returns the range bits of fixedpoint.md section 9 (R1 to R5, and the wrapped
// bit with LBM_CHECK_FULL). An fp64 value is tested against R5 before its conversion; a value
// outside is written as zero (the step is void then, and both devices write the same).
#pragma once

#include "step_int.h"
#include "wall_step.h"

namespace lbm {
namespace wall {

LBM_HD LBM_INLINE const int64_t* as_i64(const void* p) { return static_cast<const int64_t*>(p); }
LBM_HD LBM_INLINE int64_t* as_i64(void* p) { return static_cast<int64_t*>(p); }

// The integer F slot of direction q of node `ref`.
LBM_HD LBM_INLINE int64_t fi_load(const void* f, const void* s, int64_t ref, int q) {
    return ref >= 0 ? as_i64(f)[f_index(ref, q)] : as_i64(s)[s_index(ref, q)];
}

LBM_HD LBM_INLINE void fi_store(void* f, void* s, int64_t ref, int q, int64_t v) {
    if (ref >= 0) {
        as_i64(f)[f_index(ref, q)] = v;
    } else {
        as_i64(s)[s_index(ref, q)] = v;
    }
}

// Value k of the integer M of node `ref`.
LBM_HD LBM_INLINE int64_t mi_load(const Buffers& b, int64_t ref, int k) {
    return ref >= 0 ? as_i64(b.m)[m_index(ref, k)] : as_i64(b.s_m)[(size_t)(-1 - ref) * MACRO + k];
}

LBM_HD LBM_INLINE void mi_store(const Buffers& b, int64_t ref, int k, int64_t v) {
    if (ref >= 0) {
        as_i64(b.m)[m_index(ref, k)] = v;
    } else {
        as_i64(b.s_m)[(size_t)(-1 - ref) * MACRO + k] = v;
    }
}

// to_fix(x, s) of an fp64 value written into F, with R5 of direction q: a value outside
// |x| <= 2^-r5_exp(q) (or not a number) sets RANGE_R5 and is written as zero.
LBM_HD LBM_INLINE int64_t fix_checked(double x, int q, int s, uint32_t& flags) {
    const double lim = 1.0 / (double)((uint64_t)1 << ik::r5_exp(q));
    if (!(fabs(x) <= lim)) {
        flags |= ik::RANGE_R5;
        return 0;
    }
    return fx_from_f64(x, s);
}

// fix_checked() that also adds the rounding remainder x 2^s - fix(x) to `res` (units of
// 2^-s). The remainder is exact: x 2^s is exact, and either |x 2^s| < 2^53, where x 2^s and its
// nearest integer differ exactly, or x 2^s is an integer. An out-of-range x adds nothing.
LBM_HD LBM_INLINE int64_t fix_carry(double x, int q, int s, uint32_t& flags, double& res) {
    const double lim = 1.0 / (double)((uint64_t)1 << ik::r5_exp(q));
    if (!(fabs(x) <= lim)) {
        flags |= ik::RANGE_R5;
        return 0;
    }
    const double xs = x * (double)((uint64_t)1 << s);
    const int64_t v = round_to_i64(xs);
    res += xs - (double)v;
    return v;
}

// ------------------------------------------------------------------ K1 macroscopic values

template <int CHECK>
LBM_HD LBM_INLINE uint32_t k1_macro_int(const Table& t, const Buffers& b, const lbm_int_consts& k,
                                        int64_t i) {
    using V = typename ik::ValueOf<CHECK>::type;
    const int64_t ref = t.node_slot[i];
    const int64_t fr = f_ref(t, b, i);
    V f[Q];
    for (int q = 0; q < Q; ++q) f[q] = V(fi_load(b.f_src, b.s_src, fr, q));
    const ik::Moments<V> mo = ik::raw_moments(f);
    const ik::Ops o{k.s, k.w};
    uint32_t flags = 0;
    double xb[3];
    const ik::Macro<V> mac = ik::macro_of(k, o, mo.m0, mo.j, CHECK != LBM_CHECK_NONE, flags,
                                          node_centre(t, k.force, i, xb));
    mi_store(b, ref, 0, ik::raw(mac.drho));
    mi_store(b, ref, 1, ik::raw(mac.u[0]));
    mi_store(b, ref, 2, ik::raw(mac.u[1]));
    mi_store(b, ref, 3, ik::raw(mac.u[2]));
    if (ik::bad_of(mac.drho) | ik::bad_of(mac.u[0]) | ik::bad_of(mac.u[1]) | ik::bad_of(mac.u[2])) {
        flags |= ik::RANGE_WRAPPED;
    }
    return flags;
}

// ------------------------------------------------------------------ K3 collision

// A gradient neighbour in integers: a node with its M, or a solid wall moving with UW =
// to_fix(u_w, s) (a wall row outside the working range counts as R2 and stands still).
template <class V>
struct NbInt {
    bool wall;
    V drho;
    V u[3];
};

template <class V>
LBM_HD LBM_INLINE NbInt<V> neighbour_int(const Table& t, const Buffers& b, const lbm_int_consts& k,
                                         int64_t i, int side, uint32_t& flags) {
    NbInt<V> r;
    const uint32_t w = t.grad_wall[6 * i + side];
    if (w != NO_WALL) {
        int64_t uw[3];
        if (!ik::wall_velocity(t.uw + 3 * (size_t)w, k.s, uw)) flags |= ik::RANGE_R2;
        r.wall = true;
        r.drho = V(0);
        r.u[0] = V(uw[0]);
        r.u[1] = V(uw[1]);
        r.u[2] = V(uw[2]);
    } else {
        const int64_t ref = t.grad_ref[6 * i + side];
        r.wall = false;
        r.drho = V(mi_load(b, ref, 0));
        r.u[0] = V(mi_load(b, ref, 1));
        r.u[1] = V(mi_load(b, ref, 2));
        r.u[2] = V(mi_load(b, ref, 3));
    }
    return r;
}

// gradient_node() of wall_step.h in the integer operations of ik::gradient_axis: central
// difference half(up - um) between nodes; next to a wall of a no-slip body (u - u_w) +
// (u_p - u_w) / 3 with the constant k.third; one-sided differences of a wall-model node;
// the density towards a wall is the node's own. `u` and `drho` are the node's values.
template <class V>
LBM_HD LBM_INLINE uint32_t gradient_node_int(const Table& t, const Buffers& b,
                                             const lbm_int_consts& k, int64_t i, const V* u,
                                             V drho, V* g, V* grho) {
    uint32_t flags = 0;
    const bool modelled = (t.kind[i] & KIND_WALL_MODEL) != 0;
    for (int a = 0; a < 3; ++a) {
        const NbInt<V> mn = neighbour_int<V>(t, b, k, i, 2 * a, flags);
        const NbInt<V> pl = neighbour_int<V>(t, b, k, i, 2 * a + 1, flags);
        V* ga = g + 3 * a;
        for (int c = 0; c < 3; ++c) {
            const V um = mn.u[c], up = pl.u[c];
            V v;
            if (modelled && mn.wall && !pl.wall) {
                v = up - u[c];
            } else if (modelled && !mn.wall && pl.wall) {
                v = u[c] - um;
            } else if (modelled && mn.wall && pl.wall) {
                v = V(0);
            } else if (!mn.wall && !pl.wall) {
                v = ik::half(up - um);
            } else if (mn.wall && !pl.wall) {
                v = (u[c] - um) + ik::mul_cold(up - um, k.third, k.w);
            } else if (!mn.wall && pl.wall) {
                v = (up - u[c]) + ik::mul_cold(up - um, k.third, k.w);
            } else {
                v = up - um;
            }
            ga[c] = v;
        }
        const V rm = mn.wall ? drho : mn.drho;
        const V rp = pl.wall ? drho : pl.drho;
        grho[a] = ik::half(rp - rm);
    }
    return flags;
}

// Collision of node i: ik::collide of its own distribution, with the gradients above and
// the eddy viscosity of the wall law (5.3, fp64) in wall-law nodes and WALE (from the
// integer gradient) elsewhere, as the regular kernel's GRAD_RUNTIME copy turns a viscosity
// into coefficients (rates_of_nu_t). Post-collision values to `post` (int64) and, exactly,
// into F at t + 1 of the regular cells the node sends to.
template <int CHECK>
LBM_HD LBM_INLINE uint32_t k3_collide_int(const Table& t, const Buffers& b, const StepParams& sp,
                                          const lbm_int_consts& k, int64_t i) {
    using V = typename ik::ValueOf<CHECK>::type;
    const bool check = CHECK != LBM_CHECK_NONE;
    const int64_t fr = f_ref(t, b, i);
    V f[Q];
    for (int q = 0; q < Q; ++q) f[q] = V(fi_load(b.f_src, b.s_src, fr, q));
    const ik::Moments<V> mo = ik::raw_moments(f);
    const ik::Ops o{k.s, k.w};
    uint32_t flags = 0;
    double xb[3];
    const ik::Macro<V> mac = ik::macro_of(k, o, mo.m0, mo.j, check, flags,
                                          node_centre(t, k.force, i, xb));
    const bool has_grad = k.use_grad != 0;
    V g[9], grho[3];
    for (int a = 0; a < 9; ++a) g[a] = V(0);
    for (int a = 0; a < 3; ++a) grho[a] = V(0);
    if (has_grad) {
        const uint32_t r2 = gradient_node_int(t, b, k, i, mac.u, mac.drho, g, grho);
        if (check) flags |= r2;
    }
    ik::Rates rt = ik::base_rates(k);
    double nu_t = 0.0;
    if (k.wale) {
        if (t.kind[i] & KIND_WALL_LAW) {
            const double yp = t.wall_y[i] * b.u_tau[i] / k.nu;
            nu_t = k.nu * eddy_ratio(sp.law, yp);
        } else {
            nu_t = ik::wale_of(k, g);
        }
        const uint32_t r4 = ik::rates_of_nu_t<V>(k, o, nu_t, rt);
        if (check) flags |= r4;
    }
    V ra[3];
    ik::collide(k, rt, mo, mac, g, grho, has_grad, check, f, ra, flags);
    uint32_t bad = 0;
    for (int q = 0; q < Q; ++q) bad |= ik::bad_of(f[q]);
    if (bad) flags |= ik::RANGE_WRAPPED;
    int64_t* post = as_i64(static_cast<void*>(b.post)) + (size_t)Q * i;
    for (int q = 0; q < Q; ++q) post[q] = ik::raw(f[q]);
    b.nu_t[i] = nu_t;
    for (int q = 0; q < Q; ++q) {
        const int64_t os = t.out_slot[(size_t)Q * i + q];
        if (os >= 0) {
            const size_t at = b.aa != AA_NONE ? aa_link_place(b, os, q) : f_index(os, q);
            as_i64(b.f_dst)[at] = ik::raw(f[q]);
        }
    }
    return flags;
}

// ------------------------------------------------------------------ K6 gather

// F of node i at t + 1 (k6_gather of wall_step.h) in integers.
template <int CHECK>
LBM_HD LBM_INLINE uint32_t k6_gather_int(const Table& t, const Buffers& b, const lbm_int_consts& k,
                                         int64_t i) {
    const bool check = CHECK != LBM_CHECK_NONE;
    const int s = k.s;
    const int64_t ref = t.node_slot[i];
    const int64_t fr = f_ref(t, b, i);
    const double* refl = b.refl + (size_t)Q * i;
    const int64_t* post = as_i64(static_cast<const void*>(b.post));
    double dr = 0.0;
    if (t.kind[i] & KIND_MASS) {
        dr = b.dm[i] / t.mass_vbar[i];
        for (int64_t e = t.adj_start[i]; e < t.adj_start[i + 1]; ++e) {
            const int64_t j = t.adj_node[e];
            if (j != ADJ_OPEN) dr += b.dm[j] / t.mass_vbar[j];
        }
    }
    uint32_t flags = 0;
    int64_t dst[Q];
    // the remainders of this node's roundings, plus the one carried from the last step
    double res = b.carry[i];
    for (int q = 0; q < Q; ++q) {
        const size_t iq = (size_t)Q * i + q;
        const uint8_t c = t.in_case[iq];
        if (c == IN_REGULAR || c == IN_COPY) {
            int64_t v;
            if (c == IN_COPY) {
                v = post[(size_t)Q * t.in_node[t.in_start[iq]] + q];
            } else if (b.aa != AA_NONE && ref >= 0) {
                v = as_i64(b.f_dst)[aa_link_place(b, ref, q)];
            } else {
                v = fi_load(b.f_dst, b.s_dst, fr, q);
            }
            if (dr != 0.0) {
                // wraps instead of overflowing; R5 below catches a value that left the range
                v = (int64_t)((uint64_t)v + (uint64_t)fix_carry(dr * dir_weight(q), q, s, flags, res));
            }
            dst[q] = v;
        } else {
            double acc;
            if (c == IN_REFLECT) {
                acc = refl[Q - 1 - q];
            } else {
                acc = 0.0;
                for (int64_t l = t.in_start[iq]; l < t.in_start[iq + 1]; ++l) {
                    acc += t.in_w[l] * fx_to_f64(post[(size_t)Q * t.in_node[l] + q], s);
                }
                const double rw = t.refl_w[iq];
                if (rw > 0.0) acc += rw * refl[Q - 1 - q];
            }
            if (dr != 0.0) acc += dr * dir_weight(q);
            dst[q] = fix_carry(acc, q, s, flags, res);
        }
    }
    // The whole units of the remainder go to the rest population (mass only, no momentum);
    // what is left, |r| <= 1/2, waits for the next step. The node's mass then never differs
    // from the unrounded sums by more than half a unit, however long it runs (9.2).
    const int64_t whole = round_to_i64(res);
    dst[Q_REST] = (int64_t)((uint64_t)dst[Q_REST] + (uint64_t)whole);
    b.carry[i] = res - (double)whole;
    if (check) {
        uint64_t out = 0;
        for (int q = 0; q < Q; ++q) out |= ik::outside(dst[q], s - ik::r5_exp(q));
        if (out) flags |= ik::RANGE_R5;
    }
    b.drho[i] = dr;
    for (int q = 0; q < Q; ++q) fi_store(b.f_dst, b.s_dst, fr, q, dst[q]);
    return flags;
}

// ------------------------------------------------------------------ one stage

// Stage `stage` (MACRO..GATHER) of node i in integers; returns the range bits (R5 of the
// fp64 conversions is always tested: an unchecked conversion could differ between devices).
template <int CHECK>
LBM_HD LBM_INLINE uint32_t run_stage_int(int32_t stage, const Table& t, const Buffers& b,
                                         const StepParams& sp, const lbm_int_consts& k,
                                         int64_t i) {
    const StorageFx64 mv(k.s);
    switch (stage) {
    case STAGE_MACRO: return k1_macro_int<CHECK>(t, b, k, i);
    case STAGE_WALL_FUNCTION: k2_wall_function(t, b, sp, mv, i); return 0;
    case STAGE_COLLIDE: return k3_collide_int<CHECK>(t, b, sp, k, i);
    case STAGE_REFLECT: k4_reflect(t, b, mv, i); return 0;
    case STAGE_MASS: k5_mass(t, b, i); return 0;
    case STAGE_GATHER: return k6_gather_int<CHECK>(t, b, k, i);
    default: return 0;
    }
}

} // namespace wall
} // namespace lbm
