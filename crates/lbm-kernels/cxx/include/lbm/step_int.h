// The two phases of a time step in integer arithmetic (LBM_STORAGE_INT64), per cell
// (docs/spec/fixedpoint.md sections 4 to 6 and 9): the counterpart of step.h. F slots and
// the M buffer hold int64 in the small format.
//
// CHECK is an lbm_int_check: 0 tests nothing, 1 tests the working range R1 to R5 of
// section 9, 2 does that with the Chk value type, which also marks every sum and product
// that leaves 64 bits.
#pragma once

#include "intk.h"
#include "variant.h"
#include "wale_int.h"

namespace lbm {
namespace ik {

// Buffers of one level. Device pointers on the GPU.
struct View {
    const int64_t* f_src;  // [P][27][64], pre-collision deviations at time t
    int64_t* f_dst;        // same shape, receives time t+1
    int64_t* m;            // [P][4][64]: drho, ux, uy, uz
    const uint8_t* flags;  // [P][64]
    const nbr_t* nbr;    // [P][27], -1 where there is no patch
    const double* wall_u;  // [n_wall][3], fp64
    double* nu_t;          // [P][64] eddy viscosity of the step (GRAD_WALE_STORED), or null
    // ==================== wall nodes: begin (docs/spec/wall_kernel.md W3)
    // [P]: bit c set when cell c of patch p is the first node of a wall node, which the wall
    // stages (wall_step_int.h) collide and push instead of phase (b); null = no wall nodes.
    // The one-buffer phases (step_aa_int.h) skip the marked cells in phase (a) too (W3b).
    const uint64_t* wall_mask;
    // ==================== wall nodes: end
    // [P][3]: the patch origins in the frame of the body force (force.md 2.4, F-D2), read
    // only with LBM_FORCE_FIELD; may be null otherwise.
    const int32_t* origin;
};

// ==================== wall nodes: begin (docs/spec/wall_kernel.md W3)
// True when phase (b) leaves cell c of patch p to the wall stages.
LBM_HD LBM_INLINE bool wall_node_cell(const View& v, patch_t p, uint32_t c) {
    return v.wall_mask != nullptr && ((v.wall_mask[p] >> c) & 1u) != 0;
}
// ==================== wall nodes: end

template <int CHECK>
struct ValueOf {
    using type = I64;
};
template <>
struct ValueOf<LBM_CHECK_FULL> {
    using type = Chk;
};

// The row `t` of the wall table as UW of the specification: to_fix(u_w, s), the nearest
// integer of u_w 2^s with ties to even. The table itself stays fp64 in the buffers. A row
// with a component above 1/4 or not a number is outside the working range: the conversion
// is not made, UW is zero and false is returned.
LBM_HD LBM_INLINE bool wall_velocity(const double* t, int s, int64_t* uw) {
    const double scale = (double)((uint64_t)1 << s);
    const bool ok = fabs(t[0]) <= 0.25 && fabs(t[1]) <= 0.25 && fabs(t[2]) <= 0.25;
    uw[0] = ok ? round_to_i64(t[0] * scale) : 0;
    uw[1] = ok ? round_to_i64(t[1] * scale) : 0;
    uw[2] = ok ? round_to_i64(t[2] * scale) : 0;
    return ok;
}

// The paths that only cells next to a wall take are kept out of line in the kernels, with
// scalar arguments: inlined 26 times, they cost every cell registers and code.

// The moving-wall term of section 6 for the direction (cx, cy, cz): sym(c . UW, uu(rho, c6))
// with UW from the row `t` of the wall table and c6 = 6 w_q. Zero for a wall at rest.
template <class V>
LBM_HD LBM_INLINE V wall_term_inline(const double* t, int s, int w, int cx, int cy, int cz, V rho,
                                     int64_t c6) {
    int64_t uw[3];
    wall_velocity(t, s, uw);
    V cu = V(0);
    if (cx > 0) cu = cu + V(uw[0]);
    if (cx < 0) cu = cu - V(uw[0]);
    if (cy > 0) cu = cu + V(uw[1]);
    if (cy < 0) cu = cu - V(uw[1]);
    if (cz > 0) cu = cu + V(uw[2]);
    if (cz < 0) cu = cu - V(uw[2]);
    if (raw(cu) == 0) return V(0);
    const Ops o{s, w};
    return o.sym(cu, o.uu(rho, c6));
}

static LBM_HD LBM_NOINLINE int64_t wall_term_raw(const double* t, int s, int w, int cx, int cy,
                                                 int cz, int64_t rho, int64_t c6) {
    return wall_term_inline(t, s, w, cx, cy, cz, I64(rho), c6).v;
}

LBM_HD LBM_INLINE I64 wall_term(const double* t, int s, int w, int cx, int cy, int cz, I64 rho,
                                int64_t c6) {
    return I64(wall_term_raw(t, s, w, cx, cy, cz, rho.v, c6));
}
LBM_HD LBM_INLINE Chk wall_term(const double* t, int s, int w, int cx, int cy, int cz, Chk rho,
                                int64_t c6) {
    return wall_term_inline(t, s, w, cx, cy, cz, rho, c6);
}

// mul(a, b, shift) for the gradient next to a wall.
static LBM_HD LBM_NOINLINE int64_t mul_cold_raw(int64_t a, int64_t b, int shift) {
    return fx_mul(a, b, shift);
}
LBM_HD LBM_INLINE I64 mul_cold(I64 a, int64_t b, int shift) {
    return I64(mul_cold_raw(a.v, b, shift));
}
LBM_HD LBM_INLINE Chk mul_cold(Chk a, int64_t b, int shift) { return mul(a, Chk(b), shift); }

// Loads the 27 stored values of cell (p, c).
template <class V>
LBM_HD LBM_INLINE void load_cell(const View& v, patch_t p, uint32_t c, V* f) {
    const size_t base = (size_t)p * F_PER_PATCH + c;
    for (int q = 0; q < Q; ++q) f[q] = V(v.f_src[base + (size_t)q * PATCH_CELLS]);
}

// Phase (a) for one cell (section 4). Fluid: drho and u from the cell's own distribution,
// with R1 and R2. Solid: drho = 0 and the wall velocity; a wall outside the working range
// counts as R2 and stands still. Inactive: M is left untouched. Returns the range bits.
template <int CHECK>
LBM_HD LBM_INLINE uint32_t macro_cell(const View& v, const lbm_int_consts& k, patch_t p,
                                      uint32_t c) {
    using V = typename ValueOf<CHECK>::type;
    const bool check = CHECK != LBM_CHECK_NONE;
    const uint8_t flag = v.flags[(size_t)p * PATCH_CELLS + c];
    if (flag == FLAG_INACTIVE) return 0;
    int64_t* m = v.m + (size_t)p * M_PER_PATCH + c;
    if (flag != FLAG_FLUID) {
        int64_t uw[3];
        const bool ok = wall_velocity(v.wall_u + 3 * (size_t)(flag - 1), k.s, uw);
        m[0] = 0;
        m[PATCH_CELLS] = uw[0];
        m[2 * PATCH_CELLS] = uw[1];
        m[3 * PATCH_CELLS] = uw[2];
        return check && !ok ? RANGE_R2 : 0u;
    }
    V f[Q];
    load_cell(v, p, c, f);
    const Moments<V> mo = raw_moments(f);
    const Ops o{k.s, k.w};
    uint32_t flags = 0;
    double x[3];
    const Macro<V> mac = macro_of(k, o, mo.m0, mo.j, check, flags,
                                  force::centre_at(k.force, v.origin, p, c, x));
    m[0] = raw(mac.drho);
    m[PATCH_CELLS] = raw(mac.u[0]);
    m[2 * PATCH_CELLS] = raw(mac.u[1]);
    m[3 * PATCH_CELLS] = raw(mac.u[2]);
    if (bad_of(mac.drho) | bad_of(mac.u[0]) | bad_of(mac.u[1]) | bad_of(mac.u[2])) {
        flags |= RANGE_WRAPPED;
    }
    return flags;
}

// One axis of the gradients at cell (p, c) (section 5.2): g[b] = d u_b / d x_axis and
// *grho = d rho / d x_axis, from M. `u` and `drho` are the cell's own values, needed next
// to a wall. A solid neighbour stands for a wall on the shared cell face, moving with the
// velocity in its M entry. A cell of a missing patch is a solid at rest (FLAG_MISSING,
// UW = 0). An inactive neighbour on either side leaves the whole axis zero.
template <class V>
LBM_HD LBM_INLINE void gradient_axis(const View& v, const lbm_int_consts& k, patch_t p,
                                     uint32_t c, int axis, const V* u, V drho, V* g, V* grho) {
    const uint32_t stride = 1u << (2 * axis);
    const uint32_t coord = (c >> (2 * axis)) & 3u;
    const int slot = axis == 0 ? 1 : axis == 1 ? 3 : 9;
    // the centre slot of the neighbour table holds p itself
    const bool first = coord == 0, last = coord == 3;
    const patch_t pm = v.nbr[(size_t)p * NBR + (first ? NBR_SELF - slot : NBR_SELF)];
    const patch_t pp = v.nbr[(size_t)p * NBR + (last ? NBR_SELF + slot : NBR_SELF)];
    const uint32_t cm = first ? c + 3 * stride : c - stride;
    const uint32_t cp = last ? c - 3 * stride : c + stride;
    g[0] = V(0);
    g[1] = V(0);
    g[2] = V(0);
    *grho = V(0);
    const bool miss_m = pm < 0, miss_p = pp < 0;
    const uint8_t fm = miss_m ? FLAG_MISSING : v.flags[(size_t)pm * PATCH_CELLS + cm];
    const uint8_t fp = miss_p ? FLAG_MISSING : v.flags[(size_t)pp * PATCH_CELLS + cp];
    if (fm == FLAG_INACTIVE || fp == FLAG_INACTIVE) return;
    // M of a missing cell is not read: it would be drho = 0 and u = 0
    const int64_t* mm = v.m + (miss_m ? 0 : (size_t)pm * M_PER_PATCH + cm);
    const int64_t* mp = v.m + (miss_p ? 0 : (size_t)pp * M_PER_PATCH + cp);
    const bool wall_m = fm != FLAG_FLUID;
    const bool wall_p = fp != FLAG_FLUID;
    // towards a wall the density is the cell's own: zero between two walls
    const V rm = wall_m ? drho : V(mm[0]);
    const V rp = wall_p ? drho : V(mp[0]);
    *grho = half(rp - rm);
    for (int b = 0; b < 3; ++b) {
        const V um = miss_m ? V(0) : V(mm[(size_t)(1 + b) * PATCH_CELLS]);
        const V up = miss_p ? V(0) : V(mp[(size_t)(1 + b) * PATCH_CELLS]);
        if (!wall_m && !wall_p) {
            g[b] = half(up - um);
        } else if (!wall_p) { // wall on the minus side: (u - u_w) + (u_p - u_w) / 3
            g[b] = (u[b] - um) + mul_cold(up - um, k.third, k.w);
        } else if (!wall_m) { // wall on the plus side: (u_w - u) + (u_w - u_m) / 3
            g[b] = (up - u[b]) + mul_cold(up - um, k.third, k.w);
        } else { // walls on both sides
            g[b] = up - um;
        }
    }
}

// gradient_axis() of a cell of an interior patch, where both neighbours are fluid: the
// central difference.
template <class V>
LBM_HD LBM_INLINE void gradient_axis_interior(const View& v, patch_t p, uint32_t c, int axis, V* g,
                                              V* grho) {
    const uint32_t stride = 1u << (2 * axis);
    const uint32_t coord = (c >> (2 * axis)) & 3u;
    const int slot = axis == 0 ? 1 : axis == 1 ? 3 : 9;
    const bool first = coord == 0, last = coord == 3;
    const patch_t pm = v.nbr[(size_t)p * NBR + (first ? NBR_SELF - slot : NBR_SELF)];
    const patch_t pp = v.nbr[(size_t)p * NBR + (last ? NBR_SELF + slot : NBR_SELF)];
    const uint32_t cm = first ? c + 3 * stride : c - stride;
    const uint32_t cp = last ? c - 3 * stride : c + stride;
    const int64_t* mm = v.m + (size_t)pm * M_PER_PATCH + cm;
    const int64_t* mp = v.m + (size_t)pp * M_PER_PATCH + cp;
    *grho = half(V(mp[0]) - V(mm[0]));
    for (int b = 0; b < 3; ++b) {
        g[b] = half(V(mp[(size_t)(1 + b) * PATCH_CELLS]) - V(mm[(size_t)(1 + b) * PATCH_CELLS]));
    }
}

// The gradients of a cell of a patch of the kind CELLS: g[3 a + b] = d u_b / d x_a and
// grho[a] = d rho / d x_a.
template <int CELLS, class V>
LBM_HD LBM_INLINE void gradients_of(const View& v, const lbm_int_consts& k, patch_t p, uint32_t c,
                                    const V* u, V drho, V* g, V* grho) {
    if constexpr (CELLS == CELLS_INTERIOR) {
        gradient_axis_interior(v, p, c, 0, g, grho);
        gradient_axis_interior(v, p, c, 1, g + 3, grho + 1);
        gradient_axis_interior(v, p, c, 2, g + 6, grho + 2);
    } else {
        gradient_axis(v, k, p, c, 0, u, drho, g, grho);
        gradient_axis(v, k, p, c, 1, u, drho, g + 3, grho + 1);
        gradient_axis(v, k, p, c, 2, u, drho, g + 6, grho + 2);
    }
}

// Sends the post-collision value of direction QD from fluid cell (p, c) (section 6). Fluid
// target: the value arrives there. Solid target: half-way bounce-back, the value returns to
// the sender in the opposite direction less sym(c_q . UW, uu(rho, 6 w_q)), and is tested
// against R5. A cell of a missing patch is such a target at rest (FLAG_MISSING, UW = 0).
// Inactive target: the value is dropped. Returns range bits.
template <int QD, class V>
LBM_HD LBM_INLINE uint32_t push_dir(const View& v, const lbm_int_consts& k, patch_t p,
                                    uint32_t c, V value, V rho, bool check) {
    if constexpr (QD == Q_REST) {
        v.f_dst[((size_t)p * Q + Q_REST) * PATCH_CELLS + c] = raw(value);
        return 0;
    } else {
        constexpr int cx = dir_cx(QD), cy = dir_cy(QD), cz = dir_cz(QD);
        const int x = (int)(c & 3u) + cx;
        const int y = (int)((c >> 2) & 3u) + cy;
        const int z = (int)(c >> 4) + cz;
        const int slot = ((x >> 2) + 1) + 3 * ((y >> 2) + 1) + 9 * ((z >> 2) + 1);
        const uint32_t tc = (uint32_t)((x & 3) + 4 * (y & 3) + 16 * (z & 3));
        const patch_t pn = v.nbr[(size_t)p * NBR + slot];
        const uint8_t flag = pn < 0 ? FLAG_MISSING : v.flags[(size_t)pn * PATCH_CELLS + tc];
        if (flag == FLAG_FLUID) {
            v.f_dst[((size_t)pn * Q + QD) * PATCH_CELLS + tc] = raw(value);
            return 0;
        }
        if (flag == FLAG_INACTIVE) return 0;
        constexpr int cls = (cx != 0) + (cy != 0) + (cz != 0) - 1; // face, edge, corner
        // the term of a wall at rest is zero, as wall_term() of a zero row gives
        const V term = pn < 0 ? V(0)
                              : wall_term(v.wall_u + 3 * (size_t)(flag - 1), k.s, k.w, cx, cy,
                                          cz, rho, k.six_w[cls]);
        const V back = value - term;
        v.f_dst[((size_t)p * Q + (Q - 1 - QD)) * PATCH_CELLS + c] = raw(back);
        uint32_t flags = bad_of(back) ? RANGE_WRAPPED : 0u;
        if (check && outside(raw(back), k.s - r5_exp(QD))) flags |= RANGE_R5;
        return flags;
    }
}

// push_dir() from a cell of an interior patch, whose every target is a fluid cell.
template <int QD, class V>
LBM_HD LBM_INLINE void push_dir_interior(const View& v, patch_t p, uint32_t c, V value) {
    if constexpr (QD == Q_REST) {
        v.f_dst[((size_t)p * Q + Q_REST) * PATCH_CELLS + c] = raw(value);
    } else {
        constexpr int cx = dir_cx(QD), cy = dir_cy(QD), cz = dir_cz(QD);
        const int x = (int)(c & 3u) + cx;
        const int y = (int)((c >> 2) & 3u) + cy;
        const int z = (int)(c >> 4) + cz;
        const int slot = ((x >> 2) + 1) + 3 * ((y >> 2) + 1) + 9 * ((z >> 2) + 1);
        const uint32_t tc = (uint32_t)((x & 3) + 4 * (y & 3) + 16 * (z & 3));
        const patch_t pn = v.nbr[(size_t)p * NBR + slot];
        v.f_dst[((size_t)pn * Q + QD) * PATCH_CELLS + tc] = raw(value);
    }
}

// Sections 5.2 to 5.7 for one cell from its moments, in the gradient variant GRAD
// (variant.h): gradients given, coefficients of the cell, collision. With
// GRAD_WALE_STORED the eddy viscosity is `nu_t`, which the subgrid pass computed from the
// same gradient; otherwise `nu_t` is not read.
template <int GRAD, class V>
LBM_HD LBM_INLINE void collide_cell_v(const lbm_int_consts& k, const Moments<V>& mo,
                                      const Macro<V>& mac, const V* g, const V* grho,
                                      bool has_grad, bool check, double nu_t, V* f, V* ra,
                                      uint32_t& flags) {
    Rates rt = base_rates(k);
    const Ops o{k.s, k.w};
    uint32_t r4 = 0;
    if constexpr (GRAD == GRAD_RUNTIME) {
        if (k.wale && has_grad) r4 = wale_rates(k, o, g, rt);
    } else if constexpr (GRAD == GRAD_WALE) {
        r4 = wale_rates(k, o, g, rt);
    } else if constexpr (GRAD == GRAD_WALE_STORED) {
        r4 = rates_of_nu_t<V>(k, o, nu_t, rt);
    }
    if (check) flags |= r4;
    collide(k, rt, mo, mac, g, grho, has_grad, check, f, ra, flags);
}

// collide_cell_v() in the generic variant. Shared by phase (b) and the single-cell entry
// points.
template <class V>
LBM_HD LBM_INLINE void collide_cell(const lbm_int_consts& k, const Moments<V>& mo,
                                    const Macro<V>& mac, const V* g, const V* grho,
                                    bool has_grad, bool check, V* f, V* ra, uint32_t& flags) {
    collide_cell_v<GRAD_RUNTIME>(k, mo, mac, g, grho, has_grad, check, 0.0, f, ra, flags);
}

// Phase (b) for one cell: gradients from the neighbours' M, collision, push into F_dst with
// the wall rule, in the copy for patches of the kind CELLS and the gradient variant GRAD
// (variant.h). Solid and inactive cells neither collide nor push, nor do the cells of wall
// nodes (the wall stages do; an interior patch may hold them too). Returns the range bits.
template <int CHECK, int CELLS, int GRAD>
LBM_HD LBM_INLINE uint32_t collide_push_cell_v(const View& v, const lbm_int_consts& k, patch_t p,
                                               uint32_t c) {
    using V = typename ValueOf<CHECK>::type;
    // ==================== wall nodes: begin (docs/spec/wall_kernel.md W3)
    if (wall_node_cell(v, p, c)) return 0;
    // ==================== wall nodes: end
    if constexpr (CELLS == CELLS_ANY) {
        if (v.flags[(size_t)p * PATCH_CELLS + c] != FLAG_FLUID) return 0;
    }
    const bool check = CHECK != LBM_CHECK_NONE;
    V f[Q];
    load_cell(v, p, c, f);
    const Moments<V> mo = raw_moments(f);
    const Ops o{k.s, k.w};
    uint32_t flags = 0;
    double x[3];
    const Macro<V> mac = macro_of(k, o, mo.m0, mo.j, check, flags,
                                  force::centre_at(k.force, v.origin, p, c, x));

    const bool has_grad = GRAD == GRAD_RUNTIME ? k.use_grad != 0 : GRAD != GRAD_NONE;
    V g[9], grho[3];
    for (int i = 0; i < 9; ++i) g[i] = V(0);
    for (int i = 0; i < 3; ++i) grho[i] = V(0);
    if (has_grad) gradients_of<CELLS>(v, k, p, c, mac.u, mac.drho, g, grho);

    double nu_t = 0.0;
    if constexpr (GRAD == GRAD_WALE_STORED) nu_t = v.nu_t[(size_t)p * PATCH_CELLS + c];
    V ra[3];
    collide_cell_v<GRAD>(k, mo, mac, g, grho, has_grad, check, nu_t, f, ra, flags);

    uint32_t bad = 0;
    for (int q = 0; q < Q; ++q) bad |= bad_of(f[q]);
    if (bad) flags |= RANGE_WRAPPED;
    if constexpr (CELLS == CELLS_INTERIOR) {
#define LBM_IK_PUSH(QD) push_dir_interior<QD, V>(v, p, c, f[QD]);
        LBM_IK_PUSH(0) LBM_IK_PUSH(1) LBM_IK_PUSH(2) LBM_IK_PUSH(3) LBM_IK_PUSH(4) LBM_IK_PUSH(5)
        LBM_IK_PUSH(6) LBM_IK_PUSH(7) LBM_IK_PUSH(8) LBM_IK_PUSH(9) LBM_IK_PUSH(10) LBM_IK_PUSH(11)
        LBM_IK_PUSH(12) LBM_IK_PUSH(13) LBM_IK_PUSH(14) LBM_IK_PUSH(15) LBM_IK_PUSH(16)
        LBM_IK_PUSH(17) LBM_IK_PUSH(18) LBM_IK_PUSH(19) LBM_IK_PUSH(20) LBM_IK_PUSH(21)
        LBM_IK_PUSH(22) LBM_IK_PUSH(23) LBM_IK_PUSH(24) LBM_IK_PUSH(25) LBM_IK_PUSH(26)
#undef LBM_IK_PUSH
    } else {
#define LBM_IK_PUSH(QD) flags |= push_dir<QD, V>(v, k, p, c, f[QD], mac.rho, check);
        LBM_IK_PUSH(0) LBM_IK_PUSH(1) LBM_IK_PUSH(2) LBM_IK_PUSH(3) LBM_IK_PUSH(4) LBM_IK_PUSH(5)
        LBM_IK_PUSH(6) LBM_IK_PUSH(7) LBM_IK_PUSH(8) LBM_IK_PUSH(9) LBM_IK_PUSH(10) LBM_IK_PUSH(11)
        LBM_IK_PUSH(12) LBM_IK_PUSH(13) LBM_IK_PUSH(14) LBM_IK_PUSH(15) LBM_IK_PUSH(16)
        LBM_IK_PUSH(17) LBM_IK_PUSH(18) LBM_IK_PUSH(19) LBM_IK_PUSH(20) LBM_IK_PUSH(21)
        LBM_IK_PUSH(22) LBM_IK_PUSH(23) LBM_IK_PUSH(24) LBM_IK_PUSH(25) LBM_IK_PUSH(26)
#undef LBM_IK_PUSH
    }
    return flags;
}

// Phase (b) for one cell in the generic copy.
template <int CHECK>
LBM_HD LBM_INLINE uint32_t collide_push_cell(const View& v, const lbm_int_consts& k, patch_t p,
                                             uint32_t c) {
    return collide_push_cell_v<CHECK, CELLS_ANY, GRAD_RUNTIME>(v, k, p, c);
}

// The subgrid pass of a step (KERNELS_SGS_PASS): the eddy viscosity of a fluid cell from
// the gradient of M (section 8), into v.nu_t, for the collision of the same step to read.
// The range test R4 is the collision's, which turns the viscosity into coefficients. Needs
// M of the cell and of its face neighbours from phase (a). Other cells are left.
LBM_HD LBM_INLINE void sgs_cell(const View& v, const lbm_int_consts& k, patch_t p, uint32_t c) {
    if (v.flags[(size_t)p * PATCH_CELLS + c] != FLAG_FLUID) return;
    const int64_t* m = v.m + (size_t)p * M_PER_PATCH + c;
    const I64 u[3] = {I64(m[PATCH_CELLS]), I64(m[2 * PATCH_CELLS]), I64(m[3 * PATCH_CELLS])};
    I64 g[9], grho[3];
    gradients_of<CELLS_ANY>(v, k, p, c, u, I64(m[0]), g, grho);
    v.nu_t[(size_t)p * PATCH_CELLS + c] = wale_of(k, g);
}

} // namespace ik
} // namespace lbm
