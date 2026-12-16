// Flux correction (refluxing) at the interface of two refinement levels
// (docs/spec/coupling.md section 7). Over one coarse step the coarse level exchanges mass and
// momentum with its covered cells, the fine level with its ghost cells in two fine steps;
// neither exchange is the other's, so the sum of the real cells drifts. The coarse real cells
// next to the interface count both exchanges and, at the end of the coarse step, take the
// difference: the coarse exchange is replaced by the fine one and the total over the real
// cells of both levels is conserved.
//
// Every fine crossing is charged to one coarse cell by the path of its population over the
// coarse step (section 7.2), so that in a uniform state the two counts of each coarse cell
// cancel exactly. Each thread owns one coarse cell and sums in a fixed order: no atomics,
// and the CPU and GPU builds give the same bits.
#pragma once

#include "lattice.h"
#include "storage.h"

namespace lbm {

// Accumulators per coarse interface cell: [0] coarse net mass into the coarse real cell,
// [1..3] its momentum, [4] fine net mass into the fine real cells charged to it (fine cell
// volumes), [5..7] that momentum. Stored as acc[(i * REFLUX_K + k) * 64 + c].
constexpr int REFLUX_K = 8;

// What the three passes read and write. Patch indices are those of each level's buffers.
struct RefluxView {
    void* coarse_f;               // [Pc][27][64], F_src of the coarse level
    const uint8_t* coarse_flags;  // [Pc][64]
    const nbr_t* coarse_nbr;      // [Pc][27]
    uint64_t covered_begin;       // covered patches of the coarse level:
    uint64_t covered_end;         //   [covered_begin, covered_end)
    const void* fine_f;           // [Pf][27][64], F_src of the fine level
    const uint8_t* fine_flags;    // [Pf][64]
    const nbr_t* fine_nbr;        // [Pf][27]
    uint64_t real_begin;          // real patches of the fine level: [real_begin, real_end)
    uint64_t real_end;
    uint64_t ghost_begin;         // ghost patches of the fine level: [ghost_begin, ghost_end)
    uint64_t ghost_end;
    const nbr_t* patches;         // [n]: coarse real patches with a covered neighbour patch
    const nbr_t* children;        // [n][8]: ghost patch of the fine level in octant o, or -1
    double* acc;                  // [n][REFLUX_K][64]
    // Levels that share one patch numbering (the slots of device-resident AMR,
    // docs/spec/amr_pool.md 13.6): the role of every patch, REFLUX_SLOT_*, read in place of
    // the ranges above. Null: the ranges.
    const uint8_t* slot_role;
    // One buffer in the AA pattern (docs/spec/amr_pool.md 14.16): nonzero when the step whose
    // pushes the pass counts was an even one, so that the post-collision value f_q of cell a
    // lies in a's own element dir_opp(q) instead of element q of a + c_q. Zero (the default):
    // the elements above.
    uint8_t coarse_aa_even = 0;
    uint8_t fine_aa_even = 0;
};

// Role of a fine cell in the crossing count.
constexpr int REFLUX_OTHER = 0; // missing patch, or a patch that is neither real nor ghost
constexpr int REFLUX_REAL = 1;
constexpr int REFLUX_GHOST = 2;

// Entries of RefluxView::slot_role: REFLUX_REAL, REFLUX_GHOST, this, or REFLUX_OTHER.
constexpr uint8_t REFLUX_SLOT_COVERED = 3;
// A covered patch in a transit buffer (LBM_POOL_SLOT_COVERED_RING, docs/spec/load_queue.md Q-D8).
constexpr uint8_t REFLUX_SLOT_COVERED_RING = 6;

// Whether coarse patch p (>= 0) is a covered patch.
LBM_HD LBM_INLINE bool reflux_covered(const RefluxView& v, patch_t p) {
    if (v.slot_role) {
        return v.slot_role[p] == REFLUX_SLOT_COVERED || v.slot_role[p] == REFLUX_SLOT_COVERED_RING;
    }
    return (uint64_t)p >= v.covered_begin && (uint64_t)p < v.covered_end;
}

// The REFLUX_* role of fine patch q.
LBM_HD LBM_INLINE int reflux_fine_role(const RefluxView& v, uint64_t q) {
    if (v.slot_role) {
        const uint8_t r = v.slot_role[q];
        return r == REFLUX_REAL || r == REFLUX_GHOST ? (int)r : REFLUX_OTHER;
    }
    if (q >= v.real_begin && q < v.real_end) return REFLUX_REAL;
    if (q >= v.ghost_begin && q < v.ghost_end) return REFLUX_GHOST;
    return REFLUX_OTHER;
}

struct RefluxSite {
    patch_t patch; // -1 when missing
    uint32_t cell;
    int role;      // REFLUX_*
    bool fluid;
};

// The fine cell at offset (dx, dy, dz), each in -3 .. 3, from cell `cell` of fine patch `p`.
LBM_HD LBM_INLINE RefluxSite reflux_site(const RefluxView& v, patch_t p, int cell, int dx, int dy,
                                         int dz) {
    const int x = (cell & 3) + dx;
    const int y = ((cell >> 2) & 3) + dy;
    const int z = (cell >> 4) + dz;
    const int n = ((x >> 2) + 1) + 3 * ((y >> 2) + 1) + 9 * ((z >> 2) + 1);
    RefluxSite s;
    s.patch = v.fine_nbr[(size_t)p * NBR + n];
    s.cell = (uint32_t)((x & 3) + 4 * (y & 3) + 16 * (z & 3));
    s.role = REFLUX_OTHER;
    s.fluid = false;
    if (s.patch < 0) return s;
    const uint64_t q = (uint64_t)s.patch;
    s.role = reflux_fine_role(v, q);
    s.fluid = v.fine_flags[(size_t)q * PATCH_CELLS + s.cell] == FLAG_FLUID;
    return s;
}

// Where the value that fine site a pushed to site b = a + c_q in the step the fine pass counts
// lies.
LBM_HD LBM_INLINE size_t reflux_link_at(const RefluxView& v, int q, const RefluxSite& a,
                                        const RefluxSite& b) {
    return v.fine_aa_even ? ((size_t)a.patch * Q + (size_t)dir_opp(q)) * PATCH_CELLS + a.cell
                          : ((size_t)b.patch * Q + (size_t)q) * PATCH_CELLS + b.cell;
}

// What cell c of coarse patch pc received from fluid covered cells (F[C][q] from C - c_q) less
// what it sent to them (F[C + c_q][q]) in the coarse step just done: mass and momentum
// sum[0..3]. It reads only the coarse level (`coarse_*`, `slot_role`).
template <class S>
LBM_HD LBM_INLINE void reflux_coarse_sum(const RefluxView& v, const S& st, size_t pc, uint32_t c,
                                         double sum[4]) {
    double m = 0.0, jx = 0.0, jy = 0.0, jz = 0.0;
    if (v.coarse_flags[pc * PATCH_CELLS + c] == FLAG_FLUID) {
        const nbr_t* nb = v.coarse_nbr + pc * NBR;
        for (int q = 0; q < Q; ++q) {
            if (q == Q_REST) continue;
            const double cx = (double)dir_cx(q), cy = (double)dir_cy(q), cz = (double)dir_cz(q);
            // in: from C - c_q, which pushed into slot q of C
            const PushTarget from = push_target((int)c, dir_opp(q));
            const patch_t pf = nb[from.nbr];
            if (pf >= 0 && reflux_covered(v, pf) &&
                v.coarse_flags[(size_t)pf * PATCH_CELLS + from.cell] == FLAG_FLUID) {
                const size_t at =
                    v.coarse_aa_even
                        ? ((size_t)pf * Q + (size_t)dir_opp(q)) * PATCH_CELLS + from.cell
                        : (pc * Q + (size_t)q) * PATCH_CELLS + c;
                const double f = st.load(v.coarse_f, at);
                m = m + f;
                jx = jx + cx * f;
                jy = jy + cy * f;
                jz = jz + cz * f;
            }
            // out: to C + c_q, which holds it in its slot q
            const PushTarget to = push_target((int)c, q);
            const patch_t pt = nb[to.nbr];
            if (pt >= 0 && reflux_covered(v, pt) &&
                v.coarse_flags[(size_t)pt * PATCH_CELLS + to.cell] == FLAG_FLUID) {
                const size_t at = v.coarse_aa_even
                                      ? (pc * Q + (size_t)dir_opp(q)) * PATCH_CELLS + c
                                      : ((size_t)pt * Q + (size_t)q) * PATCH_CELLS + to.cell;
                const double f = st.load(v.coarse_f, at);
                m = m - f;
                jx = jx - cx * f;
                jy = jy - cy * f;
                jz = jz - cz * f;
            }
        }
    }
    sum[0] = m;
    sum[1] = jx;
    sum[2] = jy;
    sum[3] = jz;
}

// Coarse pass, after the coarse step's buffer swap and before the covered cells are rebuilt:
// reflux_coarse_sum of cell c of interface patch i into acc[0..3]. Clears acc[4..7] for the fine
// passes of the step.
template <class S>
LBM_HD LBM_INLINE void reflux_coarse_cell(const RefluxView& v, const S& st, uint64_t i,
                                          uint32_t c) {
    double sum[4];
    reflux_coarse_sum(v, st, (size_t)v.patches[i], c, sum);
    double* a = v.acc + (size_t)i * REFLUX_K * PATCH_CELLS + c;
    for (int k = 0; k < 4; ++k) a[(size_t)k * PATCH_CELLS] = sum[k];
    for (int k = 4; k < REFLUX_K; ++k) a[(size_t)k * PATCH_CELLS] = 0.0;
}

// Whether cell c of coarse patch pc has a covered cell among its 26 neighbours. Only such a
// cell is charged fine crossings: the real fine cell of a crossing lies within two fine cells
// of a child of the charged cell along c_q, so its coarse parent, a covered cell, is a
// neighbour of that cell.
LBM_HD LBM_INLINE bool reflux_near_covered(const RefluxView& v, size_t pc, uint32_t c) {
    const nbr_t* nb = v.coarse_nbr + pc * NBR;
    for (int q = 0; q < Q; ++q) {
        if (q == Q_REST) continue;
        const patch_t p = nb[push_target((int)c, q).nbr];
        if (p >= 0 && reflux_covered(v, p)) return true;
    }
    return false;
}

// Fine pass, after the buffer swap of fine step `sub` (0 or 1) of the coarse step: the
// crossings between real and ghost fluid cells of that step charged to coarse cell c of
// interface patch i, added to acc[4..7]. A population of direction q that sits at P0 when the
// coarse step begins is at P1 = P0 + c_q after the first fine step and at P2 = P0 + 2 c_q
// after the second; the path is charged to the coarse cell holding the first ghost cell among
// P0, P2, P1 (coupling.md 7.2). That cell is one of the eight children of an interface cell,
// which finds its paths by taking each child X in turn as P0, P2 and P1. A path whose P0 and
// P2 are both ghosts enters the fine level and leaves it again (it cuts an edge or a corner of
// the refined region) and has no coarse crossing: it is charged by halves to the coarse cells
// of P0 and P2.
// Timing (coupling.md 7.2): a crossing f of link L is shared by the path whose first link is
// L (A) and the path whose second link is L (B). The population's own path takes it, A in
// the first step and B in the second, and half the change g = out - in of the population
// along its characteristic at the real cell of the crossing moves from B to A (in: what
// reached that cell along c_q in the first step, out: what left it along c_q in the second).
// So A takes f - in / 2 in the first step and out / 2 in the second, B in / 2 and
// f - out / 2: each crossing of each step is charged once in all. A population that only
// streams (g = 0) is charged to its own path, for any field it carries; one that changes
// uniformly in time (a body force) is charged the mean of the two steps, as the coarse
// crossing at the coarse step's middle is. Charging the own path alone leaves the change in
// time at an edge (corner), where a diagonal link is charged 6:2 (7:1) between the two
// steps, a first-order error; charging half of each link in either step leaves the change
// along c_q, a first-order error for a population that streams. Where the cell before (after)
// the real cell is not a fluid cell of the level, in (out) is the crossing itself.
//
// reflux_fine_sum: those crossings of coarse cell c, whose children lie in ghost patch gp, as
// mass and momentum sum[0..3]. It reads only the fine level (`fine_*`, `slot_role`), so that a
// buffer without the coarse level counts them too (docs/spec/load_queue.md Q-D2).
template <class S>
LBM_HD LBM_INLINE void reflux_fine_sum(const RefluxView& v, const S& st, int sub, patch_t gp,
                                       uint32_t c, double* sum) {
    const int cx = (int)(c & 3u), cy = (int)((c >> 2) & 3u), cz = (int)(c >> 4);
    double m = 0.0, jx = 0.0, jy = 0.0, jz = 0.0;
    for (int k = 0; k < 8; ++k) {
        const int fx = 2 * (cx & 1) + (k & 1);
        const int fy = 2 * (cy & 1) + ((k >> 1) & 1);
        const int fz = 2 * (cz & 1) + (k >> 2);
        const int x0 = fx + 4 * fy + 16 * fz;
        for (int q = 0; q < Q; ++q) {
            if (q == Q_REST) continue;
            const int ex = dir_cx(q), ey = dir_cy(q), ez = dir_cz(q);
            // the sites X + j c_q, j = -3 .. 3
            RefluxSite s[7];
            for (int j = 0; j < 7; ++j) {
                s[j] = reflux_site(v, gp, x0, (j - 3) * ex, (j - 3) * ey, (j - 3) * ez);
            }
            // X as P0 (shift 0), as P2 (shift 2), as P1 (shift 1): p[k] is P_k, p[-1] the
            // site before P0 and p[3] the one after P2
            for (int r = 0; r < 3; ++r) {
                const int shift = r == 0 ? 0 : (r == 1 ? 2 : 1);
                const RefluxSite* p = s + 3 - shift;
                // X is charged when it is the first ghost site among P0, P2, P1, by halves
                // with the other when P0 and P2 are both ghosts
                const bool g0 = p[0].role == REFLUX_GHOST;
                const bool g2 = p[2].role == REFLUX_GHOST;
                if (shift == 1 && (g0 || g2)) continue;
                if (shift == 2 && g0 && !g2) continue;
                const double share = g0 && g2 ? 0.5 : 1.0;
                for (int link = 0; link < 2; ++link) {
                    const RefluxSite& a = p[link];
                    const RefluxSite& b = p[link + 1];
                    if (!a.fluid || !b.fluid) continue;
                    const bool into_real = a.role == REFLUX_GHOST && b.role == REFLUX_REAL;
                    const bool into_ghost = a.role == REFLUX_REAL && b.role == REFLUX_GHOST;
                    if (!into_real && !into_ghost) continue;
                    const double f = st.load(v.fine_f, reflux_link_at(v, q, a, b));
                    // this path is A (link 0) or B (link 1) of the crossing
                    double g;
                    if (sub == 0) {
                        const RefluxSite& w = p[link - 1];
                        g = into_ghost && w.fluid && w.role != REFLUX_OTHER
                                ? st.load(v.fine_f, reflux_link_at(v, q, w, a))
                                : f;
                        g = link == 0 ? f - 0.5 * g : 0.5 * g;
                    } else {
                        const RefluxSite& w = p[link + 2];
                        g = into_real && w.fluid && w.role != REFLUX_OTHER
                                ? st.load(v.fine_f, reflux_link_at(v, q, b, w))
                                : f;
                        g = link == 0 ? 0.5 * g : f - 0.5 * g;
                    }
                    g = share * g;
                    if (into_ghost) g = -g;
                    m = m + g;
                    jx = jx + (double)ex * g;
                    jy = jy + (double)ey * g;
                    jz = jz + (double)ez * g;
                }
            }
        }
    }
    sum[0] = m;
    sum[1] = jx;
    sum[2] = jy;
    sum[3] = jz;
}

// The fine pass of coarse cell c of interface patch i: reflux_fine_sum added to acc[4..7].
template <class S>
LBM_HD LBM_INLINE void reflux_fine_cell(const RefluxView& v, const S& st, int sub, uint64_t i,
                                        uint32_t c) {
    const int cx = (int)(c & 3u), cy = (int)((c >> 2) & 3u), cz = (int)(c >> 4);
    const int oct = (cx >> 1) + 2 * (cy >> 1) + 4 * (cz >> 1);
    const patch_t gp = v.children[(size_t)i * 8 + (size_t)oct];
    if (gp < 0 || !reflux_near_covered(v, (size_t)v.patches[i], c)) return;
    double sum[4];
    reflux_fine_sum(v, st, sub, gp, c, sum);
    double* acc = v.acc + (size_t)i * REFLUX_K * PATCH_CELLS + c;
    for (int k = 0; k < 4; ++k) {
        acc[(size_t)(4 + k) * PATCH_CELLS] = acc[(size_t)(4 + k) * PATCH_CELLS] + sum[k];
    }
}

// The correction of coarse cell c of interface patch i at the end of the coarse step, after
// both fine passes: dm = -(coarse net + fine net / 8) and the same for the momentum (fine
// cells hold an eighth of the volume). The mass goes to every direction in proportion to its
// weight (the rest equilibrium of dm), the momentum by halves to the two axis directions with
// opposite signs, so neither moves the other. With `momentum` == 0 only the mass is
// corrected. A coarse cell that is not fluid is left as it is.
template <class S>
LBM_HD LBM_INLINE void reflux_apply_cell(const RefluxView& v, const S& st, int momentum,
                                         uint64_t i, uint32_t c) {
    const size_t pc = (size_t)v.patches[i];
    if (v.coarse_flags[pc * PATCH_CELLS + c] != FLAG_FLUID) return;
    const double* a = v.acc + (size_t)i * REFLUX_K * PATCH_CELLS + c;
    const double dm = -(a[0] + 0.125 * a[4 * PATCH_CELLS]);
    double dj[3] = {0.0, 0.0, 0.0};
    if (momentum) {
        for (int k = 0; k < 3; ++k) {
            dj[k] = -(a[(size_t)(1 + k) * PATCH_CELLS] + 0.125 * a[(size_t)(5 + k) * PATCH_CELLS]);
        }
    }
    for (int q = 0; q < Q; ++q) {
        const size_t idx = (pc * Q + (size_t)q) * PATCH_CELLS + c;
        double f = st.load(v.coarse_f, idx);
        f = f + dir_weight(q) * dm;
        // +x 14, -x 12, +y 16, -y 10, +z 22, -z 4
        if (q == 14) f = f + 0.5 * dj[0];
        if (q == 12) f = f - 0.5 * dj[0];
        if (q == 16) f = f + 0.5 * dj[1];
        if (q == 10) f = f - 0.5 * dj[1];
        if (q == 22) f = f + 0.5 * dj[2];
        if (q == 4) f = f - 0.5 * dj[2];
        st.store(v.coarse_f, idx, f);
    }
}

} // namespace lbm
