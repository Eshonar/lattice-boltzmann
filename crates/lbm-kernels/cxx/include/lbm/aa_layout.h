// Where values lie in the one-buffer (AA pattern) layout of docs/spec/layout.md section 8,
// shared by the fp64 kernels (step_aa.h) and the integer kernels (step_aa_int.h).
//
// The level has a single F buffer. Before an even step it holds the normal layout of
// section 3: the pre-collision value of direction q of cell x in F[x][q]. Before an odd step
// it holds the odd layout:
//
//                                      even step            odd step
//   read direction q of cell x         F[x][q]              F[x - c_q][26 - q]
//   write, target x + c_q fluid        F[x][26 - q]         F[x + c_q][q]
//   write, target solid                F[x + c_q][q]        F[x][26 - q]
//   write, target patch missing        F[x][26 - q]         F[x][26 - q]
//   write, target inactive             dropped              dropped
//
// On odd steps a read whose source x - c_q lies in a missing patch takes F[x][q], where the
// even step put the value bounced back from that direction; a read from an inactive cell
// gives zero (the result of such a cell is void, as in the two-buffer kernels).
#pragma once

#include "lattice.h"
#include "variant.h"

namespace lbm {
namespace aa {

constexpr int PARITY_EVEN = 0;
constexpr int PARITY_ODD = 1;

// Element of an F buffer: (p * 27 + q) * 64 + c.
LBM_HD LBM_INLINE size_t f_at(size_t p, int q, uint32_t c) {
    return (p * Q + (size_t)q) * PATCH_CELLS + c;
}

// The cell at offset (DX, DY, DZ) from cell c of a patch: the neighbour-table slot of its
// patch and its cell index there. The offsets are compile-time constants, so no direction
// table is evaluated at run time.
template <int DX, int DY, int DZ>
LBM_HD LBM_INLINE void offset_cell(uint32_t c, int& slot, uint32_t& cell) {
    const int x = (int)(c & 3u) + DX;
    const int y = (int)((c >> 2) & 3u) + DY;
    const int z = (int)(c >> 4) + DZ;
    slot = ((x >> 2) + 1) + 3 * ((y >> 2) + 1) + 9 * ((z >> 2) + 1);
    cell = (uint32_t)((x & 3) + 4 * (y & 3) + 16 * (z & 3));
}

// Odd step: the element that holds the pre-collision value of direction QD of fluid cell
// (p, c), in the copy CELLS (variant.h). Returns false when the source cell x - c_q is
// inactive: the value is then zero and `at` is not set. In an interior patch the source
// always exists and is fluid.
template <int QD, int CELLS>
LBM_HD LBM_INLINE bool odd_source(const nbr_t* nbr, const uint8_t* flags, patch_t p, uint32_t c,
                                  size_t& at) {
    if constexpr (QD == Q_REST) {
        at = f_at(p, Q_REST, c);
        return true;
    } else {
        int slot;
        uint32_t sc;
        offset_cell<-dir_cx(QD), -dir_cy(QD), -dir_cz(QD)>(c, slot, sc);
        // the centre slot of the neighbour table holds p itself
        const patch_t ps = nbr[(size_t)p * NBR + slot];
        if constexpr (CELLS == CELLS_INTERIOR) {
            at = f_at((size_t)ps, Q - 1 - QD, sc);
            return true;
        } else {
            if (ps < 0) {
                at = f_at(p, QD, c);
                return true;
            }
            if (flags[(size_t)ps * PATCH_CELLS + sc] == FLAG_INACTIVE) return false;
            at = f_at((size_t)ps, Q - 1 - QD, sc);
            return true;
        }
    }
}

// The target x + c_q of direction QD from cell (p, c): its patch (the neighbour-table entry,
// -1 when the patch is missing), its cell index and its flag (FLAG_MISSING for a missing
// patch).
struct Target {
    patch_t pn;
    uint32_t tc;
    uint8_t flag;
};

template <int QD>
LBM_HD LBM_INLINE Target target_of(const nbr_t* nbr, const uint8_t* flags, patch_t p,
                                   uint32_t c) {
    int slot;
    uint32_t tc;
    offset_cell<dir_cx(QD), dir_cy(QD), dir_cz(QD)>(c, slot, tc);
    const patch_t pn = nbr[(size_t)p * NBR + slot];
    const uint8_t flag = pn < 0 ? FLAG_MISSING : flags[(size_t)pn * PATCH_CELLS + tc];
    return Target{pn, tc, flag};
}

// Where the value that fluid cell (p, c) sends along direction QD is stored, given the
// target: the element, or false when the value is dropped (inactive target).
template <int QD, int PARITY>
LBM_HD LBM_INLINE bool send_place(const Target& t, patch_t p, uint32_t c, size_t& at) {
    const size_t own_opp = f_at(p, Q - 1 - QD, c);
    if (t.flag == FLAG_FLUID) {
        at = PARITY == PARITY_EVEN ? own_opp : f_at((size_t)t.pn, QD, t.tc);
        return true;
    }
    if (t.flag == FLAG_INACTIVE) return false;
    // solid: into the solid cell on even steps; the cell's own place on odd steps and for a
    // missing patch, which has no storage
    at = PARITY == PARITY_EVEN && t.pn >= 0 ? f_at((size_t)t.pn, QD, t.tc) : own_opp;
    return true;
}

// Where the value that a fluid cell of an interior patch sends along direction QD is
// stored: its own opposite place on even steps, the forward place of the target on odd ones.
template <int QD, int PARITY>
LBM_HD LBM_INLINE size_t send_place_interior(const nbr_t* nbr, patch_t p, uint32_t c) {
    if constexpr (QD == Q_REST || PARITY == PARITY_EVEN) {
        return f_at(p, Q - 1 - QD, c);
    } else {
        int slot;
        uint32_t tc;
        offset_cell<dir_cx(QD), dir_cy(QD), dir_cz(QD)>(c, slot, tc);
        return f_at((size_t)nbr[(size_t)p * NBR + slot], QD, tc);
    }
}

} // namespace aa
} // namespace lbm
