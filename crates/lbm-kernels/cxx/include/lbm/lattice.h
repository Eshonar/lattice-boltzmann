// D3Q27 lattice and 4x4x4 patch constants (docs/spec/layout.md sections 1, 2, 5 and 6).
// crates/lbm-core carries the same tables on the Rust side; tests/constants.rs compares the
// two through the C ABI.
//
// The tables are constexpr functions, so device code can evaluate them with run-time
// arguments and both compilers fold them when the argument is a constant.
#pragma once

#include "platform.h"

namespace lbm {

constexpr int Q = 27;           // directions
constexpr int Q_REST = 13;      // rest direction
constexpr int PATCH_N = 4;      // cells along one patch edge
constexpr int PATCH_CELLS = 64; // cells in a patch
constexpr int NBR = 27;         // neighbour slots per patch, including the patch itself
constexpr int NBR_SELF = 13;    // neighbour slot of the patch itself
constexpr int MACRO = 4;        // macroscopic components per cell: drho, ux, uy, uz

constexpr uint8_t FLAG_FLUID = 0;
constexpr uint8_t FLAG_INACTIVE = 255; // every other value is solid, wall row = flag - 1
// The flag a cell of a missing patch (neighbour table entry -1) counts as: a solid at rest,
// u_w = 0 whatever the wall table holds (docs/spec/layout.md section 5).
constexpr uint8_t FLAG_MISSING = 1;

// Elements of one patch in an F buffer and in the M buffer.
constexpr size_t F_PER_PATCH = (size_t)Q * PATCH_CELLS;
constexpr size_t M_PER_PATCH = (size_t)MACRO * PATCH_CELLS;

// Velocity of direction q = (cx+1) + 3 (cy+1) + 9 (cz+1).
LBM_HD constexpr int dir_cx(int q) { return q % 3 - 1; }
LBM_HD constexpr int dir_cy(int q) { return (q / 3) % 3 - 1; }
LBM_HD constexpr int dir_cz(int q) { return q / 9 - 1; }
LBM_HD constexpr int dir_opp(int q) { return Q - 1 - q; }

// Weight: 8/27 (rest), 2/27 (6 faces), 1/54 (12 edges), 1/216 (8 corners).
LBM_HD constexpr double dir_weight(int q) {
    const int n = (dir_cx(q) != 0) + (dir_cy(q) != 0) + (dir_cz(q) != 0);
    return n == 0 ? 8.0 / 27.0 : n == 1 ? 2.0 / 27.0 : n == 2 ? 1.0 / 54.0 : 1.0 / 216.0;
}

LBM_HD constexpr bool is_solid(uint8_t flag) { return flag != FLAG_FLUID && flag != FLAG_INACTIVE; }

// Where a cell sends its post-collision value of one direction (layout spec section 6,
// steps 1 to 3): the neighbour slot of the destination patch and the cell index inside it.
struct PushTarget {
    uint8_t nbr;
    uint8_t cell;
};

LBM_HD constexpr PushTarget push_target(int cell, int q) {
    // Each coordinate lands in -1..4. The arithmetic shift gives the patch offset (-1, 0, +1)
    // and the mask wraps the coordinate into the destination patch.
    const int x = (cell & 3) + dir_cx(q);
    const int y = ((cell >> 2) & 3) + dir_cy(q);
    const int z = (cell >> 4) + dir_cz(q);
    const int n = ((x >> 2) + 1) + 3 * ((y >> 2) + 1) + 9 * ((z >> 2) + 1);
    const int c = (x & 3) + 4 * (y & 3) + 16 * (z & 3);
    return PushTarget{(uint8_t)n, (uint8_t)c};
}

static_assert(push_target(0, 0).nbr == 0 && push_target(0, 0).cell == 63);
static_assert(push_target(63, 26).nbr == 26 && push_target(63, 26).cell == 0);
static_assert(push_target(21, 14).nbr == NBR_SELF && push_target(21, 14).cell == 22);
static_assert(dir_cx(14) == 1 && dir_cy(14) == 0 && dir_cz(14) == 0);

} // namespace lbm
