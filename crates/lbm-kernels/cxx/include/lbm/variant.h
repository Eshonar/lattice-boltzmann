// Compile-time variants of phase (b) and the interior test of a patch.
//
// A GPU kernel is given registers for the largest code path it contains and fetches its
// instructions from a cache of fixed size, so code that a cell never runs (the wall rule,
// the subgrid model) still costs every cell. Phase (b) is therefore compiled several times,
// each copy carrying only the code of one case:
//
//   CELLS   which patches the copy serves;
//   GRAD    whether it computes gradients and how it gets the subgrid viscosity.
//
// All copies compute the same numbers in the same order: for a cell they serve, every
// copy gives the bits of the generic one (CELLS_ANY, GRAD_RUNTIME).
#pragma once

#include "lattice.h"

namespace lbm {

// Any patch: walls, inactive cells and missing neighbours are handled.
constexpr int CELLS_ANY = 0;
// Interior patches only (patch_interior()): no flag is read, every gradient is the central
// difference and every value is pushed into a fluid cell.
constexpr int CELLS_INTERIOR = 1;

// Gradients and subgrid model as the run-time parameters say: the generic copy.
constexpr int GRAD_RUNTIME = 0;
// No gradients (has_grad false): the cumulant collision alone.
constexpr int GRAD_NONE = 1;
// Gradients for the stress blend, no subgrid model.
constexpr int GRAD_PLAIN = 2;
// Gradients and the WALE viscosity computed in the cell's collision.
constexpr int GRAD_WALE = 3;
// Gradients, and the WALE viscosity read from the level's nu_t buffer, which the subgrid
// pass of the same step wrote (sgs_cell()).
constexpr int GRAD_WALE_STORED = 4;

// The run-time switch between the copies (lbm_kernels of the C ABI).
constexpr int KERNELS_SPECIALISED = 0;
constexpr int KERNELS_GENERIC = 1;
constexpr int KERNELS_SGS_PASS = 2;

// The copy of phase (b) for a run: has_grad and wale are what the parameters ask for,
// stored whether the subgrid viscosity comes from the separate pass.
LBM_HD constexpr int grad_variant(bool has_grad, bool wale, bool stored) {
    return !has_grad ? GRAD_NONE : !wale ? GRAD_PLAIN : stored ? GRAD_WALE_STORED : GRAD_WALE;
}

// True when patch p is interior: the patch and its 26 neighbours exist, and every cell of
// the 6 x 6 x 6 block made of the patch and the layer of cells around it is fluid. Phase (b)
// of such a patch reads M of fluid cells only (gradients along the axes) and pushes into
// fluid cells only (all 26 directions), so the wall rule and the rules for missing or
// inactive neighbours never apply.
LBM_HD inline bool patch_interior(const uint8_t* flags, const nbr_t* nbr, patch_t p) {
    const nbr_t* nb = nbr + (size_t)p * NBR;
    for (int n = 0; n < NBR; ++n) {
        if (nb[n] < 0) return false;
    }
    for (int z = -1; z <= PATCH_N; ++z) {
        for (int y = -1; y <= PATCH_N; ++y) {
            for (int x = -1; x <= PATCH_N; ++x) {
                // the patch shift of a coordinate is -1, 0 or +1 (arithmetic shift)
                const int slot = ((x >> 2) + 1) + 3 * ((y >> 2) + 1) + 9 * ((z >> 2) + 1);
                const int cell = (x & 3) + 4 * (y & 3) + 16 * (z & 3);
                if (flags[(size_t)nb[slot] * PATCH_CELLS + cell] != FLAG_FLUID) return false;
            }
        }
    }
    return true;
}

} // namespace lbm
