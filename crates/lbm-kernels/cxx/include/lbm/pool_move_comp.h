// Element functions of the compressible part of the data move of a regrid
// (docs/spec/amr_pool.md section 6.9), shared by the CPU (pool_move_comp_cpu.cpp) and the GPU
// (pool_move_gpu.cu) builds: E, its remainder r and A of one destination cell, with the level
// rules of lbm/comp_level.h (compressible.md section 13.8). The node's move is the one of
// lbm/pool_move.h.
#pragma once

#include <cstdint>

#include "lbm/comp_level.h"
#include "lbm/pool_move.h"
#include "lbm_pool_move_comp.h"

namespace lbm::pool {

constexpr int32_t COMP_MAX_LEVELS_BELOW = 10; // N = 8^10 = 2^30 fits a uint32 remainder

// The fields can be read: a null message when they can, else what is wrong. `rows`: the CPU
// reads f.nbr_old.
inline const char* comp_fields_problem(const lbm_pool_comp_move_fields& f, bool rows) {
    if (!f.e || !f.r || !f.a || !f.m || !f.flags || (rows && !f.nbr_old)) return "a buffer is null";
    if (f.n_macro < 6 || f.n_macro > 8) return "n_macro must be 6, 7 or 8";
    if (f.levels_below < 0 || f.levels_below > COMP_MAX_LEVELS_BELOW) {
        return "levels_below must lie in 0 .. 10";
    }
    return nullptr;
}

// E of the cell (x, y, z) of the old tree, in cells of the patch whose kernel row is `nb`
// (each coordinate in -1 .. 4): ENERGY_NONE when that patch is missing or the cell is not
// fluid.
LBM_HD LBM_INLINE int64_t energy_near(const lbm_pool_comp_move_fields& f, const nbr_t* nb, int x,
                                      int y, int z) {
    const int slot = ((x >> 2) + 1) + 3 * ((y >> 2) + 1) + 9 * ((z >> 2) + 1);
    const nbr_t p = nb[slot];
    if (p < 0 || (uint64_t)p >= f.n_slots) return comp::ENERGY_NONE;
    const size_t i = (size_t)p * PATCH_CELLS + (size_t)((x & 3) + 4 * (y & 3) + 16 * (z & 3));
    return f.flags[i] == FLAG_FLUID ? f.e[i] : comp::ENERGY_NONE;
}

// Cell c of the move m. A destination cell that is not fluid is left as it is (as the
// distribution moves do). Returns false, writing nothing, when a remainder read is not below
// N of its level or a merged node lies on the finest level.
LBM_HD LBM_INLINE bool move_comp_cell(const lbm_pool_comp_move_fields& f, const nbr_t* nbr_old,
                                      const MoveOf& m, uint32_t c) {
    if (m.kind == MOVE_NONE) return true;
    const size_t d = (size_t)m.dst * PATCH_CELLS + c;
    if (f.flags[d] != FLAG_FLUID) return true;
    const int x = (int)(c & 3u), y = (int)((c >> 2) & 3u), z = (int)(c >> 4);
    if (m.kind == MOVE_PROLONG) {
        // The parent cell holding this cell, in cells of the parent patch.
        const int o = (int)m.octant;
        const int px = 2 * (o & 1) + (x >> 1);
        const int py = 2 * ((o >> 1) & 1) + (y >> 1);
        const int pz = 2 * ((o >> 2) & 1) + (z >> 1);
        const nbr_t* nb = nbr_old + (size_t)m.src[0] * NBR;
        const size_t pc = (size_t)m.src[0] * PATCH_CELLS + (size_t)(px + 4 * py + 16 * pz);
        const uint32_t n_child = comp::energy_subunits(f.levels_below);
        const int64_t e_p = energy_near(f, nb, px, py, pz);
        uint32_t r_p = 0u;
        if (e_p != comp::ENERGY_NONE) {
            r_p = f.r[pc];
            if ((uint64_t)r_p >= (uint64_t)n_child * 8u) return false;
        }
        int64_t slope[3];
        slope[0] = comp::energy_slope(energy_near(f, nb, px - 1, py, pz), e_p,
                                      energy_near(f, nb, px + 1, py, pz));
        slope[1] = comp::energy_slope(energy_near(f, nb, px, py - 1, pz), e_p,
                                      energy_near(f, nb, px, py + 1, pz));
        slope[2] = comp::energy_slope(energy_near(f, nb, px, py, pz - 1), e_p,
                                      energy_near(f, nb, px, py, pz + 1));
        int64_t e8[comp::OCTANTS];
        uint32_t r8[comp::OCTANTS];
        comp::prolong_energy(e_p, r_p, slope, n_child, e8, r8);
        const int k = (x & 1) + 2 * (y & 1) + 4 * (z & 1);
        f.e[d] = e8[k];
        f.r[d] = r8[k];
        f.a[d] = f.a[pc];
        return true;
    }
    // MOVE_RESTRICT: the eight cells of the old child patch that this coarse cell covers.
    if (f.levels_below < 1) return false;
    const uint32_t n_child = comp::energy_subunits(f.levels_below - 1);
    const int64_t kid = m.src[(x >> 1) + 2 * (y >> 1) + 4 * (z >> 1)];
    int64_t e8[comp::OCTANTS];
    uint32_t r8[comp::OCTANTS];
    double drho8[comp::OCTANTS], a8[comp::OCTANTS];
    bool fluid8[comp::OCTANTS];
    bool all_fluid = true;
    for (int k = 0; k < comp::OCTANTS; ++k) {
        const int fx = 2 * (x & 1) + (k & 1);
        const int fy = 2 * (y & 1) + ((k >> 1) & 1);
        const int fz = 2 * (z & 1) + (k >> 2);
        const size_t cell = (size_t)(fx + 4 * fy + 16 * fz);
        const size_t i = (size_t)kid * PATCH_CELLS + cell;
        fluid8[k] = f.flags[i] == FLAG_FLUID;
        all_fluid = all_fluid && fluid8[k];
        e8[k] = f.e[i];
        r8[k] = e8[k] == comp::ENERGY_NONE ? 0u : f.r[i];
        drho8[k] = f.m[(size_t)kid * (size_t)f.n_macro * PATCH_CELLS + cell];
        a8[k] = f.a[i];
    }
    if (all_fluid) {
        for (int k = 0; k < comp::OCTANTS; ++k) {
            if (e8[k] != comp::ENERGY_NONE && r8[k] >= n_child) return false;
        }
    }
    int64_t e_p;
    uint32_t r_p;
    comp::restrict_energy(e8, r8, all_fluid, n_child, e_p, r_p);
    f.e[d] = e_p;
    f.r[d] = r_p;
    f.a[d] = comp::restrict_entropy(drho8, a8, fluid8);
    return true;
}

} // namespace lbm::pool
