// C ABI of the compressible part of the data move of a regrid of device-resident AMR
// (docs/spec/amr_pool.md section 6.9): the total energy E, its remainder r and the entropy
// variable A of the patches that a regrid creates, with the level rules of
// docs/spec/compressible.md section 13.8 (the element functions of lbm/comp_level.h). A child
// of a refined leaf takes the limited linear reconstruction of its parent cell's E and the
// parent's A; a merged patch takes the exact sum of its eight old children's E and their
// mass-weighted A. Same conventions as lbm_capi.h: int32_t status, lbm_last_error().
//
// The fields are slot-indexed buffers of the data pool: E [slots][64] (int64,
// LBM_COMP_ENERGY_NONE = none), r [slots][64] (uint32, in 1/N_l of E's unit with
// N_l = 8^(L - l), L the finest level of the run; every slot has one, since a slot may hold
// any level, and it is 0 on the finest level), A [slots][64] (fp64), M [slots][n_macro][64]
// (drho in entry 0, the moments after the last step) and flags [slots][64] already set for
// the new slots. The moves read the kernel rows of the tree before the derive
// (LBM_POOL_TABLE_NBR_OLD) and write only E, r and A of fluid cells of the moved patches.
//
// Order: a child reads E of its parent's level around the parent (the slope), which the moves
// of that level may overwrite (a ghost slot becomes a new child). Run the levels from the
// finest to the coarsest, so every read sees the tree before the regrid.
#pragma once

#include "lbm_capi.h"
#include "lbm_pool.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lbm_pool_comp_move_fields {
    int64_t* e;               // [n_slots][64], written for the moved patches
    uint32_t* r;              // [n_slots][64], written for the moved patches
    double* a;                // [n_slots][64], written for the moved patches
    const double* m;          // [n_slots][n_macro][64]: drho (entry 0) is read
    const uint8_t* flags;     // [n_slots][64]
    const lbm_nbr_t* nbr_old; // [n_slots][27]: CPU only (the GPU reads the tree's table)
    uint64_t n_slots;
    int32_t n_macro;          // 6, 7 or 8 (compressible.md 13.3, turbulence.md 9.1)
    int32_t levels_below;     // L - l for the level l of the listed nodes: 0 .. 10
} lbm_pool_comp_move_fields;

// The moves of the nodes list[begin .. end) (list null: node i), all of one level l (the list
// of LBM_POOL_SEL_MOVED over its real patches). Fails when a node moves outside the pools, a
// merged node lies on the finest level (levels_below 0) or a remainder read is not below N of
// its level.
int32_t lbm_pool_cpu_move_comp(const lbm_pool_tree_view* t, const lbm_pool_comp_move_fields* f,
                               const uint64_t* list, uint64_t begin, uint64_t end);

// GPU: lbm_pool_cpu_move_comp over the tree list `list` [begin, begin + n), with device
// fields (f.nbr_old is not read).
int32_t lbm_pool_tree_gpu_move_comp(lbm_pool_tree_gpu* t, const lbm_pool_comp_move_fields* f,
                                    int32_t list, uint64_t begin, uint64_t n);

#ifdef __cplusplus
}
#endif
