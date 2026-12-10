// C ABI of the data move of a regrid of device-resident AMR (docs/spec/amr_pool.md section
// 6.3): between the derive and the finish, every real patch of a level that was not real
// before gets its distribution from the old tree. A child of a refined leaf takes the
// coarse-to-fine operator of coupling.md section 3 from its parent; a merged patch takes the
// fine-to-coarse operator of section 4 from its eight old children. Both are the operators
// of lbm/coupling.h, so the bits are those of the level coupling. Same conventions as
// lbm_capi.h: int32_t status, lbm_last_error().
//
// The fields are slot-indexed buffers of the data pool: F [slots][27][64] (8-byte values,
// LBM_STORAGE_FP64 or LBM_STORAGE_FX64; the integer arithmetic of LBM_STORAGE_INT64 is not
// supported by the coupling yet), M [slots][4][64] holding the moments of F (run the macro
// phase after the last step), flags [slots][64] already set for the new slots. The operators
// read the kernel rows of the tree before the derive (LBM_POOL_TABLE_NBR_OLD, saved by
// lbm_pool_tree_gpu_save_rows on the GPU) and write only F of the moved patches, so the
// moves of a level may run in any order. M of the moved patches is not written: the next
// step's macro phase makes it.
#pragma once

#include "lbm_capi.h"
#include "lbm_pool.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lbm_pool_move_fields {
    void* f;                  // [n_slots][27][64], written for the moved patches
    const double* m;          // [n_slots][4][64]
    const uint8_t* flags;     // [n_slots][64]
    const lbm_nbr_t* nbr_old; // [n_slots][27]: CPU only (the GPU reads the tree's table)
    uint64_t n_slots;
    // [n_slots][3]: patch coordinates of the slot's node at its level in the frame of the body
    // force (docs/spec/force.md 2.4, 5.2), the new slots' already written; read only with
    // LBM_FORCE_FIELD, refused while null
    const int32_t* origin;
} lbm_pool_move_fields;

// The moves of the nodes list[begin .. end) (list null: node i), all of one level l (the
// list of LBM_POOL_SEL_MOVED over its real patches). `self` are the parameters of level l,
// `coarse` those of level l - 1 (read by new children only; may equal `self` at level 0),
// `finer` those of level l + 1 (read by merged patches only; may equal `self` when no node
// of the list is merged). *out_fallback = the cells of new children whose 4 x 4 x 4 coarse
// stencil was not complete (coupling.md 3.3).
int32_t lbm_pool_cpu_move(const lbm_pool_tree_view* t, const lbm_pool_move_fields* f,
                          const uint64_t* list, uint64_t begin, uint64_t end,
                          const lbm_params* self, const lbm_params* coarse,
                          const lbm_params* finer, uint64_t* out_fallback);

// GPU: copies the kernel rows of the slots below the slot allocator's mark to
// LBM_POOL_TABLE_NBR_OLD. Call it before the derive whose data move follows.
int32_t lbm_pool_tree_gpu_save_rows(lbm_pool_tree_gpu* t);

// GPU: lbm_pool_cpu_move over the tree list `list` [begin, begin + n), with device fields
// (f.nbr_old is not read).
int32_t lbm_pool_tree_gpu_move(lbm_pool_tree_gpu* t, const lbm_pool_move_fields* f, int32_t list,
                               uint64_t begin, uint64_t n, const lbm_params* self,
                               const lbm_params* coarse, const lbm_params* finer,
                               uint64_t* out_fallback);

#ifdef __cplusplus
}
#endif
