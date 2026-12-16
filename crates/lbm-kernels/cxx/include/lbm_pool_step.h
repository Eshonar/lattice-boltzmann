// C ABI of the multi-level time step on the slots of a node pool (docs/spec/amr_pool.md
// section 13): the step of lbm-amr (macro, ghosts of the finer level, collide_push, the
// refluxing passes, the covered patches) on fields that every level shares, each level with
// its own buffer parity. The operators are those of lbm/step.h, lbm/coupling.h and
// lbm/reflux.h, called on views of one element, so the bits are those of lbm-amr. Same
// conventions as lbm_capi.h: int32_t status, lbm_last_error().
//
// Fields are slot-indexed: F twice ([n_slots][27][64] 8-byte values, LBM_STORAGE_FP64 or
// LBM_STORAGE_FX64), M [n_slots][4][64], flags [n_slots][64]. Level l reads F_src = F[p_l] and
// writes F_dst = F[1 - p_l]; the caller keeps the parities p_l.
#pragma once

#include "lbm_capi.h"
#include "lbm_pool.h"

#ifdef __cplusplus
extern "C" {
#endif

// Role of a slot for the refluxing (the REFLUX_* values of lbm/reflux.h).
#define LBM_POOL_SLOT_OTHER 0
#define LBM_POOL_SLOT_REAL 1
#define LBM_POOL_SLOT_GHOST 2
#define LBM_POOL_SLOT_COVERED 3
// ==================== load movement: begin (amr_pool.md 14.40)
// Roles of the compressible step's passes alone (lbm_pool_comp_step.h), in a window of two
// steps of a level whose patches are in part computed elsewhere: RING, real cells that hold
// valid values only to a depth (the distance to the nearest REAL cell) and are computed that
// far; AWAY, a patch another buffer computes, which the passes skip.
#define LBM_POOL_SLOT_RING 4
#define LBM_POOL_SLOT_AWAY 5
// A covered patch in a transit buffer (docs/spec/load_queue.md Q-D8): covered for the refluxing,
// valid to the depths of RING for the passes.
#define LBM_POOL_SLOT_COVERED_RING 6
// ==================== load movement: end

// The refluxing passes (lbm/reflux.h): arg is the fine sub step (0, 1) for FINE, nonzero for
// momentum for APPLY, unused for COARSE.
#define LBM_POOL_REFLUX_COARSE 0
#define LBM_POOL_REFLUX_FINE 1
#define LBM_POOL_REFLUX_APPLY 2

typedef struct lbm_pool_step_fields {
    void* f[2];               // F0, F1: [n_slots][27][64]
    double* m;                // [n_slots][4][64]
    const uint8_t* flags;     // [n_slots][64]
    const lbm_nbr_t* nbr;     // [n_slots][27] the tree's LBM_POOL_TABLE_NBR (CPU; the GPU
                              // entry points read the tree's own table)
    const uint8_t* slot_role; // [n_slots] LBM_POOL_SLOT_* (refluxing only; may be null without)
    const uint8_t* interior;  // [n_slots] lbm_cpu_interior_mask, or null (CPU macro/collide)
    const double* wall_u;     // [n_wall][3]
    uint32_t n_wall;
    int32_t kernels;          // lbm_kernels of the CPU phases (the GPU runs the generic copy)
    uint64_t n_slots;
    // [n_slots][3]: patch coordinates of the slot's node at its level in the frame of the body
    // force (docs/spec/force.md 2.4, 5.2); read only with LBM_FORCE_FIELD, refused while null
    const int32_t* origin;
} lbm_pool_step_fields;

// ------------------------------------------------------------- CPU: one range per call
//
// Every pass writes only its own elements (patches, or interface accumulators), so ranges of
// one pass may run on different threads.

// Ghost patches i in [begin, end) of a level: slots[i] its slot, nodes[i] its tree node (the
// octant is the node number mod 8), src[i] the slot of its coarse leaf (LBM_POOL_TABLE_GHOST).
// Coarse M -> F[fine_parity] of the ghost. *out_fallback = cells whose coarse stencil was not
// complete (coupling.md 3.3).
int32_t lbm_pool_cpu_step_prolong(const lbm_pool_step_fields* f, int32_t fine_parity,
                                  const uint64_t* slots, const uint64_t* nodes,
                                  const int64_t* src, uint64_t begin, uint64_t end,
                                  const lbm_params* fine, const lbm_params* coarse,
                                  uint64_t* out_fallback);

// Covered patches i in [begin, end) of a level: slots[i] its slot, children[8 i ..] the slots
// of its children (LBM_POOL_TABLE_COVERED, -1 for none). F[fine_parity] of the children ->
// F[coarse_parity] of the covered patch.
int32_t lbm_pool_cpu_step_restrict(const lbm_pool_step_fields* f, int32_t fine_parity,
                                   int32_t coarse_parity, const uint64_t* slots,
                                   const int64_t* children, uint64_t begin, uint64_t end,
                                   const lbm_params* fine, const lbm_params* coarse);

// Refluxing pass `pass` over the interface nodes nodes[i], i in [begin, end) (the list of
// LBM_POOL_SEL_INTERFACE for one level pair; the ghosts in their groups are the children).
// acc[(i * LBM_REFLUX_K + k) * 64 + c] are the accumulators of entry i. `params`: those of the
// level whose F the pass reads (only the storage is used).
int32_t lbm_pool_cpu_step_reflux(const lbm_pool_tree_view* t, const lbm_pool_step_fields* f,
                                 int32_t pass, int32_t arg, int32_t coarse_parity,
                                 int32_t fine_parity, const uint64_t* nodes, uint64_t begin,
                                 uint64_t end, double* acc, const lbm_params* params);

// F[from] -> F[to] of slots[i], i in [begin, end) (13.7: the parity of a level set to 0).
int32_t lbm_pool_cpu_step_copy(const lbm_pool_step_fields* f, int32_t from, int32_t to,
                               const uint64_t* slots, uint64_t begin, uint64_t end);

// Conservation after refinement (13.8): for every new child among the nodes list[begin .. end)
// (list null: node i), the moves of one level l >= 1 as lbm_pool_cpu_move took them, each
// 2 x 2 x 2 block of fluid cells that one parent cell covers takes the difference between the
// parent cell's mass and momentum (rho V = rho pend(w), docs/spec/force.md 3, read from the
// parent's old slot) and the block's mean. Other moves are skipped. Run on F[parity] after the move of the level and before the
// finish. `fine`: parameters of level l, `coarse`: of level l - 1.
int32_t lbm_pool_cpu_step_conserve(const lbm_pool_tree_view* t, const lbm_pool_step_fields* f,
                                   int32_t parity, const uint64_t* list, uint64_t begin,
                                   uint64_t end, const lbm_params* fine,
                                   const lbm_params* coarse);

// Several devices (docs/spec/amr_pool.md 13.9). owner[slots[i]] = the device that owns node
// nodes[i] under the tree's cuts (8.2), for i in [begin, end) with slots[i] < n_slots (the
// patch list and LBM_POOL_LIST_PATCH_SLOTS; a patch without a slot here is skipped).
int32_t lbm_pool_cpu_step_owners(const lbm_pool_tree_view* t, uint8_t* owner, uint64_t n_slots,
                                 const uint64_t* nodes, const uint64_t* slots, uint64_t begin,
                                 uint64_t end);

// The F_dst of slots[i], i in [begin, end), that device `sender` pushed into its copies:
// packed row i ([27][64] 8-byte values, i counted from 0 at the list's start) gives F[parity]
// of slots[i] here the entries the sender wrote (lbm/pool_step.h merge_takes: the source cell
// c - c_q lies in a slot of the sender, and it and c are fluid); the other entries stay.
// owner: lbm_pool_cpu_step_owners. f->nbr: the tree's neighbour table.
int32_t lbm_pool_cpu_step_merge(const lbm_pool_step_fields* f, const uint8_t* owner,
                                int32_t parity, uint32_t sender, const uint64_t* slots,
                                uint64_t begin, uint64_t end, const void* packed);

// ------------------------------------------------------------------------------ GPU
//
// On the tree's own stream and arrays: lists are tree lists (LBM_POOL_LIST_*), tables the tree's
// tables, the fields device buffers of the tree's device. The calls queue work and return;
// lbm_pool_tree_gpu_step_sync waits for it. Elements that would read or write outside the
// fields add 2^40 to *counter (a device u64), fallback cells add 1 each.

// role[slot] for every patch of the patch list: ranges[4 l .. 4 l + 4] are the role ranges of
// level l (tree::Derived::ranges), n_levels levels; role[0 .. n_slots) is cleared first.
int32_t lbm_pool_tree_gpu_step_roles(lbm_pool_tree_gpu* t, uint8_t* role, uint64_t n_slots,
                                     const uint64_t* ranges, uint32_t n_levels);

// Phase (a), phase (b) (generic copy) on the slots LBM_POOL_LIST_PATCH_SLOTS[begin, begin + n)
// with F_src = F[parity].
int32_t lbm_pool_tree_gpu_step_macro(lbm_pool_tree_gpu* t, const lbm_pool_step_fields* f,
                                     int32_t parity, uint64_t begin, uint64_t n,
                                     const lbm_params* params, uint64_t* counter);
int32_t lbm_pool_tree_gpu_step_collide(lbm_pool_tree_gpu* t, const lbm_pool_step_fields* f,
                                       int32_t parity, uint64_t begin, uint64_t n,
                                       const lbm_params* params, uint64_t* counter);

// lbm_pool_cpu_step_prolong for the ghosts at patch list positions [begin, begin + n), whose
// sources are LBM_POOL_TABLE_GHOST[table_begin ..].
int32_t lbm_pool_tree_gpu_step_prolong(lbm_pool_tree_gpu* t, const lbm_pool_step_fields* f,
                                       int32_t fine_parity, uint64_t begin, uint64_t n,
                                       uint64_t table_begin, const lbm_params* fine,
                                       const lbm_params* coarse, uint64_t* counter);

// lbm_pool_cpu_step_restrict for the covered patches at patch list positions [begin, begin + n),
// whose children are LBM_POOL_TABLE_COVERED[8 table_begin ..].
int32_t lbm_pool_tree_gpu_step_restrict(lbm_pool_tree_gpu* t, const lbm_pool_step_fields* f,
                                        int32_t fine_parity, int32_t coarse_parity,
                                        uint64_t begin, uint64_t n, uint64_t table_begin,
                                        const lbm_params* fine, const lbm_params* coarse,
                                        uint64_t* counter);

// lbm_pool_cpu_step_reflux over LBM_POOL_LIST_REFLUX[begin, begin + n); acc (device) holds the
// n entries.
int32_t lbm_pool_tree_gpu_step_reflux(lbm_pool_tree_gpu* t, const lbm_pool_step_fields* f,
                                      int32_t pass, int32_t arg, int32_t coarse_parity,
                                      int32_t fine_parity, uint64_t begin, uint64_t n,
                                      double* acc, const lbm_params* params, uint64_t* counter);

// lbm_pool_cpu_step_copy over LBM_POOL_LIST_PATCH_SLOTS[begin, begin + n).
int32_t lbm_pool_tree_gpu_step_copy(lbm_pool_tree_gpu* t, const lbm_pool_step_fields* f,
                                    int32_t from, int32_t to, uint64_t begin, uint64_t n,
                                    uint64_t* counter);

// lbm_pool_cpu_step_conserve over LBM_POOL_LIST_MOVES [begin, begin + n).
int32_t lbm_pool_tree_gpu_step_conserve(lbm_pool_tree_gpu* t, const lbm_pool_step_fields* f,
                                        int32_t parity, uint64_t begin, uint64_t n,
                                        const lbm_params* fine, const lbm_params* coarse,
                                        uint64_t* counter);

// lbm_pool_cpu_step_owners over the patch list [0, n_patches) and LBM_POOL_LIST_PATCH_SLOTS;
// owner[0 .. n_slots) is cleared first.
int32_t lbm_pool_tree_gpu_step_owners(lbm_pool_tree_gpu* t, uint8_t* owner, uint64_t n_slots,
                                      uint64_t n_patches);

// lbm_pool_cpu_step_merge for slots[0 .. n) and packed rows (device buffers of the tree's
// device, which the caller keeps until the step sync).
int32_t lbm_pool_tree_gpu_step_merge(lbm_pool_tree_gpu* t, const lbm_pool_step_fields* f,
                                     const uint8_t* owner, int32_t parity, uint32_t sender,
                                     const uint64_t* slots, uint64_t n, const void* packed,
                                     uint64_t* counter);

// Waits for the queued work; *out_count = *counter, which is then cleared. counter may be null
// (then out_count too).
int32_t lbm_pool_tree_gpu_step_sync(lbm_pool_tree_gpu* t, uint64_t* counter, uint64_t* out_count);

#ifdef __cplusplus
}
#endif
