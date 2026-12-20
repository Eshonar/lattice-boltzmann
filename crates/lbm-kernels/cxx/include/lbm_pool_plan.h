// C ABI of the threshold search of a regrid on the node pool (docs/spec/amr_pool.md 6.8 and
// 12.5): the requests of the real nodes from the refinement indicator (lbm_indicator.h) for
// one set of thresholds, the band mask of the indicator values, and the copy of a tree into a
// trial tree whose change is counted (LBM_POOL_MAP_PLAN_COUNT). Element functions:
// lbm/pool_plan.h. Same conventions as lbm_pool.h.
#pragma once

#include <stdint.h>

#include "lbm_indicator.h"
#include "lbm_pool.h"

#ifdef __cplusplus
extern "C" {
#endif

// j of a patch whose values the band mask cleared.
#define LBM_POOL_PLAN_BAND (-2)

// The thresholds of one evaluation.
typedef struct lbm_pool_plan_args {
    double theta;    // flow threshold: DEC_SEED when eta >= theta
    double ratio;    // coarsen ratio: DEC_COK needs ratio > 0 and eta / ratio < theta
    double acoustic; // acoustic threshold a = (N / N_eff)^2 >= 1: DEC_SEED when d2 > a, no
                     // DEC_COK when 4 d2 > a (the patch keeps its level)
    int32_t flow_level; // finest level the indicator refines to (C-D92): no DEC_SEED from it
                        // on; a finer patch, there for a wall band, gets DEC_COK (ratio > 0)
                        // whatever its values
    int32_t reserved;   // 0
} lbm_pool_plan_args;

// ------------------------------------------------------------- CPU: one range per call
//
// Element e of list[begin .. end) (list null: node e) has the values ind[e].

// Band mask: a REAL node with lock LBM_POOL_LOCK_BAND gets eta, d2 and amp2 0, shock 0 and j
// LBM_POOL_PLAN_BAND. *out_count = the masked elements.
int32_t lbm_pool_cpu_plan_mask(const lbm_pool_tree_view* t, const uint64_t* list,
                               uint64_t begin, uint64_t end, lbm_indicator_out* ind,
                               uint64_t* out_count);
// Requests: `dec` of every REAL node becomes DEC_SEED / DEC_COK from its values (the
// decision's seed pass applies the levels and the locks). Other nodes are not touched.
int32_t lbm_pool_cpu_plan_seed(const lbm_pool_tree_view* t, const uint64_t* list,
                               uint64_t begin, uint64_t end, const lbm_indicator_out* ind,
                               const lbm_pool_plan_args* a);

// ------------------------------------------------------------- GPU
//
// The same over list `list` (LBM_POOL_LIST_*) of the tree, element e with ind[e] in device
// memory; the calls wait for the device.
int32_t lbm_pool_tree_gpu_plan_mask(lbm_pool_tree_gpu* t, int32_t list, uint64_t begin,
                                    uint64_t n, lbm_indicator_out* ind, uint64_t* out_count);
int32_t lbm_pool_tree_gpu_plan_seed(lbm_pool_tree_gpu* t, int32_t list, uint64_t begin,
                                    uint64_t n, const lbm_indicator_out* ind,
                                    const lbm_pool_plan_args* a);
// dst (on the device of src) takes src's node arrays, group allocator and lists: a trial
// tree on which a decision, its change and the derivation's level, row and role passes can
// run. The slot allocator and the kernel tables of dst are not touched.
int32_t lbm_pool_tree_gpu_copy_nodes(lbm_pool_tree_gpu* dst, const lbm_pool_tree_gpu* src);
// Device pointers of a list and of a kernel table with their lengths in entries, for the
// kernels of other libraries (the indicator reads the neighbour table and the patch slots).
// They stay valid until the tree grows.
int32_t lbm_pool_tree_gpu_list_ptr(lbm_pool_tree_gpu* t, int32_t list, const uint64_t** out,
                                   uint64_t* out_len);
int32_t lbm_pool_tree_gpu_table_ptr(lbm_pool_tree_gpu* t, int32_t table, const int64_t** out,
                                    uint64_t* out_len);

#ifdef __cplusplus
}
#endif
