// Internal to the GPU library: the arrays of a node pool (pool_tree_gpu.cu) that the
// multi-level step (pool_step_gpu.cu, docs/spec/amr_pool.md section 13) launches on.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "lbm_pool.h"

namespace lbm::pool_tree_gpu {

constexpr int kPartLists = 8;  // LBM_POOL_LIST_* 0 .. 7
constexpr int kPartTables = 5; // LBM_POOL_TABLE_* 0 .. 4

// Device arrays and stream of a tree, valid until its next grow.
struct Parts {
    int device;
    cudaStream_t stream;
    uint64_t* host_word; // one page-locked word of the host, free between calls
    lbm_pool_tree_view v;
    uint64_t* lists[kPartLists];
    int64_t* tables[kPartTables];
    uint64_t table_len[kPartTables];
};

// Fills *out and makes the tree's device current. Returns an LBM status.
int parts(lbm_pool_tree_gpu* t, Parts* out, const char* who);

} // namespace lbm::pool_tree_gpu
