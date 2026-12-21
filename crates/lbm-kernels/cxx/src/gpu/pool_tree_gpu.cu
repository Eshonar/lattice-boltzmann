// GPU entry points of the node pool (docs/spec/amr_pool.md sections 4 and 6.2). The element
// functions are lbm/pool_tree.h, which the CPU entry points run over ranges; here a selection
// pass is a CUB exclusive scan of the counts and a scatter kernel, a map pass is a
// grid-stride kernel and a CUB sum of its error flags. Every thread writes only the nodes and
// outputs of its own element, so the bits equal the CPU's.

// CUB (CCCL) needs MSVC's conforming preprocessor: build.rs passes /Zc:preprocessor to cl.exe.
#include <cuda_runtime.h>

#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/iterator>

#include <cstddef>
#include <new>

#include "cuda_util.h"
#include "lbm/pool_tree.h"
#include "lbm_pool.h"
#include "lbm_pool_move.h"
#include "lbm_pool_move_comp.h"
#include "lbm_pool_plan.h"
#include "pool_gpu_internal.h"
#include "pool_move_gpu_internal.h"
#include "pool_plan_gpu_internal.h"
#include "pool_tree_gpu_internal.h"

namespace {

constexpr int kThreads = 256;
constexpr uint64_t kMaxBlocks = 1u << 16;
constexpr int kLists = 8;
constexpr int kTables = 5;

unsigned blocks_for(uint64_t n) {
    const uint64_t b = (n + kThreads - 1) / kThreads;
    return (unsigned)(b < 1 ? 1 : (b > kMaxBlocks ? kMaxBlocks : b));
}

__device__ __forceinline__ uint64_t first_index() {
    return (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
}

__device__ __forceinline__ uint64_t grid_stride() { return (uint64_t)gridDim.x * blockDim.x; }

// Node of element e of a list (null list: the identity) or n_nodes when out of range.
LBM_HD LBM_INLINE uint64_t node_at(const uint64_t* list, uint64_t begin, uint64_t e,
                                   uint64_t n_nodes) {
    const uint64_t i = list ? list[begin + e] : begin + e;
    return i < n_nodes ? i : n_nodes;
}

// Selection count of element e for e < n, 0 at n (the extra item that carries the total).
struct SelCountAt {
    lbm_pool_tree_view t;
    int pass;
    const uint64_t* list;
    uint64_t begin;
    uint64_t n;
    LBM_HD uint64_t operator()(uint64_t e) const {
        if (e >= n) return 0u;
        const uint64_t i = node_at(list, begin, e, t.n_nodes);
        return i < t.n_nodes ? lbm::pool::select_count(t, pass, i) : 0u;
    }
};

struct ValueAt {
    const uint64_t* v;
    LBM_HD uint64_t operator()(uint64_t i) const { return v[i]; }
};

__global__ void scatter_kernel(lbm_pool_tree_view t, int pass, const uint64_t* list,
                               uint64_t begin, uint64_t n, const uint64_t* offsets,
                               uint64_t* out) {
    for (uint64_t e = first_index(); e < n; e += grid_stride()) {
        const uint64_t i = node_at(list, begin, e, t.n_nodes);
        if (i >= t.n_nodes) continue;
        if (lbm::pool::select_count(t, pass, i) > 0) {
            lbm::pool::select_write(t, pass, i, out + offsets[e]);
        }
    }
}

__global__ void map_kernel(lbm_pool_tree_view t, int pass, const uint64_t* list, uint64_t begin,
                           uint64_t n, lbm_pool_tree_args a, uint64_t* errors) {
    for (uint64_t e = first_index(); e < n; e += grid_stride()) {
        const uint64_t i = node_at(list, begin, e, t.n_nodes);
        errors[e] = i < t.n_nodes ? lbm::pool::map_element(t, pass, e, i, a) : 1u;
    }
}

} // namespace

struct lbm_pool_tree_gpu {
    int device = 0;
    cudaStream_t stream = nullptr;
    uint64_t n_groups = 0;
    lbm_pool_tree_view v{};               // device arrays, n_nodes = 8 n_groups
    lbm_pool_gpu* pools[2] = {nullptr, nullptr};
    uint64_t* lists[kLists] = {};          // [n_nodes] each
    int64_t* tables[kTables] = {};         // NBR [slots * 27], GHOST [n_nodes], COVERED [8 n_nodes],
                                           // NBR_OLD [slots * 27], ORIGIN [ceil(3 slots / 2)]
    uint64_t table_len[kTables] = {};
    uint64_t* offsets = nullptr;           // [n_nodes + 1]
    uint64_t* errors = nullptr;            // [n_nodes]
    uint64_t* scalar = nullptr;            // [1]
    uint64_t* host_word = nullptr;         // [1], page-locked host memory
    void* temp = nullptr;
    size_t temp_bytes = 0;
    uint64_t* cuts = nullptr;              // [cut_levels * (n_devices - 1)] (amr_pool.md 8.2)
    uint64_t* cuts_old = nullptr;          // null outside a recut
    uint64_t* own_keys = nullptr;          // [n_own] (amr_pool.md 14.64, C-D96)
};

namespace {

using Tree = lbm_pool_tree_gpu;

int select_device(const Tree* t, const char* who) {
    if (!t) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: tree is null", who);
    LBM_CUDA_CHECK(cudaSetDevice(t->device));
    return LBM_OK;
}

cudaError_t finish(Tree* t) {
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaStreamSynchronize(t->stream);
    return e;
}

// *p becomes an array of n_new elements: the first n_old copied from the old array, the rest
// set to the byte `fill`. n_old may be 0 (and *p null).
template <class T>
cudaError_t regrow(T** p, uint64_t n_old, uint64_t n_new, int fill, cudaStream_t s) {
    T* q = nullptr;
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&q), (n_new < 1 ? 1 : n_new) * sizeof(T));
    if (e != cudaSuccess) return e;
    // Nothing to keep before the first allocation (the offsets count n_old + 1 even then).
    const uint64_t keep = *p == nullptr ? 0 : n_old < n_new ? n_old : n_new;
    if (keep > 0) e = cudaMemcpyAsync(q, *p, keep * sizeof(T), cudaMemcpyDeviceToDevice, s);
    if (e == cudaSuccess && n_new > keep) {
        e = cudaMemsetAsync(q + keep, fill, (n_new - keep) * sizeof(T), s);
    }
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) {
        cudaFree(q);
        return e;
    }
    if (*p) e = cudaFree(*p);
    *p = q;
    return e;
}

// Node arrays, lists and node-sized tables for `groups` groups (keeping what is there).
cudaError_t grow_nodes(Tree* t, uint64_t groups) {
    const uint64_t n_old = t->v.n_nodes;
    const uint64_t n_new = groups * lbm::pool::CHILDREN;
    cudaStream_t s = t->stream;
    cudaError_t e = regrow(&t->v.key, n_old, n_new, 0, s);
    if (e == cudaSuccess) e = regrow(&t->v.level, n_old, n_new, 0, s);
    if (e == cudaSuccess) e = regrow(&t->v.state, n_old, n_new, 0, s);
    if (e == cudaSuccess) e = regrow(&t->v.role, n_old, n_new, 0, s);
    if (e == cudaSuccess) e = regrow(&t->v.mark, n_old, n_new, 0, s);
    if (e == cudaSuccess) e = regrow(&t->v.dec, n_old, n_new, 0, s);
    if (e == cudaSuccess) e = regrow(&t->v.lock, n_old, n_new, 0, s);
    if (e == cudaSuccess) e = regrow(&t->v.dist, n_old, n_new, 0, s);
    if (e == cudaSuccess) e = regrow(&t->v.dist_next, n_old, n_new, 0, s);
    if (e == cudaSuccess) e = regrow(&t->v.need, n_old, n_new, 0, s);
    if (e == cudaSuccess) e = regrow(&t->v.peer, n_old, n_new, 0, s);
    if (e == cudaSuccess) e = regrow(&t->v.child, n_old, n_new, 0xff, s);
    if (e == cudaSuccess) e = regrow(&t->v.data, n_old, n_new, 0xff, s);
    if (e == cudaSuccess) e = regrow(&t->v.nbr, n_old * lbm::NBR, n_new * lbm::NBR, 0xff, s);
    if (e == cudaSuccess) e = regrow(&t->v.parent, t->n_groups, groups, 0xff, s);
    for (int k = 0; k < kLists && e == cudaSuccess; ++k) e = regrow(&t->lists[k], n_old, n_new, 0, s);
    if (e == cudaSuccess) e = regrow(&t->offsets, n_old + 1, n_new + 1, 0, s);
    if (e == cudaSuccess) e = regrow(&t->errors, n_old, n_new, 0, s);
    if (e == cudaSuccess) {
        e = regrow(&t->tables[LBM_POOL_TABLE_GHOST], t->table_len[LBM_POOL_TABLE_GHOST], n_new,
                   0xff, s);
    }
    if (e == cudaSuccess) t->table_len[LBM_POOL_TABLE_GHOST] = n_new;
    if (e == cudaSuccess) {
        e = regrow(&t->tables[LBM_POOL_TABLE_COVERED], t->table_len[LBM_POOL_TABLE_COVERED],
                   n_new * lbm::pool::CHILDREN, 0xff, s);
    }
    if (e == cudaSuccess) t->table_len[LBM_POOL_TABLE_COVERED] = n_new * lbm::pool::CHILDREN;
    if (e == cudaSuccess) {
        t->v.n_nodes = n_new;
        t->n_groups = groups;
    }
    return e;
}

cudaError_t grow_slot_table(Tree* t, uint64_t slots) {
    const uint64_t n_new = slots * lbm::NBR;
    cudaError_t e = regrow(&t->tables[LBM_POOL_TABLE_NBR], t->table_len[LBM_POOL_TABLE_NBR],
                           n_new, 0xff, t->stream);
    if (e == cudaSuccess) t->table_len[LBM_POOL_TABLE_NBR] = n_new;
    if (e == cudaSuccess) {
        e = regrow(&t->tables[LBM_POOL_TABLE_NBR_OLD], t->table_len[LBM_POOL_TABLE_NBR_OLD], n_new,
                   0xff, t->stream);
    }
    if (e == cudaSuccess) t->table_len[LBM_POOL_TABLE_NBR_OLD] = n_new;
    const uint64_t n_origin = (slots * 3 + 1) / 2;
    if (e == cudaSuccess) {
        e = regrow(&t->tables[LBM_POOL_TABLE_ORIGIN], t->table_len[LBM_POOL_TABLE_ORIGIN],
                   n_origin, 0xff, t->stream);
    }
    if (e == cudaSuccess) t->table_len[LBM_POOL_TABLE_ORIGIN] = n_origin;
    return e;
}

cudaError_t ensure_temp(Tree* t, size_t bytes) {
    if (t->temp_bytes >= bytes && t->temp) return cudaSuccess;
    if (t->temp) {
        cudaError_t e = cudaFree(t->temp);
        t->temp = nullptr;
        t->temp_bytes = 0;
        if (e != cudaSuccess) return e;
    }
    cudaError_t e = cudaMalloc(&t->temp, bytes < 1 ? 1 : bytes);
    if (e == cudaSuccess) t->temp_bytes = bytes < 1 ? 1 : bytes;
    return e;
}

template <class Fn>
cudaError_t scan_items(Tree* t, Fn fn, uint64_t n_items, uint64_t* out) {
    auto in = cuda::make_transform_iterator(cuda::make_counting_iterator<uint64_t>(0), fn);
    size_t bytes = 0;
    cudaError_t e = cub::DeviceScan::ExclusiveSum(nullptr, bytes, in, out, n_items, t->stream);
    if (e != cudaSuccess) return e;
    e = ensure_temp(t, bytes);
    if (e != cudaSuccess) return e;
    return cub::DeviceScan::ExclusiveSum(t->temp, bytes, in, out, n_items, t->stream);
}

template <class Fn>
cudaError_t reduce_sum(Tree* t, Fn fn, uint64_t n_items, uint64_t* out) {
    auto in = cuda::make_transform_iterator(cuda::make_counting_iterator<uint64_t>(0), fn);
    size_t bytes = 0;
    cudaError_t e = cub::DeviceReduce::Sum(nullptr, bytes, in, out, n_items, t->stream);
    if (e != cudaSuccess) return e;
    e = ensure_temp(t, bytes);
    if (e != cudaSuccess) return e;
    return cub::DeviceReduce::Sum(t->temp, bytes, in, out, n_items, t->stream);
}

cudaError_t release_all(Tree* t) {
    cudaError_t first = cudaSuccess;
    auto note = [&](cudaError_t e) {
        if (first == cudaSuccess) first = e;
    };
    note(cudaFree(t->v.key));
    note(cudaFree(t->v.level));
    note(cudaFree(t->v.state));
    note(cudaFree(t->v.role));
    note(cudaFree(t->v.mark));
    note(cudaFree(t->v.dec));
    note(cudaFree(t->v.lock));
    note(cudaFree(t->v.dist));
    note(cudaFree(t->v.dist_next));
    note(cudaFree(t->v.need));
    note(cudaFree(t->v.peer));
    note(cudaFree(t->cuts));
    note(cudaFree(t->cuts_old));
    note(cudaFree(t->own_keys));
    note(cudaFree(t->v.child));
    note(cudaFree(t->v.data));
    note(cudaFree(t->v.nbr));
    note(cudaFree(t->v.parent));
    for (int k = 0; k < kLists; ++k) note(cudaFree(t->lists[k]));
    for (int k = 0; k < kTables; ++k) note(cudaFree(t->tables[k]));
    note(cudaFree(t->offsets));
    note(cudaFree(t->errors));
    note(cudaFree(t->scalar));
    if (t->host_word) note(cudaFreeHost(t->host_word));
    note(cudaFree(t->temp));
    for (int k = 0; k < 2; ++k) {
        if (t->pools[k] && lbm_pool_gpu_destroy(t->pools[k]) != LBM_OK && first == cudaSuccess) {
            first = cudaErrorUnknown;
        }
    }
    if (t->stream) note(cudaStreamDestroy(t->stream));
    delete t;
    return first;
}

int check_pool(int32_t pool, const char* who) {
    if (pool != LBM_POOL_GROUPS && pool != LBM_POOL_SLOTS) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: allocator %d", who, (int)pool);
    }
    return LBM_OK;
}

// Device list `id` (-1: the identity, null) or an error.
int list_of(const Tree* t, int32_t id, bool writable, const uint64_t** out, const char* who) {
    if (id == LBM_POOL_LIST_NODES && !writable) {
        *out = nullptr;
        return LBM_OK;
    }
    if (id < 0 || id >= kLists) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: list %d", who, (int)id);
    *out = t->lists[id];
    return LBM_OK;
}

int check_span(uint64_t begin, uint64_t n, uint64_t len, const char* who) {
    if (begin > len || n > len - begin) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: [%llu, +%llu) outside %llu entries", who,
                              (unsigned long long)begin, (unsigned long long)n,
                              (unsigned long long)len);
    }
    return LBM_OK;
}

// Runs a map pass with device arguments a; *out_errors = the error flags' sum.
int run_map(Tree* t, int32_t pass, const uint64_t* list, uint64_t begin, uint64_t n,
            const lbm_pool_tree_args& a, uint64_t* out_errors) {
    *out_errors = 0;
    if (n == 0) return LBM_OK;
    map_kernel<<<blocks_for(n), kThreads, 0, t->stream>>>(t->v, pass, list, begin, n, a,
                                                          t->errors);
    LBM_CUDA_CHECK(cudaGetLastError());
    LBM_CUDA_CHECK(reduce_sum(t, ValueAt{t->errors}, n, t->scalar));
    LBM_CUDA_CHECK(cudaMemcpyAsync(out_errors, t->scalar, sizeof(uint64_t),
                                   cudaMemcpyDeviceToHost, t->stream));
    LBM_CUDA_CHECK(finish(t));
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_pool_tree_gpu_create(int32_t device, uint64_t n_groups, uint64_t n_slots,
                                            lbm_pool_tree_gpu** out) {
    const char* who = "lbm_pool_tree_gpu_create";
    if (!out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    *out = nullptr;
    if (n_groups > (UINT64_MAX / lbm::NBR) / lbm::pool::CHILDREN) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu groups", who,
                              (unsigned long long)n_groups);
    }
    LBM_CUDA_CHECK(cudaSetDevice(device));
    Tree* t = new (std::nothrow) Tree();
    if (!t) return lbm::set_error(LBM_ERR_OUT_OF_MEMORY, "%s: host allocation failed", who);
    t->device = device;
    t->v.n_devices = 1;
    cudaError_t e = cudaStreamCreateWithFlags(&t->stream, cudaStreamNonBlocking);
    if (e == cudaSuccess) e = grow_nodes(t, n_groups);
    if (e == cudaSuccess) e = grow_slot_table(t, n_slots);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&t->scalar), sizeof(uint64_t));
    if (e == cudaSuccess) {
        e = cudaHostAlloc(reinterpret_cast<void**>(&t->host_word), sizeof(uint64_t),
                          cudaHostAllocDefault);
    }
    if (e != cudaSuccess) {
        release_all(t);
        return lbm::cuda_fail(e, who);
    }
    if (int rc = lbm_pool_gpu_create(device, n_groups, &t->pools[LBM_POOL_GROUPS])) {
        release_all(t);
        return rc;
    }
    if (int rc = lbm_pool_gpu_create(device, n_slots, &t->pools[LBM_POOL_SLOTS])) {
        release_all(t);
        return rc;
    }
    *out = t;
    return LBM_OK;
}

extern "C" int32_t lbm_pool_tree_gpu_destroy(lbm_pool_tree_gpu* t) {
    if (!t) return LBM_OK;
    cudaError_t e = cudaSetDevice(t->device);
    if (e == cudaSuccess && t->stream) e = cudaStreamSynchronize(t->stream);
    const cudaError_t r = release_all(t);
    if (e == cudaSuccess) e = r;
    if (e != cudaSuccess) return lbm::cuda_fail(e, "lbm_pool_tree_gpu_destroy");
    return LBM_OK;
}

extern "C" int32_t lbm_pool_tree_gpu_grow(lbm_pool_tree_gpu* t, int32_t pool, uint64_t capacity) {
    const char* who = "lbm_pool_tree_gpu_grow";
    if (int rc = select_device(t, who)) return rc;
    if (int rc = check_pool(pool, who)) return rc;
    uint64_t cap = 0, hwm = 0;
    if (int rc = lbm_pool_gpu_state(t->pools[pool], &cap, &hwm)) return rc;
    if (capacity <= cap) return LBM_OK;
    if (pool == LBM_POOL_GROUPS) {
        if (capacity > (UINT64_MAX / lbm::NBR) / lbm::pool::CHILDREN) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu groups", who,
                                  (unsigned long long)capacity);
        }
        LBM_CUDA_CHECK(grow_nodes(t, capacity));
    } else {
        if (capacity > UINT64_MAX / lbm::NBR) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu slots", who,
                                  (unsigned long long)capacity);
        }
        LBM_CUDA_CHECK(grow_slot_table(t, capacity));
    }
    return lbm_pool_gpu_grow(t->pools[pool], capacity);
}

extern "C" int32_t lbm_pool_tree_gpu_set_cuts(lbm_pool_tree_gpu* t, uint32_t n_devices,
                                              uint32_t cut_levels, const uint64_t* cuts,
                                              const uint64_t* cuts_old) {
    const char* who = "lbm_pool_tree_gpu_set_cuts";
    if (int rc = select_device(t, who)) return rc;
    if (n_devices < 1 || n_devices > LBM_POOL_MAX_DEVICES ||
        (n_devices > 1 && (!cuts || cut_levels == 0))) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %u devices with %u cut levels", who,
                              (unsigned)n_devices, (unsigned)cut_levels);
    }
    LBM_CUDA_CHECK(cudaStreamSynchronize(t->stream));
    LBM_CUDA_CHECK(cudaFree(t->cuts));
    LBM_CUDA_CHECK(cudaFree(t->cuts_old));
    t->cuts = nullptr;
    t->cuts_old = nullptr;
    t->v.cuts = nullptr;
    t->v.cuts_old = nullptr;
    t->v.n_devices = 1;
    t->v.cut_levels = 0;
    if (n_devices > 1) {
        const uint64_t n = (uint64_t)cut_levels * (n_devices - 1u);
        LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&t->cuts), n * sizeof(uint64_t)));
        LBM_CUDA_CHECK(cudaMemcpy(t->cuts, cuts, n * sizeof(uint64_t), cudaMemcpyHostToDevice));
        if (cuts_old) {
            LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&t->cuts_old), n * sizeof(uint64_t)));
            LBM_CUDA_CHECK(cudaMemcpy(t->cuts_old, cuts_old, n * sizeof(uint64_t),
                                      cudaMemcpyHostToDevice));
        }
        // pageable copies may still be in flight on the legacy stream, which the tree's
        // non-blocking stream does not wait for
        LBM_CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
        t->v.cuts = t->cuts;
        t->v.cuts_old = t->cuts_old;
        t->v.n_devices = n_devices;
        t->v.cut_levels = cut_levels;
    }
    return LBM_OK;
}

// ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
extern "C" int32_t lbm_pool_tree_gpu_set_own(lbm_pool_tree_gpu* t, uint32_t own_level,
                                             uint32_t own_top, uint64_t n_own,
                                             const uint64_t* own_keys) {
    const char* who = "lbm_pool_tree_gpu_set_own";
    if (int rc = select_device(t, who)) return rc;
    if (n_own > 0 && !own_keys) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu keys without an array", who,
                              (unsigned long long)n_own);
    }
    for (uint64_t k = 1; k < n_own; ++k) {
        if (own_keys[k - 1] >= own_keys[k]) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: keys %llu and %llu do not increase",
                                  who, (unsigned long long)(k - 1), (unsigned long long)k);
        }
    }
    LBM_CUDA_CHECK(cudaStreamSynchronize(t->stream));
    LBM_CUDA_CHECK(cudaFree(t->own_keys));
    t->own_keys = nullptr;
    t->v.own_keys = nullptr;
    t->v.n_own = 0;
    t->v.own_level = 0;
    t->v.own_top = 0;
    if (n_own > 0) {
        LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&t->own_keys), n_own * sizeof(uint64_t)));
        LBM_CUDA_CHECK(cudaMemcpy(t->own_keys, own_keys, n_own * sizeof(uint64_t),
                                  cudaMemcpyHostToDevice));
        // pageable copies may still be in flight on the legacy stream (as in set_cuts)
        LBM_CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
        t->v.own_keys = t->own_keys;
        t->v.n_own = n_own;
        t->v.own_level = own_level;
        t->v.own_top = own_top != 0 ? 1u : 0u;
    }
    return LBM_OK;
}
// ==================== own set of a level: end

extern "C" int32_t lbm_pool_tree_gpu_pool_state(const lbm_pool_tree_gpu* t, int32_t pool,
                                                uint64_t* out_capacity, uint64_t* out_hwm) {
    const char* who = "lbm_pool_tree_gpu_pool_state";
    if (!t) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: tree is null", who);
    if (int rc = check_pool(pool, who)) return rc;
    return lbm_pool_gpu_state(t->pools[pool], out_capacity, out_hwm);
}

extern "C" int32_t lbm_pool_tree_gpu_restore(lbm_pool_tree_gpu* t, int32_t pool,
                                             const uint8_t* live, uint64_t hwm) {
    const char* who = "lbm_pool_tree_gpu_restore";
    if (int rc = select_device(t, who)) return rc;
    if (int rc = check_pool(pool, who)) return rc;
    return lbm_pool_gpu_restore(t->pools[pool], live, hwm);
}

extern "C" int32_t lbm_pool_tree_gpu_live(lbm_pool_tree_gpu* t, int32_t pool, uint8_t* out,
                                          uint64_t first, uint64_t count) {
    const char* who = "lbm_pool_tree_gpu_live";
    if (int rc = select_device(t, who)) return rc;
    if (int rc = check_pool(pool, who)) return rc;
    return lbm_pool_gpu_live(t->pools[pool], out, first, count);
}

namespace {

// Copies groups [first, first + count) between device and host; to_device picks the way.
int copy_groups(Tree* t, const lbm_pool_tree_view* h, uint64_t first, uint64_t count,
                bool to_device, const char* who) {
    if (!h || (count > 0 && (!h->key || !h->level || !h->state || !h->role || !h->mark ||
                             !h->dec || !h->lock || !h->dist || !h->dist_next ||
                             !h->child || !h->data || !h->nbr || !h->parent || !h->need ||
                             !h->peer))) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: incomplete host view", who);
    }
    if (int rc = check_span(first, count, t->n_groups, who)) return rc;
    const uint64_t n0 = first * lbm::pool::CHILDREN;
    const uint64_t n = count * lbm::pool::CHILDREN;
    const cudaMemcpyKind kind = to_device ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
    auto copy = [&](void* dev, void* host, size_t elem, uint64_t at, uint64_t len) {
        char* d = static_cast<char*>(dev) + at * elem;
        return to_device ? cudaMemcpyAsync(d, host, len * elem, kind, t->stream)
                         : cudaMemcpyAsync(host, d, len * elem, kind, t->stream);
    };
    if (count > 0) {
        LBM_CUDA_CHECK(copy(t->v.key, h->key, sizeof(uint64_t), n0, n));
        LBM_CUDA_CHECK(copy(t->v.level, h->level, 1, n0, n));
        LBM_CUDA_CHECK(copy(t->v.state, h->state, 1, n0, n));
        LBM_CUDA_CHECK(copy(t->v.role, h->role, 1, n0, n));
        LBM_CUDA_CHECK(copy(t->v.mark, h->mark, 1, n0, n));
        LBM_CUDA_CHECK(copy(t->v.dec, h->dec, 1, n0, n));
        LBM_CUDA_CHECK(copy(t->v.lock, h->lock, 1, n0, n));
        LBM_CUDA_CHECK(copy(t->v.dist, h->dist, 1, n0, n));
        LBM_CUDA_CHECK(copy(t->v.dist_next, h->dist_next, 1, n0, n));
        LBM_CUDA_CHECK(copy(t->v.need, h->need, 1, n0, n));
        LBM_CUDA_CHECK(copy(t->v.peer, h->peer, 1, n0, n));
        LBM_CUDA_CHECK(copy(t->v.child, h->child, sizeof(int64_t), n0, n));
        LBM_CUDA_CHECK(copy(t->v.data, h->data, sizeof(int64_t), n0, n));
        LBM_CUDA_CHECK(copy(t->v.nbr, h->nbr, sizeof(int64_t) * lbm::NBR, n0, n));
        LBM_CUDA_CHECK(copy(t->v.parent, h->parent, sizeof(int64_t), first, count));
    }
    LBM_CUDA_CHECK(finish(t));
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_pool_tree_gpu_put_groups(lbm_pool_tree_gpu* t,
                                                const lbm_pool_tree_view* host, uint64_t first,
                                                uint64_t count) {
    const char* who = "lbm_pool_tree_gpu_put_groups";
    if (int rc = select_device(t, who)) return rc;
    return copy_groups(t, host, first, count, true, who);
}

extern "C" int32_t lbm_pool_tree_gpu_get_groups(lbm_pool_tree_gpu* t,
                                                const lbm_pool_tree_view* host, uint64_t first,
                                                uint64_t count) {
    const char* who = "lbm_pool_tree_gpu_get_groups";
    if (int rc = select_device(t, who)) return rc;
    return copy_groups(t, host, first, count, false, who);
}

extern "C" int32_t lbm_pool_tree_gpu_put_list(lbm_pool_tree_gpu* t, int32_t list, uint64_t at,
                                              const uint64_t* src, uint64_t n) {
    const char* who = "lbm_pool_tree_gpu_put_list";
    if (int rc = select_device(t, who)) return rc;
    const uint64_t* l = nullptr;
    if (int rc = list_of(t, list, true, &l, who)) return rc;
    if (int rc = check_span(at, n, t->v.n_nodes, who)) return rc;
    if (n > 0) {
        if (!src) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
        LBM_CUDA_CHECK(cudaMemcpyAsync(t->lists[list] + at, src, n * sizeof(uint64_t),
                                       cudaMemcpyHostToDevice, t->stream));
    }
    LBM_CUDA_CHECK(finish(t));
    return LBM_OK;
}

extern "C" int32_t lbm_pool_tree_gpu_get_list(lbm_pool_tree_gpu* t, int32_t list, uint64_t at,
                                              uint64_t* dst, uint64_t n) {
    const char* who = "lbm_pool_tree_gpu_get_list";
    if (int rc = select_device(t, who)) return rc;
    const uint64_t* l = nullptr;
    if (int rc = list_of(t, list, true, &l, who)) return rc;
    if (int rc = check_span(at, n, t->v.n_nodes, who)) return rc;
    if (n > 0) {
        if (!dst) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
        LBM_CUDA_CHECK(cudaMemcpyAsync(dst, l + at, n * sizeof(uint64_t), cudaMemcpyDeviceToHost,
                                       t->stream));
    }
    LBM_CUDA_CHECK(finish(t));
    return LBM_OK;
}

extern "C" int32_t lbm_pool_tree_gpu_get_table(lbm_pool_tree_gpu* t, int32_t table, uint64_t at,
                                               int64_t* dst, uint64_t n) {
    const char* who = "lbm_pool_tree_gpu_get_table";
    if (int rc = select_device(t, who)) return rc;
    if (table < 0 || table >= kTables) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: table %d", who, (int)table);
    }
    if (int rc = check_span(at, n, t->table_len[table], who)) return rc;
    if (n > 0) {
        if (!dst) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
        LBM_CUDA_CHECK(cudaMemcpyAsync(dst, t->tables[table] + at, n * sizeof(int64_t),
                                       cudaMemcpyDeviceToHost, t->stream));
    }
    LBM_CUDA_CHECK(finish(t));
    return LBM_OK;
}

extern "C" int32_t lbm_pool_tree_gpu_select(lbm_pool_tree_gpu* t, int32_t pass, int32_t src,
                                            uint64_t begin, uint64_t n, int32_t dst, uint64_t at,
                                            uint64_t* out_count) {
    const char* who = "lbm_pool_tree_gpu_select";
    if (int rc = select_device(t, who)) return rc;
    if (!out_count) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (!lbm::pool::valid_select(pass)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: selection pass %d", who, (int)pass);
    }
    const uint64_t* in = nullptr;
    const uint64_t* out_ro = nullptr;
    if (int rc = list_of(t, src, false, &in, who)) return rc;
    if (int rc = list_of(t, dst, true, &out_ro, who)) return rc;
    if (int rc = check_span(begin, n, t->v.n_nodes, who)) return rc;
    LBM_CUDA_CHECK(scan_items(t, SelCountAt{t->v, pass, in, begin, n}, n + 1, t->offsets));
    uint64_t total = 0;
    LBM_CUDA_CHECK(cudaMemcpyAsync(&total, t->offsets + n, sizeof total, cudaMemcpyDeviceToHost,
                                   t->stream));
    LBM_CUDA_CHECK(finish(t));
    if (at > t->v.n_nodes || total > t->v.n_nodes - at) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: %llu entries from %llu exceed the list of %llu", who,
                              (unsigned long long)total, (unsigned long long)at,
                              (unsigned long long)t->v.n_nodes);
    }
    if (total > 0) {
        scatter_kernel<<<blocks_for(n), kThreads, 0, t->stream>>>(t->v, pass, in, begin, n,
                                                                  t->offsets, t->lists[dst] + at);
        LBM_CUDA_CHECK(finish(t));
    }
    *out_count = total;
    return LBM_OK;
}

extern "C" int32_t lbm_pool_tree_gpu_map(lbm_pool_tree_gpu* t, int32_t pass, int32_t list,
                                         uint64_t begin, uint64_t n,
                                         const lbm_pool_gpu_tree_args* args,
                                         uint64_t* out_errors) {
    const char* who = "lbm_pool_tree_gpu_map";
    if (int rc = select_device(t, who)) return rc;
    if (!args || !out_errors) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (!lbm::pool::valid_map(pass)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: map pass %d", who, (int)pass);
    }
    const uint64_t* in = nullptr;
    if (int rc = list_of(t, list, false, &in, who)) return rc;
    if (int rc = check_span(begin, n, t->v.n_nodes, who)) return rc;
    lbm_pool_tree_args a{};
    a.has_next = args->has_next;
    a.out_base = args->out_base;
    a.max_level = args->max_level;
    a.min_level = args->min_level;
    a.buffer = args->buffer;
    a.target = args->target;
    a.from = args->from;
    a.need_mask = args->need_mask;
    if (args->round >= 0) {
        if (int rc = check_pool(args->round, who)) return rc;
        a.round_offsets = lbm::pool_gpu::round_offsets(t->pools[args->round]);
        a.round_slots = lbm::pool_gpu::round_slots(t->pools[args->round]);
        if (!a.round_offsets) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: no round", who);
    }
    if (args->out_u64 >= 0) {
        const uint64_t* l = nullptr;
        if (int rc = list_of(t, args->out_u64, true, &l, who)) return rc;
        if (args->out_u64 == list) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: list %d is input and output", who,
                                  (int)list);
        }
        a.out_u64 = t->lists[args->out_u64];
    }
    if (args->table >= 0) {
        if (args->table >= kTables) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: table %d", who, (int)args->table);
        }
        a.out_i64 = t->tables[args->table];
        a.out_len = t->table_len[args->table];
    }
    const bool needs_round = lbm::pool::map_needs_round(pass);
    const bool needs_u64 = lbm::pool::map_needs_u64(pass);
    const bool needs_i64 = lbm::pool::map_needs_i64(pass);
    if (n > 0 && ((needs_round && !a.round_offsets) || (needs_u64 && !a.out_u64) ||
                  (needs_i64 && !a.out_i64))) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: pass %d lacks an input or output", who,
                              (int)pass);
    }
    return run_map(t, pass, in, begin, n, a, out_errors);
}

extern "C" int32_t lbm_pool_tree_gpu_allocate(lbm_pool_tree_gpu* t, int32_t pool,
                                              int32_t count_pass, int32_t list, uint64_t begin,
                                              uint64_t n, uint64_t* out_total,
                                              uint64_t* out_available, int32_t* out_done) {
    const char* who = "lbm_pool_tree_gpu_allocate";
    if (int rc = select_device(t, who)) return rc;
    if (int rc = check_pool(pool, who)) return rc;
    if (!lbm::pool::is_count_pass(count_pass)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: count pass %d", who, (int)count_pass);
    }
    const uint64_t* in = nullptr;
    if (int rc = list_of(t, list, false, &in, who)) return rc;
    if (int rc = check_span(begin, n, t->v.n_nodes, who)) return rc;
    // The counts go to `offsets`, which no map pass reads; the allocator scans them.
    lbm_pool_tree_args a{};
    a.out_u64 = t->offsets;
    uint64_t errors = 0;
    if (int rc = run_map(t, count_pass, in, begin, n, a, &errors)) return rc;
    return lbm::pool_gpu::allocate_device(t->pools[pool], t->offsets, n, out_total, out_available,
                                          out_done);
}

extern "C" int32_t lbm_pool_tree_gpu_release(lbm_pool_tree_gpu* t, int32_t pool, int32_t list,
                                             uint64_t begin, uint64_t n) {
    const char* who = "lbm_pool_tree_gpu_release";
    if (int rc = select_device(t, who)) return rc;
    if (int rc = check_pool(pool, who)) return rc;
    const uint64_t* l = nullptr;
    if (int rc = list_of(t, list, true, &l, who)) return rc;
    if (int rc = check_span(begin, n, t->v.n_nodes, who)) return rc;
    LBM_CUDA_CHECK(finish(t));
    return lbm::pool_gpu::release_device(t->pools[pool], l + begin, n);
}

// ==================== data move (section 6.3, lbm_pool_move.h)

extern "C" int32_t lbm_pool_tree_gpu_save_rows(lbm_pool_tree_gpu* t) {
    const char* who = "lbm_pool_tree_gpu_save_rows";
    if (int rc = select_device(t, who)) return rc;
    uint64_t cap = 0, hwm = 0;
    if (int rc = lbm_pool_gpu_state(t->pools[LBM_POOL_SLOTS], &cap, &hwm)) return rc;
    const uint64_t n = hwm * (uint64_t)lbm::NBR;
    if (n > t->table_len[LBM_POOL_TABLE_NBR_OLD]) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu rows past the table", who,
                              (unsigned long long)hwm);
    }
    if (n > 0) {
        LBM_CUDA_CHECK(cudaMemcpyAsync(t->tables[LBM_POOL_TABLE_NBR_OLD],
                                       t->tables[LBM_POOL_TABLE_NBR], n * sizeof(int64_t),
                                       cudaMemcpyDeviceToDevice, t->stream));
    }
    LBM_CUDA_CHECK(finish(t));
    return LBM_OK;
}

extern "C" int32_t lbm_pool_tree_gpu_move(lbm_pool_tree_gpu* t, const lbm_pool_move_fields* f,
                                          int32_t list, uint64_t begin, uint64_t n,
                                          const lbm_params* self, const lbm_params* coarse,
                                          const lbm_params* finer, uint64_t* out_fallback) {
    const char* who = "lbm_pool_tree_gpu_move";
    if (int rc = select_device(t, who)) return rc;
    if (!f || !self || !coarse || !finer || !out_fallback) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    *out_fallback = 0;
    const uint64_t* l = nullptr;
    if (int rc = list_of(t, list, false, &l, who)) return rc;
    if (int rc = check_span(begin, n, t->v.n_nodes, who)) return rc;
    if (n == 0) return LBM_OK;
    if (!f->f || !f->m || !f->flags) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a field buffer is null", who);
    }
    if (f->n_slots > t->table_len[LBM_POOL_TABLE_NBR_OLD] / (uint64_t)lbm::NBR) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu slots of fields, rows for %llu", who,
                              (unsigned long long)f->n_slots,
                              (unsigned long long)(t->table_len[LBM_POOL_TABLE_NBR_OLD] /
                                                   (uint64_t)lbm::NBR));
    }
    // the slot origins of the tree (docs/spec/force.md 2.4)
    lbm_pool_move_fields g = *f;
    g.origin = reinterpret_cast<const int32_t*>(t->tables[LBM_POOL_TABLE_ORIGIN]);
    if (int rc = lbm::pool_move_gpu::launch(t->v, g, t->tables[LBM_POOL_TABLE_NBR_OLD], self,
                                            coarse, finer, l, begin, n, t->errors, t->stream,
                                            who)) {
        return rc;
    }
    LBM_CUDA_CHECK(reduce_sum(t, ValueAt{t->errors}, n, t->scalar));
    uint64_t total = 0;
    LBM_CUDA_CHECK(cudaMemcpyAsync(&total, t->scalar, sizeof(uint64_t), cudaMemcpyDeviceToHost,
                                   t->stream));
    LBM_CUDA_CHECK(finish(t));
    const uint64_t bad = total / lbm::pool_move_gpu::kBad;
    if (bad > 0) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu elements move outside the pools",
                              who, (unsigned long long)bad);
    }
    *out_fallback = total;
    return LBM_OK;
}

// ------------------------------------------------- threshold search (lbm_pool_plan.h, 6.8)

namespace {

// Sums counts[0 .. n) of a plan pass; an element outside the pool is an error.
int plan_total(Tree* t, uint64_t n, uint64_t* out, const char* who) {
    LBM_CUDA_CHECK(reduce_sum(t, ValueAt{t->errors}, n, t->scalar));
    uint64_t total = 0;
    LBM_CUDA_CHECK(cudaMemcpyAsync(&total, t->scalar, sizeof(uint64_t), cudaMemcpyDeviceToHost,
                                   t->stream));
    LBM_CUDA_CHECK(finish(t));
    const uint64_t bad = total / lbm::pool_plan_gpu::kBad;
    if (bad > 0) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu elements lie outside the pool", who,
                              (unsigned long long)bad);
    }
    *out = total;
    return LBM_OK;
}

// Copies n elements of a device array on the tree's stream.
template <class T>
cudaError_t copy_array(T* dst, const T* src, uint64_t n, cudaStream_t s) {
    if (n == 0) return cudaSuccess;
    return cudaMemcpyAsync(dst, src, n * sizeof(T), cudaMemcpyDeviceToDevice, s);
}

// Sets elements [from, to) of a device array to the byte `fill`.
template <class T>
cudaError_t fill_tail(T* p, uint64_t from, uint64_t to, int fill, cudaStream_t s) {
    if (to <= from) return cudaSuccess;
    return cudaMemsetAsync(p + from, fill, (to - from) * sizeof(T), s);
}

} // namespace

extern "C" int32_t lbm_pool_tree_gpu_plan_mask(lbm_pool_tree_gpu* t, int32_t list, uint64_t begin,
                                               uint64_t n, lbm_indicator_out* ind,
                                               uint64_t* out_count) {
    const char* who = "lbm_pool_tree_gpu_plan_mask";
    if (int rc = select_device(t, who)) return rc;
    if (!out_count) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    *out_count = 0;
    const uint64_t* l = nullptr;
    if (int rc = list_of(t, list, false, &l, who)) return rc;
    if (int rc = check_span(begin, n, t->v.n_nodes, who)) return rc;
    if (n == 0) return LBM_OK;
    if (!ind) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (int rc = lbm::pool_plan_gpu::launch_mask(t->v, l, begin, n, ind, t->errors, t->stream,
                                                 who)) {
        return rc;
    }
    return plan_total(t, n, out_count, who);
}

extern "C" int32_t lbm_pool_tree_gpu_plan_seed(lbm_pool_tree_gpu* t, int32_t list, uint64_t begin,
                                               uint64_t n, const lbm_indicator_out* ind,
                                               const lbm_pool_plan_args* a) {
    const char* who = "lbm_pool_tree_gpu_plan_seed";
    if (int rc = select_device(t, who)) return rc;
    if (!a) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    const uint64_t* l = nullptr;
    if (int rc = list_of(t, list, false, &l, who)) return rc;
    if (int rc = check_span(begin, n, t->v.n_nodes, who)) return rc;
    if (n == 0) return LBM_OK;
    if (!ind) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (int rc = lbm::pool_plan_gpu::launch_seed(t->v, l, begin, n, ind, *a, t->errors,
                                                 t->stream, who)) {
        return rc;
    }
    uint64_t total = 0;
    return plan_total(t, n, &total, who);
}

extern "C" int32_t lbm_pool_tree_gpu_copy_nodes(lbm_pool_tree_gpu* dst,
                                                const lbm_pool_tree_gpu* src) {
    const char* who = "lbm_pool_tree_gpu_copy_nodes";
    if (!dst || !src) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: tree is null", who);
    if (dst == src) return LBM_OK;
    if (dst->device != src->device) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: trees on devices %d and %d", who,
                              (int)dst->device, (int)src->device);
    }
    if (int rc = select_device(dst, who)) return rc;
    LBM_CUDA_CHECK(cudaStreamSynchronize(src->stream));
    uint64_t cap = 0, hwm = 0;
    if (int rc = lbm_pool_gpu_state(src->pools[LBM_POOL_GROUPS], &cap, &hwm)) return rc;
    if (int rc = lbm_pool_tree_gpu_grow(dst, LBM_POOL_GROUPS, cap)) return rc;
    if (int rc = lbm::pool_gpu::copy_state(dst->pools[LBM_POOL_GROUPS], src->pools[LBM_POOL_GROUPS])) {
        return rc;
    }
    const uint64_t n = src->v.n_nodes, m = dst->v.n_nodes;
    const uint64_t g = src->n_groups, gm = dst->n_groups;
    const lbm_pool_tree_view& a = src->v;
    lbm_pool_tree_view& b = dst->v;
    cudaStream_t s = dst->stream;
    const uint64_t nbr = (uint64_t)lbm::NBR;
    cudaError_t e = copy_array(b.key, a.key, n, s);
    if (e == cudaSuccess) e = copy_array(b.level, a.level, n, s);
    if (e == cudaSuccess) e = copy_array(b.state, a.state, n, s);
    if (e == cudaSuccess) e = copy_array(b.role, a.role, n, s);
    if (e == cudaSuccess) e = copy_array(b.mark, a.mark, n, s);
    if (e == cudaSuccess) e = copy_array(b.dec, a.dec, n, s);
    if (e == cudaSuccess) e = copy_array(b.lock, a.lock, n, s);
    if (e == cudaSuccess) e = copy_array(b.dist, a.dist, n, s);
    if (e == cudaSuccess) e = copy_array(b.dist_next, a.dist_next, n, s);
    if (e == cudaSuccess) e = copy_array(b.need, a.need, n, s);
    if (e == cudaSuccess) e = copy_array(b.peer, a.peer, n, s);
    if (e == cudaSuccess) e = copy_array(b.child, a.child, n, s);
    if (e == cudaSuccess) e = copy_array(b.data, a.data, n, s);
    if (e == cudaSuccess) e = copy_array(b.nbr, a.nbr, n * nbr, s);
    if (e == cudaSuccess) e = copy_array(b.parent, a.parent, g, s);
    for (int k = 0; k < kLists && e == cudaSuccess; ++k) e = copy_array(dst->lists[k], src->lists[k], n, s);
    // Nodes past src's capacity (dst was larger) become unused nodes, as a fresh tree has them.
    if (e == cudaSuccess) e = fill_tail(b.key, n, m, 0, s);
    if (e == cudaSuccess) e = fill_tail(b.level, n, m, 0, s);
    if (e == cudaSuccess) e = fill_tail(b.state, n, m, 0, s);
    if (e == cudaSuccess) e = fill_tail(b.role, n, m, 0, s);
    if (e == cudaSuccess) e = fill_tail(b.mark, n, m, 0, s);
    if (e == cudaSuccess) e = fill_tail(b.dec, n, m, 0, s);
    if (e == cudaSuccess) e = fill_tail(b.lock, n, m, 0, s);
    if (e == cudaSuccess) e = fill_tail(b.dist, n, m, 0, s);
    if (e == cudaSuccess) e = fill_tail(b.dist_next, n, m, 0, s);
    if (e == cudaSuccess) e = fill_tail(b.need, n, m, 0, s);
    if (e == cudaSuccess) e = fill_tail(b.peer, n, m, 0, s);
    if (e == cudaSuccess) e = fill_tail(b.child, n, m, 0xff, s);
    if (e == cudaSuccess) e = fill_tail(b.data, n, m, 0xff, s);
    if (e == cudaSuccess) e = fill_tail(b.nbr, n * nbr, m * nbr, 0xff, s);
    if (e == cudaSuccess) e = fill_tail(b.parent, g, gm, 0xff, s);
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    LBM_CUDA_CHECK(finish(dst));
    return LBM_OK;
}

extern "C" int32_t lbm_pool_tree_gpu_list_ptr(lbm_pool_tree_gpu* t, int32_t list,
                                              const uint64_t** out, uint64_t* out_len) {
    const char* who = "lbm_pool_tree_gpu_list_ptr";
    if (!t || !out || !out_len) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (list < 0 || list >= kLists) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: list %d", who, (int)list);
    }
    *out = t->lists[list];
    *out_len = t->v.n_nodes;
    return LBM_OK;
}

extern "C" int32_t lbm_pool_tree_gpu_table_ptr(lbm_pool_tree_gpu* t, int32_t table,
                                               const int64_t** out, uint64_t* out_len) {
    const char* who = "lbm_pool_tree_gpu_table_ptr";
    if (!t || !out || !out_len) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (table < 0 || table >= kTables) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: table %d", who, (int)table);
    }
    *out = t->tables[table];
    *out_len = t->table_len[table];
    return LBM_OK;
}

// ------------------------------------- compressible data move (lbm_pool_move_comp.h, 6.9)

extern "C" int32_t lbm_pool_tree_gpu_move_comp(lbm_pool_tree_gpu* t,
                                               const lbm_pool_comp_move_fields* f, int32_t list,
                                               uint64_t begin, uint64_t n) {
    const char* who = "lbm_pool_tree_gpu_move_comp";
    if (int rc = select_device(t, who)) return rc;
    if (!f) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    const uint64_t* l = nullptr;
    if (int rc = list_of(t, list, false, &l, who)) return rc;
    if (int rc = check_span(begin, n, t->v.n_nodes, who)) return rc;
    if (n == 0) return LBM_OK;
    if (f->n_slots > t->table_len[LBM_POOL_TABLE_NBR_OLD] / (uint64_t)lbm::NBR) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu slots of fields, rows for %llu", who,
                              (unsigned long long)f->n_slots,
                              (unsigned long long)(t->table_len[LBM_POOL_TABLE_NBR_OLD] /
                                                   (uint64_t)lbm::NBR));
    }
    if (int rc = lbm::pool_move_gpu::launch_comp(t->v, *f, t->tables[LBM_POOL_TABLE_NBR_OLD], l,
                                                 begin, n, t->errors, t->stream, who)) {
        return rc;
    }
    LBM_CUDA_CHECK(reduce_sum(t, ValueAt{t->errors}, n, t->scalar));
    uint64_t total = 0;
    LBM_CUDA_CHECK(cudaMemcpyAsync(&total, t->scalar, sizeof(uint64_t), cudaMemcpyDeviceToHost,
                                   t->stream));
    LBM_CUDA_CHECK(finish(t));
    const uint64_t bad_nodes = total / lbm::pool_move_gpu::kBad;
    const uint64_t bad_cells = total % lbm::pool_move_gpu::kBad;
    if (bad_nodes > 0) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu elements move outside the pools",
                              who, (unsigned long long)bad_nodes);
    }
    if (bad_cells > 0) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: %llu cells read a remainder not below N of its level, or a "
                              "merge lies on the finest level",
                              who, (unsigned long long)bad_cells);
    }
    return LBM_OK;
}

// ------------------------------------------- arrays for the multi-level step (13)

namespace lbm::pool_tree_gpu {

int parts(lbm_pool_tree_gpu* t, Parts* out, const char* who) {
    if (!out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (int rc = select_device(t, who)) return rc;
    static_assert(kLists == kPartLists && kTables == kPartTables, "Parts mirrors the tree");
    out->device = t->device;
    out->stream = t->stream;
    out->host_word = t->host_word;
    out->v = t->v;
    for (int k = 0; k < kLists; ++k) out->lists[k] = t->lists[k];
    for (int k = 0; k < kTables; ++k) {
        out->tables[k] = t->tables[k];
        out->table_len[k] = t->table_len[k];
    }
    return LBM_OK;
}

} // namespace lbm::pool_tree_gpu
