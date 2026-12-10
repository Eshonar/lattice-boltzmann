// GPU entry points of the patch pool (docs/spec/amr_pool.md): the slot allocator of one pool
// and the integer sums. The element functions are lbm/pool.h, which the CPU entry points run
// over ranges; here the exclusive scans are CUB's (64-bit item counts) and the passes are
// grid-stride kernels in which every thread writes its own outputs. No atomics on results:
// partial results are combined by integer additions only, so the bits do not depend on the
// order and equal the CPU's.

// CUB (CCCL) needs MSVC's conforming preprocessor: build.rs passes /Zc:preprocessor to cl.exe.
#include <cuda_runtime.h>

#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/iterator>
#include <cuda/std/iterator>

#include <cstddef>
#include <cstring>
#include <new>

#include "cuda_util.h"
#include "lbm/pool.h"
#include "lbm_pool.h"
#include "pool_gpu_internal.h"

static_assert(sizeof(lbm_pool_i128) == sizeof(lbm::I128), "lbm_pool_i128 layout");

namespace {

constexpr int kThreads = 256;
// Blocks of a grid-stride pass: enough to fill the device, few enough for any count.
constexpr uint64_t kMaxBlocks = 1u << 16;
// Blocks of the patch sum: one partial result each, added by one thread at the end.
constexpr uint64_t kSumBlocks = 1024;

unsigned blocks_for(uint64_t n) {
    const uint64_t b = (n + kThreads - 1) / kThreads;
    return (unsigned)(b < 1 ? 1 : (b > kMaxBlocks ? kMaxBlocks : b));
}

__device__ __forceinline__ uint64_t first_index() {
    return (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
}

__device__ __forceinline__ uint64_t grid_stride() { return (uint64_t)gridDim.x * blockDim.x; }

// ------------------------------------------------------------------ scan inputs (functors)

// Free flag of slot i for i < n, 0 for the extra item at n that carries the total.
struct FreeFlagAt {
    const uint8_t* live;
    uint64_t n;
    LBM_HD uint64_t operator()(uint64_t i) const {
        return i < n ? lbm::pool::free_flag(live, i) : 0u;
    }
};

// counts[i] for i < n, 0 at n.
struct CountAt {
    const uint64_t* counts;
    uint64_t n;
    LBM_HD uint64_t operator()(uint64_t i) const { return i < n ? counts[i] : 0u; }
};

// 1 for every slots[i] that may not be released.
struct ReleaseBadAt {
    const uint8_t* live;
    uint64_t hwm;
    const uint64_t* slots;
    LBM_HD uint64_t operator()(uint64_t i) const {
        return lbm::pool::release_bad(live, hwm, slots[i]);
    }
};

// ------------------------------------------------------------------------------- kernels

__global__ void free_scatter_kernel(const uint8_t* live, uint64_t hwm, const uint64_t* scan,
                                    uint64_t* free_list) {
    for (uint64_t i = first_index(); i < hwm; i += grid_stride()) {
        if (lbm::pool::free_flag(live, i)) free_list[scan[i]] = i;
    }
}

__global__ void assign_kernel(uint64_t total, const uint64_t* free_list, uint64_t n_free,
                              uint64_t hwm, uint64_t* slots, uint8_t* live) {
    for (uint64_t j = first_index(); j < total; j += grid_stride()) {
        const uint64_t s = lbm::pool::slot_of(j, free_list, n_free, hwm);
        slots[j] = s;
        live[s] = 1;
    }
}

__global__ void set_live_kernel(uint8_t* live, const uint64_t* slots, uint64_t n, uint8_t value) {
    for (uint64_t i = first_index(); i < n; i += grid_stride()) live[slots[i]] = value;
}

// The two totals a round needs on the host: the free count and the slots asked for.
__global__ void round_scalars_kernel(const uint64_t* free_scan, uint64_t hwm,
                                     const uint64_t* offsets, uint64_t n, uint64_t* out) {
    out[0] = free_scan[hwm];
    out[1] = offsets[n];
}

// One block per stretch of patches, thread = cell: each thread adds its cell of every patch
// of the block, the block adds its 64 threads in a fixed tree and writes one partial.
__global__ void patch_sum_kernel(const int64_t* f, const uint64_t* slots, uint64_t n,
                                 lbm::I128* partial) {
    __shared__ lbm::I128 red[lbm::PATCH_CELLS];
    const int c = (int)threadIdx.x;
    lbm::I128 acc = lbm::i128_zero();
    for (uint64_t i = blockIdx.x; i < n; i += gridDim.x) {
        acc = lbm::i128_add(acc, lbm::pool::cell_sum(f, slots[i], c));
    }
    red[c] = acc;
    __syncthreads();
    for (int s = lbm::PATCH_CELLS / 2; s > 0; s >>= 1) {
        if (c < s) red[c] = lbm::i128_add(red[c], red[c + s]);
        __syncthreads();
    }
    if (c == 0) partial[blockIdx.x] = red[0];
}

__global__ void sum_partials_kernel(const lbm::I128* partial, unsigned n, lbm::I128* out) {
    lbm::I128 s = lbm::i128_zero();
    for (unsigned b = 0; b < n; ++b) s = lbm::i128_add(s, partial[b]);
    *out = s;
}

// Self-test pattern: counts 2, 1, 0 repeating, and the closed form of their exclusive scan.
struct Pattern {
    LBM_HD uint64_t operator()(uint64_t i) const {
        const uint64_t r = i % 3u;
        return r == 0 ? 2u : (r == 1 ? 1u : 0u);
    }
};

LBM_HD inline uint64_t pattern_prefix(uint64_t i) {
    const uint64_t r = i % 3u;
    return 3u * (i / 3u) + (r == 0 ? 0u : (r == 1 ? 2u : 3u));
}

// Output of the self-test scan: an iterator over entries 0, 1, ... whose element, when
// assigned, is compared with the closed form; the entry at `last_index` is kept. CUB needs an
// output value type (it sizes its tuning by it), so this is a full random-access iterator. The
// error count is a test counter, not a result, so an atomic is fine here.
struct CheckRef {
    unsigned long long* bad;
    unsigned long long* last;
    uint64_t last_index;
    uint64_t index;
    LBM_HD const CheckRef& operator=(uint64_t value) const {
#if defined(__CUDA_ARCH__)
        if (value != pattern_prefix(index)) atomicAdd(bad, 1ull);
        if (index == last_index) *last = value;
#else
        (void)value;
#endif
        return *this;
    }
};

struct CheckIt {
    using iterator_category = ::cuda::std::random_access_iterator_tag;
    using value_type = uint64_t;
    using difference_type = long long;
    using pointer = void;
    using reference = CheckRef;

    unsigned long long* bad;
    unsigned long long* last;
    uint64_t last_index;
    uint64_t index;

    LBM_HD CheckIt at(uint64_t i) const { return CheckIt{bad, last, last_index, i}; }
    LBM_HD CheckRef operator*() const { return CheckRef{bad, last, last_index, index}; }
    LBM_HD CheckRef operator[](difference_type i) const {
        return CheckRef{bad, last, last_index, index + (uint64_t)i};
    }
    LBM_HD CheckIt operator+(difference_type i) const { return at(index + (uint64_t)i); }
    LBM_HD difference_type operator-(const CheckIt& o) const {
        return (difference_type)(index - o.index);
    }
};

} // namespace

struct lbm_pool_gpu {
    int device = 0;
    uint64_t capacity = 0;
    uint64_t hwm = 0;
    uint8_t* live = nullptr;       // [capacity]
    uint64_t* free_scan = nullptr; // [capacity + 1]
    uint64_t* free_list = nullptr; // [capacity]
    uint64_t* counts = nullptr;    // request counts or scan input, [counts_cap]
    uint64_t counts_cap = 0;
    uint64_t* offsets = nullptr;   // [offsets_cap]
    uint64_t offsets_cap = 0;
    uint64_t* slots = nullptr;     // slots of the last round, [slots_cap]
    uint64_t slots_cap = 0;
    uint64_t* list = nullptr;      // release list or patch list, [list_cap]
    uint64_t list_cap = 0;
    bool round_valid = false;
    uint64_t round_n = 0;
    uint64_t round_total = 0;
    lbm::I128* partial = nullptr;  // [kSumBlocks]
    lbm::I128* sum = nullptr;      // [1]
    uint64_t* scalars = nullptr;   // [2]
    void* temp = nullptr;          // CUB scratch
    size_t temp_bytes = 0;
    cudaStream_t stream = nullptr;
};

namespace {

template <class T>
cudaError_t ensure(T** p, uint64_t* cap, uint64_t n) {
    if (*cap >= n && *p) return cudaSuccess;
    if (*p) {
        cudaError_t e = cudaFree(*p);
        *p = nullptr;
        *cap = 0;
        if (e != cudaSuccess) return e;
    }
    const uint64_t want = n < 1 ? 1 : n;
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(p), want * sizeof(T));
    if (e == cudaSuccess) *cap = want;
    return e;
}

cudaError_t ensure_temp(lbm_pool_gpu* p, size_t bytes) {
    if (p->temp_bytes >= bytes && p->temp) return cudaSuccess;
    if (p->temp) {
        cudaError_t e = cudaFree(p->temp);
        p->temp = nullptr;
        p->temp_bytes = 0;
        if (e != cudaSuccess) return e;
    }
    cudaError_t e = cudaMalloc(&p->temp, bytes < 1 ? 1 : bytes);
    if (e == cudaSuccess) p->temp_bytes = bytes < 1 ? 1 : bytes;
    return e;
}

// out[0 .. n_items) = exclusive scan of fn(0 .. n_items), as 64-bit sums of 64-bit items.
template <class Fn>
cudaError_t scan_items(lbm_pool_gpu* p, Fn fn, uint64_t n_items, uint64_t* out) {
    auto in = cuda::make_transform_iterator(cuda::make_counting_iterator<uint64_t>(0), fn);
    size_t bytes = 0;
    cudaError_t e = cub::DeviceScan::ExclusiveSum(nullptr, bytes, in, out, n_items, p->stream);
    if (e != cudaSuccess) return e;
    e = ensure_temp(p, bytes);
    if (e != cudaSuccess) return e;
    return cub::DeviceScan::ExclusiveSum(p->temp, bytes, in, out, n_items, p->stream);
}

// *out = sum of fn(0 .. n_items) (device scalar).
template <class Fn>
cudaError_t reduce_sum(lbm_pool_gpu* p, Fn fn, uint64_t n_items, uint64_t* out) {
    auto in = cuda::make_transform_iterator(cuda::make_counting_iterator<uint64_t>(0), fn);
    size_t bytes = 0;
    cudaError_t e = cub::DeviceReduce::Sum(nullptr, bytes, in, out, n_items, p->stream);
    if (e != cudaSuccess) return e;
    e = ensure_temp(p, bytes);
    if (e != cudaSuccess) return e;
    return cub::DeviceReduce::Sum(p->temp, bytes, in, out, n_items, p->stream);
}

// The free list of [0, hwm) into p->free_list; its length is left in p->free_scan[hwm].
cudaError_t build_free_list(lbm_pool_gpu* p) {
    cudaError_t e = scan_items(p, FreeFlagAt{p->live, p->hwm}, p->hwm + 1, p->free_scan);
    if (e != cudaSuccess || p->hwm == 0) return e;
    free_scatter_kernel<<<blocks_for(p->hwm), kThreads, 0, p->stream>>>(p->live, p->hwm,
                                                                        p->free_scan, p->free_list);
    return cudaGetLastError();
}

cudaError_t finish(lbm_pool_gpu* p) {
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaStreamSynchronize(p->stream);
    return e;
}

// Copies host counts in after checking that they add up within 64 bits.
int upload_counts(lbm_pool_gpu* p, const uint64_t* counts, uint64_t n, const char* who) {
    uint64_t t = 0;
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t next = t + counts[i];
        if (next < t) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the counts exceed 64 bits at %llu",
                                  who, (unsigned long long)i);
        }
        t = next;
    }
    LBM_CUDA_CHECK(ensure(&p->counts, &p->counts_cap, n));
    LBM_CUDA_CHECK(ensure(&p->offsets, &p->offsets_cap, n + 1));
    if (n > 0) {
        LBM_CUDA_CHECK(cudaMemcpyAsync(p->counts, counts, n * sizeof(uint64_t),
                                       cudaMemcpyHostToDevice, p->stream));
    }
    return LBM_OK;
}

cudaError_t release_all(lbm_pool_gpu* p) {
    cudaError_t first = cudaSuccess;
    auto note = [&](cudaError_t e) {
        if (first == cudaSuccess) first = e;
    };
    note(cudaFree(p->live));
    note(cudaFree(p->free_scan));
    note(cudaFree(p->free_list));
    note(cudaFree(p->counts));
    note(cudaFree(p->offsets));
    note(cudaFree(p->slots));
    note(cudaFree(p->list));
    note(cudaFree(p->partial));
    note(cudaFree(p->sum));
    note(cudaFree(p->scalars));
    note(cudaFree(p->temp));
    if (p->stream) note(cudaStreamDestroy(p->stream));
    delete p;
    return first;
}

int select_device(const lbm_pool_gpu* p, const char* who) {
    if (!p) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: pool is null", who);
    LBM_CUDA_CHECK(cudaSetDevice(p->device));
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_pool_gpu_create(int32_t device, uint64_t capacity, lbm_pool_gpu** out) {
    const char* who = "lbm_pool_gpu_create";
    if (!out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    *out = nullptr;
    LBM_CUDA_CHECK(cudaSetDevice(device));
    lbm_pool_gpu* p = new (std::nothrow) lbm_pool_gpu();
    if (!p) return lbm::set_error(LBM_ERR_OUT_OF_MEMORY, "%s: host allocation failed", who);
    p->device = device;
    p->capacity = capacity;
    uint64_t cap_live = 0, cap_scan = 0, cap_list = 0, cap_partial = 0, cap_one = 0, cap_two = 0;
    cudaError_t e = cudaStreamCreateWithFlags(&p->stream, cudaStreamNonBlocking);
    if (e == cudaSuccess) e = ensure(&p->live, &cap_live, capacity);
    // On the pool's own stream: a non-blocking stream does not wait for the legacy stream.
    if (e == cudaSuccess) e = cudaMemsetAsync(p->live, 0, cap_live, p->stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(p->stream);
    if (e == cudaSuccess) e = ensure(&p->free_scan, &cap_scan, capacity + 1);
    if (e == cudaSuccess) e = ensure(&p->free_list, &cap_list, capacity);
    if (e == cudaSuccess) e = ensure(&p->partial, &cap_partial, kSumBlocks);
    if (e == cudaSuccess) e = ensure(&p->sum, &cap_one, 1);
    if (e == cudaSuccess) e = ensure(&p->scalars, &cap_two, 2);
    if (e != cudaSuccess) {
        release_all(p);
        return lbm::cuda_fail(e, who);
    }
    *out = p;
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_destroy(lbm_pool_gpu* p) {
    if (!p) return LBM_OK;
    cudaError_t e = cudaSetDevice(p->device);
    if (e == cudaSuccess && p->stream) e = cudaStreamSynchronize(p->stream);
    const cudaError_t r = release_all(p);
    if (e == cudaSuccess) e = r;
    if (e != cudaSuccess) return lbm::cuda_fail(e, "lbm_pool_gpu_destroy");
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_state(const lbm_pool_gpu* p, uint64_t* out_capacity,
                                      uint64_t* out_hwm) {
    if (!p || !out_capacity || !out_hwm) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_pool_gpu_state: null argument");
    }
    *out_capacity = p->capacity;
    *out_hwm = p->hwm;
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_grow(lbm_pool_gpu* p, uint64_t capacity) {
    const char* who = "lbm_pool_gpu_grow";
    if (int rc = select_device(p, who)) return rc;
    if (capacity <= p->capacity) return LBM_OK;
    LBM_CUDA_CHECK(cudaStreamSynchronize(p->stream));
    uint8_t* live = nullptr;
    LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&live), capacity));
    cudaError_t e = cudaMemsetAsync(live, 0, capacity, p->stream);
    if (e == cudaSuccess && p->capacity > 0) {
        e = cudaMemcpyAsync(live, p->live, p->capacity, cudaMemcpyDeviceToDevice, p->stream);
    }
    if (e == cudaSuccess) e = cudaStreamSynchronize(p->stream);
    if (e != cudaSuccess) {
        cudaFree(live);
        return lbm::cuda_fail(e, who);
    }
    LBM_CUDA_CHECK(cudaFree(p->live));
    p->live = live;
    uint64_t cap_scan = 0, cap_list = 0;
    LBM_CUDA_CHECK(cudaFree(p->free_scan));
    p->free_scan = nullptr;
    LBM_CUDA_CHECK(cudaFree(p->free_list));
    p->free_list = nullptr;
    LBM_CUDA_CHECK(ensure(&p->free_scan, &cap_scan, capacity + 1));
    LBM_CUDA_CHECK(ensure(&p->free_list, &cap_list, capacity));
    p->capacity = capacity;
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_restore(lbm_pool_gpu* p, const uint8_t* live, uint64_t hwm) {
    const char* who = "lbm_pool_gpu_restore";
    if (int rc = select_device(p, who)) return rc;
    if (hwm > p->capacity || (hwm > 0 && !live)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: mark %llu, capacity %llu", who,
                              (unsigned long long)hwm, (unsigned long long)p->capacity);
    }
    for (uint64_t i = 0; i < hwm; ++i) {
        if (live[i] > 1) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: live flag %u at %llu", who,
                                  (unsigned)live[i], (unsigned long long)i);
        }
    }
    if (p->capacity > 0) LBM_CUDA_CHECK(cudaMemsetAsync(p->live, 0, p->capacity, p->stream));
    if (hwm > 0) {
        LBM_CUDA_CHECK(cudaMemcpyAsync(p->live, live, hwm, cudaMemcpyHostToDevice, p->stream));
    }
    LBM_CUDA_CHECK(finish(p));
    p->hwm = hwm;
    p->round_valid = false;
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_live(lbm_pool_gpu* p, uint8_t* out, uint64_t first,
                                     uint64_t count) {
    const char* who = "lbm_pool_gpu_live";
    if (int rc = select_device(p, who)) return rc;
    if ((count > 0 && !out) || first > p->capacity || count > p->capacity - first) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: [%llu, +%llu) outside %llu slots", who,
                              (unsigned long long)first, (unsigned long long)count,
                              (unsigned long long)p->capacity);
    }
    if (count > 0) {
        LBM_CUDA_CHECK(cudaMemcpyAsync(out, p->live + first, count, cudaMemcpyDeviceToHost,
                                       p->stream));
    }
    LBM_CUDA_CHECK(finish(p));
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_free_list(lbm_pool_gpu* p, uint64_t* out_list, uint64_t out_len,
                                          uint64_t* out_n_free) {
    const char* who = "lbm_pool_gpu_free_list";
    if (int rc = select_device(p, who)) return rc;
    if (!out_n_free) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    LBM_CUDA_CHECK(build_free_list(p));
    uint64_t n_free = 0;
    LBM_CUDA_CHECK(cudaMemcpyAsync(&n_free, p->free_scan + p->hwm, sizeof n_free,
                                   cudaMemcpyDeviceToHost, p->stream));
    LBM_CUDA_CHECK(finish(p));
    *out_n_free = n_free;
    if (out_list) {
        if (out_len < n_free) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: room for %llu of %llu entries", who,
                                  (unsigned long long)out_len, (unsigned long long)n_free);
        }
        if (n_free > 0) {
            LBM_CUDA_CHECK(cudaMemcpy(out_list, p->free_list, n_free * sizeof(uint64_t),
                                      cudaMemcpyDeviceToHost));
        }
    }
    return LBM_OK;
}

namespace {

// Steps 1 to 3 of a round for device counts d_counts[0 .. n) (p->offsets holds n + 1).
int allocate_impl(lbm_pool_gpu* p, const uint64_t* d_counts, uint64_t n, uint64_t* out_total,
                  uint64_t* out_available, int32_t* out_done) {
    LBM_CUDA_CHECK(build_free_list(p));
    LBM_CUDA_CHECK(scan_items(p, CountAt{d_counts, n}, n + 1, p->offsets));
    round_scalars_kernel<<<1, 1, 0, p->stream>>>(p->free_scan, p->hwm, p->offsets, n, p->scalars);
    uint64_t sc[2] = {0, 0};
    LBM_CUDA_CHECK(cudaGetLastError());
    LBM_CUDA_CHECK(cudaMemcpyAsync(sc, p->scalars, sizeof sc, cudaMemcpyDeviceToHost, p->stream));
    LBM_CUDA_CHECK(finish(p));
    const uint64_t n_free = sc[0];
    const uint64_t total = sc[1];
    const uint64_t available = n_free + (p->capacity - p->hwm);
    *out_total = total;
    *out_available = available;
    if (total > available) return LBM_OK;
    LBM_CUDA_CHECK(ensure(&p->slots, &p->slots_cap, total));
    if (total > 0) {
        assign_kernel<<<blocks_for(total), kThreads, 0, p->stream>>>(total, p->free_list, n_free,
                                                                     p->hwm, p->slots, p->live);
    }
    LBM_CUDA_CHECK(finish(p));
    if (total > n_free) p->hwm += total - n_free;
    p->round_valid = true;
    p->round_n = n;
    p->round_total = total;
    *out_done = 1;
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_pool_gpu_allocate(lbm_pool_gpu* p, const uint64_t* counts, uint64_t n,
                                         uint64_t* out_total, uint64_t* out_available,
                                         int32_t* out_done) {
    const char* who = "lbm_pool_gpu_allocate";
    if (int rc = select_device(p, who)) return rc;
    if (!out_total || !out_available || !out_done || (n > 0 && !counts)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    *out_done = 0;
    p->round_valid = false;
    if (int rc = upload_counts(p, counts, n, who)) return rc;
    return allocate_impl(p, p->counts, n, out_total, out_available, out_done);
}

namespace lbm::pool_gpu {

int allocate_device(lbm_pool_gpu* p, const uint64_t* d_counts, uint64_t n, uint64_t* out_total,
                    uint64_t* out_available, int32_t* out_done) {
    const char* who = "lbm::pool_gpu::allocate_device";
    if (int rc = select_device(p, who)) return rc;
    if (!out_total || !out_available || !out_done || (n > 0 && !d_counts)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    *out_done = 0;
    p->round_valid = false;
    LBM_CUDA_CHECK(ensure(&p->offsets, &p->offsets_cap, n + 1));
    return allocate_impl(p, d_counts, n, out_total, out_available, out_done);
}

const uint64_t* round_offsets(const lbm_pool_gpu* p) {
    return p && p->round_valid ? p->offsets : nullptr;
}

const uint64_t* round_slots(const lbm_pool_gpu* p) {
    return p && p->round_valid ? p->slots : nullptr;
}

} // namespace lbm::pool_gpu

extern "C" int32_t lbm_pool_gpu_round_sizes(const lbm_pool_gpu* p, uint64_t* out_n,
                                            uint64_t* out_total) {
    const char* who = "lbm_pool_gpu_round_sizes";
    if (!p || !out_n || !out_total) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    if (!p->round_valid) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: no round", who);
    *out_n = p->round_n;
    *out_total = p->round_total;
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_round_offsets(lbm_pool_gpu* p, uint64_t* out, uint64_t count) {
    const char* who = "lbm_pool_gpu_round_offsets";
    if (int rc = select_device(p, who)) return rc;
    if (!p->round_valid || count != p->round_n + 1 || !out) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: no round with %llu offsets", who,
                              (unsigned long long)count);
    }
    LBM_CUDA_CHECK(cudaMemcpy(out, p->offsets, count * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_round_slots(lbm_pool_gpu* p, uint64_t* out, uint64_t count) {
    const char* who = "lbm_pool_gpu_round_slots";
    if (int rc = select_device(p, who)) return rc;
    if (!p->round_valid || count != p->round_total || (count > 0 && !out)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: no round with %llu slots", who,
                              (unsigned long long)count);
    }
    if (count > 0) {
        LBM_CUDA_CHECK(cudaMemcpy(out, p->slots, count * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    }
    return LBM_OK;
}

namespace {

// Step 4 for device slots d_slots[0 .. n), n > 0.
int release_impl(lbm_pool_gpu* p, const uint64_t* d_slots, uint64_t n, const char* who) {
    LBM_CUDA_CHECK(reduce_sum(p, ReleaseBadAt{p->live, p->hwm, d_slots}, n, p->scalars));
    uint64_t bad = 0;
    LBM_CUDA_CHECK(cudaMemcpyAsync(&bad, p->scalars, sizeof bad, cudaMemcpyDeviceToHost, p->stream));
    LBM_CUDA_CHECK(finish(p));
    if (bad > 0) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: %llu of %llu slots are not live slots below the mark %llu", who,
                              (unsigned long long)bad, (unsigned long long)n,
                              (unsigned long long)p->hwm);
    }
    set_live_kernel<<<blocks_for(n), kThreads, 0, p->stream>>>(p->live, d_slots, n, 0);
    LBM_CUDA_CHECK(finish(p));
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_pool_gpu_release(lbm_pool_gpu* p, const uint64_t* slots, uint64_t n) {
    const char* who = "lbm_pool_gpu_release";
    if (int rc = select_device(p, who)) return rc;
    if (n == 0) return LBM_OK;
    if (!slots) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    LBM_CUDA_CHECK(ensure(&p->list, &p->list_cap, n));
    LBM_CUDA_CHECK(cudaMemcpyAsync(p->list, slots, n * sizeof(uint64_t), cudaMemcpyHostToDevice,
                                   p->stream));
    return release_impl(p, p->list, n, who);
}

int lbm::pool_gpu::release_device(lbm_pool_gpu* p, const uint64_t* d_slots, uint64_t n) {
    const char* who = "lbm::pool_gpu::release_device";
    if (int rc = select_device(p, who)) return rc;
    if (n == 0) return LBM_OK;
    if (!d_slots) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    return release_impl(p, d_slots, n, who);
}

extern "C" int32_t lbm_pool_gpu_scan(lbm_pool_gpu* p, const uint64_t* counts, uint64_t n,
                                     uint64_t* out_offsets) {
    const char* who = "lbm_pool_gpu_scan";
    if (int rc = select_device(p, who)) return rc;
    if (!out_offsets || (n > 0 && !counts)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    p->round_valid = false;
    if (int rc = upload_counts(p, counts, n, who)) return rc;
    LBM_CUDA_CHECK(scan_items(p, CountAt{p->counts, n}, n + 1, p->offsets));
    LBM_CUDA_CHECK(cudaMemcpyAsync(out_offsets, p->offsets, (n + 1) * sizeof(uint64_t),
                                   cudaMemcpyDeviceToHost, p->stream));
    LBM_CUDA_CHECK(finish(p));
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_patch_sum(lbm_pool_gpu* p, const int64_t* f, uint64_t n_patches,
                                          const uint64_t* slots, uint64_t n,
                                          lbm_pool_i128* out_sum) {
    const char* who = "lbm_pool_gpu_patch_sum";
    if (int rc = select_device(p, who)) return rc;
    if (!out_sum || (n > 0 && (!f || !slots))) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    for (uint64_t i = 0; i < n; ++i) {
        if (slots[i] >= n_patches) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: slot %llu outside %llu patches", who,
                                  (unsigned long long)slots[i], (unsigned long long)n_patches);
        }
    }
    lbm::I128 s = lbm::i128_zero();
    if (n > 0) {
        LBM_CUDA_CHECK(ensure(&p->list, &p->list_cap, n));
        LBM_CUDA_CHECK(cudaMemcpyAsync(p->list, slots, n * sizeof(uint64_t),
                                       cudaMemcpyHostToDevice, p->stream));
        const unsigned blocks = (unsigned)(n < kSumBlocks ? n : kSumBlocks);
        patch_sum_kernel<<<blocks, lbm::PATCH_CELLS, 0, p->stream>>>(f, p->list, n, p->partial);
        sum_partials_kernel<<<1, 1, 0, p->stream>>>(p->partial, blocks, p->sum);
        LBM_CUDA_CHECK(cudaGetLastError());
        LBM_CUDA_CHECK(cudaMemcpyAsync(&s, p->sum, sizeof s, cudaMemcpyDeviceToHost, p->stream));
        LBM_CUDA_CHECK(finish(p));
    }
    std::memcpy(out_sum, &s, sizeof s);
    return LBM_OK;
}

extern "C" int32_t lbm_pool_gpu_selftest_scan64(int32_t device, uint64_t n, uint64_t* out_total,
                                                uint64_t* out_bad) {
    const char* who = "lbm_pool_gpu_selftest_scan64";
    if (!out_total || !out_bad) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    LBM_CUDA_CHECK(cudaSetDevice(device));
    unsigned long long* d = nullptr; // [0] bad, [1] last
    LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d), 2 * sizeof(unsigned long long)));
    void* temp = nullptr;
    size_t bytes = 0;
    auto in = cuda::make_transform_iterator(cuda::make_counting_iterator<uint64_t>(0), Pattern{});
    const CheckIt out{d, d + 1, n, 0};
    const uint64_t items = n + 1;
    cudaError_t e = cudaMemset(d, 0, 2 * sizeof(unsigned long long));
    if (e == cudaSuccess) e = cub::DeviceScan::ExclusiveSum(nullptr, bytes, in, out, items);
    if (e == cudaSuccess) e = cudaMalloc(&temp, bytes < 1 ? 1 : bytes);
    if (e == cudaSuccess) e = cub::DeviceScan::ExclusiveSum(temp, bytes, in, out, items);
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    unsigned long long h[2] = {0, 0};
    if (e == cudaSuccess) e = cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
    cudaFree(temp);
    cudaFree(d);
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    *out_bad = h[0];
    *out_total = h[1];
    return LBM_OK;
}

// ------------------------------------------- copy of a state (threshold search, amr_pool 6.8)

int lbm::pool_gpu::copy_state(lbm_pool_gpu* dst, const lbm_pool_gpu* src) {
    const char* who = "lbm::pool_gpu::copy_state";
    if (!dst || !src) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: pool is null", who);
    if (dst == src) return LBM_OK;
    if (dst->device != src->device) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: pools on devices %d and %d", who,
                              (int)dst->device, (int)src->device);
    }
    if (int rc = select_device(dst, who)) return rc;
    LBM_CUDA_CHECK(cudaStreamSynchronize(src->stream));
    if (int rc = lbm_pool_gpu_grow(dst, src->capacity)) return rc;
    if (dst->capacity > 0) LBM_CUDA_CHECK(cudaMemsetAsync(dst->live, 0, dst->capacity, dst->stream));
    if (src->capacity > 0) {
        LBM_CUDA_CHECK(cudaMemcpyAsync(dst->live, src->live, src->capacity,
                                       cudaMemcpyDeviceToDevice, dst->stream));
    }
    LBM_CUDA_CHECK(finish(dst));
    dst->hwm = src->hwm;
    dst->round_valid = false;
    return LBM_OK;
}
