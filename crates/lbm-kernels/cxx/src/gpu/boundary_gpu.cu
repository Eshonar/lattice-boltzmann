// GPU entry points of the boundary passes: the tables on the device of a level and the
// passes as kernels on the level's stream (through lbm_gpu_level_get_view). A thread runs
// items with the functions of lbm/boundary.h, which the CPU loops call as well: one item, or
// every grid-stride item when a table has more than a grid holds.
#include <cuda_runtime.h>
#include <cstring>
#include <new>
#include <vector>

#include "cuda_util.h"
#include "lbm/boundary.h"
#include "lbm/boundary_check.h"
#include "lbm_boundary.h"
#include "lbm_capi.h"

struct lbm_gpu_bc {
    int device = 0;
    lbm_bc_tables dev{};          // device copies of the tables and the output buffers
    std::vector<void*> allocs;    // everything cudaMalloc'ed for them
    double* host_tally = nullptr; // pinned, [n_groups][LBM_BC_TALLY]
    cudaEvent_t ev_tally = nullptr;
    bool tally_queued = false;
    // the integrals of the matched layers that cross to the other device
    double* dev_send = nullptr;   // [n_pml_send][LBM_BC_PML_VALUES]
    double* dev_recv = nullptr;   // [n_pml_recv][LBM_BC_PML_VALUES]
    double* host_send = nullptr;  // pinned, the same
    double* host_recv = nullptr;  // pinned, the same
    cudaEvent_t ev_send = nullptr;
    cudaEvent_t ev_recv = nullptr;
    bool send_queued = false;
    bool recv_queued = false;
};

namespace {

using lbm::bc::Buffers;

constexpr uint32_t THREADS = 128;

void release(lbm_gpu_bc* bc) {
    for (void* p : bc->allocs) cudaFree(p);
    bc->allocs.clear();
    if (bc->host_tally) cudaFreeHost(bc->host_tally);
    bc->host_tally = nullptr;
    if (bc->ev_tally) cudaEventDestroy(bc->ev_tally);
    bc->ev_tally = nullptr;
    for (double** p : {&bc->host_send, &bc->host_recv}) {
        if (*p) cudaFreeHost(*p);
        *p = nullptr;
    }
    for (cudaEvent_t* e : {&bc->ev_send, &bc->ev_recv}) {
        if (*e) cudaEventDestroy(*e);
        *e = nullptr;
    }
}

// A device buffer of `bytes` (at least 8), filled from `host` when it is not null.
int device_copy(lbm_gpu_bc* bc, const void* host, size_t bytes, void** out) {
    void* p = nullptr;
    LBM_CUDA_CHECK(cudaMalloc(&p, bytes < 8 ? 8 : bytes));
    bc->allocs.push_back(p);
    if (host && bytes > 0) LBM_CUDA_CHECK(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice));
    *out = p;
    return LBM_OK;
}

template <class T>
int upload(lbm_gpu_bc* bc, const T* host, uint64_t n, const T** out) {
    void* p = nullptr;
    if (int rc = device_copy(bc, n ? host : nullptr, (size_t)n * sizeof(T), &p)) return rc;
    *out = static_cast<const T*>(p);
    return LBM_OK;
}

int outputs(lbm_gpu_bc* bc, size_t n, double** out) {
    void* p = nullptr;
    if (int rc = device_copy(bc, nullptr, n * sizeof(double), &p)) return rc;
    *out = static_cast<double*>(p);
    return LBM_OK;
}

Buffers buffers_of(const lbm_gpu_level_view& v) {
    return Buffers{v.f_src, v.f_dst, v.m, v.flags, v.nbr, v.wall_u};
}

// The view of `level`, with its device selected for the calling thread.
int open(lbm_gpu_level* level, lbm_gpu_bc* bc, lbm_gpu_level_view& v, const char* who) {
    if (!level || !bc) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (int rc = lbm_gpu_level_get_view(level, &v)) return rc;
    if (v.device != bc->device) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the tables belong to device %d, the level to %d",
                              who, bc->device, v.device);
    }
    LBM_CUDA_CHECK(cudaSetDevice(v.device));
    return LBM_OK;
}

// Blocks of `threads` for n items, at most the grid limit; the kernels stride over the rest.
unsigned blocks(uint64_t n, uint32_t threads = THREADS) {
    const uint64_t want = (n + threads - 1) / threads;
    return (unsigned)(want < 0x7fffffffu ? want : 0x7fffffffu);
}

// The first item of the calling thread from `begin`, and the stride of the grid.
__device__ __forceinline__ uint64_t first_item(uint64_t begin) {
    return begin + (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
}
__device__ __forceinline__ uint64_t grid_stride() { return (uint64_t)gridDim.x * blockDim.x; }

template <class S>
__global__ void macro_kernel(double* m, lbm_bc_step st, lbm_bc_tables t, uint64_t begin,
                             uint64_t end) {
    for (uint64_t i = first_item(begin); i < end; i += grid_stride()) {
        lbm::bc::macro_item(m, st, t.macro_items[i]);
    }
}

template <class S>
__global__ void sponge_kernel(Buffers b, S s, lbm_bc_step st, lbm_bc_tables t, uint64_t begin,
                              uint64_t end) {
    for (uint64_t i = first_item(begin); i < end; i += grid_stride()) {
        lbm::bc::sponge_cell(b, s, st, t, i);
    }
}

template <class S>
__global__ void inflow_kernel(Buffers b, S s, lbm_bc_step st, lbm_bc_tables t) {
    for (uint64_t i = first_item(0); i < t.n_inflows; i += grid_stride()) {
        lbm::bc::inflow_item(b, s, st, t, i);
    }
}

template <class S>
__global__ void wall_kernel(Buffers b, S s, lbm_bc_tables t) {
    for (uint64_t i = first_item(0); i < t.n_walls; i += grid_stride()) {
        lbm::bc::wall_item(b, s, t, i);
    }
}

template <class S>
__global__ void reset_kernel(Buffers b, S s, lbm_bc_tables t) {
    for (uint64_t i = first_item(0); i < t.n_reset; i += grid_stride()) {
        lbm::bc::reset_item(b, s, t, i);
    }
}

// A thread per group: its sums are serial (their order fixes the bits) and their length is
// that of the group's item lists, so the pass takes as long as the longest group. Blocks of
// one warp spread the few groups over as many multiprocessors as there are warps.
constexpr uint32_t TALLY_THREADS = 32;

__global__ void tally_kernel(lbm_bc_tables t) {
    for (uint64_t g = first_item(0); g < t.n_groups; g += grid_stride()) {
        lbm::bc::tally_group(t, g);
    }
}

__global__ void pml_d_kernel(const double* m, lbm_bc_step st, lbm_bc_tables t) {
    for (uint64_t r = first_item(0); r < t.n_pml; r += grid_stride()) {
        lbm::bc::pml_d_row(m, st, t, r);
    }
}

__global__ void pml_update_kernel(const double* m, lbm_bc_step st, lbm_bc_tables t, int pass) {
    for (uint64_t r = first_item(0); r < t.n_pml; r += grid_stride()) {
        lbm::bc::pml_update_row(m, st, t, pass, r);
    }
}

// Integrals of the rows `rows` to `out` ([n][LBM_BC_PML_VALUES]), and back.
__global__ void pml_pack_kernel(const double* integrals, const uint64_t* rows, uint64_t n,
                                double* out) {
    for (uint64_t i = first_item(0); i < n * LBM_BC_PML_VALUES; i += grid_stride()) {
        out[i] = integrals[rows[i / LBM_BC_PML_VALUES] * LBM_BC_PML_VALUES + i % LBM_BC_PML_VALUES];
    }
}

__global__ void pml_unpack_kernel(double* integrals, const uint64_t* rows, uint64_t n,
                                  const double* in) {
    for (uint64_t i = first_item(0); i < n * LBM_BC_PML_VALUES; i += grid_stride()) {
        integrals[rows[i / LBM_BC_PML_VALUES] * LBM_BC_PML_VALUES + i % LBM_BC_PML_VALUES] = in[i];
    }
}

int launched(const char* who) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

template <class S>
int finish_with(const S& s, const lbm_gpu_level_view& v, lbm_gpu_bc* bc, const lbm_bc_step& st) {
    const cudaStream_t stream = (cudaStream_t)v.stream;
    const Buffers b = buffers_of(v);
    const lbm_bc_tables& t = bc->dev;
    // inflows read the slots of the boundary cells that the reset clears: inflows first
    if (t.n_inflows) inflow_kernel<S><<<blocks(t.n_inflows), THREADS, 0, stream>>>(b, s, st, t);
    if (t.n_walls) wall_kernel<S><<<blocks(t.n_walls), THREADS, 0, stream>>>(b, s, t);
    if (t.n_reset) reset_kernel<S><<<blocks(t.n_reset), THREADS, 0, stream>>>(b, s, t);
    if (t.n_groups) {
        tally_kernel<<<blocks(t.n_groups, TALLY_THREADS), TALLY_THREADS, 0, stream>>>(t);
    }
    return launched("lbm_gpu_bc_finish");
}

} // namespace

extern "C" int32_t lbm_gpu_bc_create(lbm_gpu_level* level, const lbm_bc_tables* tables,
                                     lbm_gpu_bc** out_bc) {
    const char* who = "lbm_gpu_bc_create";
    if (!level || !tables || !out_bc) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    *out_bc = nullptr;
    lbm_gpu_level_view v{};
    if (int rc = lbm_gpu_level_get_view(level, &v)) return rc;
    const lbm_bc_tables& t = *tables;
    const struct {
        int which;
        uint64_t n;
    } parts[] = {{1, t.n_macro}, {2, t.n_layer}, {4, t.n_inflows},
                 {8, t.n_walls}, {16, t.n_reset}, {32, t.n_groups}, {64, t.n_pml}};
    for (const auto& part : parts) {
        if (int rc = lbm::bc::check_tables(tables, v.n_patches, v.n_wall, part.which, 0, part.n, who,
                                           false)) {
            return rc;
        }
    }
    if (t.n_sigma == 0 || !t.sigma) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the sigma table needs its entry 0", who);
    }
    if (int rc = lbm::bc::check_pml_lists(tables, who)) return rc;
    LBM_CUDA_CHECK(cudaSetDevice(v.device));
    lbm_gpu_bc* bc = new (std::nothrow) lbm_gpu_bc();
    if (!bc) return lbm::set_error(LBM_ERR_OUT_OF_MEMORY, "%s: host allocation failed", who);
    bc->device = v.device;
    lbm_bc_tables& d = bc->dev;
    d.n_macro = t.n_macro;
    d.n_layer = t.n_layer;
    d.n_folds = t.n_folds;
    d.n_inflows = t.n_inflows;
    d.n_walls = t.n_walls;
    d.n_reset = t.n_reset;
    d.n_sigma = t.n_sigma;
    d.n_groups = t.n_groups;
    d.n_pml = t.n_pml;
    d.n_pml_own = t.n_pml_own;
    d.n_pml_send = t.n_pml_send;
    d.n_pml_recv = t.n_pml_recv;
    int rc = LBM_OK;
    if (!rc) rc = upload(bc, t.macro_items, t.n_macro, &d.macro_items);
    if (!rc) rc = upload(bc, t.layer, t.n_layer, &d.layer);
    if (!rc) rc = upload(bc, t.folds, t.n_folds, &d.folds);
    if (!rc) rc = upload(bc, t.inflows, t.n_inflows, &d.inflows);
    if (!rc) rc = upload(bc, t.walls, t.n_walls, &d.walls);
    if (!rc) rc = upload(bc, t.reset, t.n_reset, &d.reset);
    if (!rc) rc = upload(bc, t.sigma, t.n_sigma, &d.sigma);
    if (!rc) rc = upload(bc, t.groups, t.n_groups, &d.groups);
    if (!rc) rc = outputs(bc, (size_t)t.n_layer * 4, &d.layer_sums);
    if (!rc) rc = outputs(bc, (size_t)t.n_inflows * 2, &d.inflow_values);
    if (!rc) rc = outputs(bc, (size_t)t.n_walls * 2, &d.wall_values);
    if (!rc) rc = outputs(bc, (size_t)t.n_groups * LBM_BC_TALLY, &d.tally);
    if (!rc) rc = upload(bc, t.pml, t.n_pml, &d.pml);
    if (!rc) rc = upload(bc, t.pml_send, t.n_pml_send, &d.pml_send);
    if (!rc) rc = upload(bc, t.pml_recv, t.n_pml_recv, &d.pml_recv);
    const size_t n_values = (size_t)t.n_pml * LBM_BC_PML_VALUES;
    if (!rc) rc = outputs(bc, n_values, &d.pml_integrals);
    if (!rc && n_values > 0) {
        const cudaError_t e = cudaMemset(d.pml_integrals, 0, n_values * sizeof(double));
        if (e != cudaSuccess) rc = lbm::cuda_fail(e, who);
    }
    if (!rc) rc = outputs(bc, 2 * n_values, &d.pml_scratch);
    if (!rc) rc = outputs(bc, (size_t)t.n_pml * 4, &d.pml_d);
    const size_t n_send = (size_t)t.n_pml_send * LBM_BC_PML_VALUES;
    const size_t n_recv = (size_t)t.n_pml_recv * LBM_BC_PML_VALUES;
    if (!rc) rc = outputs(bc, n_send, &bc->dev_send);
    if (!rc) rc = outputs(bc, n_recv, &bc->dev_recv);
    if (!rc) {
        void* ps = nullptr;
        void* pr = nullptr;
        cudaError_t e = cudaHostAlloc(&ps, (n_send + 1) * sizeof(double), cudaHostAllocDefault);
        if (e == cudaSuccess) {
            bc->host_send = static_cast<double*>(ps);
            e = cudaHostAlloc(&pr, (n_recv + 1) * sizeof(double), cudaHostAllocDefault);
        }
        if (e == cudaSuccess) {
            bc->host_recv = static_cast<double*>(pr);
            e = cudaEventCreateWithFlags(&bc->ev_send, cudaEventDisableTiming);
        }
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(&bc->ev_recv, cudaEventDisableTiming);
        if (e != cudaSuccess) rc = lbm::cuda_fail(e, who);
    }
    if (!rc) {
        const size_t bytes = ((size_t)t.n_groups * LBM_BC_TALLY + 1) * sizeof(double);
        void* p = nullptr;
        cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocDefault);
        if (e == cudaSuccess) {
            bc->host_tally = static_cast<double*>(p);
            e = cudaEventCreateWithFlags(&bc->ev_tally, cudaEventDisableTiming);
        }
        if (e != cudaSuccess) rc = lbm::cuda_fail(e, who);
    }
    if (rc) {
        release(bc);
        delete bc;
        return rc;
    }
    *out_bc = bc;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_bc_destroy(lbm_gpu_level* level, lbm_gpu_bc* bc) {
    if (!bc) return LBM_OK;
    LBM_CUDA_CHECK(cudaSetDevice(bc->device));
    if (level) {
        lbm_gpu_level_view v{};
        if (lbm_gpu_level_get_view(level, &v) == LBM_OK) {
            cudaStreamSynchronize((cudaStream_t)v.stream);
        }
    }
    release(bc);
    delete bc;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_bc_macro(lbm_gpu_level* level, lbm_gpu_bc* bc, const lbm_bc_step* step,
                                    uint64_t begin, uint64_t end) {
    const char* who = "lbm_gpu_bc_macro";
    lbm_gpu_level_view v{};
    if (int rc = open(level, bc, v, who)) return rc;
    if (int rc = lbm::bc::check_step(step, who)) return rc;
    if (int rc = lbm::bc::check_range(begin, end, bc->dev.n_macro, "macro items", who)) return rc;
    if (end == begin) return LBM_OK;
    macro_kernel<lbm::StorageFp64><<<blocks(end - begin), THREADS, 0, (cudaStream_t)v.stream>>>(
        v.m, *step, bc->dev, begin, end);
    return launched(who);
}

extern "C" int32_t lbm_gpu_bc_sponge(lbm_gpu_level* level, lbm_gpu_bc* bc, const lbm_bc_step* step,
                                     uint64_t begin, uint64_t end) {
    const char* who = "lbm_gpu_bc_sponge";
    lbm_gpu_level_view v{};
    if (int rc = open(level, bc, v, who)) return rc;
    if (int rc = lbm::bc::check_step(step, who)) return rc;
    if (int rc = lbm::bc::check_range(begin, end, bc->dev.n_layer, "layer cells", who)) return rc;
    if (end == begin) return LBM_OK;
    const Buffers b = buffers_of(v);
    const cudaStream_t stream = (cudaStream_t)v.stream;
    if (step->storage == LBM_STORAGE_FP64) {
        sponge_kernel<<<blocks(end - begin), THREADS, 0, stream>>>(b, lbm::StorageFp64{}, *step,
                                                                    bc->dev, begin, end);
    } else {
        sponge_kernel<<<blocks(end - begin), THREADS, 0, stream>>>(
            b, lbm::StorageFx64(step->frac), *step, bc->dev, begin, end);
    }
    return launched(who);
}

extern "C" int32_t lbm_gpu_bc_finish(lbm_gpu_level* level, lbm_gpu_bc* bc, const lbm_bc_step* step) {
    const char* who = "lbm_gpu_bc_finish";
    lbm_gpu_level_view v{};
    if (int rc = open(level, bc, v, who)) return rc;
    if (int rc = lbm::bc::check_step(step, who)) return rc;
    int rc;
    if (step->storage == LBM_STORAGE_FP64) {
        rc = finish_with(lbm::StorageFp64{}, v, bc, *step);
    } else {
        rc = finish_with(lbm::StorageFx64(step->frac), v, bc, *step);
    }
    if (rc) return rc;
    const cudaStream_t stream = (cudaStream_t)v.stream;
    if (bc->dev.n_groups) {
        LBM_CUDA_CHECK(cudaMemcpyAsync(bc->host_tally, bc->dev.tally,
                                       (size_t)bc->dev.n_groups * LBM_BC_TALLY * sizeof(double),
                                       cudaMemcpyDeviceToHost, stream));
    }
    LBM_CUDA_CHECK(cudaEventRecord(bc->ev_tally, stream));
    bc->tally_queued = true;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_bc_tally(lbm_gpu_level* level, lbm_gpu_bc* bc, const double** out_tally,
                                    uint64_t* out_groups) {
    const char* who = "lbm_gpu_bc_tally";
    if (!out_tally || !out_groups) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    lbm_gpu_level_view v{};
    if (int rc = open(level, bc, v, who)) return rc;
    if (!bc->tally_queued) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: no finish pass was queued", who);
    }
    LBM_CUDA_CHECK(cudaEventSynchronize(bc->ev_tally));
    // errors of the kernels before the copy surface here
    LBM_CUDA_CHECK(cudaGetLastError());
    *out_tally = bc->host_tally;
    *out_groups = bc->dev.n_groups;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_bc_pml_d(lbm_gpu_level* level, lbm_gpu_bc* bc, const lbm_bc_step* step) {
    const char* who = "lbm_gpu_bc_pml_d";
    lbm_gpu_level_view v{};
    if (int rc = open(level, bc, v, who)) return rc;
    if (int rc = lbm::bc::check_step(step, who)) return rc;
    if (bc->dev.n_pml == 0) return LBM_OK;
    pml_d_kernel<<<blocks(bc->dev.n_pml), THREADS, 0, (cudaStream_t)v.stream>>>(v.m, *step,
                                                                                bc->dev);
    return launched(who);
}

extern "C" int32_t lbm_gpu_bc_pml_update(lbm_gpu_level* level, lbm_gpu_bc* bc,
                                         const lbm_bc_step* step) {
    const char* who = "lbm_gpu_bc_pml_update";
    lbm_gpu_level_view v{};
    if (int rc = open(level, bc, v, who)) return rc;
    if (int rc = lbm::bc::check_step(step, who)) return rc;
    const lbm_bc_tables& t = bc->dev;
    if (t.n_pml == 0) return LBM_OK;
    const cudaStream_t stream = (cudaStream_t)v.stream;
    for (int pass = 0; pass < LBM_BC_PML_PASSES; ++pass) {
        pml_update_kernel<<<blocks(t.n_pml), THREADS, 0, stream>>>(v.m, *step, t, pass);
    }
    if (t.n_pml_send > 0) {
        const uint64_t n = t.n_pml_send;
        pml_pack_kernel<<<blocks(n * LBM_BC_PML_VALUES), THREADS, 0, stream>>>(
            t.pml_integrals, t.pml_send, n, bc->dev_send);
        LBM_CUDA_CHECK(cudaMemcpyAsync(bc->host_send, bc->dev_send,
                                       (size_t)n * LBM_BC_PML_VALUES * sizeof(double),
                                       cudaMemcpyDeviceToHost, stream));
        LBM_CUDA_CHECK(cudaEventRecord(bc->ev_send, stream));
        bc->send_queued = true;
    }
    return launched(who);
}

extern "C" int32_t lbm_gpu_bc_pml_sent(lbm_gpu_bc* bc, const double** out) {
    const char* who = "lbm_gpu_bc_pml_sent";
    if (!bc || !out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (!bc->send_queued) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: no update with rows to send was queued", who);
    }
    LBM_CUDA_CHECK(cudaSetDevice(bc->device));
    LBM_CUDA_CHECK(cudaEventSynchronize(bc->ev_send));
    LBM_CUDA_CHECK(cudaGetLastError());
    *out = bc->host_send;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_bc_pml_receive(lbm_gpu_level* level, lbm_gpu_bc* bc,
                                          const double* values) {
    const char* who = "lbm_gpu_bc_pml_receive";
    lbm_gpu_level_view v{};
    if (int rc = open(level, bc, v, who)) return rc;
    const lbm_bc_tables& t = bc->dev;
    if (t.n_pml_recv == 0) return LBM_OK;
    if (!values) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null values", who);
    // the pinned buffer is free once the copy queued last time has run
    if (bc->recv_queued) LBM_CUDA_CHECK(cudaEventSynchronize(bc->ev_recv));
    const size_t n = (size_t)t.n_pml_recv * LBM_BC_PML_VALUES;
    memcpy(bc->host_recv, values, n * sizeof(double));
    const cudaStream_t stream = (cudaStream_t)v.stream;
    LBM_CUDA_CHECK(cudaMemcpyAsync(bc->dev_recv, bc->host_recv, n * sizeof(double),
                                   cudaMemcpyHostToDevice, stream));
    LBM_CUDA_CHECK(cudaEventRecord(bc->ev_recv, stream));
    bc->recv_queued = true;
    pml_unpack_kernel<<<blocks(n), THREADS, 0, stream>>>(t.pml_integrals, t.pml_recv,
                                                          t.n_pml_recv, bc->dev_recv);
    return launched(who);
}

extern "C" int32_t lbm_gpu_bc_pml_load(lbm_gpu_level* level, lbm_gpu_bc* bc, const double* values,
                                       uint64_t begin, uint64_t end) {
    const char* who = "lbm_gpu_bc_pml_load";
    lbm_gpu_level_view v{};
    if (int rc = open(level, bc, v, who)) return rc;
    if (int rc = lbm::bc::check_range(begin, end, bc->dev.n_pml, "matched-layer rows", who)) {
        return rc;
    }
    if (end == begin) return LBM_OK;
    if (!values) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null values", who);
    const cudaStream_t stream = (cudaStream_t)v.stream;
    LBM_CUDA_CHECK(cudaStreamSynchronize(stream));
    LBM_CUDA_CHECK(cudaMemcpy(bc->dev.pml_integrals + (size_t)begin * LBM_BC_PML_VALUES, values,
                              (size_t)(end - begin) * LBM_BC_PML_VALUES * sizeof(double),
                              cudaMemcpyHostToDevice));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_bc_pml_store(lbm_gpu_level* level, lbm_gpu_bc* bc, double* values,
                                        uint64_t begin, uint64_t end) {
    const char* who = "lbm_gpu_bc_pml_store";
    lbm_gpu_level_view v{};
    if (int rc = open(level, bc, v, who)) return rc;
    if (int rc = lbm::bc::check_range(begin, end, bc->dev.n_pml, "matched-layer rows", who)) {
        return rc;
    }
    if (end == begin) return LBM_OK;
    if (!values) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null values", who);
    LBM_CUDA_CHECK(cudaStreamSynchronize((cudaStream_t)v.stream));
    LBM_CUDA_CHECK(cudaMemcpy(values, bc->dev.pml_integrals + (size_t)begin * LBM_BC_PML_VALUES,
                              (size_t)(end - begin) * LBM_BC_PML_VALUES * sizeof(double),
                              cudaMemcpyDeviceToHost));
    return LBM_OK;
}
