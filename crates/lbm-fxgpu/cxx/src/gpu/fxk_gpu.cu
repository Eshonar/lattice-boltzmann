// GPU entry points: device buffers of a box, transfers, the two phases as kernels, timing.
// A GPU thread calls the same per-cell functions as the CPU loops. One thread block serves
// one patch with 64 threads, the default layout of crates/lbm-kernels.
#include <cuda_runtime.h>
#include <new>

#include "fxk/error.h"
#include "fxk/kernel.h"
#include "fxk_capi.h"

struct fxk_gpu_box {
    int device = 0;
    uint32_t n_patches = 0;
    int64_t* f[2] = {nullptr, nullptr};
    int src = 0; // f[src] is F_src
    int64_t* m = nullptr;
    uint8_t* flags = nullptr;
    int32_t* nbr = nullptr;
    int64_t* wall_u = nullptr;
    uint32_t* range = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
};

namespace {

constexpr size_t F_BYTES = fxk::F_PER_PATCH * 8;
constexpr size_t M_BYTES = fxk::M_PER_PATCH * 8;
constexpr size_t FLAG_BYTES = fxk::PATCH_CELLS;
constexpr size_t NBR_BYTES = fxk::NBR * sizeof(int32_t);
constexpr size_t WALL_BYTES = (size_t)FXK_MAX_WALLS * 3 * sizeof(int64_t);

int cuda_fail(cudaError_t e, const char* what) {
    return fxk::set_error(FXK_ERR_CUDA, "%s: %s", what, cudaGetErrorString(e));
}

#define FXK_CUDA_CHECK(call)                                                                 \
    do {                                                                                     \
        cudaError_t fxk_e_ = (call);                                                         \
        if (fxk_e_ != cudaSuccess) return cuda_fail(fxk_e_, #call);                          \
    } while (0)

template <bool CHECK>
__global__ void macro_kernel(fxk_view v, fxk_consts k, uint32_t n_patches) {
    const uint32_t p = blockIdx.x;
    if (p >= n_patches) return;
    const uint32_t bits = fxk::macro_cell<CHECK>(v, k, p, threadIdx.x);
    if (bits) atomicOr(v.range, bits);
}

template <bool CHECK>
__global__ void collide_push_kernel(fxk_view v, fxk_consts k, uint32_t n_patches) {
    const uint32_t p = blockIdx.x;
    if (p >= n_patches) return;
    const uint32_t bits = fxk::collide_push_cell<CHECK>(v, k, p, threadIdx.x);
    if (bits) atomicOr(v.range, bits);
}

int use_box(const fxk_gpu_box* box, const char* who) {
    if (!box) return fxk::set_error(FXK_ERR_INVALID_ARG, "%s: box is null", who);
    cudaError_t e = cudaSetDevice(box->device);
    if (e != cudaSuccess) return cuda_fail(e, who);
    return FXK_OK;
}

int check_consts(const fxk_consts* k, const char* who) {
    if (!k) return fxk::set_error(FXK_ERR_INVALID_ARG, "%s: consts is null", who);
    if (k->s < 1 || k->s > 63 || k->w < 1 || k->w > 62) {
        return fxk::set_error(FXK_ERR_INVALID_ARG, "%s: binary points s = %d, w = %d", who, k->s,
                              k->w);
    }
    return FXK_OK;
}

fxk_view view_of(const fxk_gpu_box* box) {
    return fxk_view{box->f[box->src], box->f[1 - box->src], box->m,    box->flags,
                    box->nbr,         box->wall_u,          box->range};
}

int locate(const fxk_gpu_box* box, int32_t buffer, void** ptr, size_t* bytes, const char* who) {
    const size_t p = box->n_patches;
    switch (buffer) {
    case FXK_BUF_F_SRC:
        *ptr = box->f[box->src];
        *bytes = p * F_BYTES;
        return FXK_OK;
    case FXK_BUF_F_DST:
        *ptr = box->f[1 - box->src];
        *bytes = p * F_BYTES;
        return FXK_OK;
    case FXK_BUF_M:
        *ptr = box->m;
        *bytes = p * M_BYTES;
        return FXK_OK;
    case FXK_BUF_FLAGS:
        *ptr = box->flags;
        *bytes = p * FLAG_BYTES;
        return FXK_OK;
    case FXK_BUF_NBR:
        *ptr = box->nbr;
        *bytes = p * NBR_BYTES;
        return FXK_OK;
    case FXK_BUF_WALL_U:
        *ptr = box->wall_u;
        *bytes = WALL_BYTES;
        return FXK_OK;
    default:
        return fxk::set_error(FXK_ERR_INVALID_ARG, "%s: unknown buffer %d", who, buffer);
    }
}

// Frees whatever the box holds. Returns the first CUDA error met, after freeing the rest.
cudaError_t release(fxk_gpu_box* box) {
    cudaError_t first = cudaSuccess;
    auto note = [&first](cudaError_t e) {
        if (e != cudaSuccess && first == cudaSuccess) first = e;
    };
    if (box->stream) note(cudaStreamSynchronize(box->stream));
    if (box->f[0]) note(cudaFree(box->f[0]));
    if (box->f[1]) note(cudaFree(box->f[1]));
    if (box->m) note(cudaFree(box->m));
    if (box->flags) note(cudaFree(box->flags));
    if (box->nbr) note(cudaFree(box->nbr));
    if (box->wall_u) note(cudaFree(box->wall_u));
    if (box->range) note(cudaFree(box->range));
    if (box->ev_start) note(cudaEventDestroy(box->ev_start));
    if (box->ev_stop) note(cudaEventDestroy(box->ev_stop));
    if (box->stream) note(cudaStreamDestroy(box->stream));
    delete box;
    return first;
}

} // namespace

extern "C" int32_t fxk_gpu_create(int32_t device, uint32_t n_patches, fxk_gpu_box** out_box) {
    const char* who = "fxk_gpu_create";
    if (!out_box) return fxk::set_error(FXK_ERR_INVALID_ARG, "%s: out_box is null", who);
    *out_box = nullptr;
    if (n_patches == 0) return fxk::set_error(FXK_ERR_INVALID_ARG, "%s: n_patches is 0", who);
    int count = 0;
    FXK_CUDA_CHECK(cudaGetDeviceCount(&count));
    if (device < 0 || device >= count) {
        return fxk::set_error(FXK_ERR_CUDA, "%s: device %d not found (%d available)", who, device,
                              count);
    }
    FXK_CUDA_CHECK(cudaSetDevice(device));

    fxk_gpu_box* box = new (std::nothrow) fxk_gpu_box();
    if (!box) return fxk::set_error(FXK_ERR_INVALID_ARG, "%s: host allocation failed", who);
    box->device = device;
    box->n_patches = n_patches;
    const size_t p = n_patches;

    cudaError_t e = cudaStreamCreate(&box->stream);
    if (e == cudaSuccess) e = cudaEventCreate(&box->ev_start);
    if (e == cudaSuccess) e = cudaEventCreate(&box->ev_stop);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&box->f[0]), p * F_BYTES);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&box->f[1]), p * F_BYTES);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&box->m), p * M_BYTES);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&box->flags), p * FLAG_BYTES);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&box->nbr), p * NBR_BYTES);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&box->wall_u), WALL_BYTES);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&box->range), sizeof(uint32_t));
    if (e == cudaSuccess) e = cudaMemsetAsync(box->wall_u, 0, WALL_BYTES, box->stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(box->range, 0, sizeof(uint32_t), box->stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(box->f[0], 0, p * F_BYTES, box->stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(box->f[1], 0, p * F_BYTES, box->stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(box->m, 0, p * M_BYTES, box->stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(box->flags, 0, p * FLAG_BYTES, box->stream);
    // 0xFF bytes make every neighbour entry -1 until the table is uploaded
    if (e == cudaSuccess) e = cudaMemsetAsync(box->nbr, 0xFF, p * NBR_BYTES, box->stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(box->stream);
    if (e != cudaSuccess) {
        const int rc = cuda_fail(e, who);
        release(box); // the first error is the one reported
        return rc;
    }
    *out_box = box;
    return FXK_OK;
}

extern "C" int32_t fxk_gpu_destroy(fxk_gpu_box* box) {
    if (!box) return FXK_OK;
    cudaError_t e = cudaSetDevice(box->device);
    const cudaError_t r = release(box);
    if (e == cudaSuccess) e = r;
    if (e != cudaSuccess) return cuda_fail(e, "fxk_gpu_destroy");
    return FXK_OK;
}

extern "C" int32_t fxk_gpu_bytes(const fxk_gpu_box* box, uint64_t* out_bytes) {
    if (!box || !out_bytes) {
        return fxk::set_error(FXK_ERR_INVALID_ARG, "fxk_gpu_bytes: null argument");
    }
    *out_bytes = (uint64_t)box->n_patches * (2 * F_BYTES + M_BYTES + FLAG_BYTES + NBR_BYTES) +
                 WALL_BYTES + sizeof(uint32_t);
    return FXK_OK;
}

extern "C" int32_t fxk_gpu_upload(fxk_gpu_box* box, int32_t buffer, const void* host) {
    const char* who = "fxk_gpu_upload";
    if (int rc = use_box(box, who)) return rc;
    if (!host) return fxk::set_error(FXK_ERR_INVALID_ARG, "%s: host is null", who);
    void* dst = nullptr;
    size_t bytes = 0;
    if (int rc = locate(box, buffer, &dst, &bytes, who)) return rc;
    FXK_CUDA_CHECK(cudaMemcpyAsync(dst, host, bytes, cudaMemcpyHostToDevice, box->stream));
    FXK_CUDA_CHECK(cudaStreamSynchronize(box->stream));
    return FXK_OK;
}

extern "C" int32_t fxk_gpu_download(fxk_gpu_box* box, int32_t buffer, void* host) {
    const char* who = "fxk_gpu_download";
    if (int rc = use_box(box, who)) return rc;
    if (!host) return fxk::set_error(FXK_ERR_INVALID_ARG, "%s: host is null", who);
    void* src = nullptr;
    size_t bytes = 0;
    if (int rc = locate(box, buffer, &src, &bytes, who)) return rc;
    FXK_CUDA_CHECK(cudaMemcpyAsync(host, src, bytes, cudaMemcpyDeviceToHost, box->stream));
    FXK_CUDA_CHECK(cudaStreamSynchronize(box->stream));
    return FXK_OK;
}

extern "C" int32_t fxk_gpu_macro(fxk_gpu_box* box, const fxk_consts* consts) {
    const char* who = "fxk_gpu_macro";
    if (int rc = use_box(box, who)) return rc;
    if (int rc = check_consts(consts, who)) return rc;
    if (consts->check) {
        macro_kernel<true><<<box->n_patches, fxk::PATCH_CELLS, 0, box->stream>>>(
            view_of(box), *consts, box->n_patches);
    } else {
        macro_kernel<false><<<box->n_patches, fxk::PATCH_CELLS, 0, box->stream>>>(
            view_of(box), *consts, box->n_patches);
    }
    FXK_CUDA_CHECK(cudaGetLastError());
    return FXK_OK;
}

extern "C" int32_t fxk_gpu_collide_push(fxk_gpu_box* box, const fxk_consts* consts) {
    const char* who = "fxk_gpu_collide_push";
    if (int rc = use_box(box, who)) return rc;
    if (int rc = check_consts(consts, who)) return rc;
    if (consts->check) {
        collide_push_kernel<true><<<box->n_patches, fxk::PATCH_CELLS, 0, box->stream>>>(
            view_of(box), *consts, box->n_patches);
    } else {
        collide_push_kernel<false><<<box->n_patches, fxk::PATCH_CELLS, 0, box->stream>>>(
            view_of(box), *consts, box->n_patches);
    }
    FXK_CUDA_CHECK(cudaGetLastError());
    return FXK_OK;
}

extern "C" int32_t fxk_gpu_swap(fxk_gpu_box* box) {
    if (!box) return fxk::set_error(FXK_ERR_INVALID_ARG, "fxk_gpu_swap: box is null");
    box->src = 1 - box->src;
    return FXK_OK;
}

extern "C" int32_t fxk_gpu_sync(fxk_gpu_box* box) {
    if (int rc = use_box(box, "fxk_gpu_sync")) return rc;
    FXK_CUDA_CHECK(cudaStreamSynchronize(box->stream));
    return FXK_OK;
}

extern "C" int32_t fxk_gpu_range(fxk_gpu_box* box, uint32_t* out_range, int32_t clear) {
    const char* who = "fxk_gpu_range";
    if (int rc = use_box(box, who)) return rc;
    if (!out_range) return fxk::set_error(FXK_ERR_INVALID_ARG, "%s: out_range is null", who);
    FXK_CUDA_CHECK(cudaMemcpyAsync(out_range, box->range, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, box->stream));
    if (clear) FXK_CUDA_CHECK(cudaMemsetAsync(box->range, 0, sizeof(uint32_t), box->stream));
    FXK_CUDA_CHECK(cudaStreamSynchronize(box->stream));
    return FXK_OK;
}

extern "C" int32_t fxk_gpu_timer_start(fxk_gpu_box* box) {
    if (int rc = use_box(box, "fxk_gpu_timer_start")) return rc;
    FXK_CUDA_CHECK(cudaEventRecord(box->ev_start, box->stream));
    return FXK_OK;
}

extern "C" int32_t fxk_gpu_timer_stop(fxk_gpu_box* box, double* out_seconds) {
    if (int rc = use_box(box, "fxk_gpu_timer_stop")) return rc;
    if (!out_seconds) return fxk::set_error(FXK_ERR_INVALID_ARG, "fxk_gpu_timer_stop: null argument");
    FXK_CUDA_CHECK(cudaEventRecord(box->ev_stop, box->stream));
    FXK_CUDA_CHECK(cudaEventSynchronize(box->ev_stop));
    float ms = 0.0f;
    FXK_CUDA_CHECK(cudaEventElapsedTime(&ms, box->ev_start, box->ev_stop));
    *out_seconds = (double)ms * 1e-3;
    return FXK_OK;
}
