// GPU entry points for one level: device buffers, transfers, the two phases as kernels,
// buffer swap, synchronisation and timing; patch lists and the exchange links with their
// own transfer streams. The numerical code is the shared headers; a GPU thread calls the
// same per-cell functions as the CPU loops.
#include <cuda_runtime.h>
#include <cstring>
#include <new>
#include <vector>

#include "cuda_util.h"
#include "shared_int.cuh"
#include "lbm/params.h"
#include "lbm/step.h"
#include "lbm/step_int.h"
#include "lbm_capi.h"

namespace {

// A set of patches of the level, on the device.
struct PatchList {
    bool live = false;
    uint64_t* dev = nullptr;
    uint64_t count = 0;
};

// One direction of an exchange: an index list into M or F, a staging buffer on the device,
// a pinned host buffer and a stream for the copy between the two.
struct Link {
    bool live = false;
    int dir = LBM_LINK_SEND;
    bool is_f = false;         // indices address an F buffer, else M
    uint64_t count = 0;
    uint64_t* index = nullptr; // device
    uint64_t* stage = nullptr; // device
    uint64_t* host = nullptr;  // pinned
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_packed = nullptr;     // send: the gather has finished (compute stream)
    cudaEvent_t ev_copy_begin = nullptr; // link stream
    cudaEvent_t ev_copy_end = nullptr;   // link stream
    cudaEvent_t ev_wait_begin = nullptr; // receive: the compute stream reached the unpack
    cudaEvent_t ev_wait_end = nullptr;   // receive: ... and has the data
    cudaEvent_t ev_unpacked = nullptr;   // receive: the scatter has finished (compute stream)
    bool copy_queued = false;    // ev_copy_* belong to a copy queued since creation
    bool upload_pending = false; // an upload is queued and not yet unpacked
    bool unpack_queued = false;  // ev_wait_* and ev_unpacked are valid
};

} // namespace

struct lbm_gpu_level {
    int device = 0;
    uint64_t n_patches = 0;
    uint32_t n_wall = 0;
    void* f[2] = {nullptr, nullptr};
    int src = 0; // f[src] is F_src, f[1 - src] is F_dst
    double* m = nullptr;
    uint8_t* flags = nullptr;
    lbm::nbr_t* nbr = nullptr;
    double* wall_u = nullptr;
    uint32_t* range_flags = nullptr; // one word: the range record of the integer phases
    uint8_t* interior = nullptr;     // [P]: lbm::patch_interior() of every patch
    bool interior_valid = false;     // false after an upload of flags or nbr
    int kernels = LBM_KERNELS_SPECIALISED;
    double* nu_t = nullptr;          // [P][64], LBM_KERNELS_SGS_PASS only
    uint64_t* wall_mask = nullptr;   // [P] wall-node bits of phase (b), or null (lbm_wall.h)
    int32_t* origin = nullptr;       // [P][3] patch origins of the body force, or null
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    int layout = LBM_LAYOUT_PATCH_BLOCK;
    std::vector<PatchList> lists;
    std::vector<Link> links;
    cudaEvent_t marks[LBM_GPU_MARKS] = {};
    bool mark_set[LBM_GPU_MARKS] = {};
};

namespace {

constexpr size_t F_BYTES_PER_PATCH = lbm::F_PER_PATCH * 8;
constexpr size_t M_BYTES_PER_PATCH = lbm::M_PER_PATCH * 8;
constexpr size_t FLAG_BYTES_PER_PATCH = lbm::PATCH_CELLS;
constexpr size_t NBR_BYTES_PER_PATCH = lbm::NBR * sizeof(lbm::nbr_t);
constexpr size_t WALL_BYTES_PER_ROW = 3 * sizeof(double);

// Which patches of a launch a thread group serves: all, only those the interior mask marks,
// or only the others. The test is per patch, so all threads of a patch take one branch.
constexpr int PICK_ALL = 0;
constexpr int PICK_INTERIOR = 1;
constexpr int PICK_OTHER = 2;

__device__ __forceinline__ bool picked(const uint8_t* mask, lbm::patch_t p, int pick) {
    return pick == PICK_ALL || (mask[p] != 0) == (pick == PICK_INTERIOR);
}

// The patch of thread group i of a launch: list[i], or begin + i without a list. A launch
// covers at most LAUNCH_PATCHES patches, so i is 32-bit; patch numbers are 64-bit.
__device__ __forceinline__ lbm::patch_t patch_of(const uint64_t* list, uint64_t begin,
                                                 uint32_t i) {
    return (lbm::patch_t)(list ? list[i] : begin + i);
}

// Phase (a). TPP threads serve one patch: thread t of a patch handles cells t, t + TPP, ...
// The patches are list[0..count), or [begin, begin + count) without a list.
template <class S, int TPP>
__global__ void macro_kernel(lbm::LevelView lv, S st, lbm::Params prm, const uint64_t* list,
                             uint64_t begin, uint32_t count) {
    const uint32_t i = blockIdx.x * (blockDim.x / TPP) + threadIdx.x / TPP;
    if (i >= count) return;
    const lbm::patch_t p = patch_of(list, begin, i);
    for (uint32_t c = threadIdx.x % TPP; c < (uint32_t)lbm::PATCH_CELLS; c += TPP) {
        lbm::macro_cell(lv, st, prm, p, c);
    }
}

// Phase (b) in the copy CELLS, GRAD (variant.h) on the patches `pick` selects, same thread
// mapping.
template <class S, int TPP, int CELLS, int GRAD>
__global__ void collide_push_kernel(lbm::LevelView lv, S st, lbm::Params prm, const uint64_t* list,
                                    uint64_t begin, uint32_t count, const uint8_t* mask,
                                    int pick) {
    const uint32_t i = blockIdx.x * (blockDim.x / TPP) + threadIdx.x / TPP;
    if (i >= count) return;
    const lbm::patch_t p = patch_of(list, begin, i);
    if (!picked(mask, p, pick)) return;
    for (uint32_t c = threadIdx.x % TPP; c < (uint32_t)lbm::PATCH_CELLS; c += TPP) {
        lbm::collide_push_cell_v<CELLS, GRAD>(lv, st, prm, p, c);
    }
}

// Patches per block of the subgrid pass, a thread per cell.
constexpr uint32_t SGS_PATCHES_PER_BLOCK = 4;

// The subgrid pass (LBM_KERNELS_SGS_PASS): nu_t of every fluid cell of the patches.
__global__ void sgs_kernel(lbm::LevelView lv, lbm::Params prm, const uint64_t* list,
                           uint64_t begin, uint32_t count) {
    const uint32_t i = blockIdx.x * SGS_PATCHES_PER_BLOCK + threadIdx.x / lbm::PATCH_CELLS;
    if (i >= count) return;
    lbm::sgs_cell(lv, prm, patch_of(list, begin, i), threadIdx.x % lbm::PATCH_CELLS);
}

// The integer phases (LBM_STORAGE_INT64), same thread mapping. The range bits of a cell
// that has any are OR-ed into *range_flags; atomicOr loses none of concurrent writers.
template <int CHECK, int TPP>
__global__ void int_macro_kernel(lbm::ik::View v, lbm_int_consts k, const uint64_t* list,
                                 uint64_t begin, uint32_t count, uint32_t* range_flags) {
    const uint32_t i = blockIdx.x * (blockDim.x / TPP) + threadIdx.x / TPP;
    if (i >= count) return;
    const lbm::patch_t p = patch_of(list, begin, i);
    uint32_t flags = 0;
    for (uint32_t c = threadIdx.x % TPP; c < (uint32_t)lbm::PATCH_CELLS; c += TPP) {
        flags |= lbm::ik::macro_cell<CHECK>(v, k, p, c);
    }
    if (flags) atomicOr(range_flags, flags);
}

// Register cap of the integer phase (b): at most 256 threads per block (every layout) and
// at least two such blocks per SM, so at most 128 registers per thread. Left to itself
// nvcc gives the copies with WALE or the range checks 130 to 142 registers: 3 warps per
// scheduler instead of 4, and with code of ~150 KB the warps then stall on instruction
// fetch ("no instruction"), worst when all patches run the same copy
// (docs/reports/kernel_bench.md section 10). Register allocation does not change results.
constexpr int INT_COLLIDE_MAX_THREADS = 256;
constexpr int INT_COLLIDE_MIN_BLOCKS = 2;

template <int CHECK, int TPP, int CELLS, int GRAD>
__global__ void __launch_bounds__(INT_COLLIDE_MAX_THREADS, INT_COLLIDE_MIN_BLOCKS)
    int_collide_push_kernel(lbm::ik::View v, lbm_int_consts k, const uint64_t* list,
                                        uint64_t begin, uint32_t count, uint32_t* range_flags,
                                        const uint8_t* mask, int pick) {
    const uint32_t i = blockIdx.x * (blockDim.x / TPP) + threadIdx.x / TPP;
    if (i >= count) return;
    const lbm::patch_t p = patch_of(list, begin, i);
    if (!picked(mask, p, pick)) return;
    uint32_t flags = 0;
    for (uint32_t c = threadIdx.x % TPP; c < (uint32_t)lbm::PATCH_CELLS; c += TPP) {
        flags |= lbm::ik::collide_push_cell_v<CHECK, CELLS, GRAD>(v, k, p, c);
    }
    if (flags) atomicOr(range_flags, flags);
}

// The integer phase (b) of the interior patches with shared memory (LBM_KERNELS_SHARED,
// shared_int.cuh): PPB patches per block, 64 threads each, a thread per cell. A thread group
// whose patch is not interior only takes part in the barrier.
template <int CHECK, int GRAD, int PPB>
__global__ void __launch_bounds__(INT_COLLIDE_MAX_THREADS, INT_COLLIDE_MIN_BLOCKS)
    int_collide_push_shared_kernel(lbm::ik::View v, lbm_int_consts k, const uint64_t* list,
                                   uint64_t begin, uint32_t count, uint32_t* range_flags,
                                   const uint8_t* mask) {
    __shared__ lbm::ik::PatchShared sh[PPB];
    const uint32_t grp = threadIdx.x / lbm::PATCH_CELLS;
    const uint32_t c = threadIdx.x % lbm::PATCH_CELLS;
    const uint32_t i = blockIdx.x * PPB + grp;
    const lbm::patch_t p = i < count ? patch_of(list, begin, i) : 0;
    const bool active = i < count && mask[p] != 0;
    if (PPB == 1 && !active) return; // the whole block leaves
    const uint32_t flags = lbm::ik::collide_push_shared<CHECK, GRAD>(v, k, p, c, active, sh[grp]);
    if (flags) atomicOr(range_flags, flags);
}

__global__ void int_sgs_kernel(lbm::ik::View v, lbm_int_consts k, const uint64_t* list,
                               uint64_t begin, uint32_t count) {
    const uint32_t i = blockIdx.x * SGS_PATCHES_PER_BLOCK + threadIdx.x / lbm::PATCH_CELLS;
    if (i >= count) return;
    lbm::ik::sgs_cell(v, k, patch_of(list, begin, i), threadIdx.x % lbm::PATCH_CELLS);
}

// The interior test of patches [first, first + n) (variant.h), a thread per patch.
__global__ void interior_kernel(const uint8_t* flags, const lbm::nbr_t* nbr, uint64_t first,
                                uint32_t n, uint8_t* out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const lbm::patch_t p = (lbm::patch_t)(first + i);
    out[p] = lbm::patch_interior(flags, nbr, p) ? 1 : 0;
}

// Pack and unpack of 8-byte elements through an index list. The bits are copied as they
// are, whatever the element holds (fp64 of M, fp64 or int64 slots of F).
__global__ void gather_kernel(const uint64_t* src, const uint64_t* index, uint64_t* out,
                              uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = src[index[i]];
}

__global__ void scatter_kernel(uint64_t* dst, const uint64_t* index, const uint64_t* in,
                               uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[index[i]] = in[i];
}

constexpr uint32_t COPY_BLOCK = 256;

// The most patches one launch covers. Longer ranges and lists run as consecutive launches on
// the level's stream, so the thread index of a launch stays 32-bit and its block count below
// the grid limit (2^31 - 1). Every launch of a phase computes each patch on its own (a patch
// writes its own M, or pushes into slots no other patch writes, and reads only its own nu_t),
// so the split changes no result.
constexpr uint64_t LAUNCH_PATCHES = 1ull << 28;

// Calls part(list part or nullptr, first patch of the part, patches in it) for consecutive
// parts of at most LAUNCH_PATCHES patches of list[0..count), or of [begin, begin + count).
template <class F>
void in_parts(const uint64_t* list, uint64_t begin, uint64_t count, F&& part) {
    for (uint64_t done = 0; done < count; done += LAUNCH_PATCHES) {
        const uint64_t left = count - done;
        const uint32_t n = (uint32_t)(left < LAUNCH_PATCHES ? left : LAUNCH_PATCHES);
        part(list ? list + done : nullptr, begin + done, n);
    }
}

struct Layout {
    uint32_t threads_per_patch;
    uint32_t patches_per_block;
};

bool layout_of(int layout, Layout& out) {
    switch (layout) {
    case LBM_LAYOUT_PATCH_BLOCK:
        out = Layout{64, 1};
        return true;
    case LBM_LAYOUT_4PATCH_BLOCK:
        out = Layout{64, 4};
        return true;
    case LBM_LAYOUT_WARP_PATCH:
        out = Layout{32, 1};
        return true;
    case LBM_LAYOUT_4WARP_BLOCK:
        out = Layout{32, 4};
        return true;
    default:
        return false;
    }
}

// Blocks and threads of a launch over `count` patches.
struct Grid {
    uint32_t blocks;
    uint32_t threads;
};

Grid grid_of(const Layout& lay, uint32_t count) {
    return Grid{(count + lay.patches_per_block - 1) / lay.patches_per_block,
                lay.threads_per_patch * lay.patches_per_block};
}

Grid sgs_grid(uint32_t count) {
    return Grid{(count + SGS_PATCHES_PER_BLOCK - 1) / SGS_PATCHES_PER_BLOCK,
                SGS_PATCHES_PER_BLOCK * lbm::PATCH_CELLS};
}

int use_level(const lbm_gpu_level* lv, const char* who) {
    if (!lv) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: level is null", who);
    cudaError_t e = cudaSetDevice(lv->device);
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

lbm::LevelView view_of(const lbm_gpu_level* lv) {
    return lbm::LevelView{lv->f[lv->src], lv->f[1 - lv->src], lv->m,         lv->flags,
                          lv->nbr,        lv->wall_u,         lv->nu_t,      lv->wall_mask,
                          lv->origin};
}

lbm::ik::View int_view_of(const lbm_gpu_level* lv) {
    return lbm::ik::View{static_cast<const int64_t*>(lv->f[lv->src]),
                         static_cast<int64_t*>(lv->f[1 - lv->src]),
                         reinterpret_cast<int64_t*>(lv->m),
                         lv->flags,
                         lv->nbr,
                         lv->wall_u,
                         lv->nu_t,
                         // ==================== wall nodes: begin (docs/spec/wall_kernel.md W3)
                         lv->wall_mask,
                         // ==================== wall nodes: end
                         lv->origin};
}

enum class Phase { Macro, CollidePush };

// Queues the interior test if flags or nbr changed since it last ran.
int ensure_interior(lbm_gpu_level* lv, const char* who) {
    if (lv->interior_valid) return LBM_OK;
    const uint32_t threads = 128;
    in_parts(nullptr, 0, lv->n_patches, [&](const uint64_t*, uint64_t first, uint32_t n) {
        interior_kernel<<<(n + threads - 1) / threads, threads, 0, lv->stream>>>(
            lv->flags, lv->nbr, first, n, lv->interior);
    });
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    lv->interior_valid = true;
    return LBM_OK;
}

// Allocates the buffer of the subgrid pass on first use.
int ensure_nu_t(lbm_gpu_level* lv, const char* who) {
    if (lv->nu_t) return LBM_OK;
    const size_t bytes = (size_t)lv->n_patches * lbm::PATCH_CELLS * sizeof(double);
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&lv->nu_t), bytes);
    if (e != cudaSuccess) {
        lv->nu_t = nullptr;
        return lbm::cuda_fail(e, who);
    }
    return LBM_OK;
}

// Whether phase (b) runs the specialised copies: they exist for the layouts with a patch
// per 64 threads, fp64 slots or integers with checks up to LBM_CHECK_RANGE.
bool specialised(const lbm_gpu_level* lv, const Layout& lay, const lbm_params* params) {
    if (lv->kernels == LBM_KERNELS_GENERIC || lay.threads_per_patch != 64) return false;
    if (params->storage == LBM_STORAGE_INT64) return params->int_consts->check != LBM_CHECK_FULL;
    return params->storage == LBM_STORAGE_FP64;
}

// ------------------------------------------------------------------------- fp64 phases

template <class S>
void launch_fp_macro(const lbm_gpu_level* lv, const S& st, const lbm::Params& prm,
                     const uint64_t* list, uint64_t begin, uint32_t count, const Layout& lay) {
    const Grid g = grid_of(lay, count);
    if (lay.threads_per_patch == 64) {
        macro_kernel<S, 64><<<g.blocks, g.threads, 0, lv->stream>>>(view_of(lv), st, prm, list,
                                                                     begin, count);
    } else {
        macro_kernel<S, 32><<<g.blocks, g.threads, 0, lv->stream>>>(view_of(lv), st, prm, list,
                                                                     begin, count);
    }
}

template <class S>
void launch_fp_generic(const lbm_gpu_level* lv, const S& st, const lbm::Params& prm,
                       const uint64_t* list, uint64_t begin, uint32_t count, const Layout& lay) {
    const Grid g = grid_of(lay, count);
    if (lay.threads_per_patch == 64) {
        collide_push_kernel<S, 64, lbm::CELLS_ANY, lbm::GRAD_RUNTIME>
            <<<g.blocks, g.threads, 0, lv->stream>>>(view_of(lv), st, prm, list, begin, count,
                                                     nullptr, PICK_ALL);
    } else {
        collide_push_kernel<S, 32, lbm::CELLS_ANY, lbm::GRAD_RUNTIME>
            <<<g.blocks, g.threads, 0, lv->stream>>>(view_of(lv), st, prm, list, begin, count,
                                                     nullptr, PICK_ALL);
    }
}

// The interior copy on the interior patches, then the other copy on the rest.
template <int GRAD>
void launch_fp_split(const lbm_gpu_level* lv, const lbm::Params& prm, const uint64_t* list,
                     uint64_t begin, uint32_t count, const Layout& lay) {
    const Grid g = grid_of(lay, count);
    const lbm::StorageFp64 st;
    collide_push_kernel<lbm::StorageFp64, 64, lbm::CELLS_INTERIOR, GRAD>
        <<<g.blocks, g.threads, 0, lv->stream>>>(view_of(lv), st, prm, list, begin, count,
                                                 lv->interior, PICK_INTERIOR);
    collide_push_kernel<lbm::StorageFp64, 64, lbm::CELLS_ANY, GRAD>
        <<<g.blocks, g.threads, 0, lv->stream>>>(view_of(lv), st, prm, list, begin, count,
                                                 lv->interior, PICK_OTHER);
}

int run_fp(lbm_gpu_level* lv, Phase phase, const lbm_params* params, const lbm::Params& prm,
           const uint64_t* list, uint64_t begin, uint32_t count, const Layout& lay,
           const char* who) {
    if (phase == Phase::Macro) {
        if (params->storage == LBM_STORAGE_FX64) {
            launch_fp_macro(lv, lbm::StorageFx64(params->frac), prm, list, begin, count, lay);
        } else {
            launch_fp_macro(lv, lbm::StorageFp64(), prm, list, begin, count, lay);
        }
        return LBM_OK;
    }
    if (!specialised(lv, lay, params)) {
        if (params->storage == LBM_STORAGE_FX64) {
            launch_fp_generic(lv, lbm::StorageFx64(params->frac), prm, list, begin, count, lay);
        } else {
            launch_fp_generic(lv, lbm::StorageFp64(), prm, list, begin, count, lay);
        }
        return LBM_OK;
    }
    if (int rc = ensure_interior(lv, who)) return rc;
    const bool has_grad = prm.use_grad != 0;
    const bool wale = has_grad && prm.c_wale > 0.0;
    const bool stored = wale && lv->kernels == LBM_KERNELS_SGS_PASS;
    if (stored) {
        if (int rc = ensure_nu_t(lv, who)) return rc;
        const Grid g = sgs_grid(count);
        sgs_kernel<<<g.blocks, g.threads, 0, lv->stream>>>(view_of(lv), prm, list, begin, count);
    }
    switch (lbm::grad_variant(has_grad, wale, stored)) {
    case lbm::GRAD_NONE:
        launch_fp_split<lbm::GRAD_NONE>(lv, prm, list, begin, count, lay);
        break;
    case lbm::GRAD_PLAIN:
        launch_fp_split<lbm::GRAD_PLAIN>(lv, prm, list, begin, count, lay);
        break;
    case lbm::GRAD_WALE:
        launch_fp_split<lbm::GRAD_WALE>(lv, prm, list, begin, count, lay);
        break;
    default:
        launch_fp_split<lbm::GRAD_WALE_STORED>(lv, prm, list, begin, count, lay);
        break;
    }
    return LBM_OK;
}

// ---------------------------------------------------------------------- integer phases

template <int CHECK>
void launch_int_macro(const lbm_gpu_level* lv, const lbm_int_consts& k, const uint64_t* list,
                      uint64_t begin, uint32_t count, const Layout& lay) {
    const Grid g = grid_of(lay, count);
    if (lay.threads_per_patch == 64) {
        int_macro_kernel<CHECK, 64><<<g.blocks, g.threads, 0, lv->stream>>>(
            int_view_of(lv), k, list, begin, count, lv->range_flags);
    } else {
        int_macro_kernel<CHECK, 32><<<g.blocks, g.threads, 0, lv->stream>>>(
            int_view_of(lv), k, list, begin, count, lv->range_flags);
    }
}

template <int CHECK, int GRAD>
void launch_int_split(const lbm_gpu_level* lv, const lbm_int_consts& k, const uint64_t* list,
                      uint64_t begin, uint32_t count, const Layout& lay) {
    const Grid g = grid_of(lay, count);
    bool shared = false;
    if constexpr (GRAD != lbm::GRAD_WALE_STORED) {
        if (lv->kernels == LBM_KERNELS_SHARED) {
            shared = true;
            if (lay.patches_per_block == 1) {
                int_collide_push_shared_kernel<CHECK, GRAD, 1>
                    <<<g.blocks, g.threads, 0, lv->stream>>>(int_view_of(lv), k, list, begin,
                                                             count, lv->range_flags, lv->interior);
            } else {
                int_collide_push_shared_kernel<CHECK, GRAD, 4>
                    <<<g.blocks, g.threads, 0, lv->stream>>>(int_view_of(lv), k, list, begin,
                                                             count, lv->range_flags, lv->interior);
            }
        }
    }
    if (!shared) {
        int_collide_push_kernel<CHECK, 64, lbm::CELLS_INTERIOR, GRAD>
            <<<g.blocks, g.threads, 0, lv->stream>>>(int_view_of(lv), k, list, begin, count,
                                                     lv->range_flags, lv->interior, PICK_INTERIOR);
    }
    int_collide_push_kernel<CHECK, 64, lbm::CELLS_ANY, GRAD>
        <<<g.blocks, g.threads, 0, lv->stream>>>(int_view_of(lv), k, list, begin, count,
                                                 lv->range_flags, lv->interior, PICK_OTHER);
}

// Phase (b) in integers. `special`: specialised() holds, the interior mask is current and
// the subgrid buffer exists when the run needs it.
template <int CHECK>
void launch_int_collide(const lbm_gpu_level* lv, const lbm_int_consts& k, const uint64_t* list,
                        uint64_t begin, uint32_t count, const Layout& lay, bool special) {
    if constexpr (CHECK != LBM_CHECK_FULL) {
        if (special) {
            const bool has_grad = k.use_grad != 0;
            const bool wale = has_grad && k.wale != 0;
            const bool stored = wale && lv->kernels == LBM_KERNELS_SGS_PASS;
            if (stored) {
                const Grid g = sgs_grid(count);
                int_sgs_kernel<<<g.blocks, g.threads, 0, lv->stream>>>(int_view_of(lv), k, list,
                                                                        begin, count);
            }
            switch (lbm::grad_variant(has_grad, wale, stored)) {
            case lbm::GRAD_NONE:
                launch_int_split<CHECK, lbm::GRAD_NONE>(lv, k, list, begin, count, lay);
                break;
            case lbm::GRAD_PLAIN:
                launch_int_split<CHECK, lbm::GRAD_PLAIN>(lv, k, list, begin, count, lay);
                break;
            case lbm::GRAD_WALE:
                launch_int_split<CHECK, lbm::GRAD_WALE>(lv, k, list, begin, count, lay);
                break;
            default:
                launch_int_split<CHECK, lbm::GRAD_WALE_STORED>(lv, k, list, begin, count, lay);
                break;
            }
            return;
        }
    }
    const Grid g = grid_of(lay, count);
    if (lay.threads_per_patch == 64) {
        int_collide_push_kernel<CHECK, 64, lbm::CELLS_ANY, lbm::GRAD_RUNTIME>
            <<<g.blocks, g.threads, 0, lv->stream>>>(int_view_of(lv), k, list, begin, count,
                                                     lv->range_flags, nullptr, PICK_ALL);
    } else {
        int_collide_push_kernel<CHECK, 32, lbm::CELLS_ANY, lbm::GRAD_RUNTIME>
            <<<g.blocks, g.threads, 0, lv->stream>>>(int_view_of(lv), k, list, begin, count,
                                                     lv->range_flags, nullptr, PICK_ALL);
    }
}

int run_int(lbm_gpu_level* lv, Phase phase, const lbm_params* params, const uint64_t* list,
            uint64_t begin, uint32_t count, const Layout& lay, const char* who) {
    const lbm_int_consts& k = *params->int_consts;
    if (phase == Phase::Macro) {
        switch (k.check) {
        case LBM_CHECK_NONE:
            launch_int_macro<LBM_CHECK_NONE>(lv, k, list, begin, count, lay);
            break;
        case LBM_CHECK_RANGE:
            launch_int_macro<LBM_CHECK_RANGE>(lv, k, list, begin, count, lay);
            break;
        default:
            launch_int_macro<LBM_CHECK_FULL>(lv, k, list, begin, count, lay);
            break;
        }
        return LBM_OK;
    }
    const bool special = specialised(lv, lay, params);
    if (special) {
        if (int rc = ensure_interior(lv, who)) return rc;
        if (lv->kernels == LBM_KERNELS_SGS_PASS && k.wale && k.use_grad) {
            if (int rc = ensure_nu_t(lv, who)) return rc;
        }
    }
    switch (k.check) {
    case LBM_CHECK_NONE:
        launch_int_collide<LBM_CHECK_NONE>(lv, k, list, begin, count, lay, special);
        break;
    case LBM_CHECK_RANGE:
        launch_int_collide<LBM_CHECK_RANGE>(lv, k, list, begin, count, lay, special);
        break;
    default:
        launch_int_collide<LBM_CHECK_FULL>(lv, k, list, begin, count, lay, special);
        break;
    }
    return LBM_OK;
}

// Runs a phase on [begin, begin + count), or on list[0..count) when `list` is given, in
// parts of at most LAUNCH_PATCHES patches.
int run_any(lbm_gpu_level* lv, Phase phase, const lbm_params* params, const lbm::Params& prm,
            const uint64_t* list, uint64_t begin, uint64_t count, const char* who) {
    Layout lay;
    if (!layout_of(lv->layout, lay)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: unknown layout %d", who, lv->layout);
    }
    if (count == 0) return LBM_OK;
    int rc = LBM_OK;
    in_parts(list, begin, count, [&](const uint64_t* l, uint64_t b, uint32_t n) {
        if (rc) return;
        rc = params->storage == LBM_STORAGE_INT64
                 ? run_int(lv, phase, params, l, b, n, lay, who)
                 : run_fp(lv, phase, params, prm, l, b, n, lay, who);
    });
    if (rc) return rc;
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

int run_phase(lbm_gpu_level* lv, Phase phase, const lbm_params* params, uint64_t begin,
              uint64_t end, const char* who) {
    if (int rc = use_level(lv, who)) return rc;
    lbm::Params prm;
    if (int rc = lbm::params_from_c(params, prm, who)) return rc;
    if (int rc = lbm::check_origin(params, lv->origin, who)) return rc;
    if (begin > end || end > lv->n_patches) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: patch range [%llu, %llu) outside 0..%llu",
                              who, (unsigned long long)begin, (unsigned long long)end,
                              (unsigned long long)lv->n_patches);
    }
    return run_any(lv, phase, params, prm, nullptr, begin, end - begin, who);
}

PatchList* list_of(lbm_gpu_level* lv, int32_t id, const char* who) {
    if (id < 0 || (size_t)id >= lv->lists.size() || !lv->lists[id].live) {
        lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %d is not a patch list of this level", who, id);
        return nullptr;
    }
    return &lv->lists[id];
}

int run_phase_list(lbm_gpu_level* lv, Phase phase, const lbm_params* params, int32_t id,
                   const char* who) {
    if (int rc = use_level(lv, who)) return rc;
    lbm::Params prm;
    if (int rc = lbm::params_from_c(params, prm, who)) return rc;
    if (int rc = lbm::check_origin(params, lv->origin, who)) return rc;
    const PatchList* list = list_of(lv, id, who);
    if (!list) return LBM_ERR_INVALID_ARG;
    return run_any(lv, phase, params, prm, list->dev, 0, list->count, who);
}

Link* link_of(lbm_gpu_level* lv, int32_t id, const char* who) {
    if (id < 0 || (size_t)id >= lv->links.size() || !lv->links[id].live) {
        lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %d is not a link of this level", who, id);
        return nullptr;
    }
    return &lv->links[id];
}

// The device buffer a link packs from or unpacks into.
uint64_t* link_target(const lbm_gpu_level* lv, const Link* ln, int32_t buffer, const char* who) {
    if (!ln->is_f && buffer == LBM_BUF_M) return reinterpret_cast<uint64_t*>(lv->m);
    if (ln->is_f && buffer == LBM_BUF_F_SRC) return static_cast<uint64_t*>(lv->f[lv->src]);
    if (ln->is_f && buffer == LBM_BUF_F_DST) return static_cast<uint64_t*>(lv->f[1 - lv->src]);
    lbm::set_error(LBM_ERR_INVALID_ARG, "%s: buffer %d does not fit a link over %s", who, buffer,
                   ln->is_f ? "F" : "M");
    return nullptr;
}

// Frees what a link holds after waiting for its copies. Returns the first CUDA error.
cudaError_t release_link(Link& ln) {
    cudaError_t first = cudaSuccess;
    auto note = [&first](cudaError_t e) {
        if (e != cudaSuccess && first == cudaSuccess) first = e;
    };
    if (ln.stream) note(cudaStreamSynchronize(ln.stream));
    if (ln.index) note(cudaFree(ln.index));
    if (ln.stage) note(cudaFree(ln.stage));
    if (ln.host) note(cudaFreeHost(ln.host));
    for (cudaEvent_t ev : {ln.ev_packed, ln.ev_copy_begin, ln.ev_copy_end, ln.ev_wait_begin,
                           ln.ev_wait_end, ln.ev_unpacked}) {
        if (ev) note(cudaEventDestroy(ev));
    }
    if (ln.stream) note(cudaStreamDestroy(ln.stream));
    ln = Link();
    return first;
}

// Device address and size of `count` patches (rows) of one buffer starting at `first`.
int locate(const lbm_gpu_level* lv, int32_t buffer, uint64_t first, uint64_t count, void** ptr,
           size_t* bytes, const char* who) {
    char* base = nullptr;
    size_t per = 0;
    uint64_t limit = lv->n_patches;
    switch (buffer) {
    case LBM_BUF_F_SRC:
        base = static_cast<char*>(lv->f[lv->src]);
        per = F_BYTES_PER_PATCH;
        break;
    case LBM_BUF_F_DST:
        base = static_cast<char*>(lv->f[1 - lv->src]);
        per = F_BYTES_PER_PATCH;
        break;
    case LBM_BUF_M:
        base = reinterpret_cast<char*>(lv->m);
        per = M_BYTES_PER_PATCH;
        break;
    case LBM_BUF_FLAGS:
        base = reinterpret_cast<char*>(lv->flags);
        per = FLAG_BYTES_PER_PATCH;
        break;
    case LBM_BUF_NBR:
        base = reinterpret_cast<char*>(lv->nbr);
        per = NBR_BYTES_PER_PATCH;
        break;
    case LBM_BUF_WALL:
        base = reinterpret_cast<char*>(lv->wall_u);
        per = WALL_BYTES_PER_ROW;
        limit = lv->n_wall;
        break;
    default:
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: unknown buffer %d", who, buffer);
    }
    if (first > limit || count > limit - first) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: range [%llu, %llu + %llu) outside 0..%llu",
                              who, (unsigned long long)first, (unsigned long long)first,
                              (unsigned long long)count, (unsigned long long)limit);
    }
    *ptr = base + (size_t)first * per;
    *bytes = (size_t)count * per;
    return LBM_OK;
}

// Frees whatever the level holds. Returns the first CUDA error met, after freeing the rest.
cudaError_t release(lbm_gpu_level* lv) {
    cudaError_t first = cudaSuccess;
    auto note = [&first](cudaError_t e) {
        if (e != cudaSuccess && first == cudaSuccess) first = e;
    };
    if (lv->stream) note(cudaStreamSynchronize(lv->stream));
    for (Link& ln : lv->links) {
        if (ln.live) note(release_link(ln));
    }
    for (PatchList& pl : lv->lists) {
        if (pl.live && pl.dev) note(cudaFree(pl.dev));
    }
    for (cudaEvent_t ev : lv->marks) {
        if (ev) note(cudaEventDestroy(ev));
    }
    if (lv->f[0]) note(cudaFree(lv->f[0]));
    if (lv->f[1]) note(cudaFree(lv->f[1]));
    if (lv->m) note(cudaFree(lv->m));
    if (lv->flags) note(cudaFree(lv->flags));
    if (lv->nbr) note(cudaFree(lv->nbr));
    if (lv->wall_u) note(cudaFree(lv->wall_u));
    if (lv->range_flags) note(cudaFree(lv->range_flags));
    if (lv->interior) note(cudaFree(lv->interior));
    if (lv->nu_t) note(cudaFree(lv->nu_t));
    if (lv->wall_mask) note(cudaFree(lv->wall_mask));
    if (lv->origin) note(cudaFree(lv->origin));
    if (lv->ev_start) note(cudaEventDestroy(lv->ev_start));
    if (lv->ev_stop) note(cudaEventDestroy(lv->ev_stop));
    if (lv->stream) note(cudaStreamDestroy(lv->stream));
    delete lv;
    return first;
}

} // namespace

extern "C" int32_t lbm_gpu_level_create(int32_t device, uint64_t n_patches, uint32_t n_wall,
                                        lbm_gpu_level** out_level) {
    const char* who = "lbm_gpu_level_create";
    if (!out_level) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: out_level is null", who);
    *out_level = nullptr;
    if (n_patches == 0) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: n_patches is 0", who);
    if (n_wall > 254) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: n_wall = %u exceeds 254", who, n_wall);
    }
    int count = 0;
    LBM_CUDA_CHECK(cudaGetDeviceCount(&count));
    if (device < 0 || device >= count) {
        return lbm::set_error(LBM_ERR_NO_DEVICE, "%s: device %d not found (%d available)", who,
                              device, count);
    }
    LBM_CUDA_CHECK(cudaSetDevice(device));

    lbm_gpu_level* lv = new (std::nothrow) lbm_gpu_level();
    if (!lv) return lbm::set_error(LBM_ERR_OUT_OF_MEMORY, "%s: host allocation failed", who);
    lv->device = device;
    lv->n_patches = n_patches;
    lv->n_wall = n_wall;

    const size_t f_bytes = (size_t)n_patches * F_BYTES_PER_PATCH;
    const size_t m_bytes = (size_t)n_patches * M_BYTES_PER_PATCH;
    const size_t flag_bytes = (size_t)n_patches * FLAG_BYTES_PER_PATCH;
    const size_t nbr_bytes = (size_t)n_patches * NBR_BYTES_PER_PATCH;
    // one row at least, so the pointer is valid even without walls
    const size_t wall_bytes = (size_t)(n_wall > 0 ? n_wall : 1) * WALL_BYTES_PER_ROW;

    cudaError_t e = cudaStreamCreate(&lv->stream);
    if (e == cudaSuccess) e = cudaEventCreate(&lv->ev_start);
    if (e == cudaSuccess) e = cudaEventCreate(&lv->ev_stop);
    for (cudaEvent_t& ev : lv->marks) {
        if (e == cudaSuccess) e = cudaEventCreate(&ev);
    }
    if (e == cudaSuccess) e = cudaMalloc(&lv->f[0], f_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&lv->f[1], f_bytes);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&lv->m), m_bytes);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&lv->flags), flag_bytes);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&lv->nbr), nbr_bytes);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&lv->wall_u), wall_bytes);
    if (e == cudaSuccess) {
        e = cudaMalloc(reinterpret_cast<void**>(&lv->range_flags), sizeof(uint32_t));
    }
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&lv->interior), n_patches);
    if (e == cudaSuccess) e = cudaMemsetAsync(lv->interior, 0, n_patches, lv->stream);
    if (e == cudaSuccess) {
        e = cudaMemsetAsync(lv->range_flags, 0, sizeof(uint32_t), lv->stream);
    }
    if (e == cudaSuccess) e = cudaMemsetAsync(lv->f[0], 0, f_bytes, lv->stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(lv->f[1], 0, f_bytes, lv->stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(lv->m, 0, m_bytes, lv->stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(lv->flags, 0, flag_bytes, lv->stream);
    // 0xFF bytes make every neighbour entry -1 until the table is uploaded
    if (e == cudaSuccess) e = cudaMemsetAsync(lv->nbr, 0xFF, nbr_bytes, lv->stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(lv->wall_u, 0, wall_bytes, lv->stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(lv->stream);
    if (e != cudaSuccess) {
        const int rc = lbm::cuda_fail(e, who);
        release(lv); // the first error is the one reported
        return rc;
    }
    *out_level = lv;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_level_destroy(lbm_gpu_level* level) {
    if (!level) return LBM_OK;
    cudaError_t e = cudaSetDevice(level->device);
    const cudaError_t r = release(level);
    if (e == cudaSuccess) e = r;
    if (e != cudaSuccess) return lbm::cuda_fail(e, "lbm_gpu_level_destroy");
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_level_bytes(const lbm_gpu_level* level, uint64_t* out_bytes) {
    if (!level || !out_bytes) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_level_bytes: null argument");
    }
    const uint64_t p = level->n_patches;
    *out_bytes = p * (2 * F_BYTES_PER_PATCH + M_BYTES_PER_PATCH + FLAG_BYTES_PER_PATCH +
                      NBR_BYTES_PER_PATCH + 1) +
                 (uint64_t)(level->n_wall > 0 ? level->n_wall : 1) * WALL_BYTES_PER_ROW +
                 sizeof(uint32_t) +
                 (level->nu_t ? p * lbm::PATCH_CELLS * sizeof(double) : 0) +
                 (level->wall_mask ? p * sizeof(uint64_t) : 0);
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_level_set_kernels(lbm_gpu_level* level, int32_t kernels) {
    const char* who = "lbm_gpu_level_set_kernels";
    if (int rc = use_level(level, who)) return rc;
    if (kernels != LBM_KERNELS_SPECIALISED && kernels != LBM_KERNELS_GENERIC &&
        kernels != LBM_KERNELS_SGS_PASS && kernels != LBM_KERNELS_SHARED) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: unknown kernels %d", who, kernels);
    }
    if (kernels != LBM_KERNELS_SGS_PASS && level->nu_t) {
        LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
        LBM_CUDA_CHECK(cudaFree(level->nu_t));
        level->nu_t = nullptr;
    }
    level->kernels = kernels;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_interior_mask(lbm_gpu_level* level, uint8_t* out) {
    const char* who = "lbm_gpu_interior_mask";
    if (int rc = use_level(level, who)) return rc;
    if (!out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: out is null", who);
    if (int rc = ensure_interior(level, who)) return rc;
    LBM_CUDA_CHECK(cudaMemcpyAsync(out, level->interior, level->n_patches, cudaMemcpyDeviceToHost,
                                   level->stream));
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_range_flags(lbm_gpu_level* level, uint32_t* out_flags) {
    const char* who = "lbm_gpu_range_flags";
    if (int rc = use_level(level, who)) return rc;
    if (!out_flags) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    LBM_CUDA_CHECK(cudaMemcpyAsync(out_flags, level->range_flags, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, level->stream));
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_range_flags_clear(lbm_gpu_level* level) {
    if (int rc = use_level(level, "lbm_gpu_range_flags_clear")) return rc;
    LBM_CUDA_CHECK(cudaMemsetAsync(level->range_flags, 0, sizeof(uint32_t), level->stream));
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_level_set_layout(lbm_gpu_level* level, int32_t layout) {
    if (!level) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_level_set_layout: level is null");
    Layout lay;
    if (!layout_of(layout, lay)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_level_set_layout: unknown layout %d",
                              layout);
    }
    level->layout = layout;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_upload(lbm_gpu_level* level, int32_t buffer, uint64_t first,
                                  uint64_t count, const void* host, int32_t blocking) {
    const char* who = "lbm_gpu_upload";
    if (int rc = use_level(level, who)) return rc;
    void* dst = nullptr;
    size_t bytes = 0;
    if (int rc = locate(level, buffer, first, count, &dst, &bytes, who)) return rc;
    if (bytes == 0) return LBM_OK;
    if (!host) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: host is null", who);
    LBM_CUDA_CHECK(cudaMemcpyAsync(dst, host, bytes, cudaMemcpyHostToDevice, level->stream));
    // the interior test depends on these two; it runs again before the next phase (b)
    if (buffer == LBM_BUF_FLAGS || buffer == LBM_BUF_NBR) level->interior_valid = false;
    if (blocking) LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_download(lbm_gpu_level* level, int32_t buffer, uint64_t first,
                                    uint64_t count, void* host, int32_t blocking) {
    const char* who = "lbm_gpu_download";
    if (int rc = use_level(level, who)) return rc;
    void* src = nullptr;
    size_t bytes = 0;
    if (int rc = locate(level, buffer, first, count, &src, &bytes, who)) return rc;
    if (bytes == 0) return LBM_OK;
    if (!host) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: host is null", who);
    LBM_CUDA_CHECK(cudaMemcpyAsync(host, src, bytes, cudaMemcpyDeviceToHost, level->stream));
    if (blocking) LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_macro(lbm_gpu_level* level, const lbm_params* params,
                                 uint64_t patch_begin, uint64_t patch_end) {
    return run_phase(level, Phase::Macro, params, patch_begin, patch_end, "lbm_gpu_macro");
}

extern "C" int32_t lbm_gpu_collide_push(lbm_gpu_level* level, const lbm_params* params,
                                        uint64_t patch_begin, uint64_t patch_end) {
    return run_phase(level, Phase::CollidePush, params, patch_begin, patch_end,
                     "lbm_gpu_collide_push");
}

extern "C" int32_t lbm_gpu_swap(lbm_gpu_level* level) {
    if (!level) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_swap: level is null");
    level->src = 1 - level->src;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_sync(lbm_gpu_level* level) {
    if (int rc = use_level(level, "lbm_gpu_sync")) return rc;
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_timer_start(lbm_gpu_level* level) {
    if (int rc = use_level(level, "lbm_gpu_timer_start")) return rc;
    LBM_CUDA_CHECK(cudaEventRecord(level->ev_start, level->stream));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_timer_stop(lbm_gpu_level* level, double* out_seconds) {
    if (int rc = use_level(level, "lbm_gpu_timer_stop")) return rc;
    if (!out_seconds) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_timer_stop: null argument");
    LBM_CUDA_CHECK(cudaEventRecord(level->ev_stop, level->stream));
    LBM_CUDA_CHECK(cudaEventSynchronize(level->ev_stop));
    float ms = 0.0f;
    LBM_CUDA_CHECK(cudaEventElapsedTime(&ms, level->ev_start, level->ev_stop));
    *out_seconds = (double)ms * 1e-3;
    return LBM_OK;
}

// ------------------------------------------------------------------------- patch lists

extern "C" int32_t lbm_gpu_patch_list_create(lbm_gpu_level* level, const uint64_t* patches,
                                             uint64_t count, int32_t* out_list) {
    const char* who = "lbm_gpu_patch_list_create";
    if (int rc = use_level(level, who)) return rc;
    if (!out_list || (count > 0 && !patches)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    *out_list = -1;
    for (uint64_t i = 0; i < count; ++i) {
        if (patches[i] >= level->n_patches) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: entry %llu is patch %llu, outside 0..%llu",
                                  who, (unsigned long long)i, (unsigned long long)patches[i],
                                  (unsigned long long)level->n_patches);
        }
    }
    PatchList pl;
    pl.live = true;
    pl.count = count;
    // one element at least, so the pointer is valid for an empty list
    const size_t bytes = (size_t)(count > 0 ? count : 1) * sizeof(uint64_t);
    LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&pl.dev), bytes));
    if (count > 0) {
        const cudaError_t e = cudaMemcpy(pl.dev, patches, bytes, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            cudaFree(pl.dev);
            return lbm::cuda_fail(e, who);
        }
    }
    size_t id = 0;
    while (id < level->lists.size() && level->lists[id].live) ++id;
    if (id == level->lists.size()) {
        level->lists.push_back(pl);
    } else {
        level->lists[id] = pl;
    }
    *out_list = (int32_t)id;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_patch_list_destroy(lbm_gpu_level* level, int32_t list) {
    const char* who = "lbm_gpu_patch_list_destroy";
    if (int rc = use_level(level, who)) return rc;
    PatchList* pl = list_of(level, list, who);
    if (!pl) return LBM_ERR_INVALID_ARG;
    // a queued kernel may still read the list
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    const cudaError_t e = cudaFree(pl->dev);
    *pl = PatchList();
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_macro_list(lbm_gpu_level* level, const lbm_params* params,
                                      int32_t list) {
    return run_phase_list(level, Phase::Macro, params, list, "lbm_gpu_macro_list");
}

extern "C" int32_t lbm_gpu_collide_push_list(lbm_gpu_level* level, const lbm_params* params,
                                             int32_t list) {
    return run_phase_list(level, Phase::CollidePush, params, list, "lbm_gpu_collide_push_list");
}

// ----------------------------------------------------------------------- exchange links

extern "C" int32_t lbm_gpu_link_create(lbm_gpu_level* level, int32_t dir, int32_t buffer,
                                       const uint64_t* index, uint64_t count,
                                       int32_t* out_link) {
    const char* who = "lbm_gpu_link_create";
    if (int rc = use_level(level, who)) return rc;
    if (!out_link || (count > 0 && !index)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    *out_link = -1;
    if (dir != LBM_LINK_SEND && dir != LBM_LINK_RECV) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: unknown direction %d", who, dir);
    }
    const bool is_f = buffer == LBM_BUF_F_SRC || buffer == LBM_BUF_F_DST;
    if (!is_f && buffer != LBM_BUF_M) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a link is over M or F, not buffer %d",
                              who, buffer);
    }
    const uint64_t limit =
        (uint64_t)level->n_patches * (is_f ? lbm::F_PER_PATCH : lbm::M_PER_PATCH);
    for (uint64_t i = 0; i < count; ++i) {
        if (index[i] >= limit) {
            return lbm::set_error(LBM_ERR_INVALID_ARG,
                                  "%s: entry %llu is element %llu, outside 0..%llu", who,
                                  (unsigned long long)i, (unsigned long long)index[i],
                                  (unsigned long long)limit);
        }
    }
    Link ln;
    ln.live = true;
    ln.dir = dir;
    ln.is_f = is_f;
    ln.count = count;
    // one element at least, so every pointer is valid for an empty link
    const size_t bytes = (size_t)(count > 0 ? count : 1) * sizeof(uint64_t);
    cudaError_t e = cudaStreamCreate(&ln.stream);
    for (cudaEvent_t* ev : {&ln.ev_packed, &ln.ev_copy_begin, &ln.ev_copy_end, &ln.ev_wait_begin,
                            &ln.ev_wait_end, &ln.ev_unpacked}) {
        if (e == cudaSuccess) e = cudaEventCreate(ev);
    }
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&ln.index), bytes);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&ln.stage), bytes);
    if (e == cudaSuccess) {
        e = cudaHostAlloc(reinterpret_cast<void**>(&ln.host), bytes, cudaHostAllocDefault);
    }
    if (e == cudaSuccess) e = cudaMemset(ln.stage, 0, bytes);
    if (e == cudaSuccess && count > 0) {
        e = cudaMemcpy(ln.index, index, bytes, cudaMemcpyHostToDevice);
    }
    if (e != cudaSuccess) {
        const int rc = lbm::cuda_fail(e, who);
        release_link(ln);
        return rc;
    }
    std::memset(ln.host, 0, bytes);
    size_t id = 0;
    while (id < level->links.size() && level->links[id].live) ++id;
    if (id == level->links.size()) {
        level->links.push_back(ln);
    } else {
        level->links[id] = ln;
    }
    *out_link = (int32_t)id;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_link_destroy(lbm_gpu_level* level, int32_t link) {
    const char* who = "lbm_gpu_link_destroy";
    if (int rc = use_level(level, who)) return rc;
    Link* ln = link_of(level, link, who);
    if (!ln) return LBM_ERR_INVALID_ARG;
    // a queued gather or scatter may still use the link's device buffers
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    const cudaError_t e = release_link(*ln);
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_link_host(lbm_gpu_level* level, int32_t link, void** out_host,
                                     uint64_t* out_count) {
    const char* who = "lbm_gpu_link_host";
    if (!level || !out_host || !out_count) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    const Link* ln = link_of(level, link, who);
    if (!ln) return LBM_ERR_INVALID_ARG;
    *out_host = ln->host;
    *out_count = ln->count;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_link_send(lbm_gpu_level* level, int32_t link, int32_t buffer) {
    const char* who = "lbm_gpu_link_send";
    if (int rc = use_level(level, who)) return rc;
    Link* ln = link_of(level, link, who);
    if (!ln) return LBM_ERR_INVALID_ARG;
    if (ln->dir != LBM_LINK_SEND) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: link %d receives", who, link);
    }
    const uint64_t* src = link_target(level, ln, buffer, who);
    if (!src) return LBM_ERR_INVALID_ARG;
    // the staging buffer must not change under a copy that is still running
    if (ln->copy_queued) LBM_CUDA_CHECK(cudaStreamWaitEvent(level->stream, ln->ev_copy_end, 0));
    if (ln->count > 0) {
        const uint32_t blocks = (uint32_t)((ln->count + COPY_BLOCK - 1) / COPY_BLOCK);
        gather_kernel<<<blocks, COPY_BLOCK, 0, level->stream>>>(src, ln->index, ln->stage,
                                                                 ln->count);
        LBM_CUDA_CHECK(cudaGetLastError());
    }
    LBM_CUDA_CHECK(cudaEventRecord(ln->ev_packed, level->stream));
    LBM_CUDA_CHECK(cudaStreamWaitEvent(ln->stream, ln->ev_packed, 0));
    LBM_CUDA_CHECK(cudaEventRecord(ln->ev_copy_begin, ln->stream));
    if (ln->count > 0) {
        LBM_CUDA_CHECK(cudaMemcpyAsync(ln->host, ln->stage, (size_t)ln->count * sizeof(uint64_t),
                                       cudaMemcpyDeviceToHost, ln->stream));
    }
    LBM_CUDA_CHECK(cudaEventRecord(ln->ev_copy_end, ln->stream));
    ln->copy_queued = true;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_link_upload(lbm_gpu_level* level, int32_t link) {
    const char* who = "lbm_gpu_link_upload";
    if (int rc = use_level(level, who)) return rc;
    Link* ln = link_of(level, link, who);
    if (!ln) return LBM_ERR_INVALID_ARG;
    if (ln->dir != LBM_LINK_RECV) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: link %d sends", who, link);
    }
    if (ln->upload_pending) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the previous upload of link %d has not been unpacked", who,
                              link);
    }
    // the staging buffer must not change under a scatter that is still running
    if (ln->unpack_queued) LBM_CUDA_CHECK(cudaStreamWaitEvent(ln->stream, ln->ev_unpacked, 0));
    LBM_CUDA_CHECK(cudaEventRecord(ln->ev_copy_begin, ln->stream));
    if (ln->count > 0) {
        LBM_CUDA_CHECK(cudaMemcpyAsync(ln->stage, ln->host, (size_t)ln->count * sizeof(uint64_t),
                                       cudaMemcpyHostToDevice, ln->stream));
    }
    LBM_CUDA_CHECK(cudaEventRecord(ln->ev_copy_end, ln->stream));
    ln->copy_queued = true;
    ln->upload_pending = true;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_link_unpack(lbm_gpu_level* level, int32_t link, int32_t buffer) {
    const char* who = "lbm_gpu_link_unpack";
    if (int rc = use_level(level, who)) return rc;
    Link* ln = link_of(level, link, who);
    if (!ln) return LBM_ERR_INVALID_ARG;
    if (ln->dir != LBM_LINK_RECV) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: link %d sends", who, link);
    }
    if (!ln->upload_pending) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: link %d has no upload to unpack", who,
                              link);
    }
    uint64_t* dst = link_target(level, ln, buffer, who);
    if (!dst) return LBM_ERR_INVALID_ARG;
    LBM_CUDA_CHECK(cudaEventRecord(ln->ev_wait_begin, level->stream));
    LBM_CUDA_CHECK(cudaStreamWaitEvent(level->stream, ln->ev_copy_end, 0));
    LBM_CUDA_CHECK(cudaEventRecord(ln->ev_wait_end, level->stream));
    if (ln->count > 0) {
        const uint32_t blocks = (uint32_t)((ln->count + COPY_BLOCK - 1) / COPY_BLOCK);
        scatter_kernel<<<blocks, COPY_BLOCK, 0, level->stream>>>(dst, ln->index, ln->stage,
                                                                  ln->count);
        LBM_CUDA_CHECK(cudaGetLastError());
    }
    LBM_CUDA_CHECK(cudaEventRecord(ln->ev_unpacked, level->stream));
    ln->upload_pending = false;
    ln->unpack_queued = true;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_link_ready(lbm_gpu_level* level, int32_t link, int32_t* out_ready) {
    const char* who = "lbm_gpu_link_ready";
    if (int rc = use_level(level, who)) return rc;
    if (!out_ready) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    const Link* ln = link_of(level, link, who);
    if (!ln) return LBM_ERR_INVALID_ARG;
    *out_ready = 1;
    if (!ln->copy_queued) return LBM_OK;
    const cudaError_t e = cudaEventQuery(ln->ev_copy_end);
    if (e == cudaErrorNotReady) {
        *out_ready = 0;
        return LBM_OK;
    }
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_link_wait(lbm_gpu_level* level, int32_t link) {
    const char* who = "lbm_gpu_link_wait";
    if (int rc = use_level(level, who)) return rc;
    const Link* ln = link_of(level, link, who);
    if (!ln) return LBM_ERR_INVALID_ARG;
    if (ln->copy_queued) LBM_CUDA_CHECK(cudaEventSynchronize(ln->ev_copy_end));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_link_times(lbm_gpu_level* level, int32_t link,
                                      double* out_copy_seconds,
                                      double* out_stream_wait_seconds) {
    const char* who = "lbm_gpu_link_times";
    if (int rc = use_level(level, who)) return rc;
    if (!out_copy_seconds || !out_stream_wait_seconds) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    const Link* ln = link_of(level, link, who);
    if (!ln) return LBM_ERR_INVALID_ARG;
    *out_copy_seconds = 0.0;
    *out_stream_wait_seconds = 0.0;
    float ms = 0.0f;
    if (ln->copy_queued) {
        LBM_CUDA_CHECK(cudaEventSynchronize(ln->ev_copy_end));
        LBM_CUDA_CHECK(cudaEventElapsedTime(&ms, ln->ev_copy_begin, ln->ev_copy_end));
        *out_copy_seconds = (double)ms * 1e-3;
    }
    if (ln->unpack_queued) {
        LBM_CUDA_CHECK(cudaEventSynchronize(ln->ev_wait_end));
        LBM_CUDA_CHECK(cudaEventElapsedTime(&ms, ln->ev_wait_begin, ln->ev_wait_end));
        *out_stream_wait_seconds = (double)ms * 1e-3;
    }
    return LBM_OK;
}

// ------------------------------------------------------------------------------- marks

extern "C" int32_t lbm_gpu_mark(lbm_gpu_level* level, int32_t mark) {
    const char* who = "lbm_gpu_mark";
    if (int rc = use_level(level, who)) return rc;
    if (mark < 0 || mark >= LBM_GPU_MARKS) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: mark %d outside 0..%d", who, mark,
                              (int)LBM_GPU_MARKS);
    }
    LBM_CUDA_CHECK(cudaEventRecord(level->marks[mark], level->stream));
    level->mark_set[mark] = true;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_mark_elapsed(lbm_gpu_level* level, int32_t from, int32_t to,
                                        double* out_seconds) {
    const char* who = "lbm_gpu_mark_elapsed";
    if (int rc = use_level(level, who)) return rc;
    if (!out_seconds) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    for (int32_t m : {from, to}) {
        if (m < 0 || m >= LBM_GPU_MARKS || !level->mark_set[m]) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: mark %d has not been set", who, m);
        }
    }
    LBM_CUDA_CHECK(cudaEventSynchronize(level->marks[from]));
    LBM_CUDA_CHECK(cudaEventSynchronize(level->marks[to]));
    float ms = 0.0f;
    LBM_CUDA_CHECK(cudaEventElapsedTime(&ms, level->marks[from], level->marks[to]));
    *out_seconds = (double)ms * 1e-3;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_flush(lbm_gpu_level* level) {
    const char* who = "lbm_gpu_flush";
    if (int rc = use_level(level, who)) return rc;
    cudaError_t e = cudaStreamQuery(level->stream);
    if (e != cudaSuccess && e != cudaErrorNotReady) return lbm::cuda_fail(e, who);
    for (const Link& ln : level->links) {
        if (!ln.live) continue;
        e = cudaStreamQuery(ln.stream);
        if (e != cudaSuccess && e != cudaErrorNotReady) return lbm::cuda_fail(e, who);
    }
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_alloc_pinned(int32_t device, uint64_t bytes, void** out_ptr) {
    if (!out_ptr) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_alloc_pinned: null argument");
    *out_ptr = nullptr;
    if (bytes == 0) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_alloc_pinned: 0 bytes");
    LBM_CUDA_CHECK(cudaSetDevice(device));
    void* p = nullptr;
    LBM_CUDA_CHECK(cudaHostAlloc(&p, (size_t)bytes, cudaHostAllocDefault));
    *out_ptr = p;
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_free_pinned(void* ptr) {
    if (!ptr) return LBM_OK;
    LBM_CUDA_CHECK(cudaFreeHost(ptr));
    return LBM_OK;
}

extern "C" int32_t lbm_gpu_fmad_enabled(int32_t* out_enabled) {
    if (!out_enabled) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_fmad_enabled: null argument");
#if defined(LBM_GPU_FMAD) && LBM_GPU_FMAD
    *out_enabled = 1;
#else
    *out_enabled = 0;
#endif
    return LBM_OK;
}

// ==================== GPU level view: begin (boundary passes, level coupling)
extern "C" int32_t lbm_gpu_level_get_view(lbm_gpu_level* level, lbm_gpu_level_view* out_view) {
    if (!level || !out_view) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_gpu_level_get_view: null argument");
    }
    lbm_gpu_level_view v{};
    v.f_src = level->f[level->src];
    v.f_dst = level->f[1 - level->src];
    v.m = level->m;
    v.flags = level->flags;
    v.nbr = level->nbr;
    v.wall_u = level->wall_u;
    v.range_flags = level->range_flags;
    v.stream = (void*)level->stream;
    v.n_patches = level->n_patches;
    v.n_wall = level->n_wall;
    v.device = level->device;
    v.reserved = 0;
    v.origin = level->origin;
    *out_view = v;
    return LBM_OK;
}
// ==================== GPU level view: end

// ==================== body force: begin (docs/spec/force.md 2.4)
extern "C" int32_t lbm_gpu_level_set_origin(lbm_gpu_level* level, const int32_t* host_origin) {
    const char* who = "lbm_gpu_level_set_origin";
    if (int rc = use_level(level, who)) return rc;
    if (!host_origin) {
        if (level->origin) {
            LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
            LBM_CUDA_CHECK(cudaFree(level->origin));
            level->origin = nullptr;
        }
        return LBM_OK;
    }
    const size_t bytes = (size_t)level->n_patches * 3 * sizeof(int32_t);
    if (!level->origin) {
        LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&level->origin), bytes));
    }
    LBM_CUDA_CHECK(cudaMemcpyAsync(level->origin, host_origin, bytes, cudaMemcpyHostToDevice,
                                   level->stream));
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}
// ==================== body force: end

// ==================== wall nodes: begin (docs/spec/wall_kernel.md W2)
extern "C" int32_t lbm_gpu_level_set_wall_mask(lbm_gpu_level* level, const uint64_t* host_mask) {
    const char* who = "lbm_gpu_level_set_wall_mask";
    if (int rc = use_level(level, who)) return rc;
    if (!host_mask) {
        if (level->wall_mask) {
            LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
            LBM_CUDA_CHECK(cudaFree(level->wall_mask));
            level->wall_mask = nullptr;
        }
        return LBM_OK;
    }
    const size_t bytes = (size_t)level->n_patches * sizeof(uint64_t);
    if (!level->wall_mask) {
        LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&level->wall_mask), bytes));
    }
    LBM_CUDA_CHECK(cudaMemcpyAsync(level->wall_mask, host_mask, bytes, cudaMemcpyHostToDevice,
                                   level->stream));
    LBM_CUDA_CHECK(cudaStreamSynchronize(level->stream));
    return LBM_OK;
}
// ==================== wall nodes: end
