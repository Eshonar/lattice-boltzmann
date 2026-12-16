// GPU entry points of the multi-level step on the slots of a node pool (docs/spec/amr_pool.md
// section 13). One block of 64 threads per patch, one cell each, the element functions of
// lbm/step.h (phase (a), the generic copy of phase (b)) and lbm/pool_step.h (coupling and
// refluxing). Work is queued on the tree's stream; lbm_pool_tree_gpu_step_sync waits.
// Problems and fallback cells go into a device counter (integer sums, so any order).
#include <cuda_runtime.h>

#include "cuda_util.h"
#include "lbm/params.h"
#include "lbm/pool_step.h"
#include "lbm_pool_step.h"
#include "pool_tree_gpu_internal.h"

namespace {

constexpr uint64_t kMaxBlocks = 1u << 16;
constexpr unsigned long long kBad = 1ull << 40;
constexpr int kRoleThreads = 256;

using Parts = lbm::pool_tree_gpu::Parts;

unsigned blocks_for(uint64_t n) { return (unsigned)(n < kMaxBlocks ? n : kMaxBlocks); }

__device__ __forceinline__ void add(uint64_t* counter, unsigned long long v) {
    if (v) atomicAdd(reinterpret_cast<unsigned long long*>(counter), v);
}

// Sum over the 64 threads of a block (cell counts of one patch).
__device__ __forceinline__ uint32_t block_sum(uint32_t* sh, uint32_t v) {
    const unsigned c = threadIdx.x;
    sh[c] = v;
    __syncthreads();
    for (unsigned s = lbm::PATCH_CELLS / 2; s > 0; s >>= 1) {
        if (c < s) sh[c] += sh[c + s];
        __syncthreads();
    }
    const uint32_t r = sh[0];
    __syncthreads();
    return r;
}

// A patch without a slot on this device (several devices, amr_pool.md 8.3) has none to mark.
__global__ void role_kernel(uint8_t* role, uint64_t n_slots, const uint64_t* slots,
                            uint64_t begin, uint64_t n, uint8_t value) {
    for (uint64_t e = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; e < n;
         e += (uint64_t)gridDim.x * blockDim.x) {
        const uint64_t s = slots[begin + e];
        if (s < n_slots) role[s] = value;
    }
}

template <class S>
__global__ void macro_kernel(lbm_pool_step_fields f, lbm::LevelView lv, S st, lbm::Params prm,
                             const uint64_t* slots, uint64_t begin, uint64_t n,
                             uint64_t* counter) {
    const unsigned c = threadIdx.x;
    for (uint64_t e = blockIdx.x; e < n; e += gridDim.x) {
        const uint64_t p = slots[begin + e];
        if (p >= f.n_slots) {
            if (c == 0) add(counter, kBad);
            continue;
        }
        lbm::macro_cell(lv, st, prm, (lbm::patch_t)p, c);
    }
}

template <class S>
__global__ void collide_kernel(lbm_pool_step_fields f, lbm::LevelView lv, S st, lbm::Params prm,
                               const uint64_t* slots, uint64_t begin, uint64_t n,
                               uint64_t* counter) {
    const unsigned c = threadIdx.x;
    for (uint64_t e = blockIdx.x; e < n; e += gridDim.x) {
        const uint64_t p = slots[begin + e];
        if (p >= f.n_slots) {
            if (c == 0) add(counter, kBad);
            continue;
        }
        lbm::collide_push_cell(lv, st, prm, (lbm::patch_t)p, c);
    }
}

template <class S>
__global__ void prolong_kernel(lbm_pool_step_fields f, const lbm::nbr_t* nbr, S st,
                               lbm::Params fine, lbm::Params coarse, int par,
                               const uint64_t* slots, const uint64_t* nodes, const int64_t* src,
                               uint64_t begin, uint64_t n, uint64_t* counter) {
    __shared__ uint32_t sh[lbm::PATCH_CELLS];
    const unsigned c = threadIdx.x;
    for (uint64_t e = blockIdx.x; e < n; e += gridDim.x) {
        const int64_t dst = (int64_t)slots[begin + e];
        const int64_t s = src[e];
        uint32_t fb = 0;
        const bool ok = lbm::pool::prolong_ok(f, dst, s);
        if (ok) {
            const uint8_t oct = (uint8_t)(nodes[begin + e] % lbm::pool::CHILDREN);
            fb = lbm::pool::step_prolong_cell(f, nbr, st, fine, coarse, par, dst, s, oct, c) ? 0u : 1u;
        }
        const uint32_t sum = block_sum(sh, fb);
        if (c == 0) add(counter, (unsigned long long)sum + (ok ? 0ull : kBad));
    }
}

template <class S>
__global__ void restrict_kernel(lbm_pool_step_fields f, S st, lbm::Params fine,
                                lbm::Params coarse, int fpar, int cpar, const uint64_t* slots,
                                const int64_t* children, uint64_t begin, uint64_t n,
                                uint64_t* counter) {
    const unsigned c = threadIdx.x;
    for (uint64_t e = blockIdx.x; e < n; e += gridDim.x) {
        const int64_t dst = (int64_t)slots[begin + e];
        const int64_t* kids = children + e * lbm::pool::CHILDREN;
        if (!lbm::pool::restrict_ok(f, dst, kids)) {
            if (c == 0) add(counter, kBad);
            continue;
        }
        lbm::pool::step_restrict_cell(f, st, fine, coarse, fpar, cpar, dst, kids, c);
    }
}

template <class S>
__global__ void reflux_kernel(lbm_pool_tree_view t, lbm_pool_step_fields f, const lbm::nbr_t* nbr,
                              S st, int pass, int arg, int cpar, int fpar, const uint64_t* nodes,
                              uint64_t begin, uint64_t n, double* acc, uint64_t* counter) {
    const unsigned c = threadIdx.x;
    for (uint64_t e = blockIdx.x; e < n; e += gridDim.x) {
        const lbm::pool::Interface it = lbm::pool::interface_of(t, f, nodes[begin + e]);
        if (!it.valid) {
            if (c == 0) add(counter, kBad);
            continue;
        }
        double* a = acc + e * (uint64_t)lbm::REFLUX_K * lbm::PATCH_CELLS;
        lbm::pool::step_reflux_cell(f, nbr, st, pass, arg, cpar, fpar, it, a, c);
    }
}

__global__ void copy_kernel(lbm_pool_step_fields f, int from, int to, const uint64_t* slots,
                            uint64_t begin, uint64_t n, uint64_t* counter) {
    const unsigned c = threadIdx.x;
    for (uint64_t e = blockIdx.x; e < n; e += gridDim.x) {
        const uint64_t p = slots[begin + e];
        if (p >= f.n_slots) {
            if (c == 0) add(counter, kBad);
            continue;
        }
        const uint64_t* a = static_cast<const uint64_t*>(f.f[from]) + p * lbm::F_PER_PATCH;
        uint64_t* b = static_cast<uint64_t*>(f.f[to]) + p * lbm::F_PER_PATCH;
        for (int k = 0; k < lbm::Q; ++k) b[k * lbm::PATCH_CELLS + c] = a[k * lbm::PATCH_CELLS + c];
    }
}

template <class S>
__global__ void conserve_kernel(lbm_pool_tree_view t, lbm_pool_step_fields f, S st,
                                lbm::Params fine, lbm::Params coarse, int par,
                                const uint64_t* nodes, uint64_t begin, uint64_t n,
                                uint64_t* counter) {
    const unsigned c = threadIdx.x;
    for (uint64_t e = blockIdx.x; e < n; e += gridDim.x) {
        // m depends on e only: every thread of the block takes the same branches
        const lbm::pool::MoveOf m = lbm::pool::move_of(t, nodes[begin + e], f.n_slots);
        if (!m.valid) {
            if (c == 0) add(counter, kBad);
            continue;
        }
        if (m.kind != lbm::pool::MOVE_PROLONG) continue;
        const lbm::pool::BlockFix x = lbm::pool::conserve_block(
            f.f[par], f.flags, f.origin, st, fine, coarse, m, lbm::pool::conserve_block_of(c));
        __syncthreads(); // every block mean is read before any cell changes
        lbm::pool::conserve_apply(f.f[par], f.flags, f.origin, st, fine, m, x, c);
        __syncthreads();
    }
}

// ------------------------------------------------------------------------- checks

int check_params(const lbm_params* p, lbm::Params& out, const char* who) {
    if (int rc = lbm::params_from_c(p, out, who)) return rc;
    if (p->storage == LBM_STORAGE_INT64) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: integer arithmetic is not supported by the level coupling yet",
                              who);
    }
    return LBM_OK;
}

// A force with LBM_FORCE_FIELD reads the cell centres from the slot origins.
int check_origin(const lbm_pool_step_fields* f, const lbm_params* p, const char* who) {
    if ((p->force.kind & LBM_FORCE_FIELD) != 0 && f->origin == nullptr) {
        return lbm::set_error(LBM_ERR_INVALID_ARG,
                              "%s: the force depends on the position and the fields have no slot origins",
                              who);
    }
    return LBM_OK;
}

// Several devices (13.9): the owner of every patch's slot.
// (The patch list names nodes of the tree: it is the tree's own list.)
__global__ void owner_kernel(lbm_pool_tree_view t, uint8_t* owner, uint64_t n_slots,
                             const uint64_t* nodes, const uint64_t* slots, uint64_t n) {
    for (uint64_t e = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; e < n;
         e += (uint64_t)gridDim.x * blockDim.x) {
        const uint64_t node = nodes[e];
        if (node >= t.n_nodes) continue;
        const uint64_t s = slots[e];
        if (s < n_slots) owner[s] = (uint8_t)lbm::pool::owner(t, node);
    }
}

// The pushed F_dst rows of a sender merged into F[parity], one block per row.
__global__ void merge_kernel(lbm_pool_step_fields f, const uint8_t* owner, int parity,
                             uint32_t sender, const uint64_t* slots, uint64_t n,
                             const uint64_t* rows, uint64_t* counter) {
    const unsigned c = threadIdx.x;
    for (uint64_t e = blockIdx.x; e < n; e += gridDim.x) {
        const uint64_t b = slots[e];
        if (b >= f.n_slots) {
            if (c == 0) add(counter, kBad);
            continue;
        }
        lbm::pool::merge_cell(f, f.nbr, owner, sender, parity, (size_t)b,
                              rows + e * (uint64_t)lbm::F_PER_PATCH, c);
    }
}

int check_parity(int32_t p, const char* who) {
    if (p != 0 && p != 1) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: parity %d", who, p);
    return LBM_OK;
}

// The tree's parts, the fields with the tree's neighbour table, and the list span.
int prepare(lbm_pool_tree_gpu* t, const lbm_pool_step_fields* f, int list, uint64_t begin,
            uint64_t n, uint64_t* counter, bool role, Parts& p, lbm_pool_step_fields& out,
            const char* who) {
    if (!f || !counter) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (int rc = lbm::pool_tree_gpu::parts(t, &p, who)) return rc;
    if (!f->f[0] || !f->f[1] || !f->m || !f->flags || (role && !f->slot_role)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: a field buffer is null", who);
    }
    if (f->f[0] == f->f[1]) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: F0 and F1 are the same buffer", who);
    }
    if (f->n_wall > 0 && !f->wall_u) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: wall table is null", who);
    }
    const uint64_t rows = p.table_len[LBM_POOL_TABLE_NBR] / lbm::NBR;
    if (f->n_slots > rows) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu slots of fields, %llu table rows", who,
                              (unsigned long long)f->n_slots, (unsigned long long)rows);
    }
    if (list >= 0) {
        const uint64_t len = p.v.n_nodes;
        if (begin > len || n > len - begin) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: [%llu, +%llu) outside %llu entries", who,
                                  (unsigned long long)begin, (unsigned long long)n,
                                  (unsigned long long)len);
        }
    }
    if (p.table_len[LBM_POOL_TABLE_ORIGIN] * 2 < f->n_slots * 3) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu slots of fields, origins for %llu",
                              who, (unsigned long long)f->n_slots,
                              (unsigned long long)(p.table_len[LBM_POOL_TABLE_ORIGIN] * 2 / 3));
    }
    out = *f;
    out.nbr = p.tables[LBM_POOL_TABLE_NBR];
    // the slot origins of the tree (docs/spec/force.md 2.4)
    out.origin = reinterpret_cast<const int32_t*>(p.tables[LBM_POOL_TABLE_ORIGIN]);
    return LBM_OK;
}

int launched(const char* who) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return lbm::cuda_fail(e, who);
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_pool_tree_gpu_step_roles(lbm_pool_tree_gpu* t, uint8_t* role,
                                                uint64_t n_slots, const uint64_t* ranges,
                                                uint32_t n_levels) {
    const char* who = "lbm_pool_tree_gpu_step_roles";
    Parts p{};
    if (int rc = lbm::pool_tree_gpu::parts(t, &p, who)) return rc;
    if (!role || (n_levels > 0 && !ranges)) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    LBM_CUDA_CHECK(cudaMemsetAsync(role, 0, n_slots, p.stream));
    for (uint32_t l = 0; l < n_levels; ++l) {
        const uint64_t* r = ranges + 4 * (size_t)l;
        if (r[0] > r[1] || r[1] > r[2] || r[2] > r[3] || r[3] > p.v.n_nodes) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: level %u ranges are not ordered", who, l);
        }
        const uint8_t value[3] = {LBM_POOL_SLOT_REAL, LBM_POOL_SLOT_GHOST, LBM_POOL_SLOT_COVERED};
        for (int k = 0; k < 3; ++k) {
            const uint64_t n = r[k + 1] - r[k];
            if (n == 0) continue;
            const uint64_t b = (n + kRoleThreads - 1) / kRoleThreads;
            role_kernel<<<(unsigned)(b < kMaxBlocks ? b : kMaxBlocks), kRoleThreads, 0, p.stream>>>(
                role, n_slots, p.lists[LBM_POOL_LIST_PATCH_SLOTS], r[k], n, value[k]);
        }
    }
    return launched(who);
}

extern "C" int32_t lbm_pool_tree_gpu_step_macro(lbm_pool_tree_gpu* t,
                                                const lbm_pool_step_fields* f, int32_t parity,
                                                uint64_t begin, uint64_t n,
                                                const lbm_params* params, uint64_t* counter) {
    const char* who = "lbm_pool_tree_gpu_step_macro";
    Parts p{};
    lbm_pool_step_fields g{};
    if (int rc = prepare(t, f, LBM_POOL_LIST_PATCH_SLOTS, begin, n, counter, false, p, g, who)) return rc;
    if (int rc = check_parity(parity, who)) return rc;
    lbm::Params prm{};
    if (int rc = check_params(params, prm, who)) return rc;
    if (n == 0) return LBM_OK;
    const lbm::LevelView lv = lbm::pool::step_view(g, g.nbr, parity);
    const uint64_t* slots = p.lists[LBM_POOL_LIST_PATCH_SLOTS];
    if (params->storage == LBM_STORAGE_FX64) {
        macro_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            g, lv, lbm::StorageFx64(params->frac), prm, slots, begin, n, counter);
    } else {
        macro_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            g, lv, lbm::StorageFp64{}, prm, slots, begin, n, counter);
    }
    return launched(who);
}

extern "C" int32_t lbm_pool_tree_gpu_step_collide(lbm_pool_tree_gpu* t,
                                                  const lbm_pool_step_fields* f, int32_t parity,
                                                  uint64_t begin, uint64_t n,
                                                  const lbm_params* params, uint64_t* counter) {
    const char* who = "lbm_pool_tree_gpu_step_collide";
    Parts p{};
    lbm_pool_step_fields g{};
    if (int rc = prepare(t, f, LBM_POOL_LIST_PATCH_SLOTS, begin, n, counter, false, p, g, who)) return rc;
    if (int rc = check_parity(parity, who)) return rc;
    lbm::Params prm{};
    if (int rc = check_params(params, prm, who)) return rc;
    if (n == 0) return LBM_OK;
    const lbm::LevelView lv = lbm::pool::step_view(g, g.nbr, parity);
    const uint64_t* slots = p.lists[LBM_POOL_LIST_PATCH_SLOTS];
    if (params->storage == LBM_STORAGE_FX64) {
        collide_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            g, lv, lbm::StorageFx64(params->frac), prm, slots, begin, n, counter);
    } else {
        collide_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            g, lv, lbm::StorageFp64{}, prm, slots, begin, n, counter);
    }
    return launched(who);
}

extern "C" int32_t lbm_pool_tree_gpu_step_prolong(lbm_pool_tree_gpu* t,
                                                  const lbm_pool_step_fields* f,
                                                  int32_t fine_parity, uint64_t begin, uint64_t n,
                                                  uint64_t table_begin, const lbm_params* fine,
                                                  const lbm_params* coarse, uint64_t* counter) {
    const char* who = "lbm_pool_tree_gpu_step_prolong";
    Parts p{};
    lbm_pool_step_fields g{};
    if (int rc = prepare(t, f, LBM_POOL_LIST_PATCHES, begin, n, counter, false, p, g, who)) return rc;
    if (int rc = check_parity(fine_parity, who)) return rc;
    lbm::Params prm{}, cprm{};
    if (int rc = check_params(fine, prm, who)) return rc;
    if (int rc = check_params(coarse, cprm, who)) return rc;
    if (int rc = check_origin(&g, fine, who)) return rc;
    if (int rc = check_origin(&g, coarse, who)) return rc;
    const uint64_t len = p.table_len[LBM_POOL_TABLE_GHOST];
    if (table_begin > len || n > len - table_begin) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: ghost table [%llu, +%llu) outside %llu", who,
                              (unsigned long long)table_begin, (unsigned long long)n,
                              (unsigned long long)len);
    }
    if (n == 0) return LBM_OK;
    const uint64_t* slots = p.lists[LBM_POOL_LIST_PATCH_SLOTS];
    const uint64_t* nodes = p.lists[LBM_POOL_LIST_PATCHES];
    const int64_t* src = p.tables[LBM_POOL_TABLE_GHOST] + table_begin;
    if (fine->storage == LBM_STORAGE_FX64) {
        prolong_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            g, g.nbr, lbm::StorageFx64(fine->frac), prm, cprm, fine_parity, slots, nodes, src,
            begin, n, counter);
    } else {
        prolong_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            g, g.nbr, lbm::StorageFp64{}, prm, cprm, fine_parity, slots, nodes, src, begin, n,
            counter);
    }
    return launched(who);
}

extern "C" int32_t lbm_pool_tree_gpu_step_restrict(lbm_pool_tree_gpu* t,
                                                   const lbm_pool_step_fields* f,
                                                   int32_t fine_parity, int32_t coarse_parity,
                                                   uint64_t begin, uint64_t n,
                                                   uint64_t table_begin, const lbm_params* fine,
                                                   const lbm_params* coarse, uint64_t* counter) {
    const char* who = "lbm_pool_tree_gpu_step_restrict";
    Parts p{};
    lbm_pool_step_fields g{};
    if (int rc = prepare(t, f, LBM_POOL_LIST_PATCH_SLOTS, begin, n, counter, false, p, g, who)) return rc;
    if (int rc = check_parity(fine_parity, who)) return rc;
    if (int rc = check_parity(coarse_parity, who)) return rc;
    lbm::Params fp{}, cp{};
    if (int rc = check_params(fine, fp, who)) return rc;
    if (int rc = check_params(coarse, cp, who)) return rc;
    if (int rc = check_origin(&g, fine, who)) return rc;
    if (int rc = check_origin(&g, coarse, who)) return rc;
    if (fine->storage != coarse->storage || fine->frac != coarse->frac) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the two levels store differently", who);
    }
    const uint64_t len = p.table_len[LBM_POOL_TABLE_COVERED] / lbm::pool::CHILDREN;
    if (table_begin > len || n > len - table_begin) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: covered table [%llu, +%llu) outside %llu",
                              who, (unsigned long long)table_begin, (unsigned long long)n,
                              (unsigned long long)len);
    }
    if (n == 0) return LBM_OK;
    const uint64_t* slots = p.lists[LBM_POOL_LIST_PATCH_SLOTS];
    const int64_t* kids = p.tables[LBM_POOL_TABLE_COVERED] + table_begin * lbm::pool::CHILDREN;
    if (fine->storage == LBM_STORAGE_FX64) {
        restrict_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            g, lbm::StorageFx64(fine->frac), fp, cp, fine_parity, coarse_parity, slots, kids,
            begin, n, counter);
    } else {
        restrict_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            g, lbm::StorageFp64{}, fp, cp, fine_parity, coarse_parity, slots, kids, begin, n,
            counter);
    }
    return launched(who);
}

extern "C" int32_t lbm_pool_tree_gpu_step_reflux(lbm_pool_tree_gpu* t,
                                                 const lbm_pool_step_fields* f, int32_t pass,
                                                 int32_t arg, int32_t coarse_parity,
                                                 int32_t fine_parity, uint64_t begin, uint64_t n,
                                                 double* acc, const lbm_params* params,
                                                 uint64_t* counter) {
    const char* who = "lbm_pool_tree_gpu_step_reflux";
    Parts p{};
    lbm_pool_step_fields g{};
    if (int rc = prepare(t, f, LBM_POOL_LIST_REFLUX, begin, n, counter, true, p, g, who)) return rc;
    if (int rc = check_parity(fine_parity, who)) return rc;
    if (int rc = check_parity(coarse_parity, who)) return rc;
    if (pass != LBM_POOL_REFLUX_COARSE && pass != LBM_POOL_REFLUX_FINE &&
        pass != LBM_POOL_REFLUX_APPLY) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: pass %d", who, pass);
    }
    if (pass == LBM_POOL_REFLUX_FINE && arg != 0 && arg != 1) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: sub step %d", who, arg);
    }
    if (pass == LBM_POOL_REFLUX_APPLY) arg = arg != 0 ? 1 : 0;
    lbm::Params prm{};
    if (int rc = check_params(params, prm, who)) return rc;
    if (n == 0) return LBM_OK;
    if (!acc) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: accumulators are null", who);
    const uint64_t* nodes = p.lists[LBM_POOL_LIST_REFLUX];
    if (params->storage == LBM_STORAGE_FX64) {
        reflux_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            p.v, g, g.nbr, lbm::StorageFx64(params->frac), pass, arg, coarse_parity, fine_parity,
            nodes, begin, n, acc, counter);
    } else {
        reflux_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            p.v, g, g.nbr, lbm::StorageFp64{}, pass, arg, coarse_parity, fine_parity, nodes, begin,
            n, acc, counter);
    }
    return launched(who);
}

extern "C" int32_t lbm_pool_tree_gpu_step_copy(lbm_pool_tree_gpu* t, const lbm_pool_step_fields* f,
                                               int32_t from, int32_t to, uint64_t begin,
                                               uint64_t n, uint64_t* counter) {
    const char* who = "lbm_pool_tree_gpu_step_copy";
    Parts p{};
    lbm_pool_step_fields g{};
    if (int rc = prepare(t, f, LBM_POOL_LIST_PATCH_SLOTS, begin, n, counter, false, p, g, who)) return rc;
    if (int rc = check_parity(from, who)) return rc;
    if (int rc = check_parity(to, who)) return rc;
    if (n == 0 || from == to) return LBM_OK;
    copy_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
        g, from, to, p.lists[LBM_POOL_LIST_PATCH_SLOTS], begin, n, counter);
    return launched(who);
}

extern "C" int32_t lbm_pool_tree_gpu_step_sync(lbm_pool_tree_gpu* t, uint64_t* counter,
                                               uint64_t* out_count) {
    const char* who = "lbm_pool_tree_gpu_step_sync";
    Parts p{};
    if (int rc = lbm::pool_tree_gpu::parts(t, &p, who)) return rc;
    if (counter && !out_count) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    LBM_CUDA_CHECK(cudaGetLastError());
    // the read and the clearing go behind the work at once: queued after the wait, they would
    // stand behind all that other streams (a transit buffer) have queued meanwhile, a second
    // time (docs/spec/load_queue.md Q-D14)
    if (counter) {
        LBM_CUDA_CHECK(cudaMemcpyAsync(p.host_word, counter, sizeof(uint64_t),
                                       cudaMemcpyDeviceToHost, p.stream));
        LBM_CUDA_CHECK(cudaMemsetAsync(counter, 0, sizeof(uint64_t), p.stream));
    }
    LBM_CUDA_CHECK(cudaStreamSynchronize(p.stream));
    if (counter) *out_count = *p.host_word;
    return LBM_OK;
}

extern "C" int32_t lbm_pool_tree_gpu_step_conserve(lbm_pool_tree_gpu* t,
                                                   const lbm_pool_step_fields* f,
                                                   int32_t parity, uint64_t begin, uint64_t n,
                                                   const lbm_params* fine,
                                                   const lbm_params* coarse, uint64_t* counter) {
    const char* who = "lbm_pool_tree_gpu_step_conserve";
    Parts p{};
    lbm_pool_step_fields g{};
    if (int rc = prepare(t, f, LBM_POOL_LIST_MOVES, begin, n, counter, false, p, g, who)) return rc;
    if (int rc = check_parity(parity, who)) return rc;
    lbm::Params fp{}, cp{};
    if (int rc = check_params(fine, fp, who)) return rc;
    if (int rc = check_params(coarse, cp, who)) return rc;
    if (int rc = check_origin(&g, fine, who)) return rc;
    if (int rc = check_origin(&g, coarse, who)) return rc;
    if (fine->storage != coarse->storage || fine->frac != coarse->frac) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: the two levels store differently", who);
    }
    if (n == 0) return LBM_OK;
    const uint64_t* nodes = p.lists[LBM_POOL_LIST_MOVES];
    if (fine->storage == LBM_STORAGE_FX64) {
        conserve_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            p.v, g, lbm::StorageFx64(fine->frac), fp, cp, parity, nodes, begin, n, counter);
    } else {
        conserve_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
            p.v, g, lbm::StorageFp64{}, fp, cp, parity, nodes, begin, n, counter);
    }
    return launched(who);
}

extern "C" int32_t lbm_pool_tree_gpu_step_owners(lbm_pool_tree_gpu* t, uint8_t* owner,
                                                 uint64_t n_slots, uint64_t n_patches) {
    const char* who = "lbm_pool_tree_gpu_step_owners";
    Parts p{};
    if (int rc = lbm::pool_tree_gpu::parts(t, &p, who)) return rc;
    if (!owner) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    if (n_patches > p.v.n_nodes) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: %llu patches, %llu nodes", who,
                              (unsigned long long)n_patches, (unsigned long long)p.v.n_nodes);
    }
    if (n_slots > 0) LBM_CUDA_CHECK(cudaMemsetAsync(owner, 0, n_slots, p.stream));
    if (n_patches == 0) return LBM_OK;
    const uint64_t b = (n_patches + kRoleThreads - 1) / kRoleThreads;
    owner_kernel<<<(unsigned)(b < kMaxBlocks ? b : kMaxBlocks), kRoleThreads, 0, p.stream>>>(
        p.v, owner, n_slots, p.lists[LBM_POOL_LIST_PATCHES], p.lists[LBM_POOL_LIST_PATCH_SLOTS],
        n_patches);
    return launched(who);
}

extern "C" int32_t lbm_pool_tree_gpu_step_merge(lbm_pool_tree_gpu* t,
                                                const lbm_pool_step_fields* f,
                                                const uint8_t* owner, int32_t parity,
                                                uint32_t sender, const uint64_t* slots,
                                                uint64_t n, const void* packed,
                                                uint64_t* counter) {
    const char* who = "lbm_pool_tree_gpu_step_merge";
    Parts p{};
    lbm_pool_step_fields g{};
    if (int rc = prepare(t, f, -1, 0, n, counter, false, p, g, who)) return rc;
    if (int rc = check_parity(parity, who)) return rc;
    if (n == 0) return LBM_OK;
    if (!owner || !slots || !packed) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null argument", who);
    }
    merge_kernel<<<blocks_for(n), lbm::PATCH_CELLS, 0, p.stream>>>(
        g, owner, parity, sender, slots, n, static_cast<const uint64_t*>(packed), counter);
    return launched(who);
}
