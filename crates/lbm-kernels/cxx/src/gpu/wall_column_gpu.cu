// GPU entry points of the wall columns (lbm_wall.h, docs/spec/wall_column.md). Everything
// numerical is in lbm/wall_column.h, shared with wall_column_cpu.cpp; this file owns the arrays on
// the device and queues the loops of a step on the stream of the level.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <vector>

#include "cuda_util.h"
#include "lbm/wall_column_level.h"

namespace wcol = lbm::columns;

namespace {

constexpr uint32_t BLOCK = 128;

uint32_t blocks(int64_t n) { return (uint32_t)((n + BLOCK - 1) / BLOCK); }

// A range of the loop that gives the cells their values: sites, their shares, and the cells
// under them in `chunk_cell`.
struct Chunk {
    int64_t site0, site1;
    uint32_t share0, share1;
    uint64_t cell0, cell1;
};

} // namespace

struct lbm_wall_columns_gpu {
    int32_t device = 0;
    wcol::View v; // device pointers
    std::vector<void*> owned;
    std::vector<Chunk> chunks;
    uint32_t* chunk_cell = nullptr;
    double* scratch = nullptr;
    int64_t site_chunk = 0;
    char *stage_dev[2] = {nullptr, nullptr}, *stage_host[2] = {nullptr, nullptr};
    cudaEvent_t stage_done[2] = {nullptr, nullptr};
};

namespace {

template <class T> int dev_alloc(lbm_wall_columns_gpu& c, T** p, size_t len) {
    *p = nullptr;
    if (len == 0) return LBM_OK;
    LBM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), len * sizeof(T)));
    c.owned.push_back((void*)*p);
    LBM_CUDA_CHECK(cudaMemset(*p, 0, len * sizeof(T)));
    return LBM_OK;
}

struct Upload {
    lbm_wall_columns_gpu& c;
    const lbm_wall_columns_table& from;
    template <class T> int operator()(const T* lbm_wall_columns_table::*f, size_t n) const {
        c.v.t.*f = nullptr;
        if (!(from.*f)) return LBM_OK;
        T* p = nullptr;
        if (int rc = dev_alloc(c, &p, n)) return rc;
        if (n) LBM_CUDA_CHECK(cudaMemcpy(p, from.*f, n * sizeof(T), cudaMemcpyHostToDevice));
        c.v.t.*f = p;
        return LBM_OK;
    }
};

void free_columns(lbm_wall_columns_gpu* c) {
    for (void* p : c->owned) cudaFree(p);
    for (int k = 0; k < 2; ++k) {
        cudaFreeHost(c->stage_host[k]);
        if (c->stage_done[k]) cudaEventDestroy(c->stage_done[k]);
    }
    delete c;
}

// The sites in pieces whose shares fit into the scratch beside their lines, and the cells that
// each piece gives something.
int make_chunks(lbm_wall_columns_gpu& c, const lbm_wall_columns_table& t, const char* who) {
    const int64_t room =
        (wcol::scratch_len(t) - wcol::give_lines(t) * (int64_t)t.n_rows * c.site_chunk) /
        wcol::GOT;
    std::vector<uint32_t> cells;
    std::vector<uint32_t> last((size_t)t.n_under, wcol::NONE);
    for (int64_t s = 0; s < t.n_sites;) {
        const uint32_t share0 = t.share_start[s];
        const uint64_t cell0 = cells.size();
        const uint32_t id = (uint32_t)c.chunks.size();
        int64_t e = s;
        while (e < t.n_sites && e - s < c.site_chunk && t.share_start[e + 1] - share0 <= room) {
            if (!t.ring || t.ring[e] <= wcol::RING_GIVE) {
                for (uint32_t i = t.share_start[e]; i < t.share_start[e + 1]; ++i) {
                    const uint32_t k = t.share_cell[i];
                    if (last[k] == id || t.entry_start[k] == t.entry_start[k + 1]) continue;
                    last[k] = id;
                    cells.push_back(k);
                }
            }
            ++e;
        }
        if (e == s) {
            return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: site %lld has too many cells", who,
                                  (long long)s);
        }
        std::sort(cells.begin() + (ptrdiff_t)cell0, cells.end());
        c.chunks.push_back({s, e, share0, t.share_start[e], cell0, cells.size()});
        s = e;
    }
    if (int rc = dev_alloc(c, &c.chunk_cell, cells.size())) return rc;
    if (!cells.empty()) {
        LBM_CUDA_CHECK(cudaMemcpy(c.chunk_cell, cells.data(), cells.size() * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice));
    }
    return LBM_OK;
}

int create(lbm_wall_columns_gpu& c, const lbm_wall_columns_table& t, const char* who) {
    LBM_CUDA_CHECK(cudaSetDevice(c.device));
    c.v.t = t;
    if (int rc = wcol::each_array(t, Upload{c, t})) return rc;
    const size_t s = (size_t)t.n_sites, k = (size_t)t.n_rows;
    wcol::View& v = c.v;
    v.site = 1;
    v.air_site = 1;
    v.line = t.n_sites;
    if (int rc = dev_alloc(c, &v.values, wcol::VALUES * (size_t)t.n_cells)) return rc;
    const size_t lines = (size_t)wcol::state_lines(t);
    if (int rc = dev_alloc(c, &v.rows, lines * k * s)) return rc;
    if (int rc = dev_alloc(c, &v.change, lines * k * s)) return rc;
    if (int rc = dev_alloc(c, &v.air, 2 * k * s)) return rc;
    if (int rc = dev_alloc(c, &v.mu_w, s)) return rc;
    if (int rc = dev_alloc(c, &v.back, wcol::BACK * (size_t)t.n_under)) return rc;
    if (int rc = dev_alloc(c, &v.left, 3 * s)) return rc;
    if (int rc = dev_alloc(c, &v.stress, 4 * (size_t)t.n_walls)) return rc;
    c.site_chunk = wcol::site_chunk(t);
    if (int rc = dev_alloc(c, &c.scratch, (size_t)wcol::scratch_len(t))) return rc;
    if (int rc = make_chunks(c, t, who)) return rc;
    for (int i = 0; i < 2; ++i) {
        if (int rc = dev_alloc(c, &c.stage_dev[i], wcol::STAGE)) return rc;
        LBM_CUDA_CHECK(cudaMallocHost((void**)&c.stage_host[i], wcol::STAGE));
        LBM_CUDA_CHECK(cudaEventCreate(&c.stage_done[i]));
    }
    return LBM_OK;
}

__global__ void start_kernel(wcol::View c) {
    const int64_t s = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (s < c.t.n_sites) wcol::start_site(c, s);
}
__global__ void air_kernel(wcol::View c) {
    const int64_t s = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (s < c.t.n_sites) wcol::air_site(c, s);
}
// Part P of the step of the columns [first, first + n).
enum Part { EXCHANGE, MOMENTUM, VELOCITY, CHANGE };
// Columns of a block of the momentum part, and the rows with EXTRA that its memory holds.
constexpr uint32_t MOMENTUM_BLOCK = 64;
constexpr int MOMENTUM_ROWS = 64;
template <int P>
__global__ void solve_kernel(wcol::View c, int64_t first, int64_t n, double* scratch,
                             int64_t step) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, s = first + i;
    if (i >= n || !wcol::within(c, s, wcol::RING_SOLVE)) return;
    const int64_t k = c.t.n_rows;
    double* part = scratch + wcol::part_line(c.t) * k * step + (k + wcol::EXTRA) * i;
    const wcol::Scratch x{scratch + i, k * step, step, part};
    if constexpr (P == EXCHANGE) wcol::exchange_rows(c, s, x);
    if constexpr (P == MOMENTUM) {
        // every weight of a cell is added to its row: in the memory of the block, where a row is
        // read back at once
        __shared__ double rows[MOMENTUM_BLOCK][MOMENTUM_ROWS];
        const int len = (int)k + wcol::EXTRA;
        wcol::Scratch y = x;
        if (len <= MOMENTUM_ROWS) y.part = rows[threadIdx.x];
        wcol::momentum(c, s, y);
        if (len <= MOMENTUM_ROWS) {
            for (int j = 0; j < len; ++j) part[j] = y.part[j];
        }
        wcol::wall_viscosity(c, s);
    }
    if constexpr (P == VELOCITY) wcol::velocity_site(c, s, x);
    if constexpr (P == CHANGE) wcol::change_site(c, s, x);
}
__global__ void add_kernel(wcol::View c) {
    const int64_t s = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (s < c.t.n_sites && wcol::within(c, s, wcol::RING_SOLVE)) wcol::rows_site(c, s);
}
__global__ void stress_kernel(wcol::View c) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < c.t.n_walls) wcol::stress_wall(c, i);
}
wcol::Scratch __device__ give_scratch(const wcol::View& c, double* scratch, int64_t i) {
    const int lines = wcol::give_lines(c.t);
    return {scratch + i * lines * c.t.n_rows, 1, lines, nullptr};
}
__global__ void lines_kernel(wcol::View c, int64_t first, int64_t n, double* scratch) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, s = first + i;
    if (i >= n || !wcol::within(c, s, wcol::RING_GIVE)) return;
    wcol::give_rows(c, s, give_scratch(c, scratch, i));
}
// WARP threads for each column: they read the same lines.
constexpr int WARP = 32;
__global__ void give_kernel(wcol::View c, int64_t first, int64_t n, double* scratch) {
    const int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i = t / WARP, s = first + i;
    if (i >= n || !wcol::within(c, s, wcol::RING_GIVE)) return;
    wcol::give_cells(c, s, give_scratch(c, scratch, i), (uint32_t)(t % WARP), WARP);
}
__global__ void back_kernel(wcol::View c, const uint32_t* cells, int64_t n, uint32_t begin,
                            uint32_t end) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) wcol::back_cell(c, cells[i], begin, end);
}
__global__ void left_kernel(wcol::View c) {
    const int64_t s = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (s < c.t.n_sites) wcol::left_site(c, s);
}
__global__ void even_kernel(wcol::View c) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < c.t.n_under) wcol::even_cell(c, i);
}
// `data`: the numbers of the entries, which of them, and the bytes of one.
__global__ void move_kernel(wcol::View c, int32_t what, bool set, const uint32_t* which,
                            int64_t n, char* data, size_t bytes) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) wcol::move_entry(c, what, set, which[i], data + bytes * i);
}

// Entries in pieces of at most STAGE bytes, two under way at a time: while one is copied over the
// bus the host copies the other between its staging buffer and the caller's array.
int transfer(lbm_wall_columns_gpu& c, cudaStream_t stream, int32_t what, const uint32_t* which,
             uint64_t n, char* data, bool set) {
    LBM_CUDA_CHECK(cudaSetDevice(c.device));
    const size_t bytes = wcol::entry_bytes(c.v.t, what);
    // the numbers first, what they name behind them
    const uint64_t step = wcol::STAGE / (bytes + sizeof(uint32_t));
    const uint64_t pieces = (n + step - 1) / step;
    auto len = [&](uint64_t k) { return std::min(step, n - k * step); };
    auto take = [&](uint64_t k) -> int {
        LBM_CUDA_CHECK(cudaEventSynchronize(c.stage_done[k & 1]));
        if (!set) memcpy(data + bytes * (k * step), c.stage_host[k & 1], bytes * len(k));
        return LBM_OK;
    };
    for (uint64_t k = 0; k < pieces; ++k) {
        if (k >= 2) {
            if (int rc = take(k - 2)) return rc;
        }
        const uint64_t m = len(k);
        char *host = c.stage_host[k & 1], *dev = c.stage_dev[k & 1];
        memcpy(host + bytes * step, which + k * step, m * sizeof(uint32_t));
        LBM_CUDA_CHECK(cudaMemcpyAsync(dev + bytes * step, host + bytes * step,
                                       m * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        if (set) {
            memcpy(host, data + bytes * (k * step), bytes * m);
            LBM_CUDA_CHECK(cudaMemcpyAsync(dev, host, bytes * m, cudaMemcpyHostToDevice, stream));
        }
        move_kernel<<<blocks((int64_t)m), BLOCK, 0, stream>>>(
            c.v, what, set, reinterpret_cast<const uint32_t*>(dev + bytes * step), (int64_t)m,
            dev, bytes);
        LBM_CUDA_CHECK(cudaGetLastError());
        if (!set) {
            LBM_CUDA_CHECK(cudaMemcpyAsync(host, dev, bytes * m, cudaMemcpyDeviceToHost, stream));
        }
        LBM_CUDA_CHECK(cudaEventRecord(c.stage_done[k & 1], stream));
    }
    for (uint64_t k = pieces > 2 ? pieces - 2 : 0; k < pieces; ++k) {
        if (int rc = take(k)) return rc;
    }
    return LBM_OK;
}

int step(lbm_wall_columns_gpu& c, cudaStream_t stream, bool first) {
    LBM_CUDA_CHECK(cudaSetDevice(c.device));
    const lbm_wall_columns_table& t = c.v.t;
    if (t.n_sites == 0) return LBM_OK;
    const uint32_t sites = blocks(t.n_sites), cells = blocks(t.n_under);
    if (first) start_kernel<<<sites, BLOCK, 0, stream>>>(c.v);
    air_kernel<<<sites, BLOCK, 0, stream>>>(c.v);
    for (int64_t s = 0; s < t.n_sites; s += c.site_chunk) {
        const int64_t n = std::min(c.site_chunk, t.n_sites - s);
        const uint32_t b = blocks(n);
        const int64_t step = c.site_chunk;
        solve_kernel<EXCHANGE><<<b, BLOCK, 0, stream>>>(c.v, s, n, c.scratch, step);
        solve_kernel<MOMENTUM><<<(uint32_t)((n + MOMENTUM_BLOCK - 1) / MOMENTUM_BLOCK),
                                 MOMENTUM_BLOCK, 0, stream>>>(c.v, s, n, c.scratch, step);
        for (int it = 0; it < wcol::ITERATIONS; ++it) {
            solve_kernel<VELOCITY><<<b, BLOCK, 0, stream>>>(c.v, s, n, c.scratch, step);
            solve_kernel<CHANGE><<<b, BLOCK, 0, stream>>>(c.v, s, n, c.scratch, step);
        }
    }
    add_kernel<<<sites, BLOCK, 0, stream>>>(c.v);
    if (t.n_walls > 0) stress_kernel<<<blocks(t.n_walls), BLOCK, 0, stream>>>(c.v);
    LBM_CUDA_CHECK(cudaGetLastError());
    if (first || t.n_under == 0) return LBM_OK;
    LBM_CUDA_CHECK(
        cudaMemsetAsync(c.v.back, 0, wcol::BACK * (size_t)t.n_under * sizeof(double), stream));
    for (const Chunk& k : c.chunks) {
        wcol::View v = c.v;
        v.got = c.scratch + wcol::give_lines(t) * (int64_t)t.n_rows * c.site_chunk;
        v.got_first = k.share0;
        const int64_t n = k.site1 - k.site0, m = (int64_t)(k.cell1 - k.cell0);
        lines_kernel<<<blocks(n), BLOCK, 0, stream>>>(v, k.site0, n, c.scratch);
        give_kernel<<<blocks(WARP * n), BLOCK, 0, stream>>>(v, k.site0, n, c.scratch);
        if (m > 0) {
            back_kernel<<<blocks(m), BLOCK, 0, stream>>>(v, c.chunk_cell + k.cell0, m, k.share0,
                                                         k.share1);
        }
    }
    left_kernel<<<sites, BLOCK, 0, stream>>>(c.v);
    even_kernel<<<cells, BLOCK, 0, stream>>>(c.v);
    LBM_CUDA_CHECK(cudaGetLastError());
    return LBM_OK;
}

} // namespace

extern "C" int32_t lbm_wall_columns_gpu_create(const lbm_wall_columns_table* table, int32_t device,
                                               lbm_wall_columns_gpu** out) {
    const char* who = "lbm_wall_columns_gpu_create";
    if (!out) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: out is null", who);
    *out = nullptr;
    if (int rc = wcol::check_table(table, who)) return rc;
    auto* c = new lbm_wall_columns_gpu;
    c->device = device;
    if (int rc = create(*c, *table, who)) {
        free_columns(c);
        return rc;
    }
    *out = c;
    return LBM_OK;
}

extern "C" int32_t lbm_wall_columns_gpu_destroy(lbm_wall_columns_gpu* columns) {
    if (!columns) return LBM_OK;
    LBM_CUDA_CHECK(cudaSetDevice(columns->device));
    LBM_CUDA_CHECK(cudaDeviceSynchronize());
    free_columns(columns);
    return LBM_OK;
}

extern "C" int32_t lbm_wall_columns_gpu_ports(lbm_wall_columns_gpu* columns,
                                              lbm_wall_columns_ports* out) {
    if (!columns || !out) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_wall_columns_gpu_ports: null");
    }
    const wcol::View& v = columns->v;
    *out = {v.values, v.back, v.stress, v.t.wall_node};
    return LBM_OK;
}

extern "C" int32_t lbm_wall_columns_gpu_get(lbm_wall_columns_gpu* columns, void* stream,
                                            int32_t what, const uint32_t* which, uint64_t n,
                                            void* out) {
    const char* who = "lbm_wall_columns_gpu_get";
    if (!columns) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null", who);
    if (int rc = wcol::check_transfer(columns->v.t, what, false, which, n, out, who)) return rc;
    return transfer(*columns, (cudaStream_t)stream, what, which, n, static_cast<char*>(out),
                    false);
}

extern "C" int32_t lbm_wall_columns_gpu_set(lbm_wall_columns_gpu* columns, void* stream,
                                            int32_t what, const uint32_t* which, uint64_t n,
                                            const void* data) {
    const char* who = "lbm_wall_columns_gpu_set";
    if (!columns) return lbm::set_error(LBM_ERR_INVALID_ARG, "%s: null", who);
    if (int rc = wcol::check_transfer(columns->v.t, what, true, which, n, data, who)) return rc;
    return transfer(*columns, (cudaStream_t)stream, what, which, n,
                    static_cast<char*>(const_cast<void*>(data)), true);
}

extern "C" int32_t lbm_wall_columns_gpu_step(lbm_wall_columns_gpu* columns, void* stream,
                                             int32_t first) {
    if (!columns) return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_wall_columns_gpu_step: null");
    return step(*columns, (cudaStream_t)stream, first != 0);
}
