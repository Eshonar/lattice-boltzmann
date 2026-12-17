// C ABI between the Rust host and the C++ kernels.
//
// Conventions
//   * every function returns int32_t: 0 on success, a negative lbm_status otherwise;
//   * after a failure, lbm_last_error() returns a message for the calling thread;
//   * structs are plain data with fixed-width fields, mirrored by #[repr(C)] on the Rust side;
//   * `lbm_cpu_*` functions are thread-safe on disjoint ranges: the Rust side owns threading.
//
// Buffers follow docs/spec/layout.md: P patches, F is [P][27][64] 8-byte slots, M is
// [P][4][64] fp64 (int64 with LBM_STORAGE_INT64), flags is [P][64] u8, nbr is [P][27] lbm_nbr_t,
// the wall table is [n][3] fp64.
#pragma once

#include <stdint.h>

// lbm_patch_t, lbm_cell_t (64-bit index arithmetic) and lbm_nbr_t (stored neighbour tables):
// patch counts, ranges, lists and first/count arguments below are 64-bit
// (docs/spec/amr_pool.md section 3.1).
#include "lbm_index.h"
// lbm_force_step: the body force of a step (docs/spec/force.md 2.4)
#include "lbm_force.h"

#ifdef __cplusplus
extern "C" {
#endif

enum lbm_status {
    LBM_OK = 0,
    LBM_ERR_INVALID_ARG = -1,
    LBM_ERR_CUDA = -2,
    LBM_ERR_OUT_OF_MEMORY = -3,
    LBM_ERR_NO_DEVICE = -4
};

typedef struct lbm_gpu_info {
    char name[128];
    uint64_t total_bytes;
    uint64_t free_bytes;
    int32_t device_index;
    int32_t sm_major;
    int32_t sm_minor;
    int32_t multiprocessor_count;
    int32_t warp_size;
    int32_t reserved;
} lbm_gpu_info;

const char* lbm_last_error(void);

int32_t lbm_gpu_count(int32_t* out_count);
int32_t lbm_gpu_get_info(int32_t device, lbm_gpu_info* out_info);

// Self test: evaluates fx_mul(a[i], b[i], frac) and selftest_fp(x[i]) for i < n.
// The CPU and GPU versions must agree bit for bit.
int32_t lbm_cpu_selftest_eval(const int64_t* a, const int64_t* b, const double* x,
                              int64_t* out_fx, double* out_fp, uint32_t n, int32_t frac);
int32_t lbm_gpu_selftest_eval(int32_t device, const int64_t* a, const int64_t* b,
                              const double* x, int64_t* out_fx, double* out_fp, uint32_t n,
                              int32_t frac);

// ------------------------------------------------------------------------------- lattice

// The lattice and patch constants compiled into the kernels (docs/spec/layout.md).
typedef struct lbm_lattice_tables {
    int32_t q;             // 27
    int32_t patch_n;       // 4
    int32_t patch_cells;   // 64
    int32_t nbr;           // 27
    int32_t nbr_self;      // 13
    int32_t macro;         // 4
    int32_t flag_fluid;    // 0
    int32_t flag_inactive; // 255
    int32_t c[27][3];
    int32_t opp[27];
    double w[27];
    uint8_t push_nbr[64][27];  // [cell][q]: neighbour slot of the destination patch
    uint8_t push_cell[64][27]; // [cell][q]: destination cell
} lbm_lattice_tables;

// Tables as the host compiler evaluated them.
int32_t lbm_cpu_lattice_tables(lbm_lattice_tables* out);
// The same tables computed by a kernel on the device with run-time arguments.
int32_t lbm_gpu_lattice_tables(int32_t device, lbm_lattice_tables* out);

// ---------------------------------------------------------------------------- parameters

enum lbm_storage {
    LBM_STORAGE_FP64 = 0, // slot = delta f as fp64
    LBM_STORAGE_FX64 = 1, // slot = round(delta f * 2^frac) as int64, arithmetic in fp64
    LBM_STORAGE_INT64 = 2 // slots as LBM_STORAGE_FX64, arithmetic in int64: see lbm_int_consts
};

// ------------------------------------------------------------------ integer arithmetic
//
// With LBM_STORAGE_INT64 the two phases run in 64-bit integer arithmetic as
// docs/spec/fixedpoint.md prescribes. Two binary points are used: the small format with
// s = frac fractional bits (F slots, the M buffer, moments, velocity, gradients) and the unit
// format with w bits (density, relaxation coefficients, constants). The M buffer then holds
// int64 in the small format instead of fp64. The wall table stays fp64 in the buffers; the
// kernels use to_fix(u_w, s) of its entries. Mass is conserved to the last bit; so is
// momentum, up to what walls and the body force give.

// What the kernels test, per cell.
enum lbm_int_check {
    LBM_CHECK_NONE = 0,  // nothing: for timing only, the specification requires the range
    LBM_CHECK_RANGE = 1, // the working range R1 to R5 of the specification
    LBM_CHECK_FULL = 2   // the working range, and every sum and product for leaving 64 bits
};

// The range record (fixedpoint.md section 9): bits OR-ed over the cells of all calls. A
// nonzero record voids the step in which it was set and every step after it.
enum lbm_range_flag {
    LBM_RANGE_DENSITY = 1,   // R1: |drho| above 5/8 (the compressible integer path:
                             // drho outside -15/16 to 5/8, lbm/comp_int.h)
    LBM_RANGE_VELOCITY = 2,  // R2: a velocity component of a cell above 3/4 or of a wall
                             // above 1/4
    LBM_RANGE_STRESS = 4,    // R3: a non-equilibrium second moment above 1/4 (before and,
                             // in blended cells, after blending)
    LBM_RANGE_VISCOSITY = 8, // R4: nu + nu_t or r_zeta (nu + nu_t) above 1/8 (the
                             // compressible integer path: nu + nu_t above 3/16)
    LBM_RANGE_VALUE = 16,    // R5: a value written above 1/2 (rest), 1/2 (faces), 1/8
                             // (edges) or 1/32 (corners)
    LBM_RANGE_WRAPPED = 64   // LBM_CHECK_FULL only: an operation left the 64-bit range
};

// The constants of the integer kernel (fixedpoint.md section 3), computed by the host
// (crates/lbm-kernels/src/intconst.rs) as the nearest integers of the exact values.
// Everything from `one` to `six_w` is in the unit format.
typedef struct lbm_int_consts {
    int32_t s;        // fractional bits of the small format, 8..63 (..62 with a check)
    int32_t w;        // fractional bits of the unit format, 8..62
    int32_t blend;    // nonzero: sigma < 1 and gradients, the finite-difference stress is blended in
    int32_t wale;     // nonzero: C_w != 0 and gradients, coefficients per cell (section 8)
    int32_t use_grad; // nonzero: phase (b) computes the gradients (has_grad)
    int32_t check;    // lbm_int_check
    int32_t omega2_given; // nonzero: omega2 was given directly, T2 to OMW2 are never per cell
    int32_t reserved;     // 0
    int64_t one;
    int64_t third;
    int64_t ninth;
    int64_t two_ninths;
    int64_t two_thirds;
    int64_t four_thirds;
    int64_t inv27;
    int64_t one_m_w1;  // OMW1 = 1 - omega1
    int64_t one_m_w2;
    int64_t inv_w1;    // T1 = 1 / omega1
    int64_t inv_w2;
    int64_t inv_3w1;   // T1_3 = 1 / (3 omega1)
    int64_t two_9w2;   // T2_29 = 2 / (9 omega2)
    int64_t half_w1;   // HW1 = omega1 / 2
    int64_t half_w2;
    int64_t one_m_hw1; // OMHW1 = 1 - omega1 / 2
    int64_t one_m_hw2;
    int64_t sigma_c;   // SIGC = 1 - sigma
    int64_t k[3][9];   // line constants K[axis][line] of the inverse transform
    int64_t six_w[3];  // C6 = 6 w_q of the face, edge and corner directions: 4/9, 1/9, 1/36
    int64_t accel[3];      // A = to_fix(a, s), small format
    int64_t accel_prev[3]; // A_prev = to_fix(force.prev.a0, s): the half step left in F
    int64_t kick[3];       // K = half2(A_prev, A) (force.md 2.4): the uniform kick
    // the fp64 parameters section 8 computes with, as the host received them
    double nu;
    double r_zeta;
    double c_wale;
    // The body force of the step (force.md 2.4): with kind 0 the kernels take the shortcut
    // accel, accel_prev and kick above; otherwise the force function at the cell centre and
    // the matrices of the descriptor, converted in the cell.
    lbm_force_step force;
} lbm_int_consts;

// Run-time parameters of one level (docs/spec/collision.md section 2), lattice units.
typedef struct lbm_params {
    double nu;        // molecular viscosity, >= 0
    double r_zeta;    // bulk viscosity / shear viscosity, >= 0: a property of the fluid
                      // (about 0.6 for air); 2/3 makes omega2 equal omega1
    double omega2;    // > 0: bulk relaxation rate given directly, r_zeta is ignored; else 0
    double sigma;     // stress blend 0..1 (default 0.98); 1 keeps the cumulant stress
    double c_wale;    // WALE constant (default 0.325), 0 = no subgrid model
    lbm_force_step force; // the body force of the step and of the level's previous step
                          // (docs/spec/force.md 2.4)
    int32_t storage;  // lbm_storage
    int32_t frac;     // fractional bits of LBM_STORAGE_FX64, 1..63
    int32_t use_grad; // nonzero: phase (b) computes the gradients (has_grad).
                      // With 0 the blend and the subgrid model are off whatever sigma, c_wale say
    int32_t reserved; // 0
    // LBM_STORAGE_INT64: the constants of the integer kernel; the fields above are then
    // checked but not used by the phases. Null otherwise.
    const lbm_int_consts* int_consts;
    // LBM_STORAGE_INT64, CPU entry points: the range bits of the call are OR-ed into
    // *overflow. May be null. The GPU keeps its record on the device (lbm_gpu_range_flags).
    uint32_t* overflow;
} lbm_params;

// Which compiled copies of phase (b) run. All give the same bits; they differ in speed.
enum lbm_kernels {
    // Copies compiled for one case each: the patches the interior test passes (see
    // lbm_cpu_interior_mask) run a copy without the wall rule and the rules for missing or
    // inactive neighbours, the others the copy with them; and every copy carries only the
    // gradient and subgrid code the parameters need (no gradients, gradients, gradients and
    // WALE). The default.
    LBM_KERNELS_SPECIALISED = 0,
    // One copy with every path for all patches, decided at run time: for comparisons.
    LBM_KERNELS_GENERIC = 1,
    // LBM_KERNELS_SPECIALISED, and with the subgrid model a separate pass computes the WALE
    // viscosity of every fluid cell of the call into a buffer before the collision reads it
    // (8 bytes per cell). Phase (b) runs both.
    LBM_KERNELS_SGS_PASS = 2,
    // LBM_KERNELS_SPECIALISED, and on the GPU the integer copy of interior patches keeps M of
    // the patch and of the facing layers of its face neighbours, and the neighbour table, in
    // shared memory (7280 bytes per patch), filled by asynchronous copies while each thread
    // loads its own distribution. fp64 runs and the CPU take LBM_KERNELS_SPECIALISED.
    LBM_KERNELS_SHARED = 3
};

// Caller-owned buffers of one level, for the CPU entry points.
typedef struct lbm_level_view {
    const void* f_src;    // [P][27][64], time t, read
    void* f_dst;          // [P][27][64], time t+1, written by phase (b)
    double* m;            // [P][4][64], written by phase (a), read by phase (b)
    const uint8_t* flags; // [P][64]
    const lbm_nbr_t* nbr; // [P][27], -1 = no patch; entry 13 of patch p must be p itself
    const double* wall_u; // [n_wall][3]
    uint64_t n_patches;
    uint32_t n_wall;
    // [P]: nonzero for the patches lbm_cpu_interior_mask marks, from the current flags and
    // neighbour table. A wrong entry gives wrong results. May be null: no patch is then
    // treated as interior.
    const uint8_t* interior;
    // [P][64]: the subgrid viscosity of the step, written and read by phase (b) with
    // LBM_KERNELS_SGS_PASS and the subgrid model; may be null otherwise.
    double* nu_t;
    int32_t kernels;      // lbm_kernels
    int32_t reserved;     // 0
    // [P]: bit c (cell c = x + 4 y + 16 z of the patch) set for the first node of a wall node
    // (lbm_wall.h): phase (b) of the two-buffer fp64 step skips the cell and the wall stages
    // collide and push it. Null = no wall nodes, the same results as before bit for bit.
    // Phase (a) does not look at it. The integer two-buffer phase (b) skips the same cells
    // (W3); both one-buffer (AA) phases skip them, fp64 and integer (W3b).
    const uint64_t* wall_mask;
    // [P][3]: the patch origins in the frame of the body force (docs/spec/force.md 2.4, F-D2),
    // read only when the force has LBM_FORCE_FIELD, which is refused while this is null.
    const int32_t* origin;
} lbm_level_view;

// out[p - patch_begin] = 1 if patch p of the range is interior, else 0: the patch and its 26
// neighbours exist and every cell of the 6 x 6 x 6 block made of the patch and the layer of
// cells around it is fluid. Phase (b) then needs neither the wall rule nor the rules for
// missing or inactive neighbours. Reads flags and nbr only.
int32_t lbm_cpu_interior_mask(const lbm_level_view* level, uint8_t* out, uint64_t patch_begin,
                              uint64_t patch_end);

// ------------------------------------------------------------------- single-cell operators

// Collision of one cell: df[27] -> out_df[27], with the correction after the collision of
// docs/spec/collision.md section 6.1. grad[3 a + b] = d u_b / d x_a and
// grho[a] = d rho / d x_a are read only when has_grad != 0 (may be null otherwise).
// out_macro[4] = drho, ux, uy, uz. out_nu_t may be null. params->storage, frac and use_grad
// are not used.
int32_t lbm_cpu_collide_cell(const lbm_params* params, const double* df, const double* grad,
                             const double* grho, int32_t has_grad, double* out_df,
                             double* out_macro, double* out_nu_t);
// The same collision without the correction of docs/spec/collision.md section 6.1.
// The kernels never run this: it exists for the checks that must see the formulas
// themselves (conservation as their property, corrected equals open up to rounding).
int32_t lbm_cpu_collide_cell_open(const lbm_params* params, const double* df, const double* grad,
                                  const double* grho, int32_t has_grad, double* out_df,
                                  double* out_macro, double* out_nu_t);
// The gradients phase (b) would use for one cell (docs/spec/collision.md section 7):
// out_grad[3 a + b] = d u_b / d x_a and out_grho[a] = d rho / d x_a from M of the six face
// neighbours and the flags. The cell's own values are taken from M as well. f_src and f_dst
// of the view are not used.
int32_t lbm_cpu_gradient_cell(const lbm_level_view* level, uint64_t patch, uint32_t cell,
                              double* out_grad, double* out_grho);
// Raw moments of one cell: out[10] = drho, jx, jy, jz, Pxx, Pyy, Pzz, Pxy, Pxz, Pyz.
int32_t lbm_cpu_moments_cell(const double* df, double* out);
// Distribution with density deviation drho, velocity u[3], first central moments -k[3],
// second central-moment deviations m2[6] = (xx, yy, zz, xy, xz, yz) and zero higher
// cumulants. With k = 0, m2 = (drho/3, drho/3, drho/3, 0, 0, 0) this is the equilibrium.
// The inverse transform is that of spec section 6; the correction of section 6.1 belongs to
// a collision and is not applied.
int32_t lbm_cpu_reconstruct_cell(double drho, const double* u, const double* k, const double* m2,
                                 double* out_df);
// WALE subgrid viscosity for the gradient grad[9].
int32_t lbm_cpu_wale(const double* grad, double c_wale, double* out_nu_t);

// The integer collision of one cell, as phase (b) of LBM_STORAGE_INT64 runs it:
// df[27] -> out_df[27] in the small format. grad[3 a + b] and grho[a] (small format) are
// read only when has_grad != 0. out_macro[4] = drho, ux, uy, uz as phase (a) writes them;
// out_force[3] is ra, the momentum the body force gave (both may be null). *out_flags
// receives the range bits that consts->check tests.
int32_t lbm_cpu_int_collide_cell(const lbm_int_consts* consts, const int64_t* df,
                                 const int64_t* grad, const int64_t* grho, int32_t has_grad,
                                 int64_t* out_df, int64_t* out_macro, int64_t* out_force,
                                 uint32_t* out_flags);
// The same collision from the ten raw moments mo[10] = m0, jx, jy, jz, Pxx, Pyy, Pzz, Pxy,
// Pxz, Pyz instead of the 27 values: the operator depends on nothing else.
int32_t lbm_cpu_int_collide_moments(const lbm_int_consts* consts, const int64_t* mo,
                                    const int64_t* grad, const int64_t* grho,
                                    int32_t has_grad, int64_t* out_df, uint32_t* out_flags);

// Conversion between fp64 values and F-buffer slots (n values, 8 bytes each).
int32_t lbm_cpu_encode(int32_t storage, int32_t frac, const double* values, void* slots,
                       uint64_t n);
int32_t lbm_cpu_decode(int32_t storage, int32_t frac, const void* slots, double* values,
                       uint64_t n);

// ------------------------------------------------------------------------- CPU time step
//
// One step is: phase (a) on all patches, phase (b) on all patches, swap F_src and F_dst.
// Both functions process the half-open patch range [patch_begin, patch_end) on the calling
// thread. Different ranges may run concurrently within one phase: phase (a) writes only M of
// its own patches, and in phase (b) every (cell, direction) slot of F_dst has one writer.

// Phase (a): M <- density deviation and velocity of every fluid cell, wall velocity of every
// solid cell.
int32_t lbm_cpu_macro(const lbm_level_view* level, const lbm_params* params,
                      uint64_t patch_begin, uint64_t patch_end);
// Phase (b): velocity and density gradients from M, collision, push into F_dst with the
// wall rule. Needs M of the face-neighbour patches of the range from phase (a) at the same
// time level (the cell's own density and velocity are recomputed from F_src).
int32_t lbm_cpu_collide_push(const lbm_level_view* level, const lbm_params* params,
                             uint64_t patch_begin, uint64_t patch_end);

// The same two phases on the patches patches[0..count) instead of a range, on the calling
// thread: for a set of patches that is not contiguous, such as the patches of a device next
// to another device and the rest. Every entry must be below n_patches. Within one phase a
// patch must be processed once only, by this call or a concurrent one.
int32_t lbm_cpu_macro_list(const lbm_level_view* level, const lbm_params* params,
                           const uint64_t* patches, uint64_t count);
int32_t lbm_cpu_collide_push_list(const lbm_level_view* level, const lbm_params* params,
                                  const uint64_t* patches, uint64_t count);

// ------------------------------------------------------------------------- GPU time step

// Buffers of one level on one device, with its own stream. Calls on one handle must not
// overlap in time; different handles are independent.
typedef struct lbm_gpu_level lbm_gpu_level;

enum lbm_buffer {
    LBM_BUF_F_SRC = 0, // 8-byte slots, [P][27][64]
    LBM_BUF_F_DST = 1,
    LBM_BUF_M = 2,     // fp64, [P][4][64]
    LBM_BUF_FLAGS = 3, // u8, [P][64]
    LBM_BUF_NBR = 4,   // i32, [P][27]
    LBM_BUF_WALL = 5   // fp64, [n_wall][3]; ranges count rows instead of patches
};

// How threads map to cells. All layouts give the same results.
enum lbm_gpu_layout {
    LBM_LAYOUT_PATCH_BLOCK = 0,    // block = 1 patch, 64 threads, thread = cell (default)
    LBM_LAYOUT_4PATCH_BLOCK = 1,   // block = 4 patches, 256 threads
    LBM_LAYOUT_WARP_PATCH = 2,     // block = 1 patch, 32 threads, each thread 2 cells
    LBM_LAYOUT_4WARP_BLOCK = 3     // block = 4 patches, 128 threads, each thread 2 cells
};

// Allocates and zero-fills all buffers of a level with n_patches patches and a wall table of
// n_wall rows on `device`. The neighbour table is filled with -1: upload it before running
// a phase (entry 13 of patch p must be p itself, as for lbm_level_view).
int32_t lbm_gpu_level_create(int32_t device, uint64_t n_patches, uint32_t n_wall,
                             lbm_gpu_level** out_level);
// Waits for pending work and frees everything. Null is accepted.
int32_t lbm_gpu_level_destroy(lbm_gpu_level* level);
// Device memory held by the level.
int32_t lbm_gpu_level_bytes(const lbm_gpu_level* level, uint64_t* out_bytes);
int32_t lbm_gpu_level_set_layout(lbm_gpu_level* level, int32_t layout);
// Selects the copies of phase (b) (lbm_kernels; the default is LBM_KERNELS_SPECIALISED).
// The interior test runs on the device whenever flags or the neighbour table were uploaded
// since the last phase (b). The specialised copies serve the layouts with 64 threads per
// patch and the range checks up to LBM_CHECK_RANGE; other runs use the generic copy.
// LBM_KERNELS_SGS_PASS allocates its buffer (8 bytes per cell) at the first phase (b) that
// needs it and keeps it until the level is destroyed or another choice is made.
// LBM_KERNELS_SHARED applies to the integer runs with those layouts and checks.
int32_t lbm_gpu_level_set_kernels(lbm_gpu_level* level, int32_t kernels);
// The interior test of every patch as the device has it (computed now if flags or the
// neighbour table changed): out[P], 1 for interior patches. Waits for the level's stream.
int32_t lbm_gpu_interior_mask(lbm_gpu_level* level, uint8_t* out);

// Copies `count` patches (rows for LBM_BUF_WALL) starting at `first` between host memory
// and a device buffer. `host` points at the data of patch `first`. With blocking == 0 the
// copy is only queued on the level's stream: `host` must be pinned memory and must stay
// valid until lbm_gpu_sync returns.
int32_t lbm_gpu_upload(lbm_gpu_level* level, int32_t buffer, uint64_t first, uint64_t count,
                       const void* host, int32_t blocking);
int32_t lbm_gpu_download(lbm_gpu_level* level, int32_t buffer, uint64_t first, uint64_t count,
                         void* host, int32_t blocking);

// Phases (a) and (b) on [patch_begin, patch_end), queued on the level's stream; see the CPU
// functions for what they do. They return once the kernel is launched.
int32_t lbm_gpu_macro(lbm_gpu_level* level, const lbm_params* params, uint64_t patch_begin,
                      uint64_t patch_end);
int32_t lbm_gpu_collide_push(lbm_gpu_level* level, const lbm_params* params,
                             uint64_t patch_begin, uint64_t patch_end);
// Exchanges the roles of F_src and F_dst (no data moves).
int32_t lbm_gpu_swap(lbm_gpu_level* level);
// Waits until everything queued on the level's stream has finished and reports any error
// raised while it ran. Copies queued on the streams of links are waited for with
// lbm_gpu_link_wait().
int32_t lbm_gpu_sync(lbm_gpu_level* level);

// LBM_STORAGE_INT64: the range record (lbm_range_flag bits) of all phases run on the level
// since it was created or the record was last cleared. Waits for the level's stream.
int32_t lbm_gpu_range_flags(lbm_gpu_level* level, uint32_t* out_flags);
// Waits for the level's stream and sets the record to zero.
int32_t lbm_gpu_range_flags_clear(lbm_gpu_level* level);

// Device-side stopwatch on the level's stream: start marks a point in the queue, stop waits
// for everything queued since and returns the time the device spent on it.
int32_t lbm_gpu_timer_start(lbm_gpu_level* level);
int32_t lbm_gpu_timer_stop(lbm_gpu_level* level, double* out_seconds);

// --------------------------------------------------------------------- GPU patch lists
//
// A set of patches of the level kept on the device, for the two phases on patches that do
// not form a range. A list belongs to its level, is named by a small integer and is freed
// with the level at the latest. The entries must be distinct and below n_patches.
int32_t lbm_gpu_patch_list_create(lbm_gpu_level* level, const uint64_t* patches,
                                  uint64_t count, int32_t* out_list);
// Waits for the level's stream, then frees the list.
int32_t lbm_gpu_patch_list_destroy(lbm_gpu_level* level, int32_t list);
// Phases (a) and (b) on the patches of a list, queued on the level's stream.
int32_t lbm_gpu_macro_list(lbm_gpu_level* level, const lbm_params* params, int32_t list);
int32_t lbm_gpu_collide_push_list(lbm_gpu_level* level, const lbm_params* params,
                                  int32_t list);

// ------------------------------------------------------------------- GPU exchange links
//
// A link moves a fixed set of 8-byte elements of M or of an F buffer between the device and
// one contiguous, page-locked host buffer (docs/DESIGN.md section 7.2). It owns the index
// list and a staging buffer on the device, the host buffer and a stream of its own, so the
// copy over the bus runs beside the kernels on the level's stream.
//
//   LBM_LINK_SEND   device -> host: lbm_gpu_link_send() gathers into the staging buffer on
//                   the level's stream and queues the copy to the host buffer on the link's
//                   stream. The host reads the buffer after lbm_gpu_link_wait().
//   LBM_LINK_RECV   host -> device: the host fills the buffer, lbm_gpu_link_upload() queues
//                   the copy on the link's stream, lbm_gpu_link_unpack() queues the scatter
//                   on the level's stream, which waits for the copy only if it has not
//                   arrived by then.
//
// Elements are indexed as in the buffers: M[(patch * 4 + k) * 64 + cell] and
// F[(patch * 27 + q) * 64 + cell]. The bits are copied unchanged.
enum lbm_link_dir { LBM_LINK_SEND = 0, LBM_LINK_RECV = 1 };

// `buffer` is LBM_BUF_M, or LBM_BUF_F_SRC or LBM_BUF_F_DST for a link over F (which of the
// two is chosen at each use). `index` holds `count` element indices; for LBM_LINK_RECV they
// must be distinct.
int32_t lbm_gpu_link_create(lbm_gpu_level* level, int32_t dir, int32_t buffer,
                            const uint64_t* index, uint64_t count, int32_t* out_link);
// Waits for the level's stream and the link's copies, then frees the link.
int32_t lbm_gpu_link_destroy(lbm_gpu_level* level, int32_t link);
// The host buffer of `*out_count` elements. It lives as long as the link. While a copy is
// queued and not finished (see lbm_gpu_link_wait) it must not be read (send) or written
// (receive).
int32_t lbm_gpu_link_host(lbm_gpu_level* level, int32_t link, void** out_host,
                          uint64_t* out_count);
// Send: packs from `buffer` as it is after everything queued so far, then copies to the
// host. Returns at once.
int32_t lbm_gpu_link_send(lbm_gpu_level* level, int32_t link, int32_t buffer);
// Receive, step 1: copies the host buffer to the device. Returns at once.
int32_t lbm_gpu_link_upload(lbm_gpu_level* level, int32_t link);
// Receive, step 2: unpacks the uploaded data into `buffer` after everything queued so far.
// Returns at once. One unpack per upload.
int32_t lbm_gpu_link_unpack(lbm_gpu_level* level, int32_t link, int32_t buffer);
// *out_ready = 1 if the last copy of the link has finished (or none was queued).
int32_t lbm_gpu_link_ready(lbm_gpu_level* level, int32_t link, int32_t* out_ready);
// Waits for the last copy of the link.
int32_t lbm_gpu_link_wait(lbm_gpu_level* level, int32_t link);
// Device-side times of the last use of the link, after waiting for it:
// *out_copy_seconds the copy over the bus, *out_stream_wait_seconds how long the level's
// stream stood at the unpack waiting for the copy (receive; 0 when the data was there).
int32_t lbm_gpu_link_times(lbm_gpu_level* level, int32_t link, double* out_copy_seconds,
                           double* out_stream_wait_seconds);

// Time stamps in the level's queue, for splitting a step into compute and idle time:
// lbm_gpu_mark() records mark `mark` (0 .. LBM_GPU_MARKS - 1) after everything queued so
// far, lbm_gpu_mark_elapsed() waits for both marks and returns the device time between.
enum { LBM_GPU_MARKS = 16 };
int32_t lbm_gpu_mark(lbm_gpu_level* level, int32_t mark);
int32_t lbm_gpu_mark_elapsed(lbm_gpu_level* level, int32_t from, int32_t to,
                             double* out_seconds);
// Hands everything queued on the level's stream and on its links to the device now. Queued
// work starts without this call as well, but the driver may hold it back for a while when
// the host thread goes on to compute instead of calling the library again.
int32_t lbm_gpu_flush(lbm_gpu_level* level);

// Page-locked host memory for fast and asynchronous transfers.
int32_t lbm_gpu_alloc_pinned(int32_t device, uint64_t bytes, void** out_ptr);
int32_t lbm_gpu_free_pinned(void* ptr);

// 1 if the GPU kernels were built with FMA contraction (LBM_FMAD=1). CPU and GPU results
// then agree only to rounding error instead of bit for bit.
int32_t lbm_gpu_fmad_enabled(int32_t* out_enabled);

// ----------------------------------------------------------------- arithmetic micro-benchmark

// One element is a chain of `iters` dependent operations on acc, starting from acc = y:
enum lbm_arith_op {
    LBM_ARITH_FP64_MULADD = 0, // acc = acc * x + y        fp64, 8-byte elements
    LBM_ARITH_FP64_FMA = 1,    // acc = fma(acc, x, y)     fp64
    LBM_ARITH_FP32_MULADD = 2, // acc = acc * x + y        fp32, 4-byte elements
    LBM_ARITH_FP32_FMA = 3,    // acc = fmaf(acc, x, y)    fp32
    LBM_ARITH_FX64_MULADD = 4, // acc = fx_mul(acc, x, frac) + y   int64
    LBM_ARITH_I64_MULADD = 5,  // acc = acc * x + y        int64, wrapping (low 64 bits)
    LBM_ARITH_FP64_DIVADD = 6, // acc = y / (acc + x)      fp64
    LBM_ARITH_FP64_SQRTADD = 7 // acc = sqrt(acc + x)      fp64
};

// out[i] = chain(x[i], y[i]) for i < n on the calling thread.
int32_t lbm_cpu_arith_bench(int32_t op, const void* x, const void* y, void* out, uint64_t n,
                            uint32_t iters, int32_t frac);
// The same on the device. out_seconds is the device time of one kernel run after a warm-up
// run; transfers are not included.
int32_t lbm_gpu_arith_bench(int32_t device, int32_t op, const void* x, const void* y, void* out,
                            uint64_t n, uint32_t iters, int32_t frac, double* out_seconds);

// ==================== one-buffer (AA) streaming: begin (M4, crates/lbm-kernels/src/aa.rs)
//
// A level with a single F buffer, updated in place by the rules of docs/spec/layout.md
// section 8. `parity` is the parity of the step being taken: 0 (even) when the buffer holds
// the normal layout of section 3, 1 (odd) after an odd number of steps. A step of parity t
// leaves the layout of parity 1 - t. Both phases of a step take the same parity; phase (a)
// reads the 27 places phase (b) reads (even: F[x][q]; odd: F[x - c_q][26 - q], F[x][q] when
// that patch is missing, zero when that cell is inactive). The results equal the two-buffer
// step bit for bit in every arithmetic and kernel copy.

// CPU: the two phases as lbm_cpu_macro, lbm_cpu_collide_push and their list forms. The level
// view's f_src is the one buffer F; f_dst must be null or equal to f_src. `interior`, `nu_t`
// and `kernels` as for the two-buffer step. Different patch ranges or lists may run
// concurrently within one phase: a cell writes only the 27 places it read, which no other
// cell reads or writes.
int32_t lbm_cpu_aa_macro(const lbm_level_view* level, const lbm_params* params, int32_t parity,
                         uint64_t patch_begin, uint64_t patch_end);
int32_t lbm_cpu_aa_collide_push(const lbm_level_view* level, const lbm_params* params,
                                int32_t parity, uint64_t patch_begin, uint64_t patch_end);
int32_t lbm_cpu_aa_macro_list(const lbm_level_view* level, const lbm_params* params,
                              int32_t parity, const uint64_t* patches, uint64_t count);
int32_t lbm_cpu_aa_collide_push_list(const lbm_level_view* level, const lbm_params* params,
                                     int32_t parity, const uint64_t* patches, uint64_t count);

// GPU: a one-buffer level on one device with its own stream; the functions behave as their
// lbm_gpu_* counterparts. Buffers are named as in lbm_buffer with LBM_BUF_F_SRC for F
// (LBM_BUF_F_DST does not exist). Layouts: LBM_LAYOUT_PATCH_BLOCK and
// LBM_LAYOUT_4PATCH_BLOCK. Kernels: LBM_KERNELS_SHARED runs as LBM_KERNELS_SPECIALISED.
typedef struct lbm_gpu_aa_level lbm_gpu_aa_level;

int32_t lbm_gpu_aa_level_create(int32_t device, uint64_t n_patches, uint32_t n_wall,
                                lbm_gpu_aa_level** out_level);
int32_t lbm_gpu_aa_level_destroy(lbm_gpu_aa_level* level);
int32_t lbm_gpu_aa_level_bytes(const lbm_gpu_aa_level* level, uint64_t* out_bytes);
int32_t lbm_gpu_aa_level_set_layout(lbm_gpu_aa_level* level, int32_t layout);
int32_t lbm_gpu_aa_level_set_kernels(lbm_gpu_aa_level* level, int32_t kernels);
int32_t lbm_gpu_aa_interior_mask(lbm_gpu_aa_level* level, uint8_t* out);
int32_t lbm_gpu_aa_upload(lbm_gpu_aa_level* level, int32_t buffer, uint64_t first, uint64_t count,
                          const void* host, int32_t blocking);
int32_t lbm_gpu_aa_download(lbm_gpu_aa_level* level, int32_t buffer, uint64_t first,
                            uint64_t count, void* host, int32_t blocking);
int32_t lbm_gpu_aa_macro(lbm_gpu_aa_level* level, const lbm_params* params, int32_t parity,
                         uint64_t patch_begin, uint64_t patch_end);
int32_t lbm_gpu_aa_collide_push(lbm_gpu_aa_level* level, const lbm_params* params,
                                int32_t parity, uint64_t patch_begin, uint64_t patch_end);
int32_t lbm_gpu_aa_sync(lbm_gpu_aa_level* level);
int32_t lbm_gpu_aa_range_flags(lbm_gpu_aa_level* level, uint32_t* out_flags);
int32_t lbm_gpu_aa_range_flags_clear(lbm_gpu_aa_level* level);
int32_t lbm_gpu_aa_timer_start(lbm_gpu_aa_level* level);
int32_t lbm_gpu_aa_timer_stop(lbm_gpu_aa_level* level, double* out_seconds);
int32_t lbm_gpu_aa_patch_list_create(lbm_gpu_aa_level* level, const uint64_t* patches,
                                     uint64_t count, int32_t* out_list);
int32_t lbm_gpu_aa_patch_list_destroy(lbm_gpu_aa_level* level, int32_t list);
int32_t lbm_gpu_aa_macro_list(lbm_gpu_aa_level* level, const lbm_params* params, int32_t parity,
                              int32_t list);
int32_t lbm_gpu_aa_collide_push_list(lbm_gpu_aa_level* level, const lbm_params* params,
                                     int32_t parity, int32_t list);
// Exchange links over M (LBM_BUF_M) or F (LBM_BUF_F_SRC); send and unpack act on that buffer.
int32_t lbm_gpu_aa_link_create(lbm_gpu_aa_level* level, int32_t dir, int32_t buffer,
                               const uint64_t* index, uint64_t count, int32_t* out_link);
int32_t lbm_gpu_aa_link_destroy(lbm_gpu_aa_level* level, int32_t link);
int32_t lbm_gpu_aa_link_host(lbm_gpu_aa_level* level, int32_t link, void** out_host,
                             uint64_t* out_count);
int32_t lbm_gpu_aa_link_send(lbm_gpu_aa_level* level, int32_t link);
int32_t lbm_gpu_aa_link_upload(lbm_gpu_aa_level* level, int32_t link);
int32_t lbm_gpu_aa_link_unpack(lbm_gpu_aa_level* level, int32_t link);
int32_t lbm_gpu_aa_link_wait(lbm_gpu_aa_level* level, int32_t link);
int32_t lbm_gpu_aa_link_times(lbm_gpu_aa_level* level, int32_t link, double* out_copy_seconds,
                              double* out_stream_wait_seconds);
int32_t lbm_gpu_aa_mark(lbm_gpu_aa_level* level, int32_t mark);
int32_t lbm_gpu_aa_mark_elapsed(lbm_gpu_aa_level* level, int32_t from, int32_t to,
                                double* out_seconds);
int32_t lbm_gpu_aa_flush(lbm_gpu_aa_level* level);
// ==================== one-buffer (AA) streaming: end

// ==================== GPU level view: begin (boundary passes, level coupling)
//
// The device buffers of a two-buffer GPU level, for kernels in other sources of this library
// (the boundary passes, the coupling of levels) that run on the level's buffers and stream.
// The pointers are device pointers. f_src and f_dst are the buffers as they are now: query
// the view again after lbm_gpu_swap(). The view stays valid until the level is destroyed.
// Work queued on `stream` is ordered with the level's phases, links and transfers; the
// caller selects `device` (cudaSetDevice) before using the pointers or the stream.
typedef struct lbm_gpu_level_view {
    void* f_src;           // [P][27][64] 8-byte slots, F_src now
    void* f_dst;           // [P][27][64], F_dst now
    double* m;             // [P][4][64] fp64 (int64 with LBM_STORAGE_INT64)
    const uint8_t* flags;  // [P][64]
    const lbm_nbr_t* nbr;  // [P][27]
    const double* wall_u;  // [n_wall][3]
    uint32_t* range_flags; // one word: the range record of the integer phases
    void* stream;          // cudaStream_t of the level
    uint64_t n_patches;
    uint32_t n_wall;
    int32_t device;        // CUDA device index
    int32_t reserved;      // 0
    const int32_t* origin; // [P][3] patch origins of the body force (force.md 2.4), or null
} lbm_gpu_level_view;

int32_t lbm_gpu_level_get_view(lbm_gpu_level* level, lbm_gpu_level_view* out_view);
// ==================== GPU level view: end

// ==================== body force: begin (docs/spec/force.md 2.4)
// The patch origins of a level ([n_patches][3], lbm_level_view::origin), copied from host
// memory (blocking); null removes them. A force with LBM_FORCE_FIELD is refused without them.
int32_t lbm_gpu_level_set_origin(lbm_gpu_level* level, const int32_t* host_origin);
int32_t lbm_gpu_aa_level_set_origin(lbm_gpu_aa_level* level, const int32_t* host_origin);
// ==================== body force: end

// ==================== wall nodes: begin (docs/spec/wall_kernel.md W2, lbm_wall.h)
// The wall-node bits of the level (lbm_level_view::wall_mask), copied from host memory
// [n_patches] (blocking); null removes them. Phase (b) of the two-buffer step (fp64 and
// integer) skips the marked cells.
int32_t lbm_gpu_level_set_wall_mask(lbm_gpu_level* level, const uint64_t* host_mask);
// ==================== wall nodes: end

// ==================== wall nodes: begin (docs/spec/wall_kernel.md W3b)
// The same for a one-buffer level, whose phases (a) and (b) both skip the marked cells
// (lbm_wall.h W3b).
int32_t lbm_gpu_aa_level_set_wall_mask(lbm_gpu_aa_level* level, const uint64_t* host_mask);
// The view of a one-buffer level in the form of lbm_gpu_level_get_view: f_src and f_dst both
// name its one F buffer (for the wall stages, lbm_wall.h W3b).
int32_t lbm_gpu_aa_level_get_view(lbm_gpu_aa_level* level, lbm_gpu_level_view* out_view);
// ==================== wall nodes: end

#ifdef __cplusplus
}
#endif
