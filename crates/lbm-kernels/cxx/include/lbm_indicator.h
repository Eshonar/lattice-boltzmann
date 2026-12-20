// C ABI of the refinement indicator of device-resident AMR (docs/spec/amr_pool.md section
// 12): per real patch of one level, the flow indicator eta (12.1), the acoustic demand from
// the derivative invariants of the pressure (12.2) and the shock band (12.5). Same
// conventions as lbm_capi.h: int32_t status, lbm_last_error(), plain structs mirrored by
// #[repr(C)] in crates/lbm-kernels/src/indicator_ffi.rs.
//
// Two cell passes: the first writes the 7-point Laplacian L of the pressure of every cell of
// the level to scratch, the second reads p, u, rho (theta) and L around the cells of the
// listed patches and reduces them per patch. Every patch value is a maximum, so the CPU split
// over threads and the GPU give the same bits (fp64, no FMA contraction).
#pragma once

#include "lbm_capi.h"
#include "lbm_comp.h"

#ifdef __cplusplus
extern "C" {
#endif

// The buffers of one level with P patches (host memory on the CPU, device memory on the GPU).
typedef struct lbm_indicator_view {
    const double* m;      // [P][n_macro][64]: drho, ux, uy, uz (, theta, A (, rho^(gamma-1)))
    const uint8_t* flags; // [P][64]: 0 fluid (layout.md 5)
    const lbm_nbr_t* nbr; // [P][27]; -1 none
    double* lap;          // [P][64] scratch: the Laplacian of p (pass 1)
    uint8_t* lap_ok;      // [P][64] scratch: 1 where the Laplacian's 7 cells are fluid
    uint64_t n_patches;
    int32_t n_macro;      // 4 (isothermal, theta = 1), 6, 7 or 8 (compressible, theta in entry
                          // 4; 7: compressible.md 13.3; 8: turbulence.md 9.1, entry 7 not read)
    int32_t reserved;     // 0
} lbm_indicator_view;

typedef struct lbm_indicator_params {
    // Acoustic demand: amplitude threshold eps q_inf in lattice pressure units (p = rho
    // theta / 3); <= 0 turns the demand off (no free stream).
    double amp_min;
    // kappa*^2 = (2 pi / N)^2: the largest wave number with N cells per wavelength.
    double kappa2;
    // Squared weights of the relative density and temperature gradients in eta^2 (12.1): 1 takes
    // them as they are, 0 leaves the variable out.
    double rho_weight2;
    double theta_weight2;
    // Shock sensor (lbm/comp.h sensor_of): flags LBM_COMP_SENSOR, LBM_COMP_DUCROS, gamma,
    // sensor_s0 and sensor_s1 are read; flags 0 turns it off.
    lbm_comp_params comp;
} lbm_indicator_params;

// What one patch asks for.
typedef struct lbm_indicator_out {
    double eta;  // max over its fluid cells of max(|grad u|_F / c_s, w_rho |grad rho| / rho,
                 // w_theta |grad theta| / theta) with the weights of the parameters
    double d2;   // max of k^2 / kappa*^2 over the cells with an acoustic demand; 0 none
    double amp2; // max of A^2 over the acoustic candidates (sensor off, k >= kappa*); 0 none
    int32_t j;   // max levels the acoustic demand asks for: >= 1 refine, 0 keep, -1 none
    int32_t shock; // 1 when a fluid cell has psi > 0 (shock band)
} lbm_indicator_out;

// ------------------------------------------------------------- CPU: one range per call

// Pass 1 for the cells of patches [begin, end).
int32_t lbm_indicator_cpu_lap(const lbm_indicator_view* v, const lbm_indicator_params* a,
                              uint64_t begin, uint64_t end);
// Pass 2: out[e] for the patches list[e] (list null: patch e), e in [begin, end). Pass 1
// must have run over every patch of the level.
int32_t lbm_indicator_cpu_patches(const lbm_indicator_view* v, const lbm_indicator_params* a,
                                  const uint64_t* list, uint64_t begin, uint64_t end,
                                  lbm_indicator_out* out);

// ------------------------------------------------------------- GPU
//
// The view holds device pointers of `device`. Both passes run on the device and the call
// waits for them; out[0 .. n) is device memory.
int32_t lbm_indicator_gpu_run(int32_t device, const lbm_indicator_view* v,
                              const lbm_indicator_params* a, const uint64_t* list, uint64_t n,
                              lbm_indicator_out* out);
// Device memory for tests and callers without buffers of their own.
int32_t lbm_indicator_gpu_alloc(int32_t device, uint64_t bytes, void** out_ptr);
int32_t lbm_indicator_gpu_free(int32_t device, void* ptr);
// Copies bytes between host and device memory of `device`: to_device 1 host -> device. Blocking:
// the copy is finished on return, also for kernels on non-blocking streams.
int32_t lbm_indicator_gpu_copy(int32_t device, void* dst, const void* src, uint64_t bytes,
                               int32_t to_device);

#ifdef __cplusplus
}
#endif
