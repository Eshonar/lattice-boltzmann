// F-T0 (docs/spec/force.md section 6): the maps of lbm/force.h on the CPU.
#include "lbm/error.h"
#include "lbm/force.h"
#include "lbm_capi.h"
#include "lbm_force.h"

extern "C" int32_t lbm_force_maps_cpu(const lbm_force_step* s, uint32_t n, const int32_t* origin,
                                      const uint32_t* cell, const double* w, const int64_t* wi,
                                      int32_t vbits, int32_t mbits, double* out, int64_t* out_i) {
    if (!s || !origin || !cell || !w || !wi || !out || !out_i || vbits < 1 || vbits > 62 ||
        mbits < 1 || mbits > 62) {
        return lbm::set_error(LBM_ERR_INVALID_ARG, "lbm_force_maps_cpu: invalid argument");
    }
    for (uint32_t k = 0; k < n; ++k) {
        lbm::force::maps_cell(*s, origin + 3 * (size_t)k, cell[k], w + 3 * (size_t)k,
                              wi + 3 * (size_t)k, vbits, mbits, out + 18 * (size_t)k,
                              out_i + 12 * (size_t)k);
    }
    return LBM_OK;
}
