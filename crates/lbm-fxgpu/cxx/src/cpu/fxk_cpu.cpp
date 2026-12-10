// CPU entry points: the two phases over a patch range on the calling thread.
#include "fxk/error.h"
#include "fxk/kernel.h"
#include "fxk_capi.h"

namespace {

int check(const fxk_view* view, const fxk_consts* consts, uint32_t begin, uint32_t end,
          const uint32_t* out_range, const char* who) {
    if (!view || !consts || !out_range) {
        return fxk::set_error(FXK_ERR_INVALID_ARG, "%s: null argument", who);
    }
    if (!view->f_src || !view->f_dst || !view->m || !view->flags || !view->nbr ||
        !view->wall_u) {
        return fxk::set_error(FXK_ERR_INVALID_ARG, "%s: null buffer", who);
    }
    if (begin > end) {
        return fxk::set_error(FXK_ERR_INVALID_ARG, "%s: patch range [%u, %u)", who, begin, end);
    }
    if (consts->s < 1 || consts->s > 63 || consts->w < 1 || consts->w > 62) {
        return fxk::set_error(FXK_ERR_INVALID_ARG, "%s: binary points s = %d, w = %d", who,
                              consts->s, consts->w);
    }
    return FXK_OK;
}

template <bool CHECK>
uint32_t macro_range(const fxk_view& v, const fxk_consts& k, uint32_t begin, uint32_t end) {
    uint32_t bits = 0;
    for (uint32_t p = begin; p < end; ++p) {
        for (uint32_t c = 0; c < (uint32_t)fxk::PATCH_CELLS; ++c) {
            bits |= fxk::macro_cell<CHECK>(v, k, p, c);
        }
    }
    return bits;
}

template <bool CHECK>
uint32_t collide_push_range(const fxk_view& v, const fxk_consts& k, uint32_t begin,
                            uint32_t end) {
    uint32_t bits = 0;
    for (uint32_t p = begin; p < end; ++p) {
        for (uint32_t c = 0; c < (uint32_t)fxk::PATCH_CELLS; ++c) {
            bits |= fxk::collide_push_cell<CHECK>(v, k, p, c);
        }
    }
    return bits;
}

} // namespace

extern "C" const char* fxk_last_error(void) { return fxk::error_buffer(); }

extern "C" int32_t fxk_cpu_macro(const fxk_view* view, const fxk_consts* consts,
                                 uint32_t patch_begin, uint32_t patch_end,
                                 uint32_t* out_range) {
    if (int rc = check(view, consts, patch_begin, patch_end, out_range, "fxk_cpu_macro")) {
        return rc;
    }
    const fxk_view v = *view;
    const fxk_consts k = *consts;
    *out_range |= k.check ? macro_range<true>(v, k, patch_begin, patch_end)
                          : macro_range<false>(v, k, patch_begin, patch_end);
    return FXK_OK;
}

extern "C" int32_t fxk_cpu_collide_push(const fxk_view* view, const fxk_consts* consts,
                                        uint32_t patch_begin, uint32_t patch_end,
                                        uint32_t* out_range) {
    if (int rc = check(view, consts, patch_begin, patch_end, out_range,
                       "fxk_cpu_collide_push")) {
        return rc;
    }
    const fxk_view v = *view;
    const fxk_consts k = *consts;
    *out_range |= k.check ? collide_push_range<true>(v, k, patch_begin, patch_end)
                          : collide_push_range<false>(v, k, patch_begin, patch_end);
    return FXK_OK;
}
