// Element functions of the threshold search on the node pool (docs/spec/amr_pool.md 6.8):
// the band mask of the indicator values and the requests of one evaluation. Each writes its
// own element only, so the CPU with any split and the GPU give the same bits. The count of an
// evaluation is the map pass LBM_POOL_MAP_PLAN_COUNT of lbm/pool_tree.h.
#pragma once

#include <cstdint>

#include "lbm/platform.h"
#include "lbm/pool_tree.h"
#include "lbm_pool_plan.h"

namespace lbm::pool {

// A band patch asks for nothing: its values must not steer the thresholds (lbm-mesh
// regrid.rs plan). Returns 1 when node i is one.
LBM_HD LBM_INLINE uint64_t plan_mask(const TreeView& t, uint64_t i, lbm_indicator_out& v) {
    if (t.state[i] != ST_REAL || t.lock[i] != LOCK_BAND) return 0;
    v.eta = 0.0;
    v.d2 = 0.0;
    v.amp2 = 0.0;
    v.j = LBM_POOL_PLAN_BAND;
    v.shock = 0;
    return 1;
}

// The requests of real node i (lbm-mesh regrid.rs Planner::decide, with the acoustic demand of
// section 12.5 on top): refinement when the flow indicator reaches theta or the acoustic
// demand asks for a level more (k > kappa_eff, d2 > a); merging when the flow indicator is
// below the coarsen threshold and the acoustic demand does not keep the level (k > kappa_eff
// / 2, 4 d2 > a). The decision's seed pass applies the levels and the band locks.
// The indicator refines no further than a.flow_level (C-D92). A finer patch is there for a wall
// band: it may merge whatever its values, and the band's locks, the 2:1 closure and the buffer
// of the merges keep the ones the band needs.
LBM_HD LBM_INLINE void plan_seed(const TreeView& t, uint64_t i, const lbm_indicator_out& v,
                                 const lbm_pool_plan_args& a) {
    if (t.state[i] != ST_REAL) return;
    const int l = t.level[i];
    if (l > a.flow_level) {
        t.dec[i] = a.ratio > 0.0 ? DEC_COK : (uint8_t)0;
        return;
    }
    uint8_t s = 0;
    if (l < a.flow_level && (v.eta >= a.theta || v.d2 > a.acoustic)) s |= DEC_SEED;
    // Written as a comparison with theta so that eta / ratio is the exact threshold at which
    // the request flips (as in lbm-mesh).
    if (a.ratio > 0.0 && v.eta / a.ratio < a.theta && !(4.0 * v.d2 > a.acoustic)) s |= DEC_COK;
    t.dec[i] = s;
}

} // namespace lbm::pool
