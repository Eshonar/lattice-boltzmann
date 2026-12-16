//! Raw declarations of the C ABI in `cxx/include/lbm_pool_step.h`: the multi-level time step
//! on the slots of a node pool (`docs/spec/amr_pool.md` section 13). Keep this file in step
//! with that header: same names, same field order. The safe driver is in the `lbm-pool` crate.

use std::ffi::c_void;

use crate::ffi::{LbmParams, NbrIx};
use crate::pool_ffi::{LbmPoolTreeGpu, LbmPoolTreeView};

pub const LBM_POOL_SLOT_OTHER: u8 = 0;
pub const LBM_POOL_SLOT_REAL: u8 = 1;
pub const LBM_POOL_SLOT_GHOST: u8 = 2;
pub const LBM_POOL_SLOT_COVERED: u8 = 3;
// ==================== load movement: begin (amr_pool.md 14.40)
/// Real cells valid to a depth, computed that far (a window of load movement; the passes of
/// the compressible step alone).
pub const LBM_POOL_SLOT_RING: u8 = 4;
/// A patch another buffer computes in the window: the passes skip it.
pub const LBM_POOL_SLOT_AWAY: u8 = 5;
/// A covered patch in a transit buffer (`docs/spec/load_queue.md` Q-D8): covered for the
/// refluxing, valid to the depths of `LBM_POOL_SLOT_RING` for the passes.
pub const LBM_POOL_SLOT_COVERED_RING: u8 = 6;
// ==================== load movement: end

pub const LBM_POOL_REFLUX_COARSE: i32 = 0;
pub const LBM_POOL_REFLUX_FINE: i32 = 1;
pub const LBM_POOL_REFLUX_APPLY: i32 = 2;

/// `lbm_pool_step_fields`: the slot-indexed fields every level shares.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LbmPoolStepFields {
    pub f: [*mut c_void; 2],
    pub m: *mut f64,
    pub flags: *const u8,
    pub nbr: *const NbrIx,
    pub slot_role: *const u8,
    pub interior: *const u8,
    pub wall_u: *const f64,
    pub n_wall: u32,
    pub kernels: i32,
    pub n_slots: u64,
    /// `[n_slots][3]` slot origins of the body force (`docs/spec/force.md` 2.4), or null.
    pub origin: *const i32,
}

unsafe extern "C" {
    pub fn lbm_pool_cpu_step_prolong(
        f: *const LbmPoolStepFields,
        fine_parity: i32,
        slots: *const u64,
        nodes: *const u64,
        src: *const NbrIx,
        begin: u64,
        end: u64,
        fine: *const LbmParams,
        coarse: *const LbmParams,
        out_fallback: *mut u64,
    ) -> i32;
    pub fn lbm_pool_cpu_step_restrict(
        f: *const LbmPoolStepFields,
        fine_parity: i32,
        coarse_parity: i32,
        slots: *const u64,
        children: *const NbrIx,
        begin: u64,
        end: u64,
        fine: *const LbmParams,
        coarse: *const LbmParams,
    ) -> i32;
    pub fn lbm_pool_cpu_step_reflux(
        t: *const LbmPoolTreeView,
        f: *const LbmPoolStepFields,
        pass: i32,
        arg: i32,
        coarse_parity: i32,
        fine_parity: i32,
        nodes: *const u64,
        begin: u64,
        end: u64,
        acc: *mut f64,
        params: *const LbmParams,
    ) -> i32;
    pub fn lbm_pool_cpu_step_copy(
        f: *const LbmPoolStepFields,
        from: i32,
        to: i32,
        slots: *const u64,
        begin: u64,
        end: u64,
    ) -> i32;
    pub fn lbm_pool_cpu_step_conserve(
        t: *const LbmPoolTreeView,
        f: *const LbmPoolStepFields,
        parity: i32,
        list: *const u64,
        begin: u64,
        end: u64,
        fine: *const LbmParams,
        coarse: *const LbmParams,
    ) -> i32;
    pub fn lbm_pool_cpu_step_owners(
        t: *const LbmPoolTreeView,
        owner: *mut u8,
        n_slots: u64,
        nodes: *const u64,
        slots: *const u64,
        begin: u64,
        end: u64,
    ) -> i32;
    pub fn lbm_pool_cpu_step_merge(
        f: *const LbmPoolStepFields,
        owner: *const u8,
        parity: i32,
        sender: u32,
        slots: *const u64,
        begin: u64,
        end: u64,
        packed: *const c_void,
    ) -> i32;

    pub fn lbm_pool_tree_gpu_step_roles(
        t: *mut LbmPoolTreeGpu,
        role: *mut u8,
        n_slots: u64,
        ranges: *const u64,
        n_levels: u32,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_step_macro(
        t: *mut LbmPoolTreeGpu,
        f: *const LbmPoolStepFields,
        parity: i32,
        begin: u64,
        n: u64,
        params: *const LbmParams,
        counter: *mut u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_step_collide(
        t: *mut LbmPoolTreeGpu,
        f: *const LbmPoolStepFields,
        parity: i32,
        begin: u64,
        n: u64,
        params: *const LbmParams,
        counter: *mut u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_step_prolong(
        t: *mut LbmPoolTreeGpu,
        f: *const LbmPoolStepFields,
        fine_parity: i32,
        begin: u64,
        n: u64,
        table_begin: u64,
        fine: *const LbmParams,
        coarse: *const LbmParams,
        counter: *mut u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_step_restrict(
        t: *mut LbmPoolTreeGpu,
        f: *const LbmPoolStepFields,
        fine_parity: i32,
        coarse_parity: i32,
        begin: u64,
        n: u64,
        table_begin: u64,
        fine: *const LbmParams,
        coarse: *const LbmParams,
        counter: *mut u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_step_reflux(
        t: *mut LbmPoolTreeGpu,
        f: *const LbmPoolStepFields,
        pass: i32,
        arg: i32,
        coarse_parity: i32,
        fine_parity: i32,
        begin: u64,
        n: u64,
        acc: *mut f64,
        params: *const LbmParams,
        counter: *mut u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_step_copy(
        t: *mut LbmPoolTreeGpu,
        f: *const LbmPoolStepFields,
        from: i32,
        to: i32,
        begin: u64,
        n: u64,
        counter: *mut u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_step_conserve(
        t: *mut LbmPoolTreeGpu,
        f: *const LbmPoolStepFields,
        parity: i32,
        begin: u64,
        n: u64,
        fine: *const LbmParams,
        coarse: *const LbmParams,
        counter: *mut u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_step_owners(t: *mut LbmPoolTreeGpu, owner: *mut u8, n_slots: u64, n_patches: u64) -> i32;
    pub fn lbm_pool_tree_gpu_step_merge(
        t: *mut LbmPoolTreeGpu,
        f: *const LbmPoolStepFields,
        owner: *const u8,
        parity: i32,
        sender: u32,
        slots: *const u64,
        n: u64,
        packed: *const c_void,
        counter: *mut u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_step_sync(
        t: *mut LbmPoolTreeGpu,
        counter: *mut u64,
        out_count: *mut u64,
    ) -> i32;
}
