//! Raw declarations of the C ABI in `cxx/include/lbm_pool_plan.h`: the threshold search of a
//! regrid of device-resident AMR (`docs/spec/amr_pool.md` 6.8). Keep this file in step with
//! that header: same names, same field order. The safe driver is in the `lbm-pool` crate.

use crate::indicator_ffi::LbmIndicatorOut;
use crate::pool_ffi::{LbmPoolTreeGpu, LbmPoolTreeView};

/// `LBM_POOL_PLAN_BAND`: `j` of a patch whose values the band mask cleared.
pub const LBM_POOL_PLAN_BAND: i32 = -2;

/// `lbm_pool_plan_args`: the thresholds of one evaluation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LbmPoolPlanArgs {
    pub theta: f64,
    pub ratio: f64,
    pub acoustic: f64,
    pub flow_level: i32,
    pub reserved: i32,
}

unsafe extern "C" {
    pub fn lbm_pool_cpu_plan_mask(
        t: *const LbmPoolTreeView,
        list: *const u64,
        begin: u64,
        end: u64,
        ind: *mut LbmIndicatorOut,
        out_count: *mut u64,
    ) -> i32;
    pub fn lbm_pool_cpu_plan_seed(
        t: *const LbmPoolTreeView,
        list: *const u64,
        begin: u64,
        end: u64,
        ind: *const LbmIndicatorOut,
        a: *const LbmPoolPlanArgs,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_plan_mask(
        t: *mut LbmPoolTreeGpu,
        list: i32,
        begin: u64,
        n: u64,
        ind: *mut LbmIndicatorOut,
        out_count: *mut u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_plan_seed(
        t: *mut LbmPoolTreeGpu,
        list: i32,
        begin: u64,
        n: u64,
        ind: *const LbmIndicatorOut,
        a: *const LbmPoolPlanArgs,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_copy_nodes(dst: *mut LbmPoolTreeGpu, src: *const LbmPoolTreeGpu) -> i32;
    pub fn lbm_pool_tree_gpu_list_ptr(
        t: *mut LbmPoolTreeGpu,
        list: i32,
        out: *mut *const u64,
        out_len: *mut u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_table_ptr(
        t: *mut LbmPoolTreeGpu,
        table: i32,
        out: *mut *const i64,
        out_len: *mut u64,
    ) -> i32;
}
