//! Raw declarations of the C ABI in `cxx/include/lbm_pool_move_comp.h`: the compressible part
//! of the data move of a regrid of device-resident AMR (`docs/spec/amr_pool.md` 6.9). Keep this
//! file in step with that header: same names, same field order. The safe driver is in the
//! `lbm-pool` crate.

use crate::ffi::NbrIx;
use crate::pool_ffi::{LbmPoolTreeGpu, LbmPoolTreeView};

/// `lbm_pool_comp_move_fields`: slot-indexed buffers of the compressible state.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LbmPoolCompMoveFields {
    pub e: *mut i64,
    pub r: *mut u32,
    pub a: *mut f64,
    pub m: *const f64,
    pub flags: *const u8,
    pub nbr_old: *const NbrIx,
    pub n_slots: u64,
    pub n_macro: i32,
    pub levels_below: i32,
}

unsafe extern "C" {
    pub fn lbm_pool_cpu_move_comp(
        t: *const LbmPoolTreeView,
        f: *const LbmPoolCompMoveFields,
        list: *const u64,
        begin: u64,
        end: u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_move_comp(
        t: *mut LbmPoolTreeGpu,
        f: *const LbmPoolCompMoveFields,
        list: i32,
        begin: u64,
        n: u64,
    ) -> i32;
}
