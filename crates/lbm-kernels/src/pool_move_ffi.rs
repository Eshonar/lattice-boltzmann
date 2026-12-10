//! Raw declarations of the C ABI in `cxx/include/lbm_pool_move.h`: the data move of a regrid
//! of device-resident AMR (`docs/spec/amr_pool.md` section 6.3). Keep this file in step with
//! that header: same names, same field order. The safe driver is in the `lbm-pool` crate.

use std::ffi::c_void;

use crate::error::KernelError;
use crate::ffi::{LbmParams, NbrIx};
use crate::params::{Arithmetic, Params, Storage};
use crate::pool_ffi::{LbmPoolTreeGpu, LbmPoolTreeView};

/// `lbm_pool_move_fields`: slot-indexed buffers of the data pool.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LbmPoolMoveFields {
    pub f: *mut c_void,
    pub m: *const f64,
    pub flags: *const u8,
    pub nbr_old: *const NbrIx,
    pub n_slots: u64,
    /// `[n_slots][3]` slot origins of the body force (`docs/spec/force.md` 2.4), or null.
    pub origin: *const i32,
}

/// The parameters of a level for the move: fp64 arithmetic on slots of `storage`, as the
/// level coupling (`coupling.rs`) uses them; integer arithmetic is refused.
pub fn move_params(params: &Params, storage: Storage) -> Result<LbmParams, KernelError> {
    if !matches!(params.arithmetic, Arithmetic::Fp64) {
        return Err(KernelError::invalid(
            "move: integer arithmetic is not supported by the level coupling yet",
        ));
    }
    Ok(params.to_ffi_fp64(storage))
}

unsafe extern "C" {
    pub fn lbm_pool_cpu_move(
        t: *const LbmPoolTreeView,
        f: *const LbmPoolMoveFields,
        list: *const u64,
        begin: u64,
        end: u64,
        own: *const LbmParams,
        coarse: *const LbmParams,
        finer: *const LbmParams,
        out_fallback: *mut u64,
    ) -> i32;
    pub fn lbm_pool_tree_gpu_save_rows(t: *mut LbmPoolTreeGpu) -> i32;
    pub fn lbm_pool_tree_gpu_move(
        t: *mut LbmPoolTreeGpu,
        f: *const LbmPoolMoveFields,
        list: i32,
        begin: u64,
        n: u64,
        own: *const LbmParams,
        coarse: *const LbmParams,
        finer: *const LbmParams,
        out_fallback: *mut u64,
    ) -> i32;
}
