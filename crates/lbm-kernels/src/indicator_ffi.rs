//! Raw declarations of the C ABI in `cxx/include/lbm_indicator.h`: the refinement indicator
//! of device-resident AMR (`docs/spec/amr_pool.md` section 12). Keep this file in step with
//! that header: same names, same field order. The safe types are in the `lbm-pool` crate.

use crate::comp::CompParams;
use crate::ffi::NbrIx;

/// `lbm_indicator_view`: the buffers of one level (host or device memory).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LbmIndicatorView {
    pub m: *const f64,
    pub flags: *const u8,
    pub nbr: *const NbrIx,
    pub lap: *mut f64,
    pub lap_ok: *mut u8,
    pub n_patches: u64,
    pub n_macro: i32,
    pub reserved: i32,
}

/// `lbm_indicator_params`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LbmIndicatorParams {
    pub amp_min: f64,
    pub kappa2: f64,
    pub rho_weight2: f64,
    pub theta_weight2: f64,
    pub comp: CompParams,
}

/// `lbm_indicator_out`: what one patch asks for.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LbmIndicatorOut {
    pub eta: f64,
    pub d2: f64,
    pub amp2: f64,
    pub j: i32,
    pub shock: i32,
}

unsafe extern "C" {
    pub fn lbm_indicator_cpu_lap(
        v: *const LbmIndicatorView,
        a: *const LbmIndicatorParams,
        begin: u64,
        end: u64,
    ) -> i32;
    pub fn lbm_indicator_cpu_patches(
        v: *const LbmIndicatorView,
        a: *const LbmIndicatorParams,
        list: *const u64,
        begin: u64,
        end: u64,
        out: *mut LbmIndicatorOut,
    ) -> i32;
    pub fn lbm_indicator_gpu_run(
        device: i32,
        v: *const LbmIndicatorView,
        a: *const LbmIndicatorParams,
        list: *const u64,
        n: u64,
        out: *mut LbmIndicatorOut,
    ) -> i32;
    pub fn lbm_indicator_gpu_alloc(device: i32, bytes: u64, out_ptr: *mut *mut std::ffi::c_void) -> i32;
    pub fn lbm_indicator_gpu_free(device: i32, ptr: *mut std::ffi::c_void) -> i32;
    pub fn lbm_indicator_gpu_copy(
        device: i32,
        dst: *mut std::ffi::c_void,
        src: *const std::ffi::c_void,
        bytes: u64,
        to_device: i32,
    ) -> i32;
}
