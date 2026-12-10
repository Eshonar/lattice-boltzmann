//! Declarations of the C ABI in `cxx/include/fxk_capi.h`.

use std::ffi::c_char;

pub const FXK_OK: i32 = 0;
pub const FXK_ERR_INVALID_ARG: i32 = 1;

pub const FXK_MODE_FULL: i32 = 0;
pub const FXK_MODE_STREAM_ONLY: i32 = 1;

pub const FXK_BUF_F_SRC: i32 = 0;
pub const FXK_BUF_M: i32 = 2;
pub const FXK_BUF_FLAGS: i32 = 3;
pub const FXK_BUF_NBR: i32 = 4;
pub const FXK_BUF_WALL_U: i32 = 5;

pub const FXK_MAX_WALLS: usize = 254;

/// `fxk_consts`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxkConsts {
    pub s: i32,
    pub w: i32,
    pub blend: i32,
    pub correction: i32,
    pub defect: i32,
    pub mode: i32,
    pub grad: i32,
    pub wale: i32,
    pub omega2_given: i32,
    pub check: i32,
    pub one: i64,
    pub third: i64,
    pub ninth: i64,
    pub two_ninths: i64,
    pub two_thirds: i64,
    pub four_thirds: i64,
    pub inv27: i64,
    pub four_ninths: i64,
    pub inv36: i64,
    pub one_m_w1: i64,
    pub one_m_w2: i64,
    pub inv_w1: i64,
    pub inv_w2: i64,
    pub inv_3w1: i64,
    pub two_9w2: i64,
    pub half_w1: i64,
    pub half_w2: i64,
    pub one_m_hw1: i64,
    pub one_m_hw2: i64,
    pub sigma_c: i64,
    pub k: [[i64; 9]; 3],
    pub kick: [i64; 3],
    pub c_w: f64,
    pub nu: f64,
    pub r_zeta: f64,
    pub small_ulp: f64,
    pub unit_scale: f64,
}

/// `fxk_view`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FxkView {
    pub f_src: *const i64,
    pub f_dst: *mut i64,
    pub m: *mut i64,
    pub flags: *const u8,
    pub nbr: *const i32,
    pub wall_u: *const i64,
    pub range: *mut u32,
}

/// Opaque `fxk_gpu_box`.
#[repr(C)]
pub struct FxkGpuBox {
    _private: [u8; 0],
}

unsafe extern "C" {
    pub fn fxk_last_error() -> *const c_char;
    pub fn fxk_cpu_macro(
        view: *const FxkView,
        consts: *const FxkConsts,
        patch_begin: u32,
        patch_end: u32,
        out_range: *mut u32,
    ) -> i32;
    pub fn fxk_cpu_collide_push(
        view: *const FxkView,
        consts: *const FxkConsts,
        patch_begin: u32,
        patch_end: u32,
        out_range: *mut u32,
    ) -> i32;
    pub fn fxk_gpu_create(device: i32, n_patches: u32, out_box: *mut *mut FxkGpuBox) -> i32;
    pub fn fxk_gpu_destroy(gpu_box: *mut FxkGpuBox) -> i32;
    pub fn fxk_gpu_bytes(gpu_box: *const FxkGpuBox, out_bytes: *mut u64) -> i32;
    pub fn fxk_gpu_upload(gpu_box: *mut FxkGpuBox, buffer: i32, host: *const u8) -> i32;
    pub fn fxk_gpu_download(gpu_box: *mut FxkGpuBox, buffer: i32, host: *mut u8) -> i32;
    pub fn fxk_gpu_macro(gpu_box: *mut FxkGpuBox, consts: *const FxkConsts) -> i32;
    pub fn fxk_gpu_collide_push(gpu_box: *mut FxkGpuBox, consts: *const FxkConsts) -> i32;
    pub fn fxk_gpu_swap(gpu_box: *mut FxkGpuBox) -> i32;
    pub fn fxk_gpu_sync(gpu_box: *mut FxkGpuBox) -> i32;
    pub fn fxk_gpu_range(gpu_box: *mut FxkGpuBox, out_range: *mut u32, clear: i32) -> i32;
    pub fn fxk_gpu_timer_start(gpu_box: *mut FxkGpuBox) -> i32;
    pub fn fxk_gpu_timer_stop(gpu_box: *mut FxkGpuBox, out_seconds: *mut f64) -> i32;
}
