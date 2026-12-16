//! Raw declarations of the C ABI in `cxx/include/lbm_pool_multi.h`: the slot exchange between
//! devices of device-resident AMR (`docs/spec/amr_pool.md` 8.4). Keep this file in step with
//! that header: same names, same argument order. The safe driver is in the `lbm-pool` crate.

use std::ffi::c_void;

unsafe extern "C" {
    pub fn lbm_pool_cpu_gather_rows(
        base: *const c_void,
        row_bytes: u64,
        n_rows: u64,
        slots: *const u64,
        begin: u64,
        end: u64,
        packed: *mut c_void,
    ) -> i32;
    pub fn lbm_pool_cpu_scatter_rows(
        base: *mut c_void,
        row_bytes: u64,
        n_rows: u64,
        slots: *const u64,
        begin: u64,
        end: u64,
        packed: *const c_void,
    ) -> i32;
    pub fn lbm_pool_gpu_gather_rows(
        device: i32,
        base: *const c_void,
        row_bytes: u64,
        n_rows: u64,
        slots: *const u64,
        n: u64,
        packed: *mut c_void,
    ) -> i32;
    pub fn lbm_pool_gpu_scatter_rows(
        device: i32,
        base: *mut c_void,
        row_bytes: u64,
        n_rows: u64,
        slots: *const u64,
        n: u64,
        packed: *const c_void,
    ) -> i32;
    pub fn lbm_pool_gpu_rows_queue(
        device: i32,
        stream: *mut c_void,
        base: *mut c_void,
        row_bytes: u64,
        n_rows: u64,
        slots: *const u64,
        n: u64,
        packed: *mut c_void,
        gather: i32,
        bad: *mut u32,
    ) -> i32;
}
