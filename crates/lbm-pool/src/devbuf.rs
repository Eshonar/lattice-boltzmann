//! Plain device memory for the drivers of this crate (indicator, data move): an allocation on
//! one CUDA device, freed on drop, with blocking copies to and from host slices.

use std::ffi::c_void;

use lbm_kernels::indicator_ffi as ffi;
use lbm_kernels::{KernelError, check};

/// Device memory of one device, freed on drop.
pub(crate) struct DeviceBuf {
    device: i32,
    ptr: *mut c_void,
    bytes: usize,
}

// SAFETY: the buffer is plain device memory owned by this value; every call selects the
// device first.
unsafe impl Send for DeviceBuf {}

impl DeviceBuf {
    pub(crate) fn new(device: i32, bytes: usize) -> Result<Self, KernelError> {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: out pointer valid.
        check(unsafe { ffi::lbm_indicator_gpu_alloc(device, bytes as u64, &mut ptr) })?;
        Ok(DeviceBuf { device, ptr, bytes })
    }

    /// A buffer holding a copy of `src`.
    pub(crate) fn with<T: Copy>(device: i32, src: &[T]) -> Result<Self, KernelError> {
        let bytes = std::mem::size_of_val(src);
        let b = DeviceBuf::new(device, bytes)?;
        // SAFETY: the device buffer holds `bytes`, the host slice too.
        check(unsafe {
            ffi::lbm_indicator_gpu_copy(device, b.ptr, src.as_ptr() as *const c_void, bytes as u64, 1)
        })?;
        Ok(b)
    }

    /// A buffer of `n` entries that all hold `value`, written piece by piece: the host holds
    /// one piece of it, never the whole (amr_pool.md 14.39, C-D49).
    pub(crate) fn filled<T: Copy>(device: i32, n: usize, value: T) -> Result<Self, KernelError> {
        // entries of one piece: 8 MiB
        let piece = ((8usize << 20) / std::mem::size_of::<T>().max(1)).max(1);
        let b = DeviceBuf::new(device, n * std::mem::size_of::<T>())?;
        let src = vec![value; piece.min(n)];
        let mut at = 0;
        while at < n {
            let k = piece.min(n - at);
            b.write(at, &src[..k])?;
            at += k;
        }
        Ok(b)
    }

    /// Copies the first `size_of_val(dst)` bytes to `dst`.
    pub(crate) fn read<T: Copy>(&self, dst: &mut [T]) -> Result<(), KernelError> {
        let bytes = std::mem::size_of_val(dst);
        if bytes > self.bytes {
            return Err(KernelError::invalid(format!(
                "DeviceBuf::read: {bytes} bytes from a buffer of {}",
                self.bytes
            )));
        }
        // SAFETY: both hold `bytes`.
        check(unsafe {
            ffi::lbm_indicator_gpu_copy(self.device, dst.as_mut_ptr() as *mut c_void, self.ptr, bytes as u64, 0)
        })
    }

    /// Copies `src` to entries `at ..` (entries of `T`).
    pub(crate) fn write<T: Copy>(&self, at: usize, src: &[T]) -> Result<(), KernelError> {
        let bytes = std::mem::size_of_val(src);
        let off = at * std::mem::size_of::<T>();
        if off > self.bytes || bytes > self.bytes - off {
            return Err(KernelError::invalid(format!(
                "DeviceBuf::write: {bytes} bytes at {off} into a buffer of {}",
                self.bytes
            )));
        }
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: the device range [off, off + bytes) lies in the buffer; the host slice holds
        // `bytes`.
        check(unsafe {
            ffi::lbm_indicator_gpu_copy(
                self.device,
                (self.ptr as *mut u8).add(off) as *mut c_void,
                src.as_ptr() as *const c_void,
                bytes as u64,
                1,
            )
        })
    }

    /// The size of the allocation.
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn ptr(&self) -> *mut c_void {
        self.ptr
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        // SAFETY: allocated by lbm_indicator_gpu_alloc on this device.
        let _ = unsafe { ffi::lbm_indicator_gpu_free(self.device, self.ptr) };
    }
}
