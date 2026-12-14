//! Plain device memory for the drivers of this crate (indicator, data move): an allocation on
//! one CUDA device, freed on drop, with blocking copies to and from host slices.

use std::alloc::Layout;
use std::ffi::c_void;

use crate::memory::{Buffer, Cuda, Memory, check_range};

use lbm_kernels::indicator_ffi as ffi;
use lbm_kernels::{KernelError, check};

/// Device memory of one device, freed on drop.
pub struct DeviceBuf {
    device: i32,
    ptr: *mut c_void,
    bytes: usize,
}

// SAFETY: the buffer is plain device memory owned by this value; every call selects the
// device first.
unsafe impl Send for DeviceBuf {}

impl DeviceBuf {
    pub(crate) fn new(device: i32, bytes: usize) -> Result<Self, KernelError> {
        let layout = Layout::array::<u8>(bytes)
            .map_err(|_| KernelError::invalid("CUDA buffer size overflow"))?;
        Cuda(device).allocate(layout)
    }

    pub(crate) fn allocate(device: i32, bytes: usize) -> Result<Self, KernelError> {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: out pointer valid.
        check(unsafe { ffi::lbm_indicator_gpu_alloc(device, bytes as u64, &mut ptr) })?;
        Ok(DeviceBuf { device, ptr, bytes })
    }

    /// A buffer holding a copy of `src`.
    pub(crate) fn with<T: Copy>(device: i32, src: &[T]) -> Result<Self, KernelError> {
        let bytes = std::mem::size_of_val(src);
        let b = DeviceBuf::new(device, bytes)?;
        b.write(0, src)?;
        Ok(b)
    }

    /// A buffer of `n` entries that all hold `value`, written piece by piece: the host holds
    /// one piece of it, never the whole (amr_pool.md 14.39, C-D49).
    pub(crate) fn filled<T: Copy>(device: i32, n: usize, value: T) -> Result<Self, KernelError> {
        let layout =
            Layout::array::<T>(n).map_err(|_| KernelError::invalid("CUDA field size overflow"))?;
        let b = Cuda(device).allocate(layout)?;
        b.fill_tail(0, n, value)?;
        Ok(b)
    }

    /// The old prefix copied in bounded pieces, then the new entries initialized.
    pub(crate) fn grown<T: lbm_kernels::gpu::Plain>(
        &self,
        n: usize,
        value: T,
    ) -> Result<Self, KernelError> {
        let layout =
            Layout::array::<T>(n).map_err(|_| KernelError::invalid("CUDA field size overflow"))?;
        let buf = Cuda(self.device).grow(self, layout)?;
        buf.fill_tail(self.bytes / size_of::<T>(), n, value)?;
        Ok(buf)
    }

    fn fill_tail<T: Copy>(&self, mut at: usize, n: usize, value: T) -> Result<(), KernelError> {
        let piece = ((8usize << 20) / size_of::<T>().max(1)).max(1);
        let src = vec![value; piece.min(n - at)];
        while at < n {
            let k = piece.min(n - at);
            self.write(at, &src[..k])?;
            at += k;
        }
        Ok(())
    }

    /// Copies the first `size_of_val(dst)` bytes to `dst`.
    pub(crate) fn read<T: Copy>(&self, dst: &mut [T]) -> Result<(), KernelError> {
        let bytes = std::mem::size_of_val(dst);
        self.download(0, dst.as_mut_ptr().cast(), bytes)
    }

    fn download(&self, at: usize, dst: *mut c_void, bytes: usize) -> Result<(), KernelError> {
        check_range(self.bytes, at, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: both callers supply a writable slice of exactly this length.
        check(unsafe {
            ffi::lbm_indicator_gpu_copy(self.device, dst, self.ptr.byte_add(at), bytes as u64, 0)
        })
    }

    /// Copies `src` to entries `at ..` (entries of `T`).
    pub(crate) fn write<T: Copy>(&self, at: usize, src: &[T]) -> Result<(), KernelError> {
        let bytes = std::mem::size_of_val(src);
        let off = at
            .checked_mul(size_of::<T>())
            .ok_or_else(|| KernelError::invalid("CUDA offset overflow"))?;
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

impl Buffer for DeviceBuf {
    fn bytes(&self) -> usize {
        self.bytes
    }

    fn host(&self) -> Option<&[u8]> {
        None
    }

    fn read_at(&self, offset: usize, out: &mut [u8]) -> Result<(), KernelError> {
        self.download(offset, out.as_mut_ptr().cast(), out.len())
    }

    fn write_at(&mut self, offset: usize, data: &[u8]) -> Result<(), KernelError> {
        self.write(offset, data)
    }
}
