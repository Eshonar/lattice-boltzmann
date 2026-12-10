//! The pool on a CUDA device: a handle of `lbm_pool.h` (live flags, free list, scratch and a
//! stream of its own on one device). Every call waits for its work.

use std::ptr::NonNull;

use lbm_kernels::pool_ffi as ffi;
use lbm_kernels::{GpuLevel, KernelError, Storage, check};

use crate::{Alloc, Round, SlotPool};

/// The slot allocator of one pool on a CUDA device.
pub struct GpuSlots {
    raw: NonNull<ffi::LbmPoolGpu>,
    device: i32,
}

// SAFETY: the handle owns its device resources and every library call selects the device for
// the calling thread first; `&mut self` on every call that queues work keeps calls apart.
unsafe impl Send for GpuSlots {}

impl GpuSlots {
    /// A pool of `capacity` free slots (mark 0) on `device`.
    pub fn new(device: i32, capacity: u64) -> Result<Self, KernelError> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        check(unsafe { ffi::lbm_pool_gpu_create(device, capacity, &mut raw) })?;
        let raw = NonNull::new(raw)
            .ok_or_else(|| KernelError::invalid("GpuSlots: library returned a null handle"))?;
        Ok(GpuSlots { raw, device })
    }

    pub fn device(&self) -> i32 {
        self.device
    }

    fn state(&self) -> (u64, u64) {
        let (mut capacity, mut hwm) = (0u64, 0u64);
        // SAFETY: live handle, valid out pointers; the call reads host fields only.
        let rc = unsafe { ffi::lbm_pool_gpu_state(self.raw.as_ptr(), &mut capacity, &mut hwm) };
        debug_assert_eq!(rc, lbm_kernels::ffi::LBM_OK);
        (capacity, hwm)
    }

    /// Sum of the stored values of the patches `slots` of the source F buffer of `level`, as
    /// [`crate::cpu_patch_sum`]. The level must store 64-bit integers ([`Storage::Fx64`]) and
    /// live on the pool's device; its queued work is waited for first.
    pub fn patch_sum(&mut self, level: &mut GpuLevel, slots: &[u64]) -> Result<i128, KernelError> {
        if !matches!(level.storage(), Storage::Fx64 { .. }) {
            return Err(KernelError::invalid(
                "GpuSlots::patch_sum: the level does not store integers",
            ));
        }
        if level.device() != self.device {
            return Err(KernelError::invalid(format!(
                "GpuSlots::patch_sum: level on device {}, pool on device {}",
                level.device(),
                self.device
            )));
        }
        level.sync()?;
        let view = level.view()?;
        // SAFETY: f_src is the level's source F buffer of n_patches patches of 8-byte slots,
        // complete after the sync, and the level is borrowed for the whole call.
        unsafe { self.patch_sum_raw(view.f_src.cast_const().cast(), view.n_patches as u64, slots) }
    }

    /// [`GpuSlots::patch_sum`] for any F buffer in device memory.
    ///
    /// # Safety
    /// `f` must be a device pointer on the pool's device to `n_patches` patches of 64-bit
    /// integer slots, complete when the call starts and unchanged until it returns.
    pub unsafe fn patch_sum_raw(
        &mut self,
        f: *const i64,
        n_patches: u64,
        slots: &[u64],
    ) -> Result<i128, KernelError> {
        let mut s = ffi::LbmPoolI128::default();
        // SAFETY: live handle; the caller vouches for `f`; `slots` holds slots.len() entries.
        check(unsafe {
            ffi::lbm_pool_gpu_patch_sum(
                self.raw.as_ptr(),
                f,
                n_patches,
                slots.as_ptr(),
                slots.len() as u64,
                &mut s,
            )
        })?;
        Ok(s.get())
    }
}

impl Drop for GpuSlots {
    fn drop(&mut self) {
        // SAFETY: the handle came from lbm_pool_gpu_create and is not used again.
        let _ = unsafe { ffi::lbm_pool_gpu_destroy(self.raw.as_ptr()) };
    }
}

impl SlotPool for GpuSlots {
    fn capacity(&self) -> u64 {
        self.state().0
    }

    fn hwm(&self) -> u64 {
        self.state().1
    }

    fn grow(&mut self, capacity: u64) -> Result<(), KernelError> {
        // SAFETY: live handle.
        check(unsafe { ffi::lbm_pool_gpu_grow(self.raw.as_ptr(), capacity) })
    }

    fn restore(&mut self, live: &[u8]) -> Result<(), KernelError> {
        // SAFETY: live handle; `live` holds live.len() flags.
        check(unsafe {
            ffi::lbm_pool_gpu_restore(self.raw.as_ptr(), live.as_ptr(), live.len() as u64)
        })
    }

    fn live(&mut self) -> Result<Vec<u8>, KernelError> {
        let n = self.capacity();
        let mut out = vec![0u8; n as usize];
        // SAFETY: live handle; `out` holds n flags.
        check(unsafe { ffi::lbm_pool_gpu_live(self.raw.as_ptr(), out.as_mut_ptr(), 0, n) })?;
        Ok(out)
    }

    fn free_list(&mut self) -> Result<Vec<u64>, KernelError> {
        let mut n_free = 0u64;
        // SAFETY: live handle; a null list asks for the count only.
        check(unsafe {
            ffi::lbm_pool_gpu_free_list(self.raw.as_ptr(), std::ptr::null_mut(), 0, &mut n_free)
        })?;
        let mut out = vec![0u64; n_free as usize];
        // SAFETY: as above; `out` has room for n_free entries.
        check(unsafe {
            ffi::lbm_pool_gpu_free_list(self.raw.as_ptr(), out.as_mut_ptr(), n_free, &mut n_free)
        })?;
        debug_assert_eq!(n_free as usize, out.len());
        Ok(out)
    }

    fn scan(&mut self, counts: &[u64]) -> Result<Vec<u64>, KernelError> {
        let mut out = vec![0u64; counts.len() + 1];
        // SAFETY: live handle; `counts` holds n entries and `out` n + 1.
        check(unsafe {
            ffi::lbm_pool_gpu_scan(
                self.raw.as_ptr(),
                counts.as_ptr(),
                counts.len() as u64,
                out.as_mut_ptr(),
            )
        })?;
        Ok(out)
    }

    fn allocate(&mut self, counts: &[u64]) -> Result<Alloc, KernelError> {
        let (mut total, mut available, mut done) = (0u64, 0u64, 0i32);
        // SAFETY: live handle; `counts` holds n entries; valid out pointers.
        check(unsafe {
            ffi::lbm_pool_gpu_allocate(
                self.raw.as_ptr(),
                counts.as_ptr(),
                counts.len() as u64,
                &mut total,
                &mut available,
                &mut done,
            )
        })?;
        Ok(if done != 0 {
            Alloc::Done { total }
        } else {
            Alloc::Short {
                needed: total,
                available,
            }
        })
    }

    fn round(&mut self) -> Result<Round, KernelError> {
        let (mut n, mut total) = (0u64, 0u64);
        // SAFETY: live handle, valid out pointers.
        check(unsafe { ffi::lbm_pool_gpu_round_sizes(self.raw.as_ptr(), &mut n, &mut total) })?;
        let mut offsets = vec![0u64; n as usize + 1];
        // SAFETY: live handle; `offsets` holds n + 1 entries.
        check(unsafe {
            ffi::lbm_pool_gpu_round_offsets(self.raw.as_ptr(), offsets.as_mut_ptr(), n + 1)
        })?;
        let mut slots = vec![0u64; total as usize];
        // SAFETY: live handle; `slots` holds `total` entries.
        check(unsafe {
            ffi::lbm_pool_gpu_round_slots(self.raw.as_ptr(), slots.as_mut_ptr(), total)
        })?;
        Ok(Round { offsets, slots })
    }

    fn release(&mut self, slots: &[u64]) -> Result<(), KernelError> {
        // SAFETY: live handle; `slots` holds slots.len() entries.
        check(unsafe {
            ffi::lbm_pool_gpu_release(self.raw.as_ptr(), slots.as_ptr(), slots.len() as u64)
        })
    }
}

/// Exclusive scan on `device` of `n + 1` generated counts (2, 1, 0 repeating) compared with
/// its closed form inside the kernel: `(the scan's last entry, entries that differ)`. With
/// `n` past 2^32 this checks the 64-bit item count and 64-bit sums of the GPU scan without
/// memory for the items.
pub fn gpu_scan64_selftest(device: i32, n: u64) -> Result<(u64, u64), KernelError> {
    let (mut total, mut bad) = (0u64, 0u64);
    // SAFETY: valid out pointers.
    check(unsafe { ffi::lbm_pool_gpu_selftest_scan64(device, n, &mut total, &mut bad) })?;
    Ok((total, bad))
}
