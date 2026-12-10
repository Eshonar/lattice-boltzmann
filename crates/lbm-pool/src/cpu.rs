//! The pool on the CPU: every pass is a set of ranges on threads (`split.rs`) calling the C
//! entry points of `lbm_pool.h`; range results are joined in range order by integer
//! additions, so the results equal the GPU's bit for bit.

use lbm_kernels::level::F_PER_PATCH;
use lbm_kernels::pool_ffi as ffi;
use lbm_kernels::{KernelError, check};

use crate::split::{Shared, Split, run};
use crate::{Alloc, Round, SlotPool};

/// The slot allocator of one pool in host memory.
#[derive(Clone, Debug)]
pub struct CpuSlots {
    live: Vec<u8>,
    hwm: u64,
    split: Split,
    round: Option<Round>,
}

impl CpuSlots {
    /// Takes the live flags and the mark of `src`, the capacity raised to src's (the trial tree
    /// of the threshold search). No round is left.
    pub(crate) fn copy_state_from(&mut self, src: &CpuSlots) {
        let n = self.live.len().max(src.live.len());
        self.live.clear();
        self.live.extend_from_slice(&src.live);
        self.live.resize(n, 0);
        self.hwm = src.hwm;
        self.round = None;
    }

    /// A pool of `capacity` free slots (mark 0) whose passes are split as `split`.
    pub fn new(capacity: u64, split: Split) -> Result<Self, KernelError> {
        Ok(CpuSlots {
            live: vec![0; to_len(capacity, "CpuSlots::new")?],
            hwm: 0,
            split,
            round: None,
        })
    }

    pub fn split(&self) -> Split {
        self.split
    }

    pub fn set_split(&mut self, split: Split) {
        self.split = split;
    }

    /// Sums of `counts` per range of the split, and their total.
    fn range_sums(&self, counts: &[u64]) -> Result<(Vec<u64>, u64), KernelError> {
        let n = counts.len() as u64;
        let sums = run(n, self.split, |_, b, e| {
            let mut s = 0u64;
            // SAFETY: [b, e) lies in `counts`; valid out pointer.
            check(unsafe { ffi::lbm_pool_cpu_count_sum(counts.as_ptr(), b, e, &mut s) })?;
            Ok(s)
        })?;
        exclusive(&sums, "the counts")
    }

    fn build_free_list(&self) -> Result<Vec<u64>, KernelError> {
        let live = &self.live[..self.hwm as usize];
        let counts = run(self.hwm, self.split, |_, b, e| {
            let mut c = 0u64;
            // SAFETY: [b, e) lies in `live`; valid out pointer.
            check(unsafe { ffi::lbm_pool_cpu_free_count(live.as_ptr(), b, e, &mut c) })?;
            Ok(c)
        })?;
        let (bases, n_free) = exclusive(&counts, "the free flags")?;
        let mut free = vec![0u64; n_free as usize];
        let out = Shared::new(free.as_mut_ptr());
        run(self.hwm, self.split, |k, b, e| {
            // SAFETY: range k writes free[bases[k] ..] up to the next range's base, which is
            // within `free` and written by no other range.
            check(unsafe {
                ffi::lbm_pool_cpu_free_scatter(live.as_ptr(), b, e, bases[k], out.get())
            })
        })?;
        Ok(free)
    }
}

impl SlotPool for CpuSlots {
    fn capacity(&self) -> u64 {
        self.live.len() as u64
    }

    fn hwm(&self) -> u64 {
        self.hwm
    }

    fn grow(&mut self, capacity: u64) -> Result<(), KernelError> {
        let len = to_len(capacity, "CpuSlots::grow")?;
        if len > self.live.len() {
            self.live.resize(len, 0);
        }
        Ok(())
    }

    fn restore(&mut self, live: &[u8]) -> Result<(), KernelError> {
        if live.len() > self.live.len() {
            return Err(KernelError::invalid(format!(
                "CpuSlots::restore: mark {}, capacity {}",
                live.len(),
                self.live.len()
            )));
        }
        if let Some(i) = live.iter().position(|&v| v > 1) {
            return Err(KernelError::invalid(format!(
                "CpuSlots::restore: live flag {} at {i}",
                live[i]
            )));
        }
        self.live[..live.len()].copy_from_slice(live);
        self.live[live.len()..].fill(0);
        self.hwm = live.len() as u64;
        self.round = None;
        Ok(())
    }

    fn live(&mut self) -> Result<Vec<u8>, KernelError> {
        Ok(self.live.clone())
    }

    fn free_list(&mut self) -> Result<Vec<u64>, KernelError> {
        self.build_free_list()
    }

    fn scan(&mut self, counts: &[u64]) -> Result<Vec<u64>, KernelError> {
        self.round = None;
        let (bases, total) = self.range_sums(counts)?;
        scan_with(counts, &bases, total, self.split)
    }

    fn allocate(&mut self, counts: &[u64]) -> Result<Alloc, KernelError> {
        self.round = None;
        let (bases, total) = self.range_sums(counts)?;
        let free = self.build_free_list()?;
        let n_free = free.len() as u64;
        let available = n_free + (self.capacity() - self.hwm);
        if total > available {
            return Ok(Alloc::Short {
                needed: total,
                available,
            });
        }
        let offsets = scan_with(counts, &bases, total, self.split)?;
        let mut slots = vec![0u64; total as usize];
        let out = Shared::new(slots.as_mut_ptr());
        let hwm = self.hwm;
        run(total, self.split, |_, b, e| {
            // SAFETY: range [b, e) of `slots`, written by this range only.
            check(unsafe { ffi::lbm_pool_cpu_assign(free.as_ptr(), n_free, hwm, b, e, out.get()) })
        })?;
        let live = Shared::new(self.live.as_mut_ptr());
        let taken = &slots;
        run(total, self.split, |_, b, e| {
            // SAFETY: the slots of a round are distinct and below the capacity (free slots
            // below the mark, then the slots from the mark up to at most the capacity), so no
            // two ranges write the same flag.
            check(unsafe { ffi::lbm_pool_cpu_set_live(live.get(), taken.as_ptr(), b, e, 1) })
        })?;
        self.hwm += total.saturating_sub(n_free);
        self.round = Some(Round { offsets, slots });
        Ok(Alloc::Done { total })
    }

    fn round(&mut self) -> Result<Round, KernelError> {
        self.round
            .clone()
            .ok_or_else(|| KernelError::invalid("CpuSlots::round: no round"))
    }

    fn release(&mut self, slots: &[u64]) -> Result<(), KernelError> {
        let n = slots.len() as u64;
        let (live_ro, hwm) = (&self.live, self.hwm);
        let bad = run(n, self.split, |_, b, e| {
            let mut c = 0u64;
            // SAFETY: [b, e) lies in `slots`; slots below the mark lie in `live`.
            check(unsafe {
                ffi::lbm_pool_cpu_release_check(live_ro.as_ptr(), hwm, slots.as_ptr(), b, e, &mut c)
            })?;
            Ok(c)
        })?;
        let bad: u64 = bad.iter().sum();
        if bad > 0 {
            return Err(KernelError::invalid(format!(
                "CpuSlots::release: {bad} of {n} slots are not live slots below the mark {hwm}"
            )));
        }
        let live = Shared::new(self.live.as_mut_ptr());
        run(n, self.split, |_, b, e| {
            // SAFETY: every slot is below the mark (checked); the caller passes distinct
            // slots, so no two ranges write the same flag.
            check(unsafe { ffi::lbm_pool_cpu_set_live(live.get(), slots.as_ptr(), b, e, 0) })
        })?;
        Ok(())
    }
}

/// Sum of the stored values of the patches `slots` of an F buffer of 64-bit integer slots
/// (`docs/spec/layout.md` section 3), as a 128-bit integer. A slot may appear more than once.
pub fn cpu_patch_sum(f: &[i64], slots: &[u64], split: Split) -> Result<i128, KernelError> {
    if f.len() % F_PER_PATCH != 0 {
        return Err(KernelError::invalid(format!(
            "cpu_patch_sum: {} values are not whole patches",
            f.len()
        )));
    }
    let n_patches = (f.len() / F_PER_PATCH) as u64;
    let parts = run(slots.len() as u64, split, |_, b, e| {
        let mut s = ffi::LbmPoolI128::default();
        // SAFETY: [b, e) lies in `slots`; every slot is checked against n_patches.
        check(unsafe {
            ffi::lbm_pool_cpu_patch_sum(f.as_ptr(), n_patches, slots.as_ptr(), b, e, &mut s)
        })?;
        Ok(s.get())
    })?;
    Ok(parts.into_iter().fold(0i128, i128::wrapping_add))
}

/// Exclusive scan of range results: the base of every range and the total.
fn exclusive(sums: &[u64], what: &str) -> Result<(Vec<u64>, u64), KernelError> {
    let mut bases = Vec::with_capacity(sums.len());
    let mut total = 0u64;
    for &s in sums {
        bases.push(total);
        total = total
            .checked_add(s)
            .ok_or_else(|| KernelError::invalid(format!("{what} add up to more than 64 bits")))?;
    }
    Ok((bases, total))
}

/// The exclusive scan of `counts` with `n + 1` entries, given the bases of the ranges of the
/// same split.
fn scan_with(
    counts: &[u64],
    bases: &[u64],
    total: u64,
    split: Split,
) -> Result<Vec<u64>, KernelError> {
    let n = counts.len();
    let mut offsets = vec![0u64; n + 1];
    let out = Shared::new(offsets.as_mut_ptr());
    run(n as u64, split, |k, b, e| {
        // SAFETY: range k writes offsets[b .. e], written by no other range.
        check(unsafe { ffi::lbm_pool_cpu_count_scan(counts.as_ptr(), b, e, bases[k], out.get()) })
    })?;
    offsets[n] = total;
    Ok(offsets)
}

fn to_len(capacity: u64, who: &str) -> Result<usize, KernelError> {
    usize::try_from(capacity)
        .map_err(|_| KernelError::invalid(format!("{who}: capacity {capacity}")))
}
