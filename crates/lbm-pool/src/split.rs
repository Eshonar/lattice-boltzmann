//! Splitting a pass of the CPU over threads: fixed ranges, results joined in range order.

use lbm_kernels::KernelError;

/// How a CPU pass over `n` items is split: at most `threads` ranges of at least `grain` items
/// (one range when `n < grain`). The results never depend on the split; it only decides how
/// many threads work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Split {
    pub threads: usize,
    pub grain: u64,
}

impl Split {
    /// `threads` threads, ranges of at least 16,384 items.
    pub fn new(threads: usize) -> Self {
        Split {
            threads,
            grain: 1 << 14,
        }
    }

    /// One range on the calling thread.
    pub fn serial() -> Self {
        Split {
            threads: 1,
            grain: u64::MAX,
        }
    }

    /// Number of ranges for `n` items.
    pub(crate) fn parts(self, n: u64) -> usize {
        let by_grain = n / self.grain.max(1);
        let by_grain = by_grain.clamp(1, usize::MAX as u64) as usize;
        self.threads.max(1).min(by_grain)
    }
}

/// Range `k` of `parts` near-equal ranges of `[0, n)`.
pub(crate) fn range(n: u64, parts: usize, k: usize) -> (u64, u64) {
    let (n, p, k) = (n as u128, parts as u128, k as u128);
    ((n * k / p) as u64, (n * (k + 1) / p) as u64)
}

/// Runs `f(k, begin, end)` for every range `k` of a pass over `n` items, range 0 on the
/// calling thread and the others on threads of their own, and returns the results in range
/// order. Two passes over the same `n` with the same split have the same ranges.
pub(crate) fn run<T, F>(n: u64, split: Split, f: F) -> Result<Vec<T>, KernelError>
where
    T: Send,
    F: Fn(usize, u64, u64) -> Result<T, KernelError> + Sync,
{
    let parts = split.parts(n);
    if parts == 1 {
        return Ok(vec![f(0, 0, n)?]);
    }
    std::thread::scope(|s| {
        let f = &f;
        let handles: Vec<_> = (1..parts)
            .map(|k| {
                s.spawn(move || {
                    let (b, e) = range(n, parts, k);
                    f(k, b, e)
                })
            })
            .collect();
        let (b, e) = range(n, parts, 0);
        let mut out = Vec::with_capacity(parts);
        out.push(f(0, b, e));
        for h in handles {
            out.push(h.join().expect("a pool worker thread panicked"));
        }
        out.into_iter().collect()
    })
}

/// A pointer that ranges on several threads write through, each at its own elements.
pub(crate) struct Shared<T>(*mut T);

impl<T> Clone for Shared<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Shared<T> {}

// SAFETY: the ranges of one pass write disjoint elements, and the pass ends (the scope joins)
// before the buffer is used otherwise.
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

impl<T> Shared<T> {
    pub(crate) fn new(p: *mut T) -> Self {
        Shared(p)
    }

    /// A method rather than the field, so that closures capture the `Send` wrapper.
    pub(crate) fn get(self) -> *mut T {
        self.0
    }
}
