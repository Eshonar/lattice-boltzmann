//! Scoped-thread helper for the table-filling loops.

use std::sync::atomic::{AtomicUsize, Ordering};

static MAX_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Items below which a loop stays on the calling thread.
const SERIAL_BELOW: usize = 32 * 1024;
/// Items per thread at least.
const MIN_PER_THREAD: usize = 16 * 1024;
/// Default cap when the caller did not set one: the machine is shared.
const DEFAULT_CAP: usize = 8;

/// Sets the number of threads the mesh routines may use. `0` restores the default
/// (`min(available cores, 8)`).
pub fn set_max_threads(n: usize) {
    MAX_THREADS.store(n, Ordering::Relaxed);
}

/// Threads the mesh routines may use.
pub fn max_threads() -> usize {
    match MAX_THREADS.load(Ordering::Relaxed) {
        0 => std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(DEFAULT_CAP),
        n => n,
    }
}

fn threads_for(items: usize) -> usize {
    if items < SERIAL_BELOW {
        1
    } else {
        max_threads().min(items / MIN_PER_THREAD).max(1)
    }
}

/// Splits `data` (`stride` elements per item) into contiguous runs of whole items and calls
/// `f(first_item, run)` for each, in parallel when the slice is large.
pub(crate) fn chunks_mut<T, F>(data: &mut [T], stride: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    debug_assert!(stride > 0 && data.len().is_multiple_of(stride));
    let items = data.len() / stride;
    let threads = threads_for(items);
    if threads <= 1 {
        f(0, data);
        return;
    }
    let per = items.div_ceil(threads);
    std::thread::scope(|scope| {
        let mut rest = data;
        let mut first = 0usize;
        while !rest.is_empty() {
            let take = per.min(rest.len() / stride);
            let (head, tail) = rest.split_at_mut(take * stride);
            let f = &f;
            scope.spawn(move || f(first, head));
            first += take;
            rest = tail;
        }
    });
}
