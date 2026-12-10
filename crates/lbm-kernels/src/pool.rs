//! A fixed set of worker threads that join the caller in one job at a time.
//!
//! A level shared with another device is stepped in short sections (border set, pack,
//! interior set, unpack, twice per step), each well under a millisecond of work per thread.
//! A pool whose idle threads sleep at once spends a good part of such a section waking
//! them. Here every worker watches one word and keeps spinning on it for a short while
//! after a job, so the next section of the same step starts on all threads within
//! microseconds. Workers that stay without work go to sleep.
//!
//! A job never waits for a worker that has not started it: a worker the system has taken
//! off its core simply misses the job.

use std::cell::UnsafeCell;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long a worker spins after its last job before it sleeps: longer than the gaps
/// between the sections of a step, short enough to free the cores when the stepping stops.
const SPIN_TIME: Duration = Duration::from_millis(1);
/// Spins between two looks at the clock, or two yields of the caller.
const SPINS_PER_CHECK: u32 = 256;

/// The state word: the number of the job in the upper bits, then the bit that says the job
/// accepts workers, then the number of workers inside the job.
const OPEN: u64 = 1 << 20;
const COUNT: u64 = OPEN - 1;
const JOB_SHIFT: u32 = 21;

/// A job as two thin pointers: the closure and the function that calls it.
#[derive(Clone, Copy)]
struct JobRef {
    data: *const (),
    call: unsafe fn(*const (), usize),
}

/// # Safety
/// `data` must point at a live `F`.
unsafe fn call_job<F: Fn(usize) + Sync>(data: *const (), thread: usize) {
    // SAFETY: guaranteed by the caller.
    let f = unsafe { &*data.cast::<F>() };
    f(thread)
}

fn no_job(_: *const (), _: usize) {}

struct Shared {
    /// See [`OPEN`]. A worker enters a job by adding one to the count while the job is
    /// open, and leaves by subtracting one; the caller closes the job when the count is 0.
    state: AtomicU64,
    /// The current job. Written only while the state is closed, read only by workers that
    /// have entered, so never both at once.
    job: UnsafeCell<JobRef>,
    stop: AtomicBool,
    panicked: AtomicBool,
    /// Sleeping workers wait here for the next job.
    sleep: Mutex<()>,
    wake: Condvar,
}

// SAFETY: `job` is the only field that is not Sync by itself; see the field for the
// protocol that keeps its writes apart from its reads.
unsafe impl Sync for Shared {}
// SAFETY: the raw pointers in `job` are dereferenced only by workers inside a job, and
// `SpinPool::run` keeps the closure alive until no worker is inside.
unsafe impl Send for Shared {}

/// Worker threads for jobs of the form "call `f(thread)` on the caller and on every worker
/// that is ready".
pub(crate) struct SpinPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    /// One job at a time, also when the pool is shared between threads.
    turn: Mutex<()>,
}

impl SpinPool {
    /// A pool for `threads` threads: `threads - 1` workers and the thread that calls
    /// [`SpinPool::run`].
    pub(crate) fn new(threads: usize) -> std::io::Result<Self> {
        let workers = threads.saturating_sub(1);
        if workers as u64 > COUNT {
            return Err(std::io::Error::other("too many threads"));
        }
        let shared = Arc::new(Shared {
            state: AtomicU64::new(0),
            job: UnsafeCell::new(JobRef {
                data: std::ptr::null(),
                call: no_job,
            }),
            stop: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            sleep: Mutex::new(()),
            wake: Condvar::new(),
        });
        let mut pool = SpinPool {
            shared,
            workers: Vec::with_capacity(workers),
            turn: Mutex::new(()),
        };
        for id in 0..workers {
            let shared = Arc::clone(&pool.shared);
            // on failure the workers started so far are stopped by Drop
            let handle = std::thread::Builder::new()
                .name(format!("lbm-cpu-{id}"))
                .spawn(move || worker(&shared, id))?;
            pool.workers.push(handle);
        }
        Ok(pool)
    }

    /// Calls `f(t)` on the calling thread (`t` is the number of workers) and at most once
    /// on every worker (`t` in `0..workers`), and returns when all calls have returned.
    /// Workers that do not get to the job before the caller has finished its own call do
    /// not run it, so `f` must be of the kind "take pieces of work until none is left".
    /// A panic in `f` is passed on to the caller.
    pub(crate) fn run<F: Fn(usize) + Sync>(&self, f: &F) {
        let _turn = self.turn.lock().unwrap_or_else(|p| p.into_inner());
        let s = &*self.shared;
        // SAFETY: the state is closed with no worker inside (the initial state, and the
        // state every run leaves), so no worker reads `job`.
        unsafe {
            *s.job.get() = JobRef {
                data: (f as *const F).cast(),
                call: call_job::<F>,
            };
        }
        let job = (s.state.load(Ordering::Relaxed) >> JOB_SHIFT) + 1;
        let open = job << JOB_SHIFT | OPEN;
        s.state.store(open, Ordering::Release);
        {
            // taken so that a worker about to sleep either sees the new job or is waiting
            let _guard = s.sleep.lock().unwrap_or_else(|p| p.into_inner());
            s.wake.notify_all();
        }
        // The caller's panic must not unwind past this frame while workers still use `f`.
        let own = catch_unwind(AssertUnwindSafe(|| f(self.workers.len())));
        // close the job once no worker is inside
        let mut spins = 0u32;
        while s
            .state
            .compare_exchange_weak(open, job << JOB_SHIFT, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            spins += 1;
            if spins.is_multiple_of(SPINS_PER_CHECK) {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
        // no worker is inside and none can enter: the borrow of `f` may end
        let worker_panicked = s.panicked.swap(false, Ordering::AcqRel);
        if let Err(payload) = own {
            resume_unwind(payload);
        }
        if worker_panicked {
            panic!("a worker thread of the CPU stepper panicked");
        }
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        let s = &*self.shared;
        s.stop.store(true, Ordering::Release);
        {
            let _guard = s.sleep.lock().unwrap_or_else(|p| p.into_inner());
            s.wake.notify_all();
        }
        for handle in self.workers.drain(..) {
            // a worker cannot panic outside a job, and job panics are caught
            let _ = handle.join();
        }
    }
}

/// True if `state` holds an open job other than job `seen`.
fn has_work(state: u64, seen: u64) -> bool {
    state & OPEN != 0 && state >> JOB_SHIFT != seen
}

fn worker(s: &Shared, id: usize) {
    // the last job this worker ran
    let mut seen = 0u64;
    let mut idle_since = Instant::now();
    let mut spins = 0u32;
    loop {
        let state = s.state.load(Ordering::Acquire);
        if has_work(state, seen) {
            if s.state
                .compare_exchange_weak(state, state + 1, Ordering::AcqRel, Ordering::Relaxed)
                .is_err()
            {
                continue;
            }
            // SAFETY: this worker is counted in an open job, so `job` belongs to that job
            // and `run` neither rewrites it nor lets the closure go before the count is
            // back to 0.
            let job = unsafe { *s.job.get() };
            // SAFETY: as above, the closure behind `job.data` is alive.
            if catch_unwind(AssertUnwindSafe(|| unsafe { (job.call)(job.data, id) })).is_err() {
                s.panicked.store(true, Ordering::Release);
            }
            s.state.fetch_sub(1, Ordering::AcqRel);
            seen = state >> JOB_SHIFT;
            idle_since = Instant::now();
            spins = 0;
            continue;
        }
        if s.stop.load(Ordering::Acquire) {
            return;
        }
        spins += 1;
        if !spins.is_multiple_of(SPINS_PER_CHECK) {
            std::hint::spin_loop();
        } else if idle_since.elapsed() > SPIN_TIME {
            let mut guard = s.sleep.lock().unwrap_or_else(|p| p.into_inner());
            while !has_work(s.state.load(Ordering::Acquire), seen)
                && !s.stop.load(Ordering::Acquire)
            {
                guard = s.wake.wait(guard).unwrap_or_else(|p| p.into_inner());
            }
            drop(guard);
            idle_since = Instant::now();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    /// A job that keeps every thread until `want` threads have arrived, so that all of
    /// them take part.
    fn gather(pool: &SpinPool, want: usize) -> Vec<usize> {
        let calls: Vec<AtomicUsize> = (0..want).map(|_| AtomicUsize::new(0)).collect();
        let arrived = AtomicUsize::new(0);
        pool.run(&|t| {
            calls[t].fetch_add(1, Ordering::Relaxed);
            arrived.fetch_add(1, Ordering::AcqRel);
            while arrived.load(Ordering::Acquire) < want {
                std::thread::yield_now();
            }
        });
        calls.iter().map(|c| c.load(Ordering::Relaxed)).collect()
    }

    #[test]
    fn every_thread_runs_a_job_at_most_once() {
        let pool = SpinPool::new(6).unwrap();
        for _ in 0..2000 {
            assert_eq!(gather(&pool, 6), [1; 6]);
        }
        // a job that does not wait for the workers: the caller always runs it
        for _ in 0..2000 {
            let calls: Vec<AtomicUsize> = (0..6).map(|_| AtomicUsize::new(0)).collect();
            pool.run(&|t| {
                calls[t].fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(calls[5].load(Ordering::Relaxed), 1);
            assert!(calls.iter().all(|c| c.load(Ordering::Relaxed) <= 1));
        }
    }

    #[test]
    fn workers_sleep_and_wake_again() {
        let pool = SpinPool::new(4).unwrap();
        for _ in 0..3 {
            assert_eq!(gather(&pool, 4), [1; 4]);
            std::thread::sleep(4 * SPIN_TIME);
        }
    }

    #[test]
    fn a_panic_in_a_job_reaches_the_caller_and_the_pool_survives() {
        let pool = SpinPool::new(3).unwrap();
        for bad in 0..3 {
            let arrived = AtomicUsize::new(0);
            let r = catch_unwind(AssertUnwindSafe(|| {
                pool.run(&|t| {
                    arrived.fetch_add(1, Ordering::AcqRel);
                    while arrived.load(Ordering::Acquire) < 3 {
                        std::thread::yield_now();
                    }
                    if t == bad {
                        panic!("job failed on purpose");
                    }
                })
            }));
            assert!(r.is_err());
        }
        assert_eq!(gather(&pool, 3), [1; 3]);
    }

    #[test]
    fn one_thread_runs_on_the_caller() {
        let pool = SpinPool::new(1).unwrap();
        let me = std::thread::current().id();
        pool.run(&|t| {
            assert_eq!(t, 0);
            assert_eq!(std::thread::current().id(), me);
        });
    }
}
