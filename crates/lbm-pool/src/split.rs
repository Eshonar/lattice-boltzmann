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

    /// The split of a pass over patches: a patch is about a thousand times the work of a node.
    pub(crate) fn patches(self) -> Self {
        Split {
            threads: self.threads,
            grain: (self.grain >> 10).max(1),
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

// ==================== worker threads of the passes: begin
// A pass makes a thread for every range and ends them with the pass, or keeps the threads of
// its caller from one pass to the next: range k of a pass then always runs on worker k, which
// waits for the next pass in between.
//
// The steps of the devices are thousands of passes for every step of level 0, most of them
// short. With threads made at every pass the caller makes them one after another, so the last
// range starts later the more threads there are, and every stack that is unmapped at the end
// interrupts the other threads of the process. Kept threads have neither cost. But a kept
// thread wakes on the CPU it last ran on, whatever that CPU is, while a thread made anew is put
// on the best CPU that is idle: on a CPU with fast and slow cores the ranges of a pass, all of
// one size, then wait for a worker that sits on a slow core.
//
// Measured 2026-12-15 (amr_pool.md 14.57, C-D89): on cores of one kind kept threads took 1 to
// 3 % less of a step with 12 and with 16 threads; on a CPU with both kinds of cores they took
// a tenth more. Kept workers on CPUs of their own (pinned) were no faster on cores of one kind
// and slower elsewhere, so the workers are left to the system. The threads are kept where the
// caller's CPUs are of one kind (Linux and Windows tell), and made at every pass elsewhere.
// LBM_PASS_THREADS=made or kept says otherwise.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread::{JoinHandle, Thread};

thread_local! {
    /// The workers of the passes that the calling thread starts.
    static WORKERS: std::cell::RefCell<Option<Workers>> = const { std::cell::RefCell::new(None) };
}

/// The CPUs the calling thread may run on, as the system holds them: a caller that was bound
/// elsewhere since its workers were made (a NUMA node, `numa::bind_thread`) gets workers anew.
#[derive(Clone, PartialEq, Eq)]
struct Affinity(Vec<u64>);

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn sched_getaffinity(pid: i32, bytes: usize, mask: *mut u64) -> i32;
}

impl Affinity {
    #[cfg(target_os = "linux")]
    fn now() -> Affinity {
        let mut mask = vec![0u64; 16];
        // SAFETY: the mask holds 16 words (1024 CPUs) for the calling thread (pid 0).
        if unsafe { sched_getaffinity(0, mask.len() * 8, mask.as_mut_ptr()) } != 0 {
            mask.clear();
        }
        Affinity(mask)
    }

    /// CPU `c` is processor `c % 64` of processor group `c / 64`.
    #[cfg(windows)]
    fn now() -> Affinity {
        Affinity(win::affinity())
    }

    #[cfg(not(any(target_os = "linux", windows)))]
    fn now() -> Affinity {
        Affinity(Vec::new())
    }

    fn cpus(&self) -> Vec<usize> {
        (0..self.0.len() * 64)
            .filter(|&c| self.0[c / 64] >> (c % 64) & 1 == 1)
            .collect()
    }
}

/// A measure of the speed of every CPU of `cpus` from the system's description (0 where it gives
/// none): the highest frequency on Linux.
#[cfg(not(windows))]
fn speeds(cpus: &[usize]) -> Vec<u64> {
    let speed = |c: &usize| {
        std::fs::read_to_string(format!(
            "/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq"
        ))
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0)
    };
    cpus.iter().map(speed).collect()
}

/// On Windows one more than the efficiency class of the CPU's core: a faster kind of core has a
/// higher class, cores of one kind have one class.
#[cfg(windows)]
fn speeds(cpus: &[usize]) -> Vec<u64> {
    let classes = win::efficiency_classes();
    let class = |c: &usize| classes.iter().find(|(at, _)| at == c);
    cpus.iter()
        .map(|c| class(c).map_or(0, |&(_, e)| u64::from(e) + 1))
        .collect()
}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;

    /// `GROUP_AFFINITY`.
    #[repr(C)]
    #[derive(Default)]
    struct GroupAffinity {
        mask: usize,
        group: u16,
        reserved: [u16; 3],
    }

    /// `SYSTEM_CPU_SET_INFORMATION` of the type `CpuSetInformation` (0).
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct CpuSet {
        size: u32,
        kind: i32,
        id: u32,
        group: u16,
        logical_processor: u8,
        core: u8,
        last_level_cache: u8,
        numa_node: u8,
        efficiency_class: u8,
        flags: u8,
        scheduling_class: u32,
        allocation_tag: u64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn GetThreadGroupAffinity(thread: *mut c_void, affinity: *mut GroupAffinity) -> i32;
        fn GetSystemCpuSetInformation(
            sets: *mut CpuSet,
            bytes: u32,
            returned: *mut u32,
            process: *mut c_void,
            flags: u32,
        ) -> i32;
    }

    /// The CPUs of the calling thread, a word for every processor group (none when the system
    /// refuses).
    pub(super) fn affinity() -> Vec<u64> {
        let mut a = GroupAffinity::default();
        // SAFETY: the pseudo handle of the calling thread needs no close; `a` is the structure
        // the call writes.
        if unsafe { GetThreadGroupAffinity(GetCurrentThread(), &mut a) } == 0 {
            return Vec::new();
        }
        let mut words = vec![0u64; usize::from(a.group) + 1];
        words[usize::from(a.group)] = a.mask as u64;
        words
    }

    /// Every CPU of the system as [`super::Affinity`] numbers them, with the efficiency class of
    /// its core (none when the system refuses).
    pub(super) fn efficiency_classes() -> Vec<(usize, u8)> {
        let each = std::mem::size_of::<CpuSet>() as u32;
        let mut bytes = 0u32;
        // SAFETY: no buffer: the call only says how many bytes it needs (and fails for that). A
        // null process is the system's own answer.
        unsafe {
            GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, std::ptr::null_mut(), 0)
        };
        let mut sets = vec![CpuSet::default(); (bytes / each) as usize];
        // SAFETY: `sets` holds the bytes passed.
        let ok = unsafe {
            GetSystemCpuSetInformation(
                sets.as_mut_ptr(),
                sets.len() as u32 * each,
                &mut bytes,
                std::ptr::null_mut(),
                0,
            )
        };
        // (entries of another size would be a system this does not know)
        if ok == 0 || sets.iter().any(|s| s.size != each || s.kind != 0) {
            return Vec::new();
        }
        sets.iter()
            .map(|s| {
                let at = usize::from(s.group) * 64 + usize::from(s.logical_processor);
                (at, s.efficiency_class)
            })
            .collect()
    }
}

/// How the passes of a caller get their threads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Threads {
    /// A thread for every range, made at the pass and ended with it.
    Made,
    /// Workers kept between the passes.
    Kept,
}

impl Threads {
    /// `LBM_PASS_THREADS` when it names one; otherwise kept workers where the CPUs of
    /// `allowed` are of one kind (no measure of speed that differs by more than a tenth), and
    /// threads made at every pass where they are not or the system names none.
    fn of(allowed: &Affinity) -> Threads {
        match std::env::var("LBM_PASS_THREADS").as_deref() {
            Ok("made") => return Threads::Made,
            Ok("kept") => return Threads::Kept,
            _ => {}
        }
        let speeds = speeds(&allowed.cpus());
        match (speeds.iter().min(), speeds.iter().max()) {
            (Some(&slow), Some(&fast)) if fast <= slow + slow / 10 => Threads::Kept,
            _ => Threads::Made,
        }
    }
}

/// The range of a pass that worker `k` runs: `job(k)`. A pointer to a closure on the caller's
/// stack, which stays there until every worker of the pass is done.
#[derive(Clone, Copy)]
struct Job(*const (dyn Fn(usize) + Sync));

/// What a caller and its workers share.
struct Pass {
    /// The number of the pass and its ranges, one value ([`Pass::state`]): written by the
    /// caller once `job` and `left` are set. Workers `1..ranges` run a range each (range 0 is
    /// the caller's). One value, because a worker that has no range in a pass may look late,
    /// when the next pass is already set: the number and the ranges it reads then belong
    /// together, so it runs its range of that pass once, not once for each number.
    state: AtomicU64,
    job: std::cell::UnsafeCell<Option<Job>>,
    /// Workers of the pass that are not done.
    left: AtomicUsize,
    /// A range of the pass panicked.
    panicked: AtomicBool,
    stop: AtomicBool,
    caller: Thread,
}

// SAFETY: `job` is written by the caller alone, between two passes (no worker reads it then:
// a worker reads it after it saw the state of a pass in which it has a range, and the caller
// waits for `left` to reach zero before the next write); what it points at is Sync.
unsafe impl Send for Pass {}
unsafe impl Sync for Pass {}

/// Bits of the ranges in [`Pass::state`]; the number of the pass lies above.
const RANGE_BITS: u32 = 24;

impl Pass {
    fn state(number: u64, ranges: usize) -> u64 {
        number << RANGE_BITS | ranges as u64
    }

    /// The number and the ranges of a state.
    fn of(state: u64) -> (u64, usize) {
        (
            state >> RANGE_BITS,
            (state & ((1 << RANGE_BITS) - 1)) as usize,
        )
    }
}

/// Turns of the wait loop before a waiting thread sleeps: passes that follow each other at
/// once (the passes of a step) find their workers awake.
const SPINS: u32 = 2_000;

struct Workers {
    affinity: Affinity,
    /// How the caller's passes get their threads; with [`Threads::Made`] there are no workers.
    how: Threads,
    pass: Arc<Pass>,
    threads: Vec<JoinHandle<()>>,
}

impl Workers {
    /// `n` workers for a caller with the CPUs `affinity` (none with [`Threads::Made`]).
    fn new(affinity: Affinity, n: usize, how: Threads) -> Result<Workers, KernelError> {
        let n = if how == Threads::Made { 0 } else { n };
        if n >= 1 << RANGE_BITS {
            return Err(KernelError::invalid(format!(
                "{n} worker threads of a pass"
            )));
        }
        let pass = Arc::new(Pass {
            state: AtomicU64::new(0),
            job: std::cell::UnsafeCell::new(None),
            left: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            caller: std::thread::current(),
        });
        let mut workers = Workers {
            affinity,
            how,
            pass,
            threads: Vec::with_capacity(n),
        };
        for k in 1..=n {
            let pass = workers.pass.clone();
            let made = std::thread::Builder::new()
                .name(format!("lbm-pass-{k}"))
                .spawn(move || work(&pass, k));
            match made {
                Ok(t) => workers.threads.push(t),
                // the workers made so far end with `workers`
                Err(e) => {
                    return Err(KernelError::invalid(format!(
                        "the worker threads of a pass: {e}"
                    )));
                }
            }
        }
        Ok(workers)
    }

    /// `job(k)` for every `k` below `parts`: `job(0)` on the calling thread, the others on
    /// the workers, all done at the return.
    fn run(&self, parts: usize, job: &(dyn Fn(usize) + Sync)) {
        let pass = &*self.pass;
        // SAFETY: no worker runs (the pass before ended with `left` at zero), so none reads
        // the job; the lifetime of the closure is the call's, and the wait below ends before
        // the return, also when `job(0)` panics.
        unsafe {
            *pass.job.get() = Some(Job(std::mem::transmute::<
                &(dyn Fn(usize) + Sync),
                *const (dyn Fn(usize) + Sync),
            >(job)))
        };
        pass.left.store(parts - 1, Ordering::Relaxed);
        let (number, _) = Pass::of(pass.state.load(Ordering::Relaxed));
        pass.state
            .store(Pass::state(number + 1, parts), Ordering::Release);
        for t in &self.threads[..parts - 1] {
            t.thread().unpark();
        }
        struct Wait<'a>(&'a Pass);
        impl Drop for Wait<'_> {
            fn drop(&mut self) {
                let mut turns = 0;
                while self.0.left.load(Ordering::Acquire) != 0 {
                    if turns < SPINS {
                        turns += 1;
                        std::hint::spin_loop();
                    } else {
                        std::thread::park();
                    }
                }
            }
        }
        let wait = Wait(pass);
        job(0);
        drop(wait);
        if pass.panicked.swap(false, Ordering::Relaxed) {
            panic!("a range of a pass panicked on its worker thread");
        }
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.pass.stop.store(true, Ordering::Release);
        for t in &self.threads {
            t.thread().unpark();
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// Worker `k`: its range of every pass with more than `k` ranges.
fn work(pass: &Pass, k: usize) {
    let mut seen = 0;
    loop {
        let mut turns = 0;
        let ranges = loop {
            let (number, ranges) = Pass::of(pass.state.load(Ordering::Acquire));
            if number != seen {
                seen = number;
                break ranges;
            }
            if pass.stop.load(Ordering::Acquire) {
                return;
            }
            if turns < SPINS {
                turns += 1;
                std::hint::spin_loop();
            } else {
                std::thread::park();
            }
        };
        // a pass with fewer ranges goes by: the caller does not wait for this worker, and
        // sets the next pass only after the workers it waits for are done
        if k >= ranges {
            continue;
        }
        // SAFETY: the caller set the job before it raised the number, and keeps it until
        // `left` is zero.
        let job = unsafe { (*pass.job.get()).expect("the job of the pass") };
        // SAFETY: as above, the closure is alive.
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*job.0)(k) }))
            .is_err()
        {
            pass.panicked.store(true, Ordering::Relaxed);
        }
        if pass.left.fetch_sub(1, Ordering::AcqRel) == 1 {
            pass.caller.unpark();
        }
    }
}

/// Runs `f(k, begin, end)` for every range `k` of a pass over `n` items, range 0 on the
/// calling thread and the others on its worker threads, and returns the results in range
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
    // the workers leave their place while they work: a pass started inside a range of this
    // one (none does today) finds none there and makes its own
    let affinity = Affinity::now();
    let kept = WORKERS.with(|w| w.borrow_mut().take());
    let workers = match kept {
        Some(w)
            if w.affinity == affinity
                && (w.how == Threads::Made || w.threads.len() >= parts - 1) =>
        {
            w
        }
        // more ranges than before, or a caller bound elsewhere: the old workers end first
        old => {
            drop(old);
            let how = Threads::of(&affinity);
            Workers::new(affinity, parts - 1, how)?
        }
    };
    let mut out: Vec<Option<Result<T, KernelError>>> = (0..parts).map(|_| None).collect();
    let slots = Shared::new(out.as_mut_ptr());
    let job = |k: usize| {
        let (b, e) = range(n, parts, k);
        // SAFETY: range k writes element k alone, and the pass ends before `out` is read.
        unsafe { *slots.get().add(k) = Some(f(k, b, e)) };
    };
    if workers.how == Threads::Made {
        let job = &job;
        std::thread::scope(|s| {
            for k in 1..parts {
                s.spawn(move || job(k));
            }
            job(0);
        });
    } else {
        workers.run(parts, &job);
    }
    WORKERS.with(|w| *w.borrow_mut() = Some(workers));
    out.into_iter()
        .map(|r| r.expect("every range ran"))
        .collect()
}
// ==================== worker threads of the passes: end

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

#[cfg(test)]
mod tests {
    use super::*;

    /// Kept workers run every range of every pass once, also when the passes follow each other
    /// at once with other numbers of ranges (a worker without a range in one pass looks late).
    #[test]
    fn kept_workers_run_every_range_of_every_pass_once() {
        let workers = Workers::new(Affinity::now(), 15, Threads::Kept).unwrap();
        assert_eq!(workers.threads.len(), 15);
        let ran: Vec<AtomicUsize> = (0..16).map(|_| AtomicUsize::new(0)).collect();
        let mut want = [0usize; 16];
        for pass in 0..200_000usize {
            // 2 to 16 ranges, few and many in turn
            let parts = 2 + (pass * 7 + pass / 3) % 15;
            workers.run(parts, &|k| {
                ran[k].fetch_add(1, Ordering::Relaxed);
            });
            for w in &mut want[..parts] {
                *w += 1;
            }
            if pass % 1000 == 0 {
                for (k, r) in ran.iter().enumerate() {
                    assert_eq!(
                        r.load(Ordering::Relaxed),
                        want[k],
                        "range {k} after pass {pass}"
                    );
                }
            }
        }
        for (k, r) in ran.iter().enumerate() {
            assert_eq!(r.load(Ordering::Relaxed), want[k], "range {k}");
        }
    }

    /// A range that panics on a worker ends the pass for the caller with a panic, after the
    /// other ranges are done; the workers serve the next pass.
    #[test]
    fn a_panic_on_a_worker_reaches_the_caller() {
        let workers = Workers::new(Affinity::now(), 3, Threads::Kept).unwrap();
        let done = AtomicUsize::new(0);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            workers.run(4, &|k| {
                if k == 2 {
                    panic!("range 2");
                }
                done.fetch_add(1, Ordering::Relaxed);
            });
        }));
        assert!(caught.is_err());
        assert_eq!(done.load(Ordering::Relaxed), 3);
        workers.run(4, &|_| {
            done.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(done.load(Ordering::Relaxed), 7);
    }

    /// The system names the CPUs of the calling thread and says something of each.
    #[cfg(windows)]
    #[test]
    fn the_system_names_the_cpus_and_their_kinds() {
        let cpus = Affinity::now().cpus();
        let speeds = speeds(&cpus);
        println!("{} CPUs, kinds {speeds:?}", cpus.len());
        assert!(!cpus.is_empty() && speeds.iter().all(|&s| s > 0));
    }

    /// The time of a pass with nothing to do, with either kind of threads (run by hand).
    #[test]
    #[ignore]
    fn time_of_an_empty_pass() {
        for how in [Threads::Made, Threads::Kept] {
            for parts in [8usize, 48] {
                let workers = Workers::new(Affinity::now(), parts - 1, how).unwrap();
                let ran = AtomicUsize::new(0);
                let job = |_: usize| {
                    ran.fetch_add(1, Ordering::Relaxed);
                };
                for (pause, n) in [(0u64, 2000u32), (2, 200)] {
                    let mut t = std::time::Duration::ZERO;
                    for _ in 0..n {
                        std::thread::sleep(std::time::Duration::from_millis(pause));
                        let t0 = std::time::Instant::now();
                        if how == Threads::Made {
                            let job = &job;
                            std::thread::scope(|s| {
                                for k in 1..parts {
                                    s.spawn(move || job(k));
                                }
                                job(0);
                            });
                        } else {
                            workers.run(parts, &job);
                        }
                        t += t0.elapsed();
                    }
                    println!(
                        "{how:?}, {parts} ranges, {pause} ms between passes: {:.1} us a pass",
                        t.as_secs_f64() * 1e6 / f64::from(n)
                    );
                }
            }
        }
    }

    /// `run` gives the results in range order with either kind of threads.
    #[test]
    fn the_results_come_in_range_order() {
        for n in [1u64, 5, 64, 1000] {
            let got = run(
                n,
                Split {
                    threads: 7,
                    grain: 1,
                },
                |k, b, e| Ok((k, b, e)),
            )
            .unwrap();
            let parts = got.len();
            assert_eq!(parts, (n as usize).min(7));
            for (k, &(i, b, e)) in got.iter().enumerate() {
                assert_eq!((i, (b, e)), (k, range(n, parts, k)));
            }
        }
    }
}
