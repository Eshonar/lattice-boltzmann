//! The file probe: a background thread that looks at the file system on behalf of the
//! time loop.
//!
//! [`RunControl::poll`](crate::RunControl::poll) is called at every step boundary, so
//! it must cost next to nothing when nothing happened. Asking the file system whether
//! the configuration file changed and whether the `STOP` file is there takes two
//! metadata queries, which on Windows is about as long as a whole step of a small
//! grid. The probe makes the two queries on its own thread, once per interval, and
//! publishes what it saw through atomics; the time loop loads two atomics and touches
//! the file system only after the probe saw the configuration file change.
//!
//! The probe decides nothing. Whether a changed file is read, when, and what becomes
//! of its content is the business of [`ConfigWatcher`](crate::ConfigWatcher), which
//! looks at the file again by itself; the probe only says "look now".

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::watcher::Stamp;

/// A wait longer than this is spent parked, which `Drop` can end at once but which is
/// only as fine as the system timer (15.6 ms on Windows: a 20 ms park lasts 31 ms).
const PARK_ABOVE: Duration = Duration::from_millis(40);

/// The rest of a wait is slept in slices of at most this, which is accurate to well
/// under a millisecond; the shutdown flag is looked at between two slices, so ending
/// the thread takes at most one slice.
const SLEEP_SLICE: Duration = Duration::from_millis(10);

/// What the probe thread and the time loop share.
#[derive(Debug)]
struct Shared {
    /// Goes up by one whenever the configuration file's stamp differs from the one of
    /// the sample before. It starts at 1, so that the first poll looks at the file
    /// whatever happened between the start of the run and the start of the probe.
    config_generation: AtomicU64,
    /// Whether the `STOP` file was there at the last sample.
    stop_file: AtomicBool,
    /// Samples taken by the thread.
    samples: AtomicU64,
    /// Time the thread spent taking them, in nanoseconds.
    busy_nanos: AtomicU64,
    shutdown: AtomicBool,
    running: AtomicBool,
    interval: Duration,
}

/// Owns the probe thread. Dropping it ends the thread and waits for it.
#[derive(Debug)]
pub(crate) struct FileProbe {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

/// Clears the `running` flag when the thread ends, however it ends.
struct Running(Arc<Shared>);

impl Drop for Running {
    fn drop(&mut self) {
        self.0.running.store(false, Ordering::Release);
    }
}

impl FileProbe {
    /// Shortest interval between two samples; a shorter one is raised to this.
    pub(crate) const MIN_INTERVAL: Duration = Duration::from_millis(1);

    /// Looks at `config` (if any) and for `stop_file` once, on the calling thread, and
    /// then every `interval` on a thread of its own. Fails only when the thread cannot
    /// be created.
    pub(crate) fn start(
        config: Option<&Path>,
        stop_file: &Path,
        interval: Duration,
    ) -> std::io::Result<FileProbe> {
        let config: Option<PathBuf> = config.map(Path::to_path_buf);
        let stop_file = stop_file.to_path_buf();
        let stamp = config.as_deref().and_then(|path| Stamp::of(path).ok());
        let shared = Arc::new(Shared {
            config_generation: AtomicU64::new(1),
            stop_file: AtomicBool::new(stop_file.exists()),
            samples: AtomicU64::new(0),
            busy_nanos: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            running: AtomicBool::new(true),
            interval: interval.max(Self::MIN_INTERVAL),
        });
        let for_thread = Arc::clone(&shared);
        let spawned = thread::Builder::new()
            .name("lbm-file-probe".to_string())
            .spawn(move || run(for_thread, config, stop_file, stamp));
        match spawned {
            Ok(thread) => Ok(FileProbe {
                shared,
                thread: Some(thread),
            }),
            Err(error) => {
                shared.running.store(false, Ordering::Release);
                Err(error)
            }
        }
    }

    /// See [`Shared::config_generation`]. One atomic load.
    pub(crate) fn config_generation(&self) -> u64 {
        self.shared.config_generation.load(Ordering::Acquire)
    }

    /// Whether the `STOP` file was there at the last sample. One atomic load.
    pub(crate) fn stop_file_present(&self) -> bool {
        self.shared.stop_file.load(Ordering::Acquire)
    }

    /// A handle for looking at the probe from outside.
    pub(crate) fn monitor(&self) -> ProbeMonitor {
        ProbeMonitor {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl Drop for FileProbe {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            // Wakes the thread at once if it is parked for a long interval; otherwise it
            // sees the flag after its current sleep slice.
            thread.thread().unpark();
            let _ = thread.join();
        }
    }
}

/// The body of the probe thread.
fn run(shared: Arc<Shared>, config: Option<PathBuf>, stop_file: PathBuf, mut stamp: Option<Stamp>) {
    let _running = Running(Arc::clone(&shared));
    let mut next = Instant::now() + shared.interval;
    loop {
        // Wait until the next sample is due: parked while that is far away, then in
        // short sleeps, which keep the interval accurate.
        loop {
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            let now = Instant::now();
            if now >= next {
                break;
            }
            let left = next - now;
            if left > PARK_ABOVE {
                thread::park_timeout(left - PARK_ABOVE);
            } else {
                thread::sleep(left.min(SLEEP_SLICE));
            }
        }

        let begun = Instant::now();
        if let Some(path) = &config {
            let now = Stamp::of(path).ok();
            if now != stamp {
                stamp = now;
                shared.config_generation.fetch_add(1, Ordering::AcqRel);
            }
        }
        shared
            .stop_file
            .store(stop_file.exists(), Ordering::Release);
        let ended = Instant::now();
        shared.samples.fetch_add(1, Ordering::Relaxed);
        shared.busy_nanos.fetch_add(
            u64::try_from((ended - begun).as_nanos()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        // Counted from the end of a sample, so that a slow disk makes the samples
        // rarer instead of making the thread run without a pause.
        next = ended + shared.interval;
    }
}

/// A view of the file probe of a [`RunControl`](crate::RunControl): how often it
/// samples, how much it has done, and whether its thread is still there. It stays
/// valid after the control is gone, which is how the end of the thread can be checked.
#[derive(Debug, Clone)]
pub struct ProbeMonitor {
    shared: Arc<Shared>,
}

impl ProbeMonitor {
    /// Time between the end of one sample and the start of the next.
    pub fn interval(&self) -> Duration {
        self.shared.interval
    }

    /// Samples taken so far by the thread (the one taken when the probe was started
    /// is not counted).
    pub fn samples(&self) -> u64 {
        self.shared.samples.load(Ordering::Relaxed)
    }

    /// Time the thread has spent taking samples, summed. The thread does nothing
    /// else, so this bounds the processor time it has used.
    pub fn busy(&self) -> Duration {
        Duration::from_nanos(self.shared.busy_nanos.load(Ordering::Relaxed))
    }

    /// False once the thread has ended. A control that was finalised or dropped has
    /// waited for its probe thread, so this is false as soon as either returns.
    pub fn is_running(&self) -> bool {
        self.shared.running.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh directory next to the test binary, that is inside the build directory.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_path_buf))
            .unwrap_or_else(std::env::temp_dir)
            .join("lbm-ctl-probe")
            .join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create the scratch directory");
        dir
    }

    /// Waits until `done` holds, for at most five seconds.
    fn wait_for(what: &str, mut done: impl FnMut() -> bool) -> Duration {
        let start = Instant::now();
        while !done() {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "{what}: not within 5 s"
            );
            thread::sleep(Duration::from_millis(1));
        }
        start.elapsed()
    }

    #[test]
    fn the_probe_publishes_what_it_sees() {
        let dir = scratch("publishes");
        let config = dir.join("case.toml");
        let stop = dir.join("STOP");
        std::fs::write(&config, "a = 1\n").unwrap();
        let probe = FileProbe::start(Some(&config), &stop, Duration::from_millis(5)).unwrap();
        let monitor = probe.monitor();
        assert_eq!(monitor.interval(), Duration::from_millis(5));
        // The first generation is 1: whoever starts at 0 looks at the file once.
        assert_eq!(probe.config_generation(), 1);
        assert!(!probe.stop_file_present());
        assert!(monitor.is_running());

        // A file that is left alone does not move the generation.
        wait_for("ten samples", || monitor.samples() >= 10);
        assert_eq!(probe.config_generation(), 1);

        // A longer file, a file that is gone and a file that is back all do.
        std::fs::write(&config, "a = 1\nb = 2\n").unwrap();
        wait_for("the edit", || probe.config_generation() == 2);
        std::fs::remove_file(&config).unwrap();
        wait_for("the removal", || probe.config_generation() == 3);
        std::fs::write(&config, "a = 1\n").unwrap();
        wait_for("the return", || probe.config_generation() == 4);

        // The STOP file is seen when it appears and when it goes.
        std::fs::write(&stop, "").unwrap();
        wait_for("the STOP file", || probe.stop_file_present());
        std::fs::remove_file(&stop).unwrap();
        wait_for("its removal", || !probe.stop_file_present());
        assert_eq!(
            probe.config_generation(),
            4,
            "the STOP file moved the generation"
        );

        drop(probe);
        assert!(!monitor.is_running(), "the thread outlived its probe");
        let samples = monitor.samples();
        thread::sleep(Duration::from_millis(30));
        assert_eq!(monitor.samples(), samples, "samples after the end");
    }

    #[test]
    fn a_stop_file_that_is_there_at_the_start_is_seen_at_once() {
        let dir = scratch("stop_at_start");
        let stop = dir.join("STOP");
        std::fs::write(&stop, "").unwrap();
        let probe = FileProbe::start(None, &stop, Duration::from_secs(3600)).unwrap();
        assert!(probe.stop_file_present());
        // Without a configuration file the generation never moves.
        assert_eq!(probe.config_generation(), 1);
    }

    #[test]
    fn a_probe_with_a_long_interval_ends_at_once() {
        let dir = scratch("long_interval");
        let probe = FileProbe::start(None, &dir.join("STOP"), Duration::from_secs(3600)).unwrap();
        let monitor = probe.monitor();
        // Give the thread time to go to sleep for its hour.
        thread::sleep(Duration::from_millis(50));
        assert!(monitor.is_running());
        let start = Instant::now();
        drop(probe);
        let waited = start.elapsed();
        println!(
            "a probe sleeping for an hour ended {:.2} ms after it was dropped",
            waited.as_secs_f64() * 1.0e3
        );
        assert!(!monitor.is_running());
        assert!(waited < Duration::from_secs(1), "the end took {waited:?}");
        assert_eq!(monitor.samples(), 0);
    }

    #[test]
    fn an_interval_of_zero_is_raised() {
        let dir = scratch("zero_interval");
        let probe = FileProbe::start(None, &dir.join("STOP"), Duration::ZERO).unwrap();
        assert_eq!(probe.monitor().interval(), FileProbe::MIN_INTERVAL);
    }

    #[cfg(windows)]
    mod cpu {
        use std::ffi::c_void;
        use std::os::windows::io::AsRawHandle;
        use std::time::Duration;

        #[repr(C)]
        #[derive(Default)]
        struct FileTime {
            low: u32,
            high: u32,
        }

        impl FileTime {
            /// The value counts 100 ns units.
            fn duration(&self) -> Duration {
                let units = (u64::from(self.high) << 32) | u64::from(self.low);
                Duration::from_nanos(units * 100)
            }
        }

        unsafe extern "system" {
            fn GetThreadTimes(
                thread: *mut c_void,
                creation: *mut FileTime,
                exit: *mut FileTime,
                kernel: *mut FileTime,
                user: *mut FileTime,
            ) -> i32;
        }

        /// Processor time used so far by `thread`, in kernel and user mode.
        pub fn thread_time<T>(thread: &std::thread::JoinHandle<T>) -> Option<Duration> {
            let mut creation = FileTime::default();
            let mut exit = FileTime::default();
            let mut kernel = FileTime::default();
            let mut user = FileTime::default();
            // SAFETY: the handle belongs to a thread that has not been joined, and the
            // four pointers refer to live values of the layout the function expects.
            let ok = unsafe {
                GetThreadTimes(
                    thread.as_raw_handle(),
                    &mut creation,
                    &mut exit,
                    &mut kernel,
                    &mut user,
                )
            };
            (ok != 0).then(|| kernel.duration() + user.duration())
        }
    }

    /// The price of the probe: what its thread costs per second of run. Measured two
    /// ways, the time the thread spends in its samples and the processor time the
    /// system has charged to it.
    #[cfg(windows)]
    #[test]
    fn the_probe_thread_uses_little_processor_time() {
        let dir = scratch("cpu_time");
        let config = dir.join("case.toml");
        std::fs::write(&config, "a = 1\n").unwrap();
        let interval = Duration::from_millis(20);
        let probe = FileProbe::start(Some(&config), &dir.join("STOP"), interval).unwrap();
        let monitor = probe.monitor();
        let thread = probe.thread.as_ref().unwrap();

        let cpu_before = cpu::thread_time(thread).expect("thread times");
        let busy_before = monitor.busy();
        let samples_before = monitor.samples();
        let start = Instant::now();
        thread::sleep(Duration::from_secs(3));
        let seconds = start.elapsed().as_secs_f64();
        let cpu = cpu::thread_time(thread).expect("thread times") - cpu_before;
        let busy = monitor.busy() - busy_before;
        let samples = monitor.samples() - samples_before;

        let rate = samples as f64 / seconds;
        println!(
            "probe thread at {} ms: {:.1} samples/s, {:.0} us per sample, {:.2} ms busy per second ({:.2} % of one core), {:.2} ms of processor time per second charged by the system",
            interval.as_millis(),
            rate,
            busy.as_secs_f64() * 1.0e6 / samples.max(1) as f64,
            busy.as_secs_f64() * 1.0e3 / seconds,
            busy.as_secs_f64() * 100.0 / seconds,
            cpu.as_secs_f64() * 1.0e3 / seconds,
        );
        // The interval is kept: 50 samples per second less the time the samples take.
        assert!(
            (35.0..=50.5).contains(&rate),
            "{rate:.1} samples per second at an interval of 20 ms"
        );
        // Generous: a busy machine makes metadata queries slower, not the probe wrong.
        assert!(
            busy.as_secs_f64() < 0.25 * seconds,
            "the probe was busy for {busy:?} of {seconds:.1} s"
        );
    }
}
