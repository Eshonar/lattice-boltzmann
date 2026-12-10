//! Watches the configuration file for edits made while the run is in progress.
//!
//! [`ConfigWatcher::poll`] costs one metadata query (modification time and size). The
//! file is read only when those have changed, and parsed only when its content differs
//! from the version examined last (length and CRC-32): saving a file without changing
//! it, or touching it, causes neither a parse nor an event. A file that is half
//! written, is not valid TOML or fails validation never replaces the configuration in
//! effect: the error is reported once and the run goes on with what it had.
//!
//! [`RunControl`](crate::RunControl) does not call `poll` at every step: its file
//! probe (a background thread) makes the metadata query, and `poll` is called when the
//! probe saw the file change and again when [`ConfigWatcher::retry_at`] says so.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use lbm_io::config::{Config, ConfigError, RuntimeDiff};

/// What identifies a version of the file without reading it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Stamp {
    modified: SystemTime,
    len: u64,
}

impl Stamp {
    pub(crate) fn of(path: &Path) -> std::io::Result<Stamp> {
        let meta = fs::metadata(path)?;
        Ok(Stamp {
            modified: meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
            len: meta.len(),
        })
    }
}

/// What identifies the content of a version: its length and its CRC-32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Digest {
    len: u64,
    crc: u32,
}

impl Digest {
    fn of(bytes: &[u8]) -> Digest {
        Digest {
            len: bytes.len() as u64,
            crc: crc32fast::hash(bytes),
        }
    }
}

/// Result of one [`ConfigWatcher::poll`].
#[derive(Debug, Clone, PartialEq)]
pub enum WatchEvent {
    /// Nothing new: the file is as it was, or is still being written.
    Unchanged,
    /// The file changed and is valid. `config` is the configuration to use from now
    /// on: the one in effect with the runtime keys that were edited. `diff` lists what
    /// was applied and what was ignored; it is empty when only comments changed.
    Changed {
        config: Box<Config>,
        diff: RuntimeDiff,
    },
    /// The file changed but cannot be used. The configuration in effect stays.
    Rejected { error: String },
}

/// How often a version that cannot be read is tried again before it is reported.
const READ_ATTEMPTS: u32 = 3;

/// Time [`ConfigWatcher::retry_at`] leaves between two attempts to read a file that
/// could not be read, for example because the program writing it holds it locked.
const READ_RETRY: Duration = Duration::from_millis(20);

/// Follows one configuration file.
#[derive(Debug)]
pub struct ConfigWatcher {
    path: PathBuf,
    /// The version examined last, valid or not.
    stamp: Option<Stamp>,
    /// The content of the version examined last, valid or not. `None` until a version
    /// has been read as text.
    digest: Option<Digest>,
    /// The last version of the file that was valid.
    file: Config,
    settle: Duration,
    missing_since: Option<Instant>,
    missing_reported: bool,
    read_failures: u32,
    /// Set by a poll that ended without a verdict: when to poll again.
    retry_at: Option<Instant>,
    checks: u64,
    reads: u64,
    parses: u64,
    unchanged_saves: u64,
}

impl ConfigWatcher {
    /// Default time a file must have been left alone before it is read.
    pub const DEFAULT_SETTLE: Duration = Duration::from_millis(200);

    /// Reads the configuration at `path` and starts watching it. Returns the watcher
    /// and the configuration the run starts with.
    pub fn open(path: &Path) -> Result<(ConfigWatcher, Config), ConfigError> {
        let mut attempt = 0;
        let (stamp, loaded) = loop {
            attempt += 1;
            let before = Stamp::of(path).ok();
            let loaded = fs::read_to_string(path)
                .map_err(|source| ConfigError::Io {
                    path: path.to_path_buf(),
                    source,
                })
                .and_then(|text| {
                    Config::from_toml_str(&text).map(|config| (config, Digest::of(text.as_bytes())))
                });
            let after = Stamp::of(path).ok();
            // A file that changed while it was read is read again.
            if before == after || attempt >= READ_ATTEMPTS {
                break (after, loaded);
            }
        };
        let (config, digest) = loaded?;
        let mut watcher = ConfigWatcher::with_stamp(path, config.clone(), stamp);
        watcher.digest = Some(digest);
        Ok((watcher, config))
    }

    /// Watches `path` for a run that already has its configuration, `file`, which is
    /// taken to be what the file said when the run started. The first poll reads the
    /// file and reports how it differs.
    pub fn with_config(path: &Path, file: Config) -> ConfigWatcher {
        ConfigWatcher::with_stamp(path, file, None)
    }

    fn with_stamp(path: &Path, file: Config, stamp: Option<Stamp>) -> ConfigWatcher {
        ConfigWatcher {
            path: path.to_path_buf(),
            stamp,
            digest: None,
            file,
            settle: Self::DEFAULT_SETTLE,
            missing_since: None,
            missing_reported: false,
            read_failures: 0,
            retry_at: None,
            checks: 0,
            reads: 0,
            parses: 0,
            unchanged_saves: 0,
        }
    }

    /// Sets how long the file must have been left alone before it is read. An editor
    /// that writes a file in several steps is given this time to finish.
    pub fn with_settle(mut self, settle: Duration) -> ConfigWatcher {
        self.settle = settle;
        self
    }

    /// The watched file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The last valid version of the file, as opposed to the configuration in effect.
    pub fn file_config(&self) -> &Config {
        &self.file
    }

    /// Number of calls of [`ConfigWatcher::poll`], each of which asks the file system
    /// for the file's modification time and size.
    pub fn checks(&self) -> u64 {
        self.checks
    }

    /// Number of times the file was read by [`ConfigWatcher::poll`].
    pub fn reads(&self) -> u64 {
        self.reads
    }

    /// Number of times the content was parsed by [`ConfigWatcher::poll`].
    pub fn parses(&self) -> u64 {
        self.parses
    }

    /// Number of times the file was read and found to hold what the version examined
    /// last held (a save without changes, or a touch), so that it was not parsed.
    pub fn unchanged_saves(&self) -> u64 {
        self.unchanged_saves
    }

    /// When the last [`ConfigWatcher::poll`] ended without a verdict (the file was
    /// modified less than the settle time ago, could not be read, changed while it was
    /// read, or has just disappeared): the time at which to poll again. `None` when
    /// there is nothing to look at until the file changes again.
    pub fn retry_at(&self) -> Option<Instant> {
        self.retry_at
    }

    /// Checks the file. `effective` is the configuration the run is using, which may
    /// differ from the file by values set over the control connection; an edit of the
    /// file changes the keys that were edited and leaves those values alone.
    pub fn poll(&mut self, effective: &Config) -> WatchEvent {
        self.checks += 1;
        self.retry_at = None;
        let stamp = match Stamp::of(&self.path) {
            Ok(stamp) => stamp,
            Err(error) => return self.missing(error),
        };
        self.missing_since = None;
        self.missing_reported = false;
        if self.stamp == Some(stamp) {
            return WatchEvent::Unchanged;
        }
        // A file modified a moment ago may still be growing.
        if let Ok(age) = SystemTime::now().duration_since(stamp.modified)
            && age < self.settle
        {
            self.retry_at = Some(Instant::now() + (self.settle - age));
            return WatchEvent::Unchanged;
        }

        self.reads += 1;
        let text = match fs::read_to_string(&self.path) {
            Ok(text) => text,
            Err(error) => {
                // Possibly locked by the program that is writing it: try again on the
                // next polls, then give up on this version.
                self.read_failures += 1;
                if self.read_failures < READ_ATTEMPTS {
                    self.retry_at = Some(Instant::now() + READ_RETRY);
                    return WatchEvent::Unchanged;
                }
                self.read_failures = 0;
                self.stamp = Some(stamp);
                return WatchEvent::Rejected {
                    error: format!("cannot read {}: {error}", self.path.display()),
                };
            }
        };
        self.read_failures = 0;
        // What was read must be the version that was stamped.
        if Stamp::of(&self.path).ok() != Some(stamp) {
            self.retry_at = Some(Instant::now());
            return WatchEvent::Unchanged;
        }
        // From here on this version counts as examined, whatever becomes of it: a
        // version that is rejected is not parsed again on every step.
        self.stamp = Some(stamp);
        // The second gate: a new stamp on the content examined last (the file was
        // saved without changes, or touched) is neither parsed nor reported. The
        // verdict on that content, accepted or rejected, has already been given.
        let digest = Digest::of(text.as_bytes());
        if self.digest == Some(digest) {
            self.unchanged_saves += 1;
            return WatchEvent::Unchanged;
        }
        self.digest = Some(digest);
        self.parses += 1;
        let new_file = match Config::from_toml_str(&text) {
            Ok(config) => config,
            Err(error) => {
                return WatchEvent::Rejected {
                    error: error.to_string(),
                };
            }
        };
        match effective.apply_file_changes(&self.file, &new_file) {
            Ok((config, diff)) => {
                self.file = new_file;
                WatchEvent::Changed {
                    config: Box::new(config),
                    diff,
                }
            }
            Err(error) => WatchEvent::Rejected {
                error: error.to_string(),
            },
        }
    }

    /// The file cannot be found. Editors replace a file by deleting or renaming it, so
    /// this is reported only once it has lasted longer than the settle time.
    fn missing(&mut self, error: std::io::Error) -> WatchEvent {
        let since = *self.missing_since.get_or_insert_with(Instant::now);
        if self.missing_reported {
            return WatchEvent::Unchanged;
        }
        if since.elapsed() < self.settle {
            self.retry_at = Some(since + self.settle);
            return WatchEvent::Unchanged;
        }
        self.missing_reported = true;
        // When the file comes back it is read again, whatever its time and size.
        self.stamp = None;
        WatchEvent::Rejected {
            error: format!("cannot read {}: {error}", self.path.display()),
        }
    }
}
