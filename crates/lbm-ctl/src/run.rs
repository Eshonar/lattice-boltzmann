//! [`RunControl`]: everything the time loop needs to be steered from outside.
//!
//! ```no_run
//! # use lbm_ctl::{Action, ControlOptions, Progress, RunControl};
//! # fn step() {} fn progress() -> Progress { Progress::default() }
//! # fn write_checkpoint() -> Result<lbm_io::CheckpointInfo, std::io::Error> { todo!() }
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut control = RunControl::start("cases/cavity3d.toml".as_ref(), ControlOptions::default())?;
//! loop {
//!     // Once per coarse step, at the step boundary.
//!     for action in control.poll(&progress()) {
//!         match action {
//!             Action::ConfigChanged { .. } => { /* read control.config() again */ }
//!             Action::Checkpoint(request) => {
//!                 let written = write_checkpoint().map_err(|e| e.to_string());
//!                 control.complete_checkpoint(request, written);
//!             }
//!             other => println!("{other}"),
//!         }
//!     }
//!     if control.should_stop().is_some() {
//!         break;
//!     }
//!     if control.is_paused() {
//!         control.idle(std::time::Duration::from_millis(100));
//!         continue;
//!     }
//!     step();
//! }
//! // The only way to end: the checkpoint is written inside this call.
//! let finished = control.finalise(&progress(), |_reason| write_checkpoint())?;
//! println!("stopped: {}; restart from {}", finished.reason, finished.checkpoint.path.display());
//! # Ok(()) }
//! ```
//!
//! # The stop contract
//!
//! A run ends for exactly one [`StopReason`], whatever asked for it: the file `STOP` in
//! the output directory, `run.stop = true` in the configuration, the `stop` command,
//! Ctrl+C, a run limit, or the solver itself through [`RunControl::request_stop`]. The
//! solver sees it at a step boundary through [`RunControl::should_stop`] and must then
//! call [`RunControl::finalise`]. `finalise` runs the checkpoint writer it is given,
//! opens the file that was written to check that it is a complete checkpoint of the
//! current step, and only then returns [`Finalised`]. That value cannot be made any
//! other way, so a solver whose `run` function returns `Finalised` cannot end a run
//! without a checkpoint on disk.

use std::collections::VecDeque;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use lbm_io::atomic::write_atomic;
use lbm_io::config::{Config, ConfigError, RestartMode, RuntimeDiff, SetError, SliceConfig};
use lbm_io::{
    CheckpointError, CheckpointInfo, CheckpointReader, CheckpointStore, OutputLayout, SliceImage,
};
use serde_json::{Value, json};
use thiserror::Error;

use crate::probe::{FileProbe, ProbeMonitor};
use crate::protocol::Command;
use crate::server::{CommandQueue, ControlServer, Pending, Reply};
use crate::status::{CheckpointStatus, Progress, RunState, Status};
use crate::stop::{self, StopReason};
use crate::watcher::{ConfigWatcher, WatchEvent};

/// Commands carried out per call of [`RunControl::poll`]; the rest wait for the next.
const COMMANDS_PER_POLL: usize = 64;

/// Where Ctrl+C comes from.
#[derive(Debug, Clone, Default)]
pub enum Interrupt {
    /// Install the process-wide handler ([`stop::install_interrupt_handler`]).
    #[default]
    CtrlC,
    /// Watch this flag instead; for hosts that own the signal, and for tests.
    Flag(Arc<AtomicBool>),
    /// Ignore interrupts.
    None,
}

/// How a [`RunControl`] is set up.
#[derive(Debug, Clone)]
pub struct ControlOptions {
    pub interrupt: Interrupt,
    /// See [`ConfigWatcher::with_settle`].
    pub settle: Duration,
    /// See [`ConfigWatcher::with_stamp_resolution`].
    pub stamp_resolution: Duration,
    /// How the file system is looked at, that is the configuration file's modification
    /// time and size and the presence of the `STOP` file.
    ///
    /// * Greater than zero (the default is 20 ms): this is the interval of the file
    ///   probe, a background thread that makes the two metadata queries and publishes
    ///   what it saw. [`RunControl::poll`] then reads two atomics at every step and
    ///   makes no system call for the files while nothing has changed. An edit or a
    ///   `STOP` file reaches the run at the first step boundary after the next sample,
    ///   so at most this interval later than it would with a query at every step.
    /// * Zero: there is no thread, and `poll` makes the two queries itself at every
    ///   call. This is the mode to fall back to where a thread is not wanted; it costs
    ///   two metadata queries per step.
    ///
    /// Commands, the interrupt flag and the run limits are checked at every poll
    /// whatever this says.
    pub file_check_interval: Duration,
}

impl ControlOptions {
    /// Default of [`ControlOptions::file_check_interval`]: the file probe samples
    /// every 20 ms.
    pub const DEFAULT_FILE_CHECK_INTERVAL: Duration = Duration::from_millis(20);
}

impl Default for ControlOptions {
    fn default() -> Self {
        Self {
            interrupt: Interrupt::CtrlC,
            settle: ConfigWatcher::DEFAULT_SETTLE,
            stamp_resolution: ConfigWatcher::DEFAULT_STAMP_RESOLUTION,
            file_check_interval: Self::DEFAULT_FILE_CHECK_INTERVAL,
        }
    }
}

/// Errors from starting the control.
#[derive(Debug, Error)]
pub enum ControlError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error("{}: {source}", path.display())]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error(transparent)]
    Checkpoint(#[from] CheckpointError),
    #[error(
        "run.restart = \"always\" but there is no valid checkpoint in {}",
        dir.display()
    )]
    NoCheckpoint { dir: PathBuf },
}

/// Who changed the configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChangeSource {
    /// An edit of the configuration file.
    File,
    /// A `set` command.
    Command,
}

/// A client asked for a checkpoint now. Hand it back with
/// [`RunControl::complete_checkpoint`].
#[derive(Debug)]
pub struct CheckpointRequest {
    reply: Reply,
}

/// A client asked for a PNG slice now. Hand it back with
/// [`RunControl::complete_slice`].
#[derive(Debug)]
pub struct SliceRequest {
    /// What to draw: a configured slice, possibly with changes, or a new one.
    pub slice: SliceConfig,
    /// Where the image should go: `slices/<name>_<step>.png` in the output directory.
    pub path: PathBuf,
    reply: Reply,
}

/// What was drawn for a [`SliceRequest`].
#[derive(Debug, Clone, PartialEq)]
pub struct SliceDone {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    /// Values at the two ends of the colour map.
    pub range: (f64, f64),
}

impl SliceDone {
    /// Describes `image` after it was written to `path`.
    pub fn new(path: &Path, image: &SliceImage) -> Self {
        Self {
            path: path.to_path_buf(),
            width: image.width,
            height: image.height,
            range: image.range,
        }
    }
}

/// Something the solver has to do or log after [`RunControl::poll`].
#[derive(Debug)]
pub enum Action {
    /// A message for the log.
    Note(String),
    /// Runtime keys changed, or changes to fixed keys were ignored; `diff` lists both.
    /// The new values are in [`RunControl::config`].
    ConfigChanged {
        source: ChangeSource,
        diff: RuntimeDiff,
    },
    /// The edited configuration file cannot be used; the run goes on with the
    /// configuration it had.
    ConfigRejected { error: String },
    /// The run is now paused: call [`RunControl::idle`] instead of stepping.
    Paused,
    /// The run goes on.
    Resumed,
    /// Write a checkpoint now.
    Checkpoint(CheckpointRequest),
    /// Write a PNG slice now.
    Slice(SliceRequest),
}

impl fmt::Display for Action {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Action::Note(text) => write!(f, "{text}"),
            Action::ConfigChanged { source, diff } => {
                let source = match source {
                    ChangeSource::File => "configuration file",
                    ChangeSource::Command => "control connection",
                };
                write!(f, "configuration changed through the {source}")?;
                for line in diff.log_lines() {
                    write!(f, "\n  {line}")?;
                }
                Ok(())
            }
            Action::ConfigRejected { error } => write!(
                f,
                "the edited configuration file is not used, the run keeps its configuration: {error}"
            ),
            Action::Paused => write!(f, "paused"),
            Action::Resumed => write!(f, "resumed"),
            Action::Checkpoint(_) => write!(f, "checkpoint requested over the control connection"),
            Action::Slice(request) => write!(
                f,
                "slice `{}` requested over the control connection",
                request.slice.name
            ),
        }
    }
}

/// Proof that a run ended with its checkpoint on disk. Only
/// [`RunControl::finalise`] makes one.
// The private field, unlike `#[non_exhaustive]`, also keeps the rest of this crate from
// making one.
#[allow(clippy::manual_non_exhaustive)]
#[derive(Debug, Clone, PartialEq)]
pub struct Finalised {
    /// Why the run stopped.
    pub reason: StopReason,
    /// The checkpoint the next run continues from.
    pub checkpoint: CheckpointInfo,
    _made_by_finalise: (),
}

/// Why [`RunControl::finalise`] could not vouch for a checkpoint.
#[derive(Debug, Error)]
pub enum FinaliseError<E: fmt::Display> {
    /// The checkpoint writer failed.
    #[error("the final checkpoint could not be written: {0}")]
    Checkpoint(E),
    /// The writer reported success but the file is not a complete checkpoint.
    #[error("the final checkpoint is not usable: {0}")]
    Invalid(CheckpointError),
    /// The writer returned a checkpoint of another step.
    #[error(
        "the final checkpoint {} holds step {checkpoint_step}, but the run is at step {step}",
        path.display()
    )]
    Stale {
        path: PathBuf,
        checkpoint_step: u64,
        step: u64,
    },
}

/// Run-time control of one simulation: the configuration in effect, its file watcher,
/// the TCP server, pausing and the single stop path.
#[derive(Debug)]
pub struct RunControl {
    config: Arc<Config>,
    watcher: Option<ConfigWatcher>,
    server: Option<ControlServer>,
    queue: Option<CommandQueue>,
    backlog: VecDeque<Pending>,
    layout: OutputLayout,
    interrupt: Interrupt,
    /// Looks at the files for `poll`; `None` when `poll` looks itself.
    probe: Option<FileProbe>,
    /// The generation of the probe up to which the watcher has looked at the file.
    seen_config_generation: u64,
    /// When the watcher asked to be polled again although the file's stamp is as the
    /// probe saw it last (the settle time, a file that could not be read).
    watch_again: Option<Instant>,
    started: Instant,
    paused: bool,
    stop: Option<StopReason>,
    stop_replies: Vec<Reply>,
    last_checkpoint: Option<CheckpointStatus>,
    progress: Progress,
    notes: Vec<String>,
    control_file_written: bool,
}

fn io_error(path: &Path) -> impl Fn(std::io::Error) -> ControlError + '_ {
    move |source| ControlError::Io {
        path: path.to_path_buf(),
        source,
    }
}

impl RunControl {
    /// Reads the configuration at `config_path`, creates the output directory, starts
    /// watching the file and, if `control.tcp` is set, starts the control server.
    pub fn start(config_path: &Path, options: ControlOptions) -> Result<RunControl, ControlError> {
        let (watcher, config) = ConfigWatcher::open(config_path)?;
        let watcher = watcher
            .with_settle(options.settle)
            .with_stamp_resolution(options.stamp_resolution);
        Self::build(config, Some(watcher), options)
    }

    /// Like [`RunControl::start`] for a configuration that is already loaded. With
    /// `config_path` the file is watched; `config` is taken to be what it said when the
    /// run started.
    pub fn with_config(
        config: Config,
        config_path: Option<&Path>,
        options: ControlOptions,
    ) -> Result<RunControl, ControlError> {
        let watcher = config_path.map(|path| {
            ConfigWatcher::with_config(path, config.clone())
                .with_settle(options.settle)
                .with_stamp_resolution(options.stamp_resolution)
        });
        Self::build(config, watcher, options)
    }

    fn build(
        config: Config,
        watcher: Option<ConfigWatcher>,
        options: ControlOptions,
    ) -> Result<RunControl, ControlError> {
        let layout = OutputLayout::for_config(&config);
        layout.create_dirs().map_err(io_error(layout.root()))?;
        let config = Arc::new(config);
        let mut notes = Vec::new();

        // A STOP file from before this start would end the run at its first step.
        let stop_file = layout.stop_file();
        if stop_file.exists() {
            match std::fs::remove_file(&stop_file) {
                Ok(()) => notes.push(format!(
                    "removed {}, which was there before the run started",
                    stop_file.display()
                )),
                Err(error) => notes.push(format!(
                    "cannot remove {}: {error}; the run will stop at once",
                    stop_file.display()
                )),
            }
        }

        if config.run.stop {
            notes.push(
                "run.stop is true in the configuration: the run writes a checkpoint and ends at \
                 its first step boundary; set it to false to run"
                    .to_string(),
            );
        }

        let mut server = None;
        let mut queue = None;
        if config.control.tcp {
            match ControlServer::start_or_any_port(config.control.port, Arc::clone(&config)) {
                Ok((started, commands, moved)) => {
                    if moved {
                        notes.push(format!(
                            "port {} is in use; the control server listens on 127.0.0.1:{} instead",
                            config.control.port,
                            started.port()
                        ));
                    } else {
                        notes.push(format!(
                            "control server listening on 127.0.0.1:{}",
                            started.port()
                        ));
                    }
                    server = Some(started);
                    queue = Some(commands);
                }
                // The run does not depend on being steerable over TCP.
                Err(error) => notes.push(format!(
                    "the control server could not be started: {error}; \
                     the run can still be stopped with Ctrl+C, the STOP file or run.stop"
                )),
            }
        }

        if matches!(options.interrupt, Interrupt::CtrlC) && !stop::install_interrupt_handler() {
            notes.push("no Ctrl+C handler could be installed; Ctrl+C will end the run without a checkpoint".to_string());
        }

        // Started after the STOP file of an earlier run was dealt with, so that the
        // probe's first look is at this run's state.
        let mut probe = None;
        if options.file_check_interval > Duration::ZERO {
            match FileProbe::start(
                watcher.as_ref().map(ConfigWatcher::path),
                &stop_file,
                options.file_check_interval,
            ) {
                Ok(started) => probe = Some(started),
                // Not fatal: the time loop looks at the files itself.
                Err(error) => notes.push(format!(
                    "the file probe thread could not be started: {error};                      the configuration file and the STOP file are looked at on every step instead"
                )),
            }
        }

        let mut control = RunControl {
            config,
            watcher,
            server,
            queue,
            backlog: VecDeque::new(),
            layout,
            interrupt: options.interrupt,
            probe,
            seen_config_generation: 0,
            watch_again: None,
            started: Instant::now(),
            paused: false,
            stop: None,
            stop_replies: Vec::new(),
            last_checkpoint: None,
            progress: Progress::default(),
            notes,
            control_file_written: false,
        };
        control.write_control_file();
        control.publish_status(RunState::Running);
        Ok(control)
    }

    /// `control.json` tells clients on this machine where the run listens.
    fn write_control_file(&mut self) {
        let Some(server) = &self.server else {
            return;
        };
        let content = json!({
            "port": server.port(),
            "pid": std::process::id(),
            "case": self.config.case.name,
            "started_unix": SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
        });
        let path = self.layout.control_file();
        let mut text = content.to_string();
        text.push('\n');
        match write_atomic(&path, text.as_bytes(), false) {
            Ok(()) => self.control_file_written = true,
            Err(error) => self
                .notes
                .push(format!("cannot write {}: {error}", path.display())),
        }
    }

    /// The configuration in effect: the file as it was when the run started, with
    /// every runtime change applied since.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Where the run writes its files.
    pub fn layout(&self) -> &OutputLayout {
        &self.layout
    }

    /// The port of the control server, if it is running.
    pub fn port(&self) -> Option<u16> {
        self.server.as_ref().map(ControlServer::port)
    }

    /// The file probe of this run: its interval, how many samples it has taken and
    /// whether its thread is alive. `None` when
    /// [`ControlOptions::file_check_interval`] is zero, in which case
    /// [`RunControl::poll`] looks at the files itself.
    pub fn file_probe(&self) -> Option<ProbeMonitor> {
        self.probe.as_ref().map(FileProbe::monitor)
    }

    /// The watcher of the configuration file, for its counters; `None` when the run
    /// was started without a file to watch.
    pub fn config_watcher(&self) -> Option<&ConfigWatcher> {
        self.watcher.as_ref()
    }

    /// The checkpoint this run should continue from, following `run.restart`:
    /// the newest valid one for `auto` if there is any, none for `never`, and an error
    /// for `always` when there is none.
    pub fn restart_checkpoint(&self) -> Result<Option<CheckpointInfo>, ControlError> {
        if self.config.run.restart == RestartMode::Never {
            return Ok(None);
        }
        let dir = self.layout.checkpoint_dir();
        let latest = CheckpointStore::new(&dir).latest()?;
        if latest.is_none() && self.config.run.restart == RestartMode::Always {
            return Err(ControlError::NoCheckpoint { dir });
        }
        Ok(latest)
    }

    fn interrupted(&self) -> bool {
        match &self.interrupt {
            Interrupt::CtrlC => stop::interrupt_flag().load(Ordering::SeqCst),
            Interrupt::Flag(flag) => flag.load(Ordering::SeqCst),
            Interrupt::None => false,
        }
    }

    fn state(&self) -> RunState {
        if self.stop.is_some() {
            RunState::Stopping
        } else if self.paused {
            RunState::Paused
        } else {
            RunState::Running
        }
    }

    fn publish_status(&self, state: RunState) {
        if let Some(server) = &self.server {
            let status = Status::new(
                &self.config.case.name,
                &self.layout.root().display().to_string(),
                state,
                &self.progress,
                self.started.elapsed().as_secs_f64(),
                self.last_checkpoint.clone(),
                self.stop.clone(),
            );
            server.publish_status(&status);
        }
    }

    fn replace_config(&mut self, config: Config) {
        self.config = Arc::new(config);
        if let Some(server) = &self.server {
            server.publish_config(Arc::clone(&self.config));
        }
    }

    /// The step-boundary call: once per coarse step, and repeatedly while paused.
    ///
    /// Looks at the interrupt flag, the configuration file, the command queue, the
    /// `STOP` file and the run limits, publishes `progress` to the clients and returns
    /// what the solver has to do. Never blocks.
    ///
    /// With the file probe ([`ControlOptions::file_check_interval`] greater than zero,
    /// the default) the two files cost two atomic loads here; the file system is
    /// touched only when the probe saw the configuration file's time or size change,
    /// and then only until the watcher has dealt with that version. Without the probe
    /// every call makes two metadata queries.
    pub fn poll(&mut self, progress: &Progress) -> Vec<Action> {
        let mut actions: Vec<Action> = self.notes.drain(..).map(Action::Note).collect();
        self.progress = progress.clone();

        if self.stop.is_none() && self.interrupted() {
            self.stop = Some(StopReason::Interrupt);
        }

        if self.config.control.poll_file
            && let Some(watcher) = &mut self.watcher
        {
            let look = match &self.probe {
                Some(probe) => {
                    // Read before the watcher looks: a change the probe reports while
                    // the watcher is at work is then looked at again by the next poll.
                    let generation = probe.config_generation();
                    let look = generation != self.seen_config_generation
                        || self.watch_again.is_some_and(|at| Instant::now() >= at);
                    if look {
                        self.seen_config_generation = generation;
                    }
                    look
                }
                None => true,
            };
            let event = if look {
                let event = watcher.poll(&self.config);
                self.watch_again = watcher.retry_at();
                event
            } else {
                WatchEvent::Unchanged
            };
            match event {
                WatchEvent::Unchanged => {}
                WatchEvent::Changed { config, diff } => {
                    if !diff.applied.is_empty() {
                        self.replace_config(*config);
                    }
                    if !diff.is_empty() {
                        actions.push(Action::ConfigChanged {
                            source: ChangeSource::File,
                            diff,
                        });
                    }
                }
                WatchEvent::Rejected { error } => actions.push(Action::ConfigRejected { error }),
            }
        }

        for _ in 0..COMMANDS_PER_POLL {
            let next = self
                .backlog
                .pop_front()
                .or_else(|| self.queue.as_ref().and_then(CommandQueue::try_next));
            match next {
                Some(pending) => self.carry_out(pending, &mut actions),
                None => break,
            }
        }

        if self.stop.is_none() {
            self.stop = self.limit_reached(progress);
        }
        self.publish_status(self.state());
        actions
    }

    /// Whether the `STOP` file is there: as the probe saw it last, or by asking the
    /// file system when there is no probe.
    fn stop_file_present(&self) -> bool {
        match &self.probe {
            Some(probe) => probe.stop_file_present(),
            None => self.layout.stop_file().exists(),
        }
    }

    /// The stop sources that are conditions rather than events.
    fn limit_reached(&self, progress: &Progress) -> Option<StopReason> {
        let run = &self.config.run;
        if self.stop_file_present() {
            return Some(StopReason::StopFile);
        }
        if run.stop {
            return Some(StopReason::ConfigFlag);
        }
        if let Some(max_steps) = run.max_steps
            && progress.step >= max_steps
        {
            return Some(StopReason::StepLimit { max_steps });
        }
        if let Some(max_time) = run.max_time
            && progress.time >= max_time
        {
            return Some(StopReason::TimeLimit { max_time });
        }
        if let Some(max_wall_hours) = run.max_wall_hours
            && self.started.elapsed().as_secs_f64() >= max_wall_hours * 3600.0
        {
            return Some(StopReason::WallClockLimit { max_wall_hours });
        }
        None
    }

    fn carry_out(&mut self, pending: Pending, actions: &mut Vec<Action>) {
        let Pending { command, reply } = pending;
        match command {
            Command::Set { key, value } => match self.config.set_json(&key, &value) {
                Ok((config, diff)) => {
                    let result = json!({
                        "key": key,
                        "value": config.get_json(&key),
                        "step": self.progress.step,
                        "applied": diff.to_json()["applied"],
                    });
                    if !diff.applied.is_empty() {
                        self.replace_config(config);
                        actions.push(Action::ConfigChanged {
                            source: ChangeSource::Command,
                            diff,
                        });
                    }
                    reply.ok(result);
                }
                Err(error) => {
                    let (code, hint) = match &error {
                        SetError::BadKey(_) => ("bad_key", ""),
                        SetError::BadValue(_) => ("bad_value", ""),
                        SetError::NotRuntime { .. } => (
                            "not_runtime",
                            "; the command `keys` lists the keys that can be changed",
                        ),
                        SetError::Invalid(_) => ("invalid_value", ""),
                    };
                    reply.error(code, &format!("{error}{hint}"));
                }
            },
            Command::Pause => {
                if !self.paused {
                    self.paused = true;
                    actions.push(Action::Paused);
                }
                reply.ok(json!({ "state": "paused", "step": self.progress.step }));
            }
            Command::Resume => {
                if self.paused {
                    self.paused = false;
                    actions.push(Action::Resumed);
                }
                reply.ok(json!({ "state": "running", "step": self.progress.step }));
            }
            Command::Stop => {
                if self.stop.is_none() {
                    self.stop = Some(StopReason::Command);
                }
                // Answered by `finalise`, when the checkpoint is on disk.
                self.stop_replies.push(reply);
            }
            Command::Checkpoint => actions.push(Action::Checkpoint(CheckpointRequest { reply })),
            Command::Slice { name, changes } => match self.resolve_slice(name, changes) {
                Ok(slice) => {
                    let path = self.layout.slice_path(&slice.name, self.progress.step);
                    actions.push(Action::Slice(SliceRequest { slice, path, reply }));
                }
                Err(message) => reply.error("bad_argument", &message),
            },
        }
    }

    /// Builds the slice a `slice` command asks for.
    fn resolve_slice(
        &self,
        name: Option<String>,
        changes: serde_json::Map<String, Value>,
    ) -> Result<SliceConfig, String> {
        let configured = name
            .as_deref()
            .and_then(|n| self.config.output.slice.iter().find(|s| s.name == n));
        let mut table = match configured {
            Some(slice) => match serde_json::to_value(slice) {
                Ok(Value::Object(table)) => table,
                _ => return Err("the configured slice cannot be encoded".to_string()),
            },
            None => {
                let complete = ["plane", "position", "field"]
                    .iter()
                    .all(|key| changes.contains_key(*key));
                if !complete {
                    let known: Vec<&str> = self
                        .config
                        .output
                        .slice
                        .iter()
                        .map(|s| s.name.as_str())
                        .collect();
                    return Err(match name {
                        Some(name) => format!(
                            "no slice named `{name}` is configured (configured: {}); \
                             a new slice needs plane, position and field",
                            if known.is_empty() {
                                "none".to_string()
                            } else {
                                known.join(", ")
                            }
                        ),
                        None => "a new slice needs plane, position and field".to_string(),
                    });
                }
                let mut table = serde_json::Map::new();
                table.insert(
                    "name".to_string(),
                    Value::String(name.unwrap_or_else(|| "request".to_string())),
                );
                table
            }
        };
        table.extend(changes);
        // A slice made on request is drawn once.
        table.insert("interval".to_string(), Value::from(0));
        let slice: SliceConfig =
            serde_json::from_value(Value::Object(table)).map_err(|e| e.to_string())?;
        self.config.check_slice(&slice).map_err(|e| e.to_string())?;
        Ok(slice)
    }

    /// The reason the run must stop, once there is one. It never goes away again.
    pub fn should_stop(&self) -> Option<&StopReason> {
        self.stop.as_ref()
    }

    /// Asks for the run to stop from inside the solver, for example when it diverged or
    /// when the flow has become steady (`run.steady_tolerance`, which the solver reads
    /// from [`RunControl::config`] so that a change during the run takes effect).
    /// An earlier reason is kept.
    pub fn request_stop(&mut self, message: impl Into<String>) {
        if self.stop.is_none() {
            self.stop = Some(StopReason::Solver {
                message: message.into(),
            });
        }
    }

    /// True between a `pause` and a `resume` command.
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    /// For a paused run: waits up to `timeout` for a command to arrive, so the loop
    /// neither spins nor reacts late. Call [`RunControl::poll`] afterwards.
    pub fn idle(&mut self, timeout: Duration) {
        if !self.backlog.is_empty() {
            return;
        }
        match &self.queue {
            Some(queue) => {
                if let Some(pending) = queue.wait(timeout) {
                    self.backlog.push_back(pending);
                }
            }
            None => std::thread::sleep(timeout),
        }
    }

    /// Tells the control that a checkpoint was written, so `status` shows it. For the
    /// periodic checkpoints of `checkpoint.interval`.
    pub fn checkpoint_written(&mut self, info: &CheckpointInfo) {
        self.last_checkpoint = Some(CheckpointStatus::now(info));
        self.publish_status(self.state());
    }

    /// Answers a checkpoint request with what was written or why it failed.
    pub fn complete_checkpoint(
        &mut self,
        request: CheckpointRequest,
        written: Result<CheckpointInfo, String>,
    ) {
        match written {
            Ok(info) => {
                self.checkpoint_written(&info);
                request.reply.ok(checkpoint_json(&info));
            }
            Err(message) => request.reply.error("failed", &message),
        }
    }

    /// Answers a slice request with what was drawn or why it failed.
    pub fn complete_slice(&mut self, request: SliceRequest, drawn: Result<SliceDone, String>) {
        match drawn {
            Ok(done) => request.reply.ok(json!({
                "name": request.slice.name,
                "path": done.path.display().to_string(),
                "width": done.width,
                "height": done.height,
                "range": [done.range.0, done.range.1],
                "step": self.progress.step,
            })),
            Err(message) => request.reply.error("failed", &message),
        }
    }

    /// Ends the run. This is the only way to end one, and it cannot be done without a
    /// checkpoint: `write_checkpoint` is called with the reason for the stop and must
    /// write the state at `progress.step` and return what it wrote. The file is then
    /// opened to check that it is a complete checkpoint of that step.
    ///
    /// On success the clients waiting on a `stop` command are told where the
    /// checkpoint is, the `STOP` file and `control.json` are removed and the server is
    /// shut down. On failure the same clean-up happens, the clients get the error, and
    /// no [`Finalised`] is returned.
    ///
    /// When no stop was requested the reason is reported as a stop by the solver.
    pub fn finalise<E: fmt::Display>(
        mut self,
        progress: &Progress,
        write_checkpoint: impl FnOnce(&StopReason) -> Result<CheckpointInfo, E>,
    ) -> Result<Finalised, FinaliseError<E>> {
        self.progress = progress.clone();
        let reason = self.stop.clone().unwrap_or(StopReason::Solver {
            message: "the run ended".to_string(),
        });
        self.stop = Some(reason.clone());
        self.publish_status(RunState::Stopping);

        let outcome = write_checkpoint(&reason)
            .map_err(FinaliseError::Checkpoint)
            .and_then(|info| match CheckpointReader::open(&info.path) {
                Err(error) => Err(FinaliseError::Invalid(error)),
                Ok(reader) if reader.step() != progress.step => Err(FinaliseError::Stale {
                    path: info.path.clone(),
                    checkpoint_step: reader.step(),
                    step: progress.step,
                }),
                Ok(reader) => Ok(reader.info()),
            });

        match &outcome {
            Ok(info) => {
                self.last_checkpoint = Some(CheckpointStatus::now(info));
                let result = json!({
                    "stopped": true,
                    "reason": reason.code(),
                    "detail": reason.to_string(),
                    "checkpoint": checkpoint_json(info),
                });
                for reply in self.stop_replies.drain(..) {
                    reply.ok(result.clone());
                }
            }
            Err(error) => {
                let message = error.to_string();
                for reply in self.stop_replies.drain(..) {
                    reply.error("checkpoint_failed", &message);
                }
            }
        }
        self.publish_status(RunState::Finished);
        self.close("the run has ended");
        outcome.map(|checkpoint| Finalised {
            reason,
            checkpoint,
            _made_by_finalise: (),
        })
    }

    /// Answers whatever is still waiting, removes the files that say "running", ends
    /// the file probe thread and shuts the server down.
    fn close(&mut self, why: &str) {
        // Dropping the probe wakes its thread and waits for it to end.
        self.probe = None;
        for reply in self.stop_replies.drain(..) {
            reply.error("no_checkpoint", why);
        }
        let waiting: Vec<Pending> = self
            .backlog
            .drain(..)
            .chain(std::iter::from_fn(|| {
                self.queue.as_ref().and_then(CommandQueue::try_next)
            }))
            .collect();
        for pending in waiting {
            pending.reply.error("stopping", why);
        }
        if self.stop.is_some() {
            // The request has been served; the next start must not find it.
            let _ = std::fs::remove_file(self.layout.stop_file());
        }
        if self.control_file_written {
            let _ = std::fs::remove_file(self.layout.control_file());
            self.control_file_written = false;
        }
        if let Some(server) = self.server.take() {
            server.shutdown();
        }
        self.queue = None;
    }
}

impl Drop for RunControl {
    /// A control that is dropped without [`RunControl::finalise`] (an error return or
    /// a panic in the solver) still answers its clients and removes `control.json`.
    fn drop(&mut self) {
        self.close("the run ended without writing its final checkpoint");
    }
}

fn checkpoint_json(info: &CheckpointInfo) -> Value {
    json!({
        "path": info.path.display().to_string(),
        "step": info.step,
        "time": info.time,
        "bytes": info.bytes,
    })
}
