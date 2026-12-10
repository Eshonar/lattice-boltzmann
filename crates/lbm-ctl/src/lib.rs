//! Run-time control of a simulation.
//!
//! * [`RunControl`] is what the time loop talks to: one call per coarse step tells it
//!   what changed and whether to stop, and [`RunControl::finalise`] ends the run with
//!   its checkpoint.
//! * [`ConfigWatcher`] follows the configuration file and applies edits of runtime
//!   keys without ever replacing a working configuration by a broken one.
//! * The file probe ([`ProbeMonitor`] shows it) is a background thread that asks the
//!   file system about the configuration file and the `STOP` file, so that the time
//!   loop does not have to at every step.
//! * [`ControlServer`] accepts line-delimited JSON commands on 127.0.0.1
//!   (see [`protocol`]); `tools/lbmctl.py` is a client for it.
//! * [`StopReason`] is the single form every way of stopping a run takes.
//!
//! The crate depends on `lbm-io` for the configuration and the checkpoint container
//! and on nothing of the solver: checkpoints and slices are written by closures and
//! requests the solver fulfils.

pub mod probe;
pub mod protocol;
pub mod run;
pub mod server;
pub mod status;
pub mod stop;
pub mod watcher;

pub use probe::ProbeMonitor;
pub use run::{
    Action, ChangeSource, CheckpointRequest, ControlError, ControlOptions, FinaliseError,
    Finalised, Interrupt, RunControl, SliceDone, SliceRequest,
};
pub use server::{CommandQueue, ControlServer, Pending, Reply};
pub use status::{CheckpointStatus, Progress, RunState, Status};
pub use stop::{StopReason, due, install_interrupt_handler};
pub use watcher::{ConfigWatcher, WatchEvent};
