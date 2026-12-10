//! Why a run stops, and the Ctrl+C handler.
//!
//! Every way of stopping a run ends in one [`StopReason`], which the solver sees at a
//! step boundary through [`crate::RunControl::should_stop`].

use std::fmt;
use std::sync::Once;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use serde::Serialize;

/// Why the run stops.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum StopReason {
    /// Ctrl+C, Ctrl+Break or the console window being closed.
    Interrupt,
    /// The `stop` command of the control connection.
    Command,
    /// The file `STOP` appeared in the output directory.
    StopFile,
    /// `run.stop = true` in the configuration.
    ConfigFlag,
    /// The step count reached `run.max_steps`.
    StepLimit { max_steps: u64 },
    /// The simulated time reached `run.max_time`.
    TimeLimit { max_time: f64 },
    /// The wall-clock time reached `run.max_wall_hours`.
    WallClockLimit { max_wall_hours: f64 },
    /// The solver itself asked for the stop (see [`crate::RunControl::request_stop`]),
    /// for example because the run diverged or reached its own criterion.
    Solver { message: String },
}

impl StopReason {
    /// Short machine-readable name, as in the JSON form.
    pub fn code(&self) -> &'static str {
        match self {
            StopReason::Interrupt => "interrupt",
            StopReason::Command => "command",
            StopReason::StopFile => "stop_file",
            StopReason::ConfigFlag => "config_flag",
            StopReason::StepLimit { .. } => "step_limit",
            StopReason::TimeLimit { .. } => "time_limit",
            StopReason::WallClockLimit { .. } => "wall_clock_limit",
            StopReason::Solver { .. } => "solver",
        }
    }
}

impl fmt::Display for StopReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StopReason::Interrupt => write!(f, "interrupted from the keyboard (Ctrl+C)"),
            StopReason::Command => write!(f, "stop command received over the control connection"),
            StopReason::StopFile => write!(f, "the file STOP was found in the output directory"),
            StopReason::ConfigFlag => write!(f, "run.stop is true in the configuration"),
            StopReason::StepLimit { max_steps } => write!(f, "run.max_steps = {max_steps} reached"),
            StopReason::TimeLimit { max_time } => write!(f, "run.max_time = {max_time} s reached"),
            StopReason::WallClockLimit { max_wall_hours } => {
                write!(f, "run.max_wall_hours = {max_wall_hours} h reached")
            }
            StopReason::Solver { message } => write!(f, "stopped by the solver: {message}"),
        }
    }
}

/// Set by the Ctrl+C handler.
static INTERRUPTED: AtomicBool = AtomicBool::new(false);
/// How many times Ctrl+C was pressed.
static PRESSES: AtomicU32 = AtomicU32::new(0);
static INSTALL: Once = Once::new();
static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Exit code of a process that is ended by the second Ctrl+C.
pub const FORCED_EXIT_CODE: i32 = 130;

/// Installs the Ctrl+C handler of the process, once.
///
/// The first Ctrl+C (or Ctrl+Break, or closing the console window) only sets a flag: the
/// run stops at the next step boundary, after its checkpoint. A second Ctrl+C ends the
/// process at once with exit code [`FORCED_EXIT_CODE`]; a checkpoint that was being
/// written is then left as a `.tmp` file and the previous checkpoint stays valid.
///
/// Returns false when no handler could be installed, for example because the host
/// program already owns the signal.
pub fn install_interrupt_handler() -> bool {
    INSTALL.call_once(|| {
        let installed = ctrlc::set_handler(|| {
            INTERRUPTED.store(true, Ordering::SeqCst);
            if PRESSES.fetch_add(1, Ordering::SeqCst) >= 1 {
                std::process::exit(FORCED_EXIT_CODE);
            }
        })
        .is_ok();
        INSTALLED.store(installed, Ordering::SeqCst);
    });
    INSTALLED.load(Ordering::SeqCst)
}

/// The flag the Ctrl+C handler sets.
pub fn interrupt_flag() -> &'static AtomicBool {
    &INTERRUPTED
}

/// True when `step` is a non-zero multiple of `interval`; an interval of 0 means
/// "never". For periodic output: `due(step, config.checkpoint.interval)`.
pub fn due(step: u64, interval: u64) -> bool {
    interval != 0 && step != 0 && step.is_multiple_of(interval)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasons_have_codes_and_text() {
        let reasons = [
            StopReason::Interrupt,
            StopReason::Command,
            StopReason::StopFile,
            StopReason::ConfigFlag,
            StopReason::StepLimit { max_steps: 10 },
            StopReason::TimeLimit { max_time: 1.5 },
            StopReason::WallClockLimit {
                max_wall_hours: 2.0,
            },
            StopReason::Solver {
                message: "density is not finite".into(),
            },
        ];
        let mut codes: Vec<&str> = reasons.iter().map(|r| r.code()).collect();
        for reason in &reasons {
            let json = serde_json::to_value(reason).unwrap();
            assert_eq!(json["reason"], reason.code());
            assert!(!reason.to_string().is_empty());
        }
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes.len(), reasons.len());
        assert_eq!(
            serde_json::to_string(&StopReason::StepLimit { max_steps: 10 }).unwrap(),
            r#"{"reason":"step_limit","max_steps":10}"#
        );
    }

    #[test]
    fn periodic_actions_skip_step_zero_and_interval_zero() {
        assert!(!due(0, 10));
        assert!(!due(5, 10));
        assert!(due(10, 10));
        assert!(due(30, 10));
        assert!(!due(30, 0));
    }
}
