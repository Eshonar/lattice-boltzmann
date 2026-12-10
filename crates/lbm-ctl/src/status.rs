//! What the solver reports at a step boundary and what clients see of it.

use std::time::{SystemTime, UNIX_EPOCH};

use lbm_io::CheckpointInfo;
use serde::Serialize;

use crate::stop::StopReason;

/// The state of the run as the solver knows it at a step boundary. Passed to
/// [`crate::RunControl::poll`]; everything in it reaches clients through `status`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Progress {
    /// Completed steps of the coarsest level.
    pub step: u64,
    /// Simulated time in s.
    pub time: f64,
    /// Number of active cells on each level, coarsest first.
    pub cells_per_level: Vec<u64>,
    /// Throughput in million lattice-cell updates per second of wall-clock time.
    pub mlups: f64,
    /// Host memory in use by the solver's buffers, in bytes.
    pub host_memory_bytes: u64,
    /// Memory in use on each GPU, in bytes, in the order of `devices.gpus`.
    pub gpu_memory_bytes: Vec<u64>,
    /// Anything else worth showing, for example patches per device. Null when unused.
    pub extra: serde_json::Value,
}

/// What the run is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RunState {
    Running,
    Paused,
    /// A stop was requested; the final checkpoint is being written.
    Stopping,
    /// The final checkpoint is on disk.
    Finished,
}

/// The newest checkpoint of the run.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CheckpointStatus {
    pub path: String,
    pub step: u64,
    pub time: f64,
    pub bytes: u64,
    /// Seconds since 1970 at which it was reported as written.
    pub written_unix: u64,
}

impl CheckpointStatus {
    /// The status entry for a checkpoint that has just been written.
    pub fn now(info: &CheckpointInfo) -> Self {
        Self {
            path: info.path.display().to_string(),
            step: info.step,
            time: info.time,
            bytes: info.bytes,
            written_unix: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
        }
    }
}

/// Memory in use.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MemoryStatus {
    pub host_bytes: u64,
    pub gpu_bytes: Vec<u64>,
}

/// The result of the `status` command.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Status {
    pub case: String,
    pub state: RunState,
    pub step: u64,
    pub time: f64,
    /// Sum of `cells_per_level`.
    pub cells: u64,
    pub cells_per_level: Vec<u64>,
    pub mlups: f64,
    pub memory: MemoryStatus,
    /// Wall-clock seconds since the control was started.
    pub wall_seconds: f64,
    pub last_checkpoint: Option<CheckpointStatus>,
    /// Set once a stop has been requested.
    pub stop: Option<StopReason>,
    pub output_dir: String,
    pub extra: serde_json::Value,
}

impl Status {
    /// Combines the solver's report with what the control knows.
    pub fn new(
        case: &str,
        output_dir: &str,
        state: RunState,
        progress: &Progress,
        wall_seconds: f64,
        last_checkpoint: Option<CheckpointStatus>,
        stop: Option<StopReason>,
    ) -> Self {
        Self {
            case: case.to_string(),
            state,
            step: progress.step,
            time: progress.time,
            cells: progress.cells_per_level.iter().sum(),
            cells_per_level: progress.cells_per_level.clone(),
            mlups: progress.mlups,
            memory: MemoryStatus {
                host_bytes: progress.host_memory_bytes,
                gpu_bytes: progress.gpu_memory_bytes.clone(),
            },
            wall_seconds,
            last_checkpoint,
            stop,
            output_dir: output_dir.to_string(),
            extra: progress.extra.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_serialises_with_the_documented_names() {
        let progress = Progress {
            step: 1200,
            time: 0.9375,
            cells_per_level: vec![262_144, 65_536],
            mlups: 812.5,
            host_memory_bytes: 1 << 30,
            gpu_memory_bytes: vec![3 << 30],
            extra: serde_json::json!({ "patches_on_gpu": 4000 }),
        };
        let status = Status::new(
            "cavity3d",
            "runs/cavity3d",
            RunState::Paused,
            &progress,
            12.5,
            None,
            Some(StopReason::StepLimit { max_steps: 1200 }),
        );
        let json = serde_json::to_value(&status).unwrap();
        assert_eq!(json["state"], "paused");
        assert_eq!(json["step"], 1200);
        assert_eq!(json["cells"], 327_680);
        assert_eq!(
            json["cells_per_level"],
            serde_json::json!([262_144, 65_536])
        );
        assert_eq!(json["memory"]["gpu_bytes"][0], 3u64 << 30);
        assert_eq!(json["last_checkpoint"], serde_json::Value::Null);
        assert_eq!(json["stop"]["reason"], "step_limit");
        assert_eq!(json["extra"]["patches_on_gpu"], 4000);
    }
}
