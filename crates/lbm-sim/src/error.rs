//! The error type of the solver.

use std::path::PathBuf;

use thiserror::Error;

/// Why a run could not be built, stepped, written or restored.
#[derive(Debug, Error)]
pub enum SimError {
    #[error(transparent)]
    Config(#[from] lbm_io::ConfigError),
    #[error(transparent)]
    Control(#[from] lbm_ctl::ControlError),
    #[error(transparent)]
    Kernel(#[from] lbm_kernels::KernelError),
    #[error(transparent)]
    Mesh(#[from] lbm_mesh::MeshError),
    #[error(transparent)]
    Checkpoint(#[from] lbm_io::CheckpointError),
    #[error(transparent)]
    Vtk(#[from] lbm_io::VtkError),
    #[error(transparent)]
    Slice(#[from] lbm_io::SliceError),
    #[error("{}: {source}", path.display())]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// The configuration asks for something this milestone does not implement.
    #[error("not supported yet: {0}")]
    Unsupported(String),
    /// An argument or an environment variable has a value that cannot be used.
    #[error("{0}")]
    Invalid(String),
    /// A checkpoint was written for another grid, storage format or time step.
    #[error("checkpoint {} does not fit the configuration: {reason}", path.display())]
    CheckpointMismatch { path: PathBuf, reason: String },
    /// The run reached its end but the final checkpoint is not on disk.
    #[error("{0}")]
    Finalise(String),
}

impl SimError {
    pub(crate) fn io(path: impl Into<PathBuf>) -> impl FnOnce(std::io::Error) -> SimError {
        let path = path.into();
        move |source| SimError::Io { path, source }
    }
}
