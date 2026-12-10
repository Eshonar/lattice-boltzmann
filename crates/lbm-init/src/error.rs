//! Errors of this crate.

use thiserror::Error;

/// What can go wrong between a source file and the initial state.
#[derive(Debug, Error)]
pub enum InitError {
    /// The file could not be read.
    #[error("{path}: {source}")]
    Io {
        /// File name.
        path: String,
        /// Underlying error.
        source: std::io::Error,
    },
    /// The file was read but its content is not what the format requires.
    #[error("{path}: {reason}")]
    Format {
        /// File name.
        path: String,
        /// What is wrong, with the position where known.
        reason: String,
    },
    /// The file is valid but uses a feature this reader does not implement.
    #[error("{path}: not supported: {reason}")]
    Unsupported {
        /// File name.
        path: String,
        /// The feature.
        reason: String,
    },
    /// A column named by the caller is missing or has the wrong shape.
    #[error("column `{name}`: {reason}")]
    Column {
        /// Column name.
        name: String,
        /// What is wrong.
        reason: String,
    },
    /// The conditions cannot be applied.
    #[error("conditions: {0}")]
    Conditions(String),
    /// The source has no usable points.
    #[error("source: {0}")]
    BadSource(String),
    /// The target description is inconsistent.
    #[error("target: {0}")]
    BadTarget(String),
    /// An option is out of range.
    #[error("option: {0}")]
    BadOption(String),
}
