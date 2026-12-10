//! Error type of the crate.

use std::fmt;

/// Everything that can go wrong while reading, writing or preparing a surface.
#[derive(Debug)]
pub enum GeomError {
    /// Reading or writing a file failed.
    Io(std::io::Error),
    /// The file content is not what its format requires.
    Parse(String),
    /// The file extension or content matches no supported format.
    UnsupportedFormat(String),
    /// The mesh has no usable triangle.
    EmptyMesh,
    /// The mesh violates a requirement of the requested operation.
    InvalidMesh(String),
}

impl fmt::Display for GeomError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GeomError::Io(e) => write!(f, "I/O error: {e}"),
            GeomError::Parse(m) => write!(f, "parse error: {m}"),
            GeomError::UnsupportedFormat(m) => write!(f, "unsupported format: {m}"),
            GeomError::EmptyMesh => write!(f, "the mesh has no usable triangle"),
            GeomError::InvalidMesh(m) => write!(f, "invalid mesh: {m}"),
        }
    }
}

impl std::error::Error for GeomError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            GeomError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for GeomError {
    fn from(e: std::io::Error) -> Self {
        GeomError::Io(e)
    }
}

/// Result alias used across the crate.
pub type Result<T> = std::result::Result<T, GeomError>;
