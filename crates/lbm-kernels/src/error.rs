//! The error type of this crate: a status code of the C ABI and a message.

use std::ffi::CStr;

use crate::ffi;

/// Error returned by the kernel library or by an argument check on the Rust side.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelError {
    /// One of the `LBM_ERR_*` codes in [`ffi`].
    pub code: i32,
    pub message: String,
}

impl KernelError {
    /// An argument was rejected before any kernel ran.
    pub fn invalid(message: impl Into<String>) -> Self {
        KernelError {
            code: ffi::LBM_ERR_INVALID_ARG,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for KernelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "kernel error {}: {}", self.code, self.message)
    }
}

impl std::error::Error for KernelError {}

/// Turns a C status code into a `Result`, reading the thread's last error message on failure.
/// Call it on the thread that made the failing call: the message is per thread.
pub fn check(code: i32) -> Result<(), KernelError> {
    if code == ffi::LBM_OK {
        return Ok(());
    }
    // SAFETY: lbm_last_error returns a pointer to a NUL-terminated thread-local buffer.
    let message = unsafe { CStr::from_ptr(ffi::lbm_last_error()) }
        .to_string_lossy()
        .into_owned();
    Err(KernelError { code, message })
}
