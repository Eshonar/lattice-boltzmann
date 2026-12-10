//! The body force of the kernels (`docs/spec/force.md` sections 2.1, 2.4 and 5): the types and
//! the Rust copy of the maps of `lbm/force.h` live in [`lbm_core::force`] (shared with the Rust
//! references, which do not depend on this crate); this module re-exports them with the
//! kernels' error type.

pub use lbm_core::force::*;

impl From<ForceError> for crate::KernelError {
    fn from(e: ForceError) -> Self {
        crate::KernelError::invalid(e.0)
    }
}
