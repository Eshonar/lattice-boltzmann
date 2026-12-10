//! The refinement indicator (`docs/spec/amr_pool.md` section 12) of the fields of a
//! compressible step where they live (`n_macro` 7, [`M_ROWS`](crate::comp_step::M_ROWS)): the
//! CPU reads its host fields, the GPU runs both passes on its device and reads back only the
//! patch values, so a regrid reads no M back (14.25). Both give the bits of
//! [`cpu_indicator`](crate::indicator::cpu_indicator) on a host copy of the fields.

use lbm_kernels::KernelError;

use crate::comp_step::CompStepExec;
use crate::indicator::{IndicatorParams, PatchIndicator};
use crate::tree::Derived;

/// A node pool that computes the indicator on its compressible step fields.
pub trait CompIndicateExec: CompStepExec {
    /// The indicator of the patches `0 .. derived.n_patches()` of the tree's patch list (in that
    /// order) from the fields' M and flags as they are: call it after `CompMultiStep::macro_all`
    /// and `refresh_ghosts` (the M of the present state). `derived` is the tree's last derive.
    fn comp_indicate(
        &mut self,
        f: &mut Self::CompStepFields,
        derived: &Derived,
        params: &IndicatorParams,
    ) -> Result<Vec<PatchIndicator>, KernelError>;
}
