//! Compressible slot passes. A tree supplies the checked list and field view.
//! An external engine borrows them for one synchronous call (amr_pool.md 14.55).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use lbm_kernels::comp::CompParams;
use lbm_kernels::pool_comp_step_ffi::{self as ffi, LbmPoolCompFields};
use lbm_kernels::pool_ffi::LbmPoolTreeGpu;
use lbm_kernels::{KernelError, check};

use crate::Split;
use crate::comp_step::CompStepFields;
use crate::memory::{Access, Handoff, Visible};
use crate::split::run;
use crate::tree_cpu::Ptr;

/// A single-use invocation. The host pointers are valid only during execute.
/// F, M, A, E, r, flux and flags are in the selected memory domain. The list,
/// neighbour table, origins, roles, wall mask and range word are host metadata.
pub struct Pass<'a> {
    pub(crate) target: Target<'a>,
    pub(crate) fields: LbmPoolCompFields,
    pub(crate) op: i32,
    pub(crate) arg: i32,
    pub(crate) parity: u8,
    pub(crate) params: &'a CompParams,
}

pub(crate) enum Target<'a> {
    Host(&'a [u64], Split),
    Cuda {
        index: i32,
        tree: *mut LbmPoolTreeGpu,
        begin: u64,
        n: u64,
        counter: *mut u64,
    },
}

/// Host-visible invocation for cache maintenance. Only the slot arrays listed
/// on Pass are mapped. Neighbour writes (including AA pushes) must be covered.
#[derive(Clone, Copy)]
pub struct MappedPass<'a> {
    pub fields: LbmPoolCompFields,
    pub slots: &'a [u64],
    pub op: i32,
    pub arg: i32,
    pub parity: u8,
    pub params: &'a CompParams,
}

impl<'a> Pass<'a> {
    pub fn op(&self) -> i32 {
        self.op
    }
    pub fn arg(&self) -> i32 {
        self.arg
    }
    pub fn parity(&self) -> u8 {
        self.parity
    }
    pub fn params(&self) -> &CompParams {
        self.params
    }

    /// Checked C ABI view and the exact ordered list, for host-visible memory.
    /// Implementations must translate host metadata separately for a remote engine.
    pub fn host(&self) -> Option<MappedPass<'a>> {
        match self.target {
            Target::Host(slots, _) => Some(MappedPass {
                fields: self.fields,
                slots,
                op: self.op,
                arg: self.arg,
                parity: self.parity,
                params: self.params,
            }),
            Target::Cuda { .. } => None,
        }
    }
}

/// A mapped engine must finish all accesses before returning, including on error.
/// The built-in CUDA path queues work on the tree stream until comp_sync.
pub trait Compute: Send + Sync {
    fn can_access(&self, access: Access) -> bool;
    fn supports(&self, _op: i32, _params: &CompParams) -> bool {
        true
    }
    fn execute(&self, pass: Pass<'_>) -> Result<(), KernelError>;
}

pub struct Cpu;

impl Compute for Cpu {
    fn can_access(&self, access: Access) -> bool {
        access.host_visible()
    }

    fn execute(&self, pass: Pass<'_>) -> Result<(), KernelError> {
        let Target::Host(list, split) = pass.target else {
            return Err(KernelError::invalid("CPU requires mapped fields"));
        };
        let raw = Ptr(pass.fields);
        let params = Ptr(*pass.params);
        run(list.len() as u64, split, |_, b, e| {
            let (r, q) = (raw.get(), params.get());
            // SAFETY: the tree validated the span. Ranges have distinct slots
            // and write only their own cells and the entries those cells push.
            check(unsafe {
                ffi::lbm_pool_cpu_comp_pass(
                    &r,
                    pass.op,
                    pass.arg,
                    pass.parity as i32,
                    list.as_ptr(),
                    b,
                    e,
                    &q,
                )
            })
        })?;
        Ok(())
    }
}

pub struct Cuda(pub i32);

impl Compute for Cuda {
    fn can_access(&self, access: Access) -> bool {
        access == Access::Explicit(self.0)
    }

    fn execute(&self, pass: Pass<'_>) -> Result<(), KernelError> {
        let Target::Cuda {
            index,
            tree,
            begin,
            n,
            counter,
        } = pass.target
        else {
            return Err(KernelError::invalid("CUDA requires device fields"));
        };
        if !self.can_access(Access::Explicit(index)) {
            return Err(KernelError::invalid("wrong CUDA device"));
        }
        // SAFETY: GpuTree checked the handle and field device. Its stream
        // owns the work until the existing wait before reuse or resize.
        check(unsafe {
            ffi::lbm_pool_tree_gpu_comp_pass(
                tree,
                &pass.fields,
                pass.op,
                pass.arg,
                pass.parity as i32,
                begin,
                n,
                pass.params,
                counter,
            )
        })
    }
}

/// One pool with an additional executor. The CPU owns the tree, hooks and
/// unsupported passes. Both engines see the same slot numbers and storage.
#[derive(Clone)]
pub struct SharedDevice {
    memory: Visible,
    compute: Arc<dyn Compute>,
    failed: Arc<AtomicBool>,
}

impl SharedDevice {
    pub fn new(memory: Visible, compute: Arc<dyn Compute>) -> Result<Self, KernelError> {
        if !Cpu.can_access(memory.access()) || !compute.can_access(memory.access()) {
            return Err(KernelError::invalid("engines cannot share this memory"));
        }
        Ok(Self {
            memory,
            compute,
            failed: Arc::default(),
        })
    }

    pub fn memory(&self) -> &Visible {
        &self.memory
    }

    /// A failed pass can leave partial writes or stale host cache lines.
    pub fn ready(&self) -> Result<(), KernelError> {
        if self.failed.load(Ordering::Acquire) {
            return Err(KernelError::invalid(
                "shared pool failed; rebuild it before reuse",
            ));
        }
        Ok(())
    }

    pub(crate) fn check(&self, f: &CompStepFields) -> Result<(), KernelError> {
        self.ready()?;
        let c = &f.comp;
        for domain in [
            f.f[0].memory(),
            f.f[1].memory(),
            f.flux.memory(),
            c.m.memory(),
            c.e.memory(),
            c.a.memory(),
            c.r.memory(),
            c.flags.memory(),
        ] {
            if !Arc::ptr_eq(domain, &self.memory) {
                return Err(KernelError::invalid(
                    "fields belong to another memory domain",
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn execute(&self, pass: Pass<'_>) -> Result<(), KernelError> {
        if !self.compute.supports(pass.op, pass.params) {
            return Cpu.execute(pass);
        }
        let result = if self.memory.access() == Access::Coherent {
            self.compute.execute(pass)
        } else {
            let view = pass
                .host()
                .ok_or_else(|| KernelError::invalid("missing host mapping"))?;
            let launch = self
                .memory
                .handoff(Handoff::ToDevice, &view)
                .and_then(|()| self.compute.execute(pass));
            // Always return ownership, even after a partial publish or launch.
            match (launch, self.memory.handoff(Handoff::ToHost, &view)) {
                (Err(first), Err(second)) => Err(KernelError::invalid(format!(
                    "{first}; returning to host also failed: {second}"
                ))),
                (a, b) => a.and(b),
            }
        };
        if result.is_err() {
            self.failed.store(true, Ordering::Release);
        }
        result
    }
}
