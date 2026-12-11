//! Devices and the work they are given.
//!
//! A step is expressed as a list of [`Work`] items: "device `d` runs a phase on the patch
//! range `[a, b)` of level `l`". The ranges come from the `lbm-mesh` [`Partition`], in
//! which device 0 is the GPU and device 1 the CPU threads, in the order of
//! `docs/DESIGN.md` section 7.1.
//!
//! A run uses both devices ([`Owner::Both`]): every level is cut once along the curve
//! order, the GPU steps the patches before the cut and the CPU those after it
//! ([`crate::split`]). One device owning every patch ([`Owner::Gpu`], [`Owner::Cpu`]) is
//! kept for tests: it is what a shared run is compared with. With kernels built without
//! CUDA a run of both devices is a run of the CPU; built with CUDA, a run that finds no CUDA
//! device ends with an error at its start ([`Owner::on_this_machine`]).

use std::ops::Range;

use lbm_kernels::CpuStepper;
use lbm_mesh::{Partition, Role, Topology};

use crate::error::SimError;

/// Environment variable that gives the whole grid to one device, for tests: `gpu` or
/// `cpu`. Not set, or `both`: the two devices share every level.
pub const OWNER_ENV: &str = "LBM_SIM_OWNER";

/// Index of the GPU in the device list and in the partition.
pub const DEVICE_GPU: usize = 0;
/// Index of the CPU threads in the device list and in the partition.
pub const DEVICE_CPU: usize = 1;

/// Which devices step the grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Owner {
    /// The GPU and the CPU share every level.
    Both,
    /// The GPU owns every patch.
    Gpu,
    /// The CPU owns every patch.
    Cpu,
}

impl Owner {
    /// The owner named by [`OWNER_ENV`]; both devices when the variable is not set.
    pub fn from_env() -> Result<Owner, SimError> {
        match std::env::var(OWNER_ENV) {
            Err(_) => Ok(Owner::Both),
            Ok(value) => match value.trim().to_ascii_lowercase().as_str() {
                "" | "both" => Ok(Owner::Both),
                "gpu" => Ok(Owner::Gpu),
                "cpu" => Ok(Owner::Cpu),
                other => Err(SimError::Invalid(format!(
                    "{OWNER_ENV} = `{other}`: expected `both`, `gpu` or `cpu`"
                ))),
            },
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Owner::Both => "both",
            Owner::Gpu => "gpu",
            Owner::Cpu => "cpu",
        }
    }

    /// The owner a run has on this machine, asked before anything else of a run is made
    /// (user decision of 2026-12-11).
    ///
    /// * Kernels built without CUDA ([`lbm_kernels::gpu_built`]): the two devices are the
    ///   CPU alone. That was chosen when the kernels were built.
    /// * Kernels built with CUDA: a run that uses the GPU needs a CUDA device. Without one
    ///   it is an error here, not a run on the CPU alone: a GPU that has gone missing (the
    ///   driver, `CUDA_VISIBLE_DEVICES`) would otherwise show as a run several times slower
    ///   and nothing else. [`OWNER_ENV`]` = cpu` runs such a machine on the CPU.
    pub fn on_this_machine(self) -> Result<Owner, SimError> {
        if self == Owner::Cpu {
            return Ok(Owner::Cpu);
        }
        if !lbm_kernels::gpu_built() {
            return match self {
                Owner::Gpu => Err(SimError::Invalid(
                    "the GPU is asked to own every patch, but the kernels are built without \
                     CUDA (LBM_GPU=0, or no CUDA Toolkit at the build): there is no GPU to run on"
                        .into(),
                )),
                _ => Ok(Owner::Cpu),
            };
        }
        let found = match lbm_kernels::gpu_count() {
            Ok(n) if n > 0 => return Ok(self),
            Ok(_) => "the CUDA runtime lists no device".to_string(),
            Err(error) => error.to_string(),
        };
        Err(SimError::Invalid(format!(
            "no CUDA device is visible ({found}), and the kernels are built with CUDA: the \
             run does not go on with the CPU alone. Check the driver and CUDA_VISIBLE_DEVICES; \
             {OWNER_ENV}=cpu runs on the CPU alone, and LBM_GPU=0 builds the kernels without \
             CUDA"
        )))
    }
}

/// A device that steps patches.
pub(crate) enum Device {
    /// CUDA device `index`. The buffers live in the level's `GpuLevel`.
    Gpu { index: i32 },
    /// CPU threads working on the level's host buffers. The thread pool exists only when
    /// the device owns patches.
    Cpu { stepper: Option<CpuStepper> },
}

/// One item of a step: `device` runs a phase on `patches` (indices inside the level) of
/// `level`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Work {
    pub device: usize,
    pub level: usize,
    pub patches: Range<usize>,
}

/// The work of one level under `partition`: one item per device that owns patches, the
/// GPU's first. The items are the two sides of the cut, so together they cover the level.
///
/// Fails when the level holds ghost or covered patches, which this milestone cannot step.
pub(crate) fn level_work(
    topology: &Topology,
    partition: &Partition,
    level: usize,
) -> Result<Vec<Work>, SimError> {
    let all = topology.level_range(level);
    if !topology.ghost_range(level).is_empty() || !topology.covered_range(level).is_empty() {
        return Err(SimError::Unsupported(format!(
            "level {level} has ghost or covered patches: coupling between levels is not implemented"
        )));
    }
    // The buffers are indexed by the patch number inside the level, and a device part is
    // the patches before or after the cut: that needs the curve to be the patch order.
    let in_order = partition
        .curve(level)
        .iter()
        .zip(all.clone())
        .all(|(on_curve, patch)| *on_curve == patch);
    if !in_order || partition.curve(level).len() != all.len() {
        return Err(SimError::Unsupported(format!(
            "level {level}: the curve order of the partition is not the patch order"
        )));
    }
    let mut work = Vec::new();
    for device in 0..partition.num_devices() {
        let owned = partition.device_role_range(topology, level, device, Role::Real);
        if !owned.is_empty() {
            work.push(Work {
                device,
                level,
                patches: (owned.start - all.start) as usize..(owned.end - all.start) as usize,
            });
        }
    }
    let covered: usize = work.iter().map(|w| w.patches.len()).sum();
    if covered != all.len() || work.first().is_none_or(|w| w.patches.start != 0) {
        return Err(SimError::Invalid(format!(
            "level {level}: the device ranges {work:?} do not cover its {} patches",
            all.len()
        )));
    }
    Ok(work)
}
