//! Lattice-Boltzmann kernels for one refinement level.
//!
//! The numerical code is C++ under `cxx/`, compiled once by MSVC for the CPU and once by nvcc
//! for the GPU from the same headers. This crate links both and wraps the C ABI
//! (`cxx/include/lbm_capi.h`, mirrored in [`ffi`]) in safe types:
//!
//! * [`HostLevel`]: the buffers of one level in host memory (`docs/spec/layout.md`);
//! * [`CpuStepper`]: the two phases of a step on a [`HostLevel`], patches split over threads;
//! * [`GpuLevel`]: the same buffers and phases on a CUDA device;
//! * [`Params`], [`Storage`]: run-time parameters and the slot format of the F buffers;
//! * [`cell`]: single-cell operators (collision, equilibrium) for tests and initialisation;
//! * [`UniformBox`]: a small box-of-patches builder for tests and benchmarks.
//!
//! One time step is phase (a) `macro_pass`, phase (b) `collide_push`, then `swap`.
//!
//! The phases compute in fp64 (`docs/spec/collision.md`) or, with
//! [`Arithmetic::Int64`] in the parameters and [`Storage::Fx64`] slots, in 64-bit integers
//! throughout (`docs/spec/fixedpoint.md`). In integer arithmetic the M buffer holds `i64`
//! ([`HostLevel::macro_at_int`]), mass and momentum are conserved to the last bit, and a
//! cell that leaves the working range sets a bit of the level's range record
//! ([`HostLevel::range_flags`], [`GpuLevel::range_flags`], [`range`]) instead of
//! producing wrong values unnoticed: the host reads the record before it uses a result.
//!
//! For a level shared by two devices (`docs/DESIGN.md` section 7.2):
//!
//! * [`PatchList`], [`SlotList`]: sets of patches and of buffer elements that are not ranges;
//!   both steppers run the phases on a patch list;
//! * [`exchange`]: which elements cross between two device parts of a level;
//! * [`GpuSendLink`], [`GpuRecvLink`]: pack, asynchronous copy on a stream of its own, unpack;
//!   [`CpuStepper::pack`] and `unpack` are the host side;
//! * [`coupled`]: a level split between a GPU and the CPU, stepped by both at once (the test
//!   driver of the protocol).

pub mod bench;
pub mod boxgrid;
pub mod cell;
pub mod coupled;
// Coupling of refinement levels (docs/spec/coupling.md)
pub mod coupling;
pub mod cpu;
pub mod error;
pub mod exchange;
pub mod ffi;
// The body force: descriptors and the maps of the two half steps (docs/spec/force.md)
pub mod force;
pub mod gpu;
mod intconst;
pub mod level;
pub mod params;
pub mod patchlist;
mod pool;

pub use boxgrid::{AxisBc, UniformBox};
pub use coupled::{
    CPU_PARTS, CoupledLevel, CoupledSizes, DeviceCounters, DevicePart, ExchangeMode, GPU_PARTS,
    StepCounters, split_level,
};
pub use cpu::CpuStepper;
pub use error::{KernelError, check};
pub use exchange::{DirectionLists, PartView, direction_lists};
pub use gpu::{
    Buffer, GPU_MARKS, GpuInfo, GpuLayout, GpuLevel, GpuPatchList, GpuRecvLink, GpuSendLink,
    LinkData, LinkTimes, PinnedBuf, gpu_built, gpu_count, gpu_fmad_enabled, gpu_for_test, gpu_info,
};
pub use level::HostLevel;
pub use params::{Arithmetic, Kernels, Params, RangeCheck, Storage, range};
pub use patchlist::{PatchList, SlotList};

// ==================== one-buffer (AA) streaming: begin (M4)
pub mod aa;
pub use aa::{AaLevel, GpuAaLevel, GpuAaPatchList, GpuAaRecvLink, GpuAaSendLink, Parity};
// ==================== one-buffer (AA) streaming: end

// ==================== boundary passes on either device: begin (docs/spec/boundary.md)
pub mod bc;
pub use bc::{BcStep, BcTables, CpuBc, GpuBc};
// ==================== boundary passes on either device: end

// ==================== patch pool of device-resident AMR: begin (docs/spec/amr_pool.md)
pub mod pool_ffi;
pub mod indicator_ffi;
pub mod pool_move_ffi;
pub mod pool_plan_ffi;
pub mod pool_move_comp_ffi;
pub mod pool_multi_ffi;
pub mod pool_step_ffi;
pub mod pool_comp_step_ffi;
// ==================== patch pool of device-resident AMR: end

// ==================== index widths: begin (docs/spec/amr_pool.md section 3.1)
pub use ffi::{CellIx, LBM_NBR_MAX, NbrIx, PatchIx};
// ==================== index widths: end

// ==================== compressible model: begin (docs/spec/compressible.md)
pub mod comp;
pub mod comp_open;
pub use comp::{CompLayout, CompLevel, CompParams, GpuCompLevel};
// ==================== compressible model: end

// ==================== cut-cell wall and wall model: begin (docs/spec/wall_kernel.md)
pub mod wall;
pub mod wall_ffi;
pub use wall::{CpuWall, GpuWall};
pub mod wall_column;
pub mod wall_comp;
pub use wall_comp::{CpuCompWall, GpuCompWall};
// ==================== cut-cell wall and wall model: end

// ==================== compressible walls on a node pool: begin (docs/spec/amr_pool.md 14.21)
pub mod pool_wall;
// open boundaries of a node pool's level 0 (docs/spec/amr_pool.md 14.23)
pub mod pool_open;
// ==================== compressible walls on a node pool: end
