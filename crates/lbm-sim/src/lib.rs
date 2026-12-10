//! The solver: builds a run from a configuration, owns the time loop, writes output and
//! checkpoints, and continues a run from a checkpoint (`docs/DESIGN.md` sections 7 and 8).
//!
//! * [`run()`] runs a case file to its end and returns the [`lbm_ctl::Finalised`] proof of
//!   the final checkpoint together with the last state.
//! * [`Simulation`] is the run in memory: [`Grid`] (the `lbm-mesh` topology with the
//!   boundary patch layer around the domain), one set of kernel buffers per level, the
//!   devices and the step.
//! * [`boundary`] turns the conditions on the faces of the domain into cell flags and
//!   wall-velocity rows.
//! * [`device`] says which device steps which patch range of which level.
//! * [`split`] steps a level on the GPU and the CPU at once, with the exchange between
//!   them overlapped with the computation; [`balance`] moves patches between the two until
//!   they finish a step together.
//! * [`ramp`] moves commanded velocities to their targets smoothly; a run starts at rest.
//! * [`Monitor`] measures mass and steadiness; [`probe`] interpolates between cells.
//!
//! A run uses both devices on one level. One device alone gives the same distributions
//! bit for bit, wherever the cut between the devices is and however it moves.

pub mod balance;
pub mod boundary;
pub mod checkpoint;
pub mod device;
pub mod error;
pub mod grid;
pub mod monitor;
pub mod open;
pub mod output;
pub mod probe;
pub mod ramp;
pub mod run;
pub mod sim;
pub mod split;
// ==================== output velocity V: begin (docs/spec/force.md 3.1)
pub mod time_velocity;
// ==================== output velocity V: end
// ==================== wall nodes: begin (docs/spec/wall_kernel.md W2)
pub mod wall;
/// Bodies in a compressible case: the compressible wall stages (`docs/spec/wall_kernel.md` W4b).
pub mod comp_wall;
// ==================== wall nodes: end
// ==================== compressible: begin (docs/spec/compressible.md 16)
/// The compressible model on one level and one device (`[compressible]` cases).
pub mod comp;
// ==================== compressible: end

pub use balance::{
    BalanceAction, BalanceEvent, BalanceSettings, BalanceTuning, Balancer, TRACE_HEADER,
};
pub use boundary::{CellClass, DomainBoundary, FaceCondition, WALL_ROWS};
pub use device::{OWNER_ENV, Owner, Work};
pub use error::SimError;
pub use grid::Grid;
pub use monitor::{CompensatedSum, Monitor, Sample, SteadyCriterion};
pub use open::{BoundaryCounters, Dd, FaceValues, Flux, OpenLevel, Tally};
pub use output::VolumeWritten;
pub use ramp::{Commands, FaceCommands, Transition, smooth_step};
pub use run::{
    RunOptions, RunOutcome, STEADY_SAMPLES, balance_path, faces_path, history_path, run,
};
pub use sim::{DEFAULT_GPU_SHARE, DenseMacros, DeviceReport, SimOptions, Simulation};
pub use split::{ExchangeSizes, Recut, Tuning};
pub use time_velocity::TimeVelocity;

// ==================== thread cap: begin (amr_pool.md 14.44)
/// Makes the shared thread pool (the geometry of the walls at the start, the parts of the wall
/// table at a regrid) as wide as the CPU device of `config` (`devices.cpu_threads`), so that a
/// run takes no more logical cores than its config names. To call once, before anything used
/// the pool: a pool that is already made stays as it is.
pub fn cap_threads(config: &lbm_io::Config) {
    let threads = config.devices.resolved_cpu_threads().max(1);
    let _ = rayon::ThreadPoolBuilder::new().num_threads(threads).build_global();
}
// ==================== thread cap: end
