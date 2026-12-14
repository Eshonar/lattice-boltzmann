//! Patch pool of device-resident AMR (`docs/spec/amr_pool.md`), step 1 of section 10: the
//! slot allocator of one pool and the integer sums, on the CPU and on the GPU from the same
//! element functions (`cxx/include/lbm/pool.h` in `lbm-kernels`).
//!
//! A pool is `capacity` slots with a live flag each and a high-water mark `hwm`: the slots at
//! and above the mark have never been used. One allocation round (section 5):
//!
//! 1. the free list: the slots below the mark whose flag is 0, in increasing order (an
//!    exclusive scan of the free flags and a scatter);
//! 2. requester `i` asks for `counts[i]` slots; an exclusive scan of the counts gives each
//!    requester its first allocation number, the total is the scan's last entry;
//! 3. allocation number `j` gets `free_list[j]` while `j < n_free`, then `hwm + (j - n_free)`;
//!    the slots are marked live and the mark moves up by what the free list could not give.
//!
//! When the total exceeds what the pool can give the round changes nothing and says so
//! ([`Alloc::Short`]): the host grows the pool and repeats it. Release clears flags only;
//! the next round's free list reuses those slots in increasing order. No step uses atomics:
//! every result is a scan or a sum of integers, so the slots, offsets and flags are the same
//! bits on every device and for every number of threads.
//!
//! - [`SlotPool`]: the operations, implemented by [`CpuSlots`] (ranges on threads, see
//!   [`Split`]) and [`GpuSlots`] (CUB scans and grid-stride kernels).
//! - [`cpu_patch_sum`], [`GpuSlots::patch_sum`]: sums of the stored values of a list of
//!   patches in 128 bits (section 7). The sums are never stored in the field buffers.
//! - [`gpu_scan64_selftest`]: checks the 64-bit path of the GPU scan past 2^32 items without
//!   memory for the items.

//!
//! Step 2 of section 10, the node pool ([`tree`]): the octree as sibling groups of eight
//! nodes, from which [`tree::derive`] makes the level lists, node rows, roles, ghost groups,
//! data slots and kernel tables on either device ([`CpuTree`], [`GpuTree`]). Step 3: marks
//! change the structure ([`tree::restructure`]), [`tree::finish`] releases what the change
//! left behind after the data move. Step 4: [`tree::decide`] makes the marks from the
//! requests on the device. Step 5: [`data_move`] gives the new patches their data with the
//! operators of the level coupling. The refinement indicator of section 12 is [`indicator`];
//! [`plan`] turns it into the marks of a regrid that fits the cell budget (wall bands, then
//! the acoustic demand, then the flow indicator, section 12.5), every candidate counted
//! exactly on a trial tree.

pub mod comp_devices;
pub mod comp_indicate;
pub mod comp_move;
pub mod comp_step;
pub mod comp_wall;
pub mod comp_open;
pub mod compute;
mod cpu;
pub mod data_move;
mod devbuf;
pub mod devices;
mod gpu;
pub mod indicator;
pub mod memory;
pub mod multi;
pub mod numa;
pub mod plan;
mod split;
pub mod step;
pub mod transit;
pub mod tree;
mod tree_cpu;
mod tree_gpu;

pub use cpu::{CpuSlots, cpu_patch_sum};
pub use gpu::{GpuSlots, gpu_scan64_selftest};
pub use lbm_kernels::KernelError;
pub use split::Split;
pub use tree_cpu::CpuTree;
pub use tree_gpu::GpuTree;

/// Outcome of one allocation round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alloc {
    /// The slots were taken: `total` of them. [`SlotPool::round`] gives them.
    Done { total: u64 },
    /// The round asks for `needed` slots and the pool can give `available` (free below the
    /// mark plus capacity minus mark). Nothing changed.
    Short { needed: u64, available: u64 },
}

/// The last round that was done: requester `i` holds `slots[offsets[i] .. offsets[i + 1]]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Round {
    /// Exclusive scan of the counts, `n + 1` entries; the last one is the total.
    pub offsets: Vec<u64>,
    /// The slot of every allocation number.
    pub slots: Vec<u64>,
}

/// The slot allocator of one pool. Every operation is complete when it returns.
pub trait SlotPool {
    /// Number of slots.
    fn capacity(&self) -> u64;
    /// High-water mark: the slots from here up have never been used.
    fn hwm(&self) -> u64;
    /// Raises the capacity (never lowers it). Flags, mark and the last round are kept.
    fn grow(&mut self, capacity: u64) -> Result<(), KernelError>;
    /// Sets the flags of slots `0 .. live.len()` from `live` (0 or 1 each), clears the rest and
    /// sets the mark to `live.len()`: a state from a checkpoint or from another device.
    fn restore(&mut self, live: &[u8]) -> Result<(), KernelError>;
    /// The live flags of all slots.
    fn live(&mut self) -> Result<Vec<u8>, KernelError>;
    /// The free list of the slots below the mark (step 1 of a round).
    fn free_list(&mut self) -> Result<Vec<u64>, KernelError>;
    /// Exclusive scan of `counts`, `counts.len() + 1` entries; fails when the counts add up to
    /// more than 64 bits.
    fn scan(&mut self, counts: &[u64]) -> Result<Vec<u64>, KernelError>;
    /// One allocation round: requester `i` asks for `counts[i]` slots.
    fn allocate(&mut self, counts: &[u64]) -> Result<Alloc, KernelError>;
    /// The last round that was done. [`SlotPool::allocate`], [`SlotPool::scan`] and
    /// [`SlotPool::restore`] end it, done or not.
    fn round(&mut self) -> Result<Round, KernelError>;
    /// Clears the flags of `slots`, which must be distinct. Fails, changing nothing, when one
    /// of them is not a live slot below the mark.
    fn release(&mut self, slots: &[u64]) -> Result<(), KernelError>;
}
