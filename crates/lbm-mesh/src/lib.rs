//! Patch octree topology for adaptive refinement (`docs/DESIGN.md` sections 4.5, 5, 6, 7).
//!
//! The block of the mesh is the 4x4x4 patch of `docs/spec/layout.md`. Level `l` has cell size
//! `dx0 / 2^l`; refining a patch replaces it by its eight children. This crate owns the
//! topology only: which patches exist, what they hold, where they sit in the flat field buffers,
//! which patches surround them, and how to get from one topology to the next. It never touches
//! field data.
//!
//! - [`Topology`]: patches of all levels with global indices, roles ([`Role`]), the 27-slot
//!   same-level neighbour table and the cross-level tables (coarse source of every ghost patch,
//!   eight children of every covered patch).
//! - [`adapt()`]: explicit refine and coarsen marks to a new topology and a [`TransferMap`].
//! - [`regrid()`]: one indicator value per real patch plus forced rules to a new topology within
//!   the cell budget; the thresholds come from the distribution of the indicator.
//! - [`Partition`]: ownership of every patch by a device along the space-filling curve of each
//!   level, border lists, split moves and rebalancing from measured times.
//! - [`Bands`]: walls given by the caller as rules about patch positions ([`Pinned`]). The
//!   patches around a wall are pinned to one level, and the inside of a solid that is not
//!   solved holds no patch at all. [`adapt_pinned`], [`regrid_pinned()`] and
//!   [`refine_to_rules_pinned`] keep both.
//! - [`Topology::to_bytes`] / [`Topology::from_bytes`]: checkpoint bytes.
//! - [`check_topology`] / [`check_transfer`] / [`check_pinned`]: the invariants, recomputed
//!   independently.

// Index loops over slots, octants, axes and devices read several tables at once.
#![allow(clippy::needless_range_loop)]
// `!(x > 0.0)` is written on purpose: it is also true for NaN.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod build;
mod par;

pub mod adapt;
pub mod bands;
pub mod check;
pub mod error;
pub mod key;
pub mod partition;
pub mod regrid;
pub mod serial;
pub mod topology;

pub use adapt::{AdaptOptions, Adapted, TransferKind, TransferMap, adapt, adapt_pinned};
pub use bands::{Bands, PatchRule, Pinned, PinnedReport, check_pinned};
pub use check::{CheckReport, TransferReport, check_topology, check_transfer};
pub use error::MeshError;
pub use key::{CHILDREN, Domain, NBR_OFFSETS, PatchKey, Role, morton_decode, morton_encode};
pub use par::{max_threads, set_max_threads};
pub use partition::{
    CrossLevel, Halo, HaloLink, MAX_DEVICES, Migration, Partition, Rebalance, RebalanceOptions,
};
pub use regrid::{
    ForcedLevel, Histogram, Limits, Regrid, RegridConfig, RegridInput, RegridStats, Thresholds,
    Tuning, refine_to_rules, refine_to_rules_pinned, regrid, regrid_pinned,
};
pub use serial::FORMAT_VERSION;
pub use topology::{Counts, Topology};
