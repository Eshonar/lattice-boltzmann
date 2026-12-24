//! The compressible run on several levels (`docs/spec/compressible.md` 18): the step of the
//! AMR pool (`docs/spec/amr_pool.md` 14) with its open boundaries (14.23), the regrids of the
//! refinement indicator (`amr_pool.md` 12) between steps, outputs of every level and
//! checkpoints.
//!
//! [`CompPoolRun`] holds the pool on one device or several (`amr_pool.md` 14.32, P-D2): every
//! device has the node tree, its slot fields, its [`CompMultiStep`] and its hooks, the
//! [`PoolOpen`] boundaries and the [`DeviceWalls`] of the bodies, and
//! [`comp_devices::step`] steps them together, one device too (C-D38). Every device does the
//! same work (`amr_pool.md` 14.39, C-D48): its pool is sized once from its memory (C-D49), and
//! the patches of every level are placed on the pools by their sizes and the devices' speeds
//! at the start and again at every regrid (Rule P, C-D51), which moves the cuts between the
//! devices when the mesh has changed. The time loop is the single level's ([`super::drive`]
//! through [`super::CompCase`]).
//!
//! | checkpoint section | type | content |
//! | --- | --- | --- |
//! | `pool/patches` | `u64` | `[level, Morton key, role]` of every patch of the patch list (role 0 real, 1 ghost, 2 covered) |
//! | `pool/f` | `u64` | the raw slots of F of the stored patches, `[27][64]` each (AA: the layout of each level's parity, from the header) |
//! | `pool/a`, `pool/e`, `pool/r` | `f64`, `i64`, `u32` | A, E, the remainders of the stored patches |
//! | `pool/f.pack`, `pool/a.pack`, ... | `u8` | in place of the four above with `checkpoint.compress`: their `lbm-pack` streams (`pool_pack`, `amr_pool.md` 14.54, C-D85) |
//! | `pool/thresholds` | `f64` | the thresholds of the last regrid (refine, coarsen, acoustic); empty before the first |
//! | `pool/open/<buffer>` | `f64`, `i64` | the open boundaries' integrals and counters; only non-empty buffers |
// ==================== compressible pool walls: begin (amr_pool.md 14.26)
//! | `pool/wall/f`, `pool/wall/a`, `pool/wall/e` | `f64`, `f64`, `i64` | the populations, A and E of the bodies' table nodes in table order (`[[geometry]]`, `amr_pool.md` 14.26) |
// ==================== compressible pool walls: end
// ==================== wall columns: begin (docs/spec/wall_column.md)
//! | `pool/wall/columns` | `f64` | the rows of the wall columns (`turbulence.wall_columns`; their number and whether they have started: `wall_columns` of the header) |
// ==================== wall columns: end
//! | `config.toml` | text | the configuration in effect |
//!
//! The stored patches are those of the patch list but the ghosts (content version 2,
//! `amr_pool.md` 14.54, C-D84): the step writes a ghost before it reads it, and the restore
//! leaves the ghost slots as fresh fields hold them. Files of content version 1 (every
//! patch's rows, raw) are read as well. The raw slots are written per patch position, so the
//! swapped AA layout of an odd step comes back whatever slots the rebuilt tree gives the
//! patches (spec 18.7, P-D6). Every
//! section is in the order of the patch list or the tables, whatever devices wrote it, so a
//! file of several devices continues on one and the other way round (14.32, C-D42).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use lbm_comp::CompParams as RefParams;
use lbm_core::{FLAG_FLUID, FLAG_INACTIVE, PATCH_CELLS, Q};
use lbm_ctl::due;
use lbm_io::config::{
    CompArithmetic, CompUnits, Field, FineLevels, POOL_BYTES_PER_CELL, POOL_SA_BYTES_PER_CELL, POOL_SST_BYTES_PER_CELL,
    SliceConfig, SliceDataConfig, SurfaceField, TurbulenceModel,
};
use lbm_io::vtp::{SurfaceArray, SurfaceMesh, VtpOptions, write_vtp};
use lbm_io::{
    CheckpointInfo, CheckpointReader, CheckpointStore, Config, Dtype, OutputLayout, PatchGeom, PatchSet, Plane, SliceDataSummary, SliceImage,
};
use lbm_kernels::comp::{self, COMP_M_THETA, CompParams, ENERGY_NONE, INT_BITS};
use lbm_kernels::comp_open::{Counters, OpenParams, OpenSnapshot, counters_of};
use lbm_kernels::force::Force;
use lbm_kernels::{KernelError, Storage, cell, gpu_count};
use lbm_mesh::PatchKey;
use lbm_pool::comp_devices::{self, CompDevice, CompLinks, CompStepDevice, Lane};
use lbm_pool::comp_indicate::CompIndicateExec;
use lbm_pool::comp_open::{CompOpen as PoolOpen, CompOpenExec, FACES, Face, Layer, join_snapshots};
use lbm_pool::comp_step::{CompMultiStep, CompRows, CompStepExec, CompStepFields, GpuCompStepFields, M_ROWS, comp_level_params};
use lbm_pool::data_move::MoveExec;
use lbm_pool::indicator::{IndicatorParams, PatchIndicator};
use lbm_pool::multi::{self, Cuts, Placement};
use lbm_pool::plan::{self, IndicatorRecord, PlanConfig, PlanExec, PlanThresholds};
use lbm_pool::step::{Exchange, Reflux};
use lbm_pool::transit::{CpuTransit, GpuTransit, Pieces, TransitExec, TransitRows};
use lbm_pool::tree::{self, DecideOptions, Derived, Forest, List, Pool as PoolKind, Table, TreeBox, TreeExec};
use lbm_pool::{CpuTree, GpuTree, Split};
use lbm_ref::Neighbor;
use serde_json::json;

use super::fields::{LevelFields, Wanted, cell_fields, schlieren, velocity_gradient};
use super::command::CompCommands;
use super::pool_pack::{self, FSink, FSource, WordSink, WordSource};
use super::pool_place::{self as place, LevelLoad, Room};
use super::{
    CompCase, CompSample, ENERGY_FRAC, Outputs, describe_gas, kernel_faces, kernel_layers,
    kernel_params, r5_limit, reference_params, slice_data_of, slice_of, snapshot_f64, snapshot_f64_mut, snapshot_i64,
    snapshot_i64_mut, storage_json, volume_of, wanted_of,
};
use crate::device::Owner;
use crate::error::SimError;
use crate::monitor::CompensatedSum;
use crate::time_velocity::TimeVelocity;
// ==================== compressible pool walls: begin (amr_pool.md 14.26, 14.32)
use super::pool_wall::{
    COLUMN_HEIGHT, DeviceWalls, SA_FREE_STREAM, SST_CD_MIN, WallCell, WallMarks, WallPlan, WallRegion, join_columns, join_fresh, join_state,
    model_stream, node_sums, wall_parts,
};
pub use super::pool_wall::{NodeWall, NodeWallValues};
use crate::comp_wall::{ColumnState, NodeValues, WallState};
use lbm_pool::comp_wall::{CompWallExec, CompWallPartExec};
// ==================== compressible pool walls: end

/// `writer` of the checkpoint header: the single-level run refuses these files and this one
/// refuses those.
const WRITER: &str = "lbm-sim-comp-pool";

/// Version of the checkpoint sections of the module documentation: 2 stores the rows of
/// every patch but the ghosts (`amr_pool.md` 14.54, C-D84).
pub const POOL_CONTENT_VERSION: u64 = 2;

/// The oldest content version the restore reads: 1 stores the rows of every patch.
const POOL_CONTENT_OLDEST: u64 = 1;

/// Whether a checkpoint of content version 2 stores the rows of a patch of `role` on a level
/// at `parity` (`amr_pool.md` 14.54, C-D84): all but the ghosts of a level at parity 0. A
/// level at parity 1 holds values of its real cells in the slots of their neighbours, the
/// ghosts too (14.16); between steps of level 0 that is only level 0 (C-D16), which has no
/// ghosts.
fn stores_row(role: u8, parity: u8) -> bool {
    role != GHOST || parity != 0
}

/// Cells per patch edge.
const PATCH_N: i64 = 4;

/// Neighbour entries per slot in the kernel table.
const NBR: usize = 27;

/// The roles of the patches of the patch list.
const REAL: u8 = 0;
const GHOST: u8 = 1;
const COVERED: u8 = 2;

/// Level-0 patches along every axis of the periodic box whose steps measure a device (C-D39).
const MEASURE_PATCHES: u32 = 16;

/// How long a device steps the measuring box at least, after one step to warm up (C-D39).
const MEASURE_TIME: Duration = Duration::from_millis(400);
// ==================== settled speeds: begin (amr_pool.md 14.48, C-D78)
/// A speed is measured in windows of [`MEASURE_TIME`] until this many in a row were not faster
/// than the fastest before them by more than [`MEASURE_GAIN`], for [`MEASURE_LIMIT`] at most.
const MEASURE_SETTLED: u32 = 3;
const MEASURE_GAIN: f64 = 0.01;
const MEASURE_LIMIT: Duration = Duration::from_secs(12);
// ==================== settled speeds: end

// ------------------------------------------------------------------ devices

/// A device of the pool (`amr_pool.md` 14.32, C-D37).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolDevice {
    /// The CUDA device of this index.
    Gpu(i32),
    /// The CPU threads.
    Cpu,
    /// The CPU threads of a NUMA node and the memory of that node (`devices.cpu_nodes`,
    /// `amr_pool.md` 14.53; Linux).
    CpuNode(u32),
}

impl PoolDevice {
    /// The devices of a run of `owner` on this machine (C-D37, user decision of 2026-12-11):
    /// those of [`PoolDevice::of`] for [`Owner::on_this_machine`]. With kernels built with
    /// CUDA a run of both devices does not go on with the CPU alone: no CUDA device at all
    /// is an error, and so is a `devices.gpus` none of whose devices exists.
    pub fn of_run(owner: Owner, config: &Config) -> Result<Vec<PoolDevice>, SimError> {
        let owner = owner.on_this_machine()?;
        let devices = Self::of(owner, config);
        if owner == Owner::Both && !devices.iter().any(|d| matches!(d, PoolDevice::Gpu(_))) {
            return Err(SimError::Invalid(format!(
                "devices.gpus = {:?}: none of these is a CUDA device of this machine ({} found), \
                 and the kernels are built with CUDA: the run does not go on with the CPU alone. \
                 List a device that exists; {}=cpu runs on the CPU alone",
                config.devices.gpus,
                gpu_count().unwrap_or(0).max(0),
                crate::device::OWNER_ENV
            )));
        }
        Ok(devices)
    }

    /// The devices of `owner` (C-D37): [`Owner::Both`] the GPUs of `devices.gpus` that exist, in
    /// their order, then the CPU (the CPU alone without a GPU: a run asks [`PoolDevice::of_run`],
    /// which refuses that in a build with CUDA); [`Owner::Gpu`] the first GPU of `devices.gpus`;
    /// [`Owner::Cpu`] the CPU. With `devices.cpu_nodes` the CPU is one device per listed NUMA
    /// node ([`PoolDevice::CpuNode`], 14.53).
    pub fn of(owner: Owner, config: &Config) -> Vec<PoolDevice> {
        let cpus = || -> Vec<PoolDevice> {
            match config.devices.cpu_nodes.as_slice() {
                [] => vec![PoolDevice::Cpu],
                nodes => nodes.iter().map(|&n| PoolDevice::CpuNode(n)).collect(),
            }
        };
        match owner {
            Owner::Gpu => vec![PoolDevice::Gpu(config.devices.gpus.first().copied().unwrap_or(0) as i32)],
            Owner::Cpu => cpus(),
            Owner::Both => {
                let present = gpu_count().unwrap_or(0).max(0);
                let mut out: Vec<PoolDevice> = Vec::new();
                for &g in &config.devices.gpus {
                    let d = PoolDevice::Gpu(g as i32);
                    if (g as i64) < i64::from(present) && !out.contains(&d) {
                        out.push(d);
                    }
                }
                out.extend(cpus());
                out
            }
        }
    }

    /// Whether this device is CPU threads (on a NUMA node or not).
    pub fn is_cpu(self) -> bool {
        matches!(self, PoolDevice::Cpu | PoolDevice::CpuNode(_))
    }

    fn name(self, threads: usize) -> String {
        match self {
            PoolDevice::Gpu(i) => format!("GPU {i}"),
            PoolDevice::Cpu => format!("CPU ({threads} threads)"),
            PoolDevice::CpuNode(n) => format!("CPU on NUMA node {n} ({threads} threads)"),
        }
    }

    /// The CPU tree of a CPU device: bound to its NUMA node for a [`PoolDevice::CpuNode`].
    fn cpu_tree(self, threads: usize) -> Result<CpuTree, KernelError> {
        let tree = CpuTree::new(1, 1, Split::new(threads))?;
        Ok(match self {
            PoolDevice::CpuNode(n) => tree.on_numa_node(n),
            _ => tree,
        })
    }
}

/// The checks of the CPU devices on NUMA nodes at the start of a run (`amr_pool.md` 14.53): each
/// node must be one of this machine with a CPU the process may use. Returns what the run tells
/// about them: their CPUs and the threads of their devices (`threads` each), and whether the
/// system lets their memory be placed.
fn numa_notes(devices: &[PoolDevice], threads: usize) -> Result<Vec<String>, SimError> {
    let listed: Vec<u32> = devices
        .iter()
        .filter_map(|d| match d {
            PoolDevice::CpuNode(n) => Some(*n),
            _ => None,
        })
        .collect();
    if listed.is_empty() {
        return Ok(Vec::new());
    }
    // the list may name a node more than once, and in any order
    let mut nodes = listed.clone();
    nodes.sort_unstable();
    nodes.dedup();
    let mut parts = Vec::new();
    for &n in &nodes {
        let cpus = lbm_pool::numa::node_cpus(n)
            .map_err(|e| SimError::Invalid(format!("devices.cpu_nodes: {e}")))?;
        // the threads are not cut to the node's CPUs: more threads than CPUs share them
        let on_node = threads * listed.iter().filter(|&&m| m == n).count();
        let crowded = if on_node > cpus.len() {
            ", more threads than CPUs"
        } else {
            ""
        };
        parts.push(format!(
            "node {n} {} CPUs for {on_node} threads{crowded}",
            cpus.len()
        ));
    }
    let probe = vec![0u8; 2 * lbm_pool::numa::MIN_BIND_BYTES];
    let memory = match lbm_pool::numa::prefer_node(&probe, nodes[0]) {
        Ok(()) => "the fields of each device are asked to live in its node's memory".to_string(),
        Err(e) => format!(
            "the system does not let the memory be placed ({e}); the fields stay where it puts them (a Docker container needs --cap-add SYS_NICE)"
        ),
    };
    Ok(vec![format!(
        "CPU devices on NUMA nodes (amr_pool.md 14.53): {}; each step runs on a thread bound to its node; {memory}",
        parts.join(", ")
    )])
}

/// A node pool the run steps on: host fields for the CPU, device fields for a GPU.
// ==================== compressible pool walls: begin (amr_pool.md 14.26, 14.32)
trait PoolDev: CompOpenExec + CompIndicateExec + CompWallPartExec + PlanExec + Sized {
// ==================== compressible pool walls: end
    /// The step fields of this device from host fields.
    fn upload(&self, host: &CompStepFields) -> Result<Self::CompStepFields, KernelError>;
    /// The step fields of this device with `slots` slots, made where they live (C-D53): zeros,
    /// every cell fluid, E none; with `sa` also the fields of the Spalart-Allmaras model
    /// (`nu~` zero and the wall distance far, turbulence.md 9.5), with `sst` those of the
    /// k-omega SST model too (turbulence.md 14.8).
    fn fields(&self, slots: u64, sa: bool, sst: bool) -> Result<Self::CompStepFields, KernelError>;
    /// A second, empty tree on the same device.
    fn trial(&self, threads: usize) -> Result<Self, KernelError>;
}

impl PoolDev for CpuTree {
    fn upload(&self, host: &CompStepFields) -> Result<CompStepFields, KernelError> {
        let f = host.clone();
        if let Some(node) = self.numa_node() {
            let _ = f.prefer_node(node);
        }
        Ok(f)
    }

    fn fields(&self, slots: u64, sa: bool, sst: bool) -> Result<CompStepFields, KernelError> {
        let mut f = CompStepFields::new_aa(slots);
        if sa {
            f.comp.enable_sa();
        }
        if sst {
            f.comp.enable_sst();
        }
        if let Some(node) = self.numa_node() {
            // a refusal of the system was told at the start (14.53)
            let _ = f.prefer_node(node);
        }
        Ok(f)
    }

    fn trial(&self, threads: usize) -> Result<Self, KernelError> {
        let tree = CpuTree::new(1, 1, Split::new(threads))?;
        Ok(match self.numa_node() {
            Some(node) => tree.on_numa_node(node),
            None => tree,
        })
    }
}

impl PoolDev for GpuTree {
    fn upload(&self, host: &CompStepFields) -> Result<GpuCompStepFields, KernelError> {
        GpuCompStepFields::upload(self.device(), host)
    }

    fn fields(&self, slots: u64, sa: bool, sst: bool) -> Result<GpuCompStepFields, KernelError> {
        let mut f = GpuCompStepFields::new_aa(self.device(), slots)?;
        if sa {
            f.enable_sa()?;
        }
        if sst {
            f.enable_sst()?;
        }
        Ok(f)
    }

    fn trial(&self, _threads: usize) -> Result<Self, KernelError> {
        GpuTree::new(self.device(), 1, 1)
    }
}

/// The hooks of a device's step: its part of the open boundaries, then its part of the walls
/// (`amr_pool.md` 14.29, C-D33: the open boundaries' rounds first).
type Hooks<E> = (
    Option<PoolOpen<<E as CompOpenExec>::CompOpen>>,
    // ==================== compressible pool walls: begin (amr_pool.md 14.32)
    Option<DeviceWalls<<E as CompWallExec>::CompWall>>,
    // ==================== compressible pool walls: end
);

/// The pool of one device.
struct Pool<E: PoolDev> {
    dev: CompDevice<E, Hooks<E>>,
    /// The second tree of the device: the threshold search counts on it (C-D41), the
    /// placement reads the coming patch list from it and the rehearsals of the regrids run on
    /// it (`amr_pool.md` 14.39, C-D51, C-D52).
    trial: E,
}

enum Dev {
    Cpu(Pool<CpuTree>),
    Gpu(Pool<GpuTree>),
}

/// `$body` with `$p` the pool of whichever device `$dev` is.
macro_rules! on_pool {
    ($dev:expr, $p:ident => $body:expr) => {
        match $dev {
            Dev::Cpu($p) => $body,
            Dev::Gpu($p) => $body,
        }
    };
}

/// The devices as the drivers of `comp_devices` take them.
fn dyns(devs: &mut [Dev]) -> Vec<&mut dyn CompStepDevice> {
    devs.iter_mut()
        .map(|d| -> &mut dyn CompStepDevice {
            match d {
                Dev::Cpu(p) => &mut p.dev,
                Dev::Gpu(p) => &mut p.dev,
            }
        })
        .collect()
}

// ==================== pieces of the patch list: begin (amr_pool.md 14.39, C-D53)
/// Patches of a piece of the patch list in host memory.
const PIECE_PATCHES: usize = 8192;

/// Level, Morton key and role of every patch of the list of `d`, read from `ex` (the keys of
/// the listed nodes, a piece of the nodes at a time).
fn patch_list<E: TreeExec>(ex: &mut E, d: &Derived) -> Result<(Vec<u8>, Vec<u64>, Vec<u8>), KernelError> {
    let n = d.n_patches();
    let nodes = ex.get_list(List::Patches, 0, n)?;
    let key = tree::keys_of(ex, &nodes)?;
    drop(nodes);
    let (mut level, mut role) = (Vec::with_capacity(n as usize), Vec::with_capacity(n as usize));
    for (l, r) in d.ranges.iter().enumerate() {
        for k in r[0]..r[3] {
            level.push(l as u8);
            role.push(if k < r[1] {
                REAL
            } else if k < r[2] {
                GHOST
            } else {
                COVERED
            });
        }
    }
    if level.len() != key.len() {
        return Err(KernelError::invalid(format!(
            "the levels list {} patches, the patch list holds {}",
            level.len(),
            key.len()
        )));
    }
    Ok((level, key, role))
}

/// Where every patch of the patch list lives: the list every device derives, with the owner of
/// each patch and its slot on every device. The outputs, samples and checkpoints read the
/// patches from their owners with it, a piece of the list at a time ([`CompPoolRun::pieces`]).
#[derive(Debug, Default)]
struct Layout {
    level: Vec<u8>,
    key: Vec<u64>,
    role: Vec<u8>,
    owner: Vec<u8>,
    /// `[device][patch]`: the slot of the patch on the device (`u64::MAX`: it holds none).
    slot: Vec<Vec<u64>>,
}

impl Layout {
    /// The list `list` ([`patch_list`]) on devices cut by `cuts` that hold the patches in the
    /// slots `slot`.
    fn new(list: (Vec<u8>, Vec<u64>, Vec<u8>), cuts: &Cuts, slot: Vec<Vec<u64>>) -> Result<Layout, SimError> {
        let (level, key, role) = list;
        let n = level.len();
        if slot.iter().any(|s| s.len() != n) {
            return Err(SimError::Invalid("the devices hold patch lists of different lengths".into()));
        }
        let mut owner = Vec::with_capacity(n);
        for k in 0..n {
            let o = cuts.owner(usize::from(level[k]), key[k]) as usize;
            if slot.get(o).is_none_or(|s| s[k] == u64::MAX) {
                return Err(SimError::Invalid(format!(
                    "device {o} owns patch {} of level {} and holds no slot for it",
                    key[k], level[k]
                )));
            }
            owner.push(o as u8);
        }
        Ok(Layout {
            level,
            key,
            role,
            owner,
            slot,
        })
    }

    /// The layout of the patch list the devices `devs` stepped last.
    fn of(devs: &mut [Dev], cuts: &Cuts) -> Result<Layout, SimError> {
        let d = on_pool!(&devs[0], p => p.dev.ms.derived().clone());
        let list = on_pool!(&mut devs[0], p => patch_list(&mut p.dev.ex, &d))?;
        let mut slot = Vec::with_capacity(devs.len());
        for dev in devs.iter_mut() {
            slot.push(on_pool!(dev, p => p.dev.ex.get_list(List::PatchSlots, 0, d.n_patches()))?);
        }
        Layout::new(list, cuts, slot)
    }

    fn len(&self) -> usize {
        self.level.len()
    }

    /// The patches every device holds a slot for without owning them: its copies of other
    /// devices' patches.
    fn copies(&self) -> Vec<u64> {
        let mut n: Vec<u64> = self.slot.iter().map(|s| s.iter().filter(|&&v| v != u64::MAX).count() as u64).collect();
        for &o in &self.owner {
            let o = usize::from(o);
            n[o] = n[o].saturating_sub(1);
        }
        n
    }

    /// The patches of role `role`, in list order.
    fn with_role(&self, role: u8) -> impl Iterator<Item = usize> + '_ {
        (0..self.len()).filter(move |&k| self.role[k] == role)
    }

    /// The device that owns patch `k` and its slot there.
    fn home(&self, k: usize) -> (usize, u64) {
        let o = usize::from(self.owner[k]);
        (o, self.slot[o][k])
    }

    /// Real patches per level (boundary patches not included).
    fn real_patches(&self, geo: &Geo) -> Vec<u64> {
        let nl = self.level.iter().map(|&l| usize::from(l) + 1).max().unwrap_or(0);
        let mut real = vec![0u64; nl];
        for k in self.with_role(REAL) {
            if self.level[k] == 0 && !geo.in_box(self.key[k]) {
                continue;
            }
            real[usize::from(self.level[k])] += 1;
        }
        real
    }
}

/// What a pass over the patch list reads ([`CompPoolRun::pieces`]).
#[derive(Clone, Copy)]
struct Read<'a> {
    /// The rows every patch of a piece brings.
    rows: &'a [CompRows],
    /// M of every level brought to the present state first (`comp_devices::current`), and the
    /// table nodes of the bodies with it.
    current: bool,
    /// The masked cells of the bodies take their M from the present state and the pieces carry
    /// the marks (what the outputs draw; with `current`).
    walls: bool,
    /// The neighbours of every patch come along with the same rows.
    neighbours: bool,
}

impl<'a> Read<'a> {
    /// The rows `rows` as the devices hold them.
    const fn rows(rows: &'a [CompRows]) -> Self {
        Read {
            rows,
            current: false,
            walls: false,
            neighbours: false,
        }
    }

    /// The rows `rows` of the present state.
    const fn current(rows: &'a [CompRows]) -> Self {
        Read {
            rows,
            current: true,
            walls: false,
            neighbours: false,
        }
    }
}

/// A piece of the patch list in host memory: slot `j` of `host` holds the rows of patch
/// `at[j]`, each from the device that owns it.
struct Piece<'a> {
    layout: &'a Layout,
    /// List positions: the first `n` are the patches of the piece in the order asked for, the
    /// rest the neighbours that came along.
    at: &'a [usize],
    n: usize,
    host: &'a CompStepFields,
    /// `[n][27]`: the slots of `host` of each patch's neighbours (-1: none); empty unless asked
    /// for.
    nbr: &'a [i64],
    /// The marks of the bodies on the slots of `host` (with [`Read::walls`]).
    marks: Option<&'a Marks>,
}

/// What the masked cells of a slot are refreshed from ([`DeviceWalls::refresh_slot`]).
const MASKED_ROWS: [CompRows; 3] = [CompRows::F(0), CompRows::E, CompRows::A];
// ==================== pieces of the patch list: end

// ------------------------------------------------------------------ the run

/// What a pool is built from besides its state.
struct Setup {
    tbox: TreeBox,
    params: Vec<CompParams>,
    /// The parameters of the reference stepper on level 0: the molecular viscosity of a cell
    /// (turbulence.md 14.6).
    reference: RefParams,
    finest: u8,
    faces: [Face; FACES],
    absorbing: Vec<Layer>,
    matched: Vec<Layer>,
    open_params: OpenParams,
    // ==================== compressible pool walls: begin (amr_pool.md 14.26)
    /// The bodies of `[[geometry]]` on the finest level.
    walls: Option<WallPlan>,
    // ==================== compressible pool walls: end
}

impl Setup {
    fn has_open(&self) -> bool {
        self.tbox.periodic.iter().any(|&p| !p)
    }

    // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
    /// Whether the levels step a model with transport equations: the Spalart-Allmaras model,
    /// or the k-omega SST model, which has the fields of that one too.
    fn sa(&self) -> bool {
        self.params[0].sa != comp::SA_OFF
    }

    /// Whether the levels step the k-omega SST model (turbulence.md 14).
    fn sst(&self) -> bool {
        comp::is_sst(self.params[0].sa)
    }

    /// The rows the windows of the load movement move.
    fn transit_rows(&self) -> TransitRows {
        TransitRows { sa: self.sa(), sst: self.sst() }
    }

    /// Field bytes of a cell (`Config::pool_bytes_per_cell`).
    fn cell_bytes(&self) -> u64 {
        POOL_BYTES_PER_CELL + if self.sa() { POOL_SA_BYTES_PER_CELL } else { 0 } + if self.sst() { POOL_SST_BYTES_PER_CELL } else { 0 }
    }
    // ==================== turbulence: end
}

/// Where the patches lie: the box and its boundary layer.
#[derive(Clone, Copy, Debug)]
struct Geo {
    /// Cells of the box at level 0 (boundary patches not included).
    n: [usize; 3],
    /// Level-0 cells of the boundary layer below the box on each axis.
    pad: [i64; 3],
}

impl Geo {
    fn coords(level: u8, key: u64) -> [u32; 3] {
        PatchKey::from_morton(level, key).coords
    }

    /// Whether the level-0 patch `key` lies in the box (not a boundary patch).
    fn in_box(&self, key: u64) -> bool {
        let c = Self::coords(0, key);
        (0..3).all(|a| {
            let x = i64::from(c[a]) * PATCH_N - self.pad[a];
            x >= 0 && x < self.n[a] as i64
        })
    }

}

/// The raw state of one real patch ([`CompPoolRun::patch_states`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchState {
    pub level: u8,
    /// Morton key of the patch on its level.
    pub key: u64,
    /// `[27][64]` raw slots.
    pub f: Vec<u64>,
    /// Bits of the entropy variables.
    pub a: Vec<u64>,
    pub e: Vec<i64>,
    pub r: Vec<u32>,
    /// Bits of the stored `nu~` of the Spalart-Allmaras model; empty without the model.
    pub nt: Vec<u64>,
    /// Bits of the stored `omega` and `S F2` of the k-omega SST model, `[2][64]`; empty without
    /// that model (`nt` holds its `k`).
    pub sst: Vec<u64>,
}

/// A compressible case on several levels on one device or several (spec 18, `amr_pool.md`
/// 14.32).
pub struct CompPoolRun {
    units: CompUnits,
    storage: Storage,
    setup: Setup,
    geo: Geo,
    dx0: f64,
    min: [f64; 3],
    /// The start-up ramp and the schedule (spec 19), brought to `step`.
    commands: CompCommands,
    /// The devices, device `d` of the cuts at `d` (C-D37).
    kinds: Vec<PoolDevice>,
    /// The pools and speeds the patches are placed by (`amr_pool.md` 14.39).
    rule: Rule,
    // ==================== speeds from the steps: begin (amr_pool.md 14.55, C-D87)
    /// The speeds followed the steps since the cuts were placed: the next regrid places the
    /// patches again though its marks change nothing (C-D74).
    speeds_moved: bool,
    // ==================== speeds from the steps: end
    /// The cuts of the present placement (C-D51).
    cuts: Cuts,
    devs: Vec<Dev>,
    links: CompLinks,
    /// Where the patches of the present list live (C-D53).
    layout: Arc<Layout>,
    threads: usize,
    step: u64,
    regrids: u64,
    /// Regrids that moved the cuts, regrids that lowered their cell budget for the patches to
    /// fit the pools, and those among them that left the mesh as it was (C-D51, C-D52).
    recuts: u64,
    lowered: u64,
    held: u64,
    // ==================== regrid times: begin (amr_pool.md 14.44)
    /// The wall-clock seconds of the stages of the last regrid, in their order.
    regrid_stages: Vec<(&'static str, f64)>,
    // ==================== regrid times: end
    // ==================== kept walls: begin (amr_pool.md 14.44, C-D72)
    /// Whether a regrid keeps the walls' parts when they would be split from the same cuts
    /// and slots (C-D72; off only to compare with the parts made anew), and how many regrids
    /// kept them.
    keep_walls: bool,
    walls_kept: u64,
    /// Why the last regrid made the walls anew: for every device, the region patches whose
    /// slot and whose owner changed.
    walls_why: Vec<(u64, u64)>,
    /// The wall-clock seconds the last regrid that made the walls anew took on every device: to
    /// cut its part of the table, of them for its wall columns, to attach the part and to set
    /// its state.
    walls_seconds: Vec<[f64; 4]>,
    // ==================== kept walls: end
    // ==================== kept wall distances: begin (amr_pool.md 14.65, C-D97)
    /// Whether a regrid writes the wall distance only where a device holds a patch in another
    /// slot than before (C-D97; off only to compare with every distance written anew), and the
    /// patches whose distance the last regrid wrote.
    keep_distances: bool,
    distance_patches: u64,
    // ==================== kept wall distances: end
    previous: Option<PlanThresholds>,
    /// Real patches per level, boundary patches not included.
    real_patches: Vec<u64>,
    /// Slots the fields of each device have (for the memory reports).
    slots: Vec<u64>,
    // ==================== compressible initial: begin (spec 20.3)
    /// The log lines of `[initial]` (empty without one).
    initial_summary: Vec<String>,
    // ==================== compressible initial: end
    /// Lines for the log since the last [`CompCase::take_notes`] (a resumed run's).
    notes: Vec<String>,
    // ==================== load movement: begin (amr_pool.md 14.40)
    /// The lane of load movement (`None`: every patch is computed where it lives).
    transit: Option<Transit>,
    // ==================== load movement: end
}

// ==================== load movement: begin (amr_pool.md 14.40)
/// Load movement between two devices of a run (`amr_pool.md` 14.40): in every window (two
/// steps of the finest level) the patches of the lane's plan are computed in a transit buffer
/// on another device and come back, with the bits they get at home.
struct Transit {
    /// A lane for every home, each with a buffer on every device of `buffers` (load_queue.md
    /// Q-D27).
    lanes: Vec<Lane>,
    buffers: Vec<usize>,
    /// Slots of a buffer (C-D61).
    slots: u64,
    /// Patches of every level to move at most whatever the speeds say (the tests).
    fixed: Option<u64>,
    /// What every lane does in a window of two steps and in one of one, as measured when the run
    /// started or given in the case file (load_queue.md Q-D10); `None`: the speeds alone say how
    /// many patches move.
    rates: Option<Vec<[LaneRates; 2]>>,
    // ==================== side rows (amr_pool.md 14.50, C-D81)
    /// What the rows that wait may take outside the home's pool.
    side: SideRoom,
}

// ==================== side rows: begin (amr_pool.md 14.50, C-D81)
/// The host memory the rows that wait during a window may take outside the home's pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SideRoom {
    /// None: they wait in free slots of the pool only (C-D64).
    None,
    /// What the host has free when the lane is planned (its commit left, at most the physical
    /// memory free) less this reserve, the one the start left on the host
    /// ([`place::reserve`]): a run whose pools are sized from the memory.
    Free { reserve: u64 },
    /// These bytes whatever the host has (the tests).
    Bytes(u64),
}

impl SideRoom {
    /// The bytes now.
    fn bytes(self) -> u64 {
        match self {
            SideRoom::None => 0,
            SideRoom::Bytes(b) => b,
            SideRoom::Free { reserve } => place::host_memory().map_or(0, |m| m.commit_free.min(m.available).saturating_sub(reserve)),
        }
    }
}
// ==================== side rows: end

impl Transit {
    /// A lane from every device of `homes`, with a buffer of `slots` slots on every device of
    /// `buffers`; `rows`: the rows of the run's turbulence model move too (turbulence.md 9.6,
    /// 14.8).
    fn new(
        kinds: &[PoolDevice],
        threads: usize,
        homes: &[usize],
        buffers: &[usize],
        slots: u64,
        fixed: Option<u64>,
        rows: TransitRows,
    ) -> Result<Transit, SimError> {
        let mut lanes = Vec::with_capacity(homes.len());
        for &home in homes {
            let mut execs: Vec<Box<dyn TransitExec>> = Vec::with_capacity(buffers.len());
            for &b in buffers {
                execs.push(match kinds[b] {
                    PoolDevice::Gpu(index) => Box::new(GpuTransit::new_rows(index, slots, rows)?),
                    PoolDevice::Cpu | PoolDevice::CpuNode(_) => Box::new(CpuTransit::new_rows(slots, Split::new(threads), rows)),
                });
            }
            let mut execs = execs.into_iter();
            let first = execs.next().ok_or_else(|| SimError::Invalid("load movement without a buffer".into()))?;
            let mut lane = Lane::new(home, first, threads);
            lane.execs.extend(execs);
            lane.buffer_threads = (buffer_threads(kinds, threads) / homes.len()).max(1);
            lanes.push(lane);
        }
        Ok(Transit {
            lanes,
            buffers: buffers.to_vec(),
            slots,
            fixed,
            rates: None,
            side: SideRoom::None,
        })
    }

    fn homes(&self) -> Vec<usize> {
        self.lanes.iter().map(|l| l.home).collect()
    }
}

// ==================== async load movement: begin (amr_pool.md 14.42, C-D69)
/// Threads of the row copies of the buffers' threads: they run beside the passes of the
/// devices, so they take the logical cores the CPU device leaves (at least one), every core
/// when no device is the CPU.
fn buffer_threads(kinds: &[PoolDevice], threads: usize) -> usize {
    let cores = std::thread::available_parallelism().map_or(threads, |n| n.get());
    let cpus = kinds.iter().filter(|k| k.is_cpu()).count();
    if cpus > 0 { cores.saturating_sub(threads * cpus).max(1) } else { cores }
}

/// Sets of fields of a transit buffer on a device of kind `kind` (C-D69).
fn buffer_sets(kind: PoolDevice) -> u64 {
    match kind {
        PoolDevice::Gpu(_) => GpuTransit::SETS as u64,
        PoolDevice::Cpu | PoolDevice::CpuNode(_) => 1,
    }
}
// ==================== async load movement: end

/// The sums of the entries.
fn sum_of<const N: usize>(all: impl Iterator<Item = [u64; N]>) -> [u64; N] {
    all.fold([0; N], |a, b| std::array::from_fn(|k| a[k] + b[k]))
}

/// The names of the devices `ds` for the log.
fn names(kinds: &[PoolDevice], ds: &[usize], threads: usize) -> String {
    ds.iter().map(|&d| kinds[d].name(threads)).collect::<Vec<_>>().join(" + ")
}

/// The lanes the memory and the speeds of a run ask for (C-D61 to C-D63, Q-D27).
struct TransitSize {
    homes: Vec<usize>,
    buffers: Vec<usize>,
    /// Slots of one buffer: every home has one on every device of `buffers`.
    slots: u64,
    /// The patches of the finest level the homes may come to hold.
    n_home: u64,
    /// The rows of the run's turbulence model, which the buffer has too.
    rows: TransitRows,
}

impl TransitSize {
    /// The lanes of the pools `rule` (those the memory gives without a lane) on the first grid
    /// `o` of devices `kinds`; `None` when no device waits ([`place::transit_ends`]) or the
    /// buffer would not hold a patch with the 26 around it.
    fn of(rule: &Rule, o: &Outline, kinds: &[PoolDevice], rows: TransitRows) -> Option<TransitSize> {
        let (homes, buffers) = place::transit_ends(&rule.caps, &rule.speed, &rule.fixed)?;
        let total = rule.total()?;
        // the patches above level 0 the run may come to hold, as `level0_split` counts them;
        // those the pools of the buffers' devices do not hold are the homes'
        let l0 = o.levels[0];
        let fine_now: u64 = o.levels[1..].iter().map(|l| l.listed).sum();
        let goal = rule
            .budget
            .map_or(0, |b| ((rule.target_fraction * b.min(total) as f64) as u64).saturating_sub(l0.listed));
        let fine = fine_now.max(goal).min(total.saturating_sub(l0.listed));
        let caps = |ds: &[usize]| ds.iter().fold(0u64, |a, &d| a.saturating_add(rule.caps[d]));
        let n_home = fine.saturating_sub(caps(&buffers)).min(caps(&homes));
        let speed = |ds: &[usize]| ds.iter().map(|&d| rule.speed[d]).sum::<f64>();
        let w = speed(&buffers) / (speed(&homes) + speed(&buffers));
        // every device of the buffers takes its part of the patches, with the sets of every home
        let sets = buffers.iter().map(|&b| buffer_sets(kinds[b])).max().unwrap_or(1) * homes.len() as u64;
        let slots = place::transit_slots(n_home / buffers.len() as u64, w, sets);
        if slots < 27 {
            return None;
        }
        Some(TransitSize {
            homes,
            buffers,
            slots,
            n_home,
            rows,
        })
    }

    /// Bytes of a buffer on device `b` there and in host memory.
    fn buffer_bytes(&self, b: PoolDevice) -> (u64, u64) {
        let rows = self.rows;
        match b {
            PoolDevice::Gpu(_) => (self.slots * GpuTransit::device_bytes(rows), self.slots * GpuTransit::host_bytes(rows)),
            PoolDevice::Cpu | PoolDevice::CpuNode(_) => (0, self.slots * CpuTransit::host_bytes(rows)),
        }
    }

    /// Host memory of the lane of a home: its buffers' rows on their way.
    fn host_bytes(&self, kinds: &[PoolDevice]) -> u64 {
        self.buffers.iter().map(|&b| self.buffer_bytes(kinds[b]).1).sum()
    }

    /// The bytes `bytes` of the devices less those of the lanes: the buffers on their devices, and
    /// their rows on their way in host memory, from the end of the lane that lives there (else
    /// from the first device that does). The rows that wait during a window take no memory
    /// from the pools: they lie in free slots of the home's pool (C-D64) and, between two
    /// regrids, in the host memory the regrids leave free (C-D81).
    fn less(&self, mut bytes: Vec<u64>, kinds: &[PoolDevice]) -> Vec<u64> {
        for &b in &self.buffers {
            let (device, _) = self.buffer_bytes(kinds[b]);
            bytes[b] = bytes[b].saturating_sub(device * self.homes.len() as u64);
        }
        for &h in &self.homes {
            let at = std::iter::once(h).chain(self.buffers.iter().copied()).chain(0..kinds.len()).find(|&d| kinds[d].is_cpu());
            if let Some(d) = at {
                bytes[d] = bytes[d].saturating_sub(self.host_bytes(kinds));
            }
        }
        bytes
    }

    fn note(&self, kinds: &[PoolDevice], threads: usize) -> String {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let (homes, buffers) = (names(kinds, &self.homes, threads), names(kinds, &self.buffers, threads));
        let device = self.buffers.iter().map(|&b| self.buffer_bytes(kinds[b]).0).max().unwrap_or(0) * self.homes.len() as u64;
        let host = self.host_bytes(kinds) * self.homes.len() as u64;
        format!(
            "load movement (amr_pool.md 14.40, C-D61 to C-D64; load_queue.md Q-D26, Q-D27): {buffers} waits for {homes} when its pool is full, so patches of {homes} are computed in transit buffers on {buffers} in every window; a home has a buffer of {} sets of {} slots on each of these devices (one runs a chunk while the buffer's thread packs the next, C-D69; sized for the {} patches of the finest level {homes} may come to hold); they take {:.2} GiB of a device and {:.2} GiB of host memory; the pools are sized from what is left, and the rows that wait during a window lie in slots of the home's pool that hold no patch and, where its rows are in host memory, in the host memory free between two regrids (14.50, C-D81)",
            self.buffers.iter().map(|&b| buffer_sets(kinds[b])).max().unwrap_or(1),
            self.slots,
            self.n_home,
            gib(device),
            gib(host),
        )
    }
}
// ==================== load movement: end

/// The tree box of the level-0 patches of `n` cells, a boundary layer of patches on every axis
/// that is not periodic (C-D28).
fn tree_box(n: [usize; 3], periodic: [bool; 3]) -> TreeBox {
    TreeBox {
        n0: [0, 1, 2].map(|a| (n[a] / PATCH_N as usize) as u32 + if periodic[a] { 0 } else { 2 }),
        periodic,
    }
}

/// The level-0 leaves of `tbox`: every patch.
fn level0_forest(tbox: TreeBox) -> Result<Forest, KernelError> {
    let mut leaves = Vec::new();
    for z in 0..tbox.n0[2] {
        for y in 0..tbox.n0[1] {
            for x in 0..tbox.n0[0] {
                leaves.push(tree::morton_encode([x, y, z]));
            }
        }
    }
    leaves.sort_unstable();
    Forest::from_leaves(tbox, &[leaves], &[])
}

// ==================== light grid: begin (amr_pool.md 14.41, C-D66)
/// The first grid of a run on the pool ([`first_grid`]).
pub struct FirstGrid {
    /// The tree the run starts from.
    pub forest: Forest,
    /// Real patches of every level, the level-0 patches of the boundary layer included.
    pub patches: Vec<u64>,
    /// Level-0 patches of the boundary layer (C-D28).
    pub boundary: u64,
    /// Cells of the wall band (with its ghosts) and patches of the region on ℓ_w; 0 without
    /// bodies.
    pub band_cells: usize,
    pub region_patches: usize,
    /// Where every real patch lies (SI units) and whether it is a patch of the boundary layer,
    /// level by level.
    pub geoms: Vec<PatchGeom>,
    pub hidden: Vec<bool>,
    /// A flag byte for every cell of `geoms` (`patch * 64 + cell`): 1 inside the bodies within
    /// two cells of the level from their surface (where the solid nodes of the wall table lie),
    /// 2 deeper inside, else 0, so that pictures show the walls.
    pub flags: Vec<u8>,
    /// For every level `l`, from the bodies' surface (m, outside the bodies): the nearest point
    /// of a leaf of level `l` and the farthest point of a leaf of level `l` near the bodies.
    /// The outer edge of the levels `l` and finer lies between `reach[l - 1][0]` and
    /// `reach[l][1]`. Empty without bodies; `NaN` where a level has no leaf near them.
    pub reach: Vec<[f64; 2]>,
    /// Where the levels end along lines from the walls (empty without bodies).
    pub stations: Vec<Station>,
}

/// A line from the wall at a station of the bodies' box (`FirstGrid::stations`): straight up
/// from the upper surface or down from the lower one, at `z` of the box's middle.
#[derive(Clone, Debug)]
pub struct Station {
    /// The station as a fraction of the bodies' box along x, and the side (+1 up, -1 down).
    pub at: f64,
    pub side: i8,
    /// The wall point, m.
    pub wall: [f64; 3],
    /// `ends[l]`: the distance from the surface (m) of the first point of the line on a level
    /// coarser than `l`, where the levels `l` and finer end (`NaN` for level 0, or if the line
    /// never leaves level `l`).
    pub ends: Vec<f64>,
}

/// The least η the flow indicator refines (`PlanConfig::refine_floor`, C-D67): a change of
/// velocity of `flow_threshold` times the free stream `goal` (lattice units) across one cell,
/// η_u = Δu / c_s with c_s = 1/√3 (amr_pool.md 12.1). 0 without the key or a free stream.
pub(crate) fn flow_floor(config: &Config, goal: &[f64; 3]) -> f64 {
    let share = config.compressible.as_ref().map_or(0.0, |c| c.amr.flow_threshold);
    let speed = goal.iter().map(|v| v * v).sum::<f64>().sqrt();
    3f64.sqrt() * share * speed
}

// ==================== thresholds by variable: begin (amr_pool.md 14.58, C-D90)
/// The weights of the density and the temperature in the flow indicator: the velocity's floor
/// [`flow_floor`] over the variable's own threshold, so that each reaches the floor at its
/// threshold. 1 where the threshold is not set, 0 where it is 0 (the variable is left out).
pub(crate) fn flow_weights(config: &Config, goal: &[f64; 3]) -> [f64; 2] {
    let floor = flow_floor(config, goal);
    let weight = |threshold: Option<f64>| match threshold {
        None => 1.0,
        Some(t) if t > 0.0 => floor / t,
        Some(_) => 0.0,
    };
    config
        .compressible
        .as_ref()
        .map_or([1.0; 2], |c| [weight(c.amr.density_threshold), weight(c.amr.temperature_threshold)])
}

/// The thresholds of `config` in words, for the lines of the start and of a change.
fn thresholds_summary(config: &Config, goal: &[f64; 3]) -> String {
    let Some(a) = config.compressible.as_ref().map(|c| &c.amr) else {
        return String::new();
    };
    let floor = flow_floor(config, goal);
    let relative = |threshold: Option<f64>| match threshold {
        Some(t) if t > 0.0 => format!("{t}"),
        Some(_) => "left out".to_string(),
        None if floor > 0.0 => format!("{floor:.3e} (follows the velocity)"),
        None => "by the cell budget".to_string(),
    };
    let velocity = if floor > 0.0 {
        format!("{} of the free stream", a.flow_threshold)
    } else {
        "by the cell budget".to_string()
    };
    format!(
        "thresholds of the refinement, change between neighbouring cells (amr_pool.md 14.58): velocity {velocity}, \
             density {}, temperature {}; merge below {:.3} of them{}",
        relative(a.density_threshold),
        relative(a.temperature_threshold),
        merge_ratio(config),
        match (flow_level(config), config.max_level()) {
            (l, finest) if l < finest => format!("; they refine to level {l}, levels {} to {finest} are for the walls (14.60)", l + 1),
            _ => String::new(),
        } + &a.threshold_distance.map_or(String::new(), |d| format!("; times the distance from the walls over {d} m beyond it (14.61)"))
    )
}

/// The finest level the flow itself refines to (amr_pool.md 14.60, C-D92): the case's, else
/// `amr.max_level`. The levels above it are for the cells around the bodies.
pub(crate) fn flow_level(config: &Config) -> u8 {
    let finest = config.max_level();
    config.compressible.as_ref().and_then(|c| c.amr.flow_max_level).map_or(finest, |l| l.min(finest))
}

/// The merge threshold over the refine threshold: the case's, else that of `amr.quality`.
pub(crate) fn merge_ratio(config: &Config) -> f64 {
    config
        .compressible
        .as_ref()
        .and_then(|c| c.amr.merge_ratio)
        .unwrap_or_else(|| lbm_mesh::regrid::Tuning::from_quality(config.amr.quality).coarsen_ratio)
}
// ==================== thresholds by variable: end

impl FirstGrid {
    /// Cells of every level.
    pub fn cells(&self) -> Vec<u64> {
        self.patches.iter().map(|&p| p * PATCH_CELLS as u64).collect()
    }
}

/// The first grid of the compressible run of `config` on the pool (C-D66): the tree
/// [`CompPoolRun::new_placed`] starts from, made from the region of the bodies alone, without
/// their table, the devices or a step. Relative surface files are found in `config_dir`;
/// `threads` split the CPU tree's passes.
pub fn first_grid(config: &Config, config_dir: &Path, threads: usize) -> Result<FirstGrid, SimError> {
    let Some(comp_config) = &config.compressible else {
        return Err(SimError::Invalid("the configuration has no [compressible] table".into()));
    };
    config.validate()?;
    let units = CompUnits::new(config, comp_config);
    let finest = config.max_level();
    let faces = kernel_faces(config, &units)?;
    let (absorbing, matched) = kernel_layers(config);
    let n = config.level0_cells().map(|v| v as usize);
    if n.iter().any(|&v| v == 0 || v % PATCH_N as usize != 0) {
        return Err(SimError::Invalid(format!(
            "the box of {n:?} cells is no whole number of 4-cell patches along every axis"
        )));
    }
    let periodic = [0, 1, 2].map(|a| faces[2 * a].is_periodic());
    let tbox = tree_box(n, periodic);
    let buffer = config.amr.buffer_width.min(254) as u8;
    let region = WallRegion::build(config, config_dir, finest, n, periodic)?;
    let (forest, band_cells, region_patches) = match &region {
        Some(r) => {
            let (forest, _) = r.forest(&tbox, buffer, threads.max(1), &faces, &absorbing, &matched)?;
            (forest, r.band_cells(), r.region_patches())
        }
        None => (level0_forest(tbox)?, 0, 0),
    };
    let geo = Geo {
        n,
        pad: [0, 1, 2].map(|a| if periodic[a] { 0 } else { PATCH_N }),
    };
    let (dx0, min) = (config.domain.dx0, config.domain.min);
    let nodes = &forest.nodes;
    let mut real: Vec<usize> = (0..nodes.state.len()).filter(|&i| nodes.state[i] == tree::REAL).collect();
    real.sort_by_key(|&i| (nodes.level[i], nodes.key[i]));
    let levels = real.last().map_or(1, |&i| usize::from(nodes.level[i]) + 1);
    let mut patches = vec![0u64; levels];
    let mut boundary = 0u64;
    let mut geoms = Vec::with_capacity(real.len());
    let mut hidden = Vec::with_capacity(real.len());
    for &i in &real {
        let (l, key) = (nodes.level[i], nodes.key[i]);
        patches[usize::from(l)] += 1;
        let dx = dx0 * (-f64::from(l)).exp2();
        let c = Geo::coords(l, key);
        geoms.push(PatchGeom {
            origin: [0, 1, 2].map(|a| min[a] + f64::from(c[a]) * PATCH_N as f64 * dx - geo.pad[a] as f64 * dx0),
            dx,
            level: l,
        });
        let outside = l == 0 && !geo.in_box(key);
        boundary += u64::from(outside);
        hidden.push(outside);
    }
    // the cells inside the bodies: the cell centres of the patches that meet the bodies' box
    let mut flags = vec![FLAG_FLUID; geoms.len() * PATCH_CELLS];
    if let Some(r) = &region {
        use rayon::prelude::*;
        let (lo, hi) = r.bounds();
        flags.par_chunks_mut(PATCH_CELLS).zip(geoms.par_iter()).for_each(|(f, g)| {
            let w = g.size();
            if !(0..3).all(|a| g.origin[a] < hi[a] && g.origin[a] + w > lo[a]) {
                return;
            }
            let n = PATCH_N as usize;
            for c in 0..PATCH_CELLS {
                let i = [c % n, (c / n) % n, c / (n * n)];
                let x = [0, 1, 2].map(|a| g.origin[a] + (i[a] as f64 + 0.5) * g.dx);
                let d = r.wall_distance(x);
                if d < 0.0 {
                    f[lbm_core::cell_index(i[0], i[1], i[2])] = if d < -2.0 * g.dx { 2 } else { 1 };
                }
            }
        });
    }
    // how far the levels reach from the walls: the corners of the leaves within two chords
    // of the bodies' box (the levels above 0 lie there)
    let reach = match &region {
        None => Vec::new(),
        Some(r) => {
            use rayon::prelude::*;
            let (lo, hi) = r.bounds();
            let margin = (0..3).map(|a| hi[a] - lo[a]).fold(0.0f64, f64::max) * 2.0;
            let near = |g: &PatchGeom| (0..3).all(|a| g.origin[a] < hi[a] + margin && g.origin[a] + g.size() > lo[a] - margin);
            let span = |g: &PatchGeom| -> [f64; 2] {
                let w = g.size();
                let d: Vec<f64> = (0..8)
                    .map(|k| r.wall_distance([0, 1, 2].map(|a| g.origin[a] + if (k >> a) & 1 == 1 { w } else { 0.0 })))
                    .collect();
                let (mn, mx) = d.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
                [mn.max(0.0), mx]
            };
            let mut reach = vec![[f64::NAN; 2]; levels];
            for (l, rl) in reach.iter_mut().enumerate() {
                let spans: Vec<[f64; 2]> = geoms
                    .par_iter()
                    .zip(hidden.par_iter())
                    .filter(|(g, h)| usize::from(g.level) == l && !**h && near(g))
                    .map(|(g, _)| span(g))
                    .filter(|s| s[1] > 0.0)
                    .collect();
                if !spans.is_empty() {
                    *rl = [
                        spans.iter().map(|s| s[0]).fold(f64::INFINITY, f64::min),
                        spans.iter().map(|s| s[1]).fold(f64::NEG_INFINITY, f64::max),
                    ];
                }
            }
            reach
        }
    };
    // the level along lines from the walls: the leaf of the finest level that holds a point
    let stations = match &region {
        None => Vec::new(),
        Some(r) => {
            let leaves: std::collections::HashSet<(u8, u64)> = real.iter().map(|&i| (nodes.level[i], nodes.key[i])).collect();
            let level_at = |p: [f64; 3]| -> Option<usize> {
                (0..levels).rev().find(|&l| {
                    let dx = dx0 * (-(l as f64)).exp2();
                    let c = [0, 1, 2].map(|a| ((p[a] - min[a] + geo.pad[a] as f64 * dx0) / (PATCH_N as f64 * dx)).floor());
                    c.iter().all(|&v| v >= 0.0) && leaves.contains(&(l as u8, PatchKey::new(l as u8, c[0] as u32, c[1] as u32, c[2] as u32).morton()))
                })
            };
            let (lo, hi) = r.bounds();
            let z = 0.5 * (config.domain.min[2] + config.domain.max[2]);
            let dxf = dx0 * (-(finest as f64)).exp2();
            let mut out = Vec::new();
            for k in 1..20 {
                let at = f64::from(k) / 20.0;
                let x = lo[0] + at * (hi[0] - lo[0]);
                for side in [1i8, -1] {
                    let s = f64::from(side);
                    // from outside the box to the first wall point along y
                    let (mut a, mut b) = (if side > 0 { hi[1] + 0.1 } else { lo[1] - 0.1 }, 0.5 * (lo[1] + hi[1]));
                    if r.wall_distance([x, a, z]) <= 0.0 || r.wall_distance([x, b, z]) > 0.0 {
                        continue;
                    }
                    for _ in 0..60 {
                        let m = 0.5 * (a + b);
                        if r.wall_distance([x, m, z]) > 0.0 { a = m } else { b = m }
                    }
                    let wall = [x, a, z];
                    let mut ends = vec![f64::NAN; levels];
                    let mut t = 0.0;
                    while t < 4.0 {
                        let p = [x, a + s * t, z];
                        if let Some(l) = level_at(p) {
                            // the levels finer than l end at the first point on l or coarser
                            let d = r.wall_distance(p);
                            for e in ends.iter_mut().skip(l + 1) {
                                if e.is_nan() {
                                    *e = d;
                                }
                            }
                            if l == 0 {
                                break;
                            }
                        }
                        // a quarter of a finest cell near the wall, coarser farther out
                        t += 0.25 * dxf * (t / (16.0 * dxf)).floor().clamp(1.0, 64.0);
                    }
                    out.push(Station { at, side, wall, ends });
                }
            }
            out
        }
    };
    Ok(FirstGrid {
        forest,
        patches,
        boundary,
        band_cells,
        region_patches,
        geoms,
        hidden,
        flags,
        reach,
        stations,
    })
}
// ==================== light grid: end

/// `c` on the level below: 3 bits more, the end kept.
fn shifted(c: u64) -> u64 {
    if c == u64::MAX || c > u64::MAX >> 3 { u64::MAX } else { c << 3 }
}

// ==================== placement: begin (amr_pool.md 14.39, C-D48 to C-D52)
/// How the patches of a new run are placed on its devices (`amr_pool.md` 14.39). Whatever the
/// placement, the state is that of one device, bit for bit (C-D38).
#[derive(Clone, Copy, Debug)]
pub enum Placing<'a> {
    /// The pools from the memory of the devices (C-D49), the levels by Rule P from the pools
    /// and the measured speeds of the devices (C-D51).
    Measured,
    /// Pools that grow as the patches ask, and these speeds: Rule P gives every device its
    /// share of every level (the partitions of the tests).
    Shares(&'a [f64]),
    /// Pools of these data slots and never more, and these speeds (the tests of the pools of
    /// fixed size).
    Given { speeds: &'a [f64], slots: &'a [u64] },
}

/// The slots of a pool that grows.
const NO_CAP: u64 = u64::MAX;

/// Rounds of Rule P and the rehearsals of its split before a placement falls back on the
/// present cuts (C-D52).
const PLACE_ROUNDS: usize = 6;

/// Times a regrid lowers its cell budget to [`BACK_OFF`] of it at most and plans again when
/// its patches do not fit the pools, before it leaves the mesh as it is (C-D52). The lowering
/// by what was short alone comes before them and is not one of them (C-D82).
const BACK_OFFS: u32 = 3;

/// The most of its cell budget a regrid keeps when it lowers it, after the first lowering by
/// what was short alone did not do (C-D52, C-D82).
const BACK_OFF: f64 = 0.9;

// ==================== first lowering by what was short: begin (amr_pool.md 14.51, C-D82)
/// The cell budget whose target is the `cells_after` cells of a plan less `lack` patches
/// (C-D52): the plan found with it has that many patches fewer.
fn budget_less(cells_after: u64, lack: u64, target_fraction: f64) -> u64 {
    (cells_after.saturating_sub(lack.saturating_mul(PATCH_CELLS as u64)) as f64 / target_fraction) as u64
}

/// The slots to leave free from which the search of a placement goes on after its rounds
/// (C-D82): `over` as the last round left it and, for every device whose rounds came closer to
/// its pool, what the rounds to come would still have added. A device that was `a` slots above
/// its pool in the round before the last and `b < a` in the last one would be `b r`, `b r^2`,
/// ... above it in the next ones, `r = b / a`: `b r / (1 - r) = b^2 / (a - b)` slots in all,
/// rounded up. A device whose rounds came no closer gets nothing more.
fn go_on_from(mut over: Vec<u64>, before: &[u64], last: &[u64]) -> Vec<u64> {
    for ((o, &a), &b) in over.iter_mut().zip(before).zip(last) {
        if b > 0 && a > b {
            let rest = (u128::from(b) * u128::from(b)).div_ceil(u128::from(a - b));
            *o = o.saturating_add(u64::try_from(rest).unwrap_or(u64::MAX));
        }
    }
    over
}

/// How the placement of one regrid was found, for its line in the log.
#[derive(Clone, Debug, Default)]
struct Searched {
    /// The slots that were short in every round of every search, one search after the other
    /// (a search ends with 0 when a round fit).
    rounds: Vec<Vec<u64>>,
    /// The slots by which the cell budget went down the first time, when that lowering was by
    /// what was short alone.
    by_lack: Option<u64>,
}
// ==================== first lowering by what was short: end

/// The thresholds that ask for nothing: the mesh stays as it is.
const HOLD: plan::PlanArgs = plan::PlanArgs {
    theta: f64::INFINITY,
    ratio: 0.0,
    acoustic: f64::INFINITY,
    flow_level: 0,
    reserved: 0,
};

/// The pools and speeds the patches are placed by (C-D49 to C-D52). Nothing in it names a kind
/// of device (C-D48).
#[derive(Clone, Debug)]
struct Rule {
    /// The level-0 cell updates per second of each device, or the shares given.
    speed: Vec<f64>,
    /// Whether the speeds were measured.
    measured: bool,
    /// The data slots of each device's pool ([`NO_CAP`]: the pool grows).
    caps: Vec<u64>,
    /// Whether the pool of each device was made whole at the start and never grows.
    fixed: Vec<bool>,
    /// Nodes the trees of every device hold and never more (`None`: they grow).
    nodes: Option<u64>,
    /// The slots each device holds between two regrids beyond those of the patches it owns:
    /// its copies of other devices' patches in the present list ([`Layout::copies`]). The
    /// next placement starts with them left free and the cell budget counts without them
    /// (C-D52).
    overhead: Vec<u64>,
    /// The patches the patch list may reach by the cell budget of the user (`None` without
    /// regrids or without a budget).
    budget: Option<u64>,
    /// The part of the budget the regrids aim at.
    target_fraction: f64,
    // ==================== fine levels by the pools: begin (amr_pool.md 14.48, C-D77)
    /// The levels above 0 go by the pools alone, the faster end of the devices first
    /// (`devices.fine_levels = "pools"`), not by the speeds.
    fine_by_pools: bool,
    // ==================== fine levels by the pools: end
    // ==================== every level by itself: begin (amr_pool.md 14.56, C-D88)
    /// Every level is placed by itself (`devices.fine_levels = "levels"`).
    fine_by_levels: bool,
    // ==================== every level by itself: end
    // ==================== the levels of the walls first: begin (amr_pool.md 14.63, C-D95)
    /// The levels above the flow's take the pools before those of the flow
    /// (`devices.fine_levels = "walls_first"`).
    fine_walls_first: bool,
    /// The first level above the flow's: `compressible.amr.flow_max_level` + 1 (C-D92), which
    /// every regrid reads again. Beyond the finest level when the flow refines to it.
    walls_from: usize,
    // ==================== the levels of the walls first: end
    // ==================== speeds from the steps: begin (amr_pool.md 14.55, C-D87)
    /// The speeds measured on a box of one level at the start (C-D39, C-D78). `speed` starts
    /// as these and then follows the steps ([`CompPoolRun::follow_steps`]).
    box_speed: Vec<f64>,
    /// `speed` follows the busy time of the devices in the steps when the busiest is busier
    /// than the least busy by more than this part (`devices.balance.tolerance`, with
    /// `devices.balance.enabled` and measured speeds); `None`: it stays that of the box.
    follow: Option<f64>,
    // ==================== speeds from the steps: end
}

impl Rule {
    /// How the levels above 0 are placed (`devices.fine_levels`).
    fn fine(&self) -> FineLevels {
        if self.fine_by_levels {
            FineLevels::Levels
        } else if self.fine_walls_first {
            FineLevels::WallsFirst
        } else if self.fine_by_pools {
            FineLevels::Pools
        } else {
            FineLevels::Speed
        }
    }

    /// The slots of each pool less `over` (a pool that grows stays without a limit).
    fn caps_less(&self, over: &[u64]) -> Vec<u64> {
        self.caps
            .iter()
            .zip(over)
            .map(|(&c, &o)| if c == NO_CAP { NO_CAP } else { c.saturating_sub(o) })
            .collect()
    }

    /// The slots of all pools; `None` when one grows.
    fn total(&self) -> Option<u64> {
        self.caps
            .iter()
            .try_fold(0u64, |a, &c| if c == NO_CAP { None } else { a.checked_add(c) })
    }

    /// The pools from the bytes `bytes` each device may take (C-D49, C-D50): the slots the
    /// memory holds beside both trees of every device. A device whose memory holds fewer slots
    /// than the run can ever fill gets a pool of fixed size, made whole at the start; then the
    /// trees of every device are held at the nodes the pools' patches need.
    #[allow(clippy::too_many_arguments)]
    fn sized(
        speed: Vec<f64>,
        bytes: Vec<u64>,
        o: &Outline,
        nodes: u64,
        tbox: &TreeBox,
        budget: Option<u64>,
        target_fraction: f64,
        // the bytes of a data slot (`place::slot_bytes`)
        slot: u64,
        notes: &mut Vec<String>,
    ) -> Rule {
        let n = bytes.len();
        let listed = o.listed();
        // the old and the new patches of a regrid at once, at most (C-D50)
        let most = budget.map_or(listed, |b| 2 * b.max(listed));
        let room = Room {
            bytes,
            nodes,
            patches: listed,
            nodes0: (tbox.groups() * tree::CHILDREN).min(nodes),
            patches0: o.levels[0].listed,
            most: Some(most),
            slot,
        };
        let sizes = room.sizes();
        let fixed: Vec<bool> = sizes.slots.iter().map(|&s| s <= most).collect();
        let bound = fixed.iter().any(|&f| f);
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        notes.push(format!(
            "pools (amr_pool.md 14.39, C-D49): {} data slots of {} B ({:.2} GiB) in the memory left; the run can fill {} at most{}",
            sizes.slots.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(" + "),
            slot,
            gib(sizes.slots.iter().sum::<u64>() * slot),
            most,
            if bound {
                format!(
                    "; trees of {} nodes on every device ({:.2} GiB each, the tree has {} now)",
                    sizes.nodes,
                    gib(place::TREES * place::NODE_BYTES * sizes.nodes),
                    nodes
                )
            } else {
                "; no device is bound by its memory: the pools grow as the patches ask".to_string()
            }
        ));
        Rule {
            box_speed: speed.clone(),
            follow: None,
            speed,
            measured: true,
            caps: sizes.slots,
            fixed,
            nodes: bound.then_some(sizes.nodes),
            overhead: vec![0; n],
            fine_by_pools: false,
            fine_by_levels: false,
            fine_walls_first: false,
            walls_from: 0,
            budget,
            target_fraction,
        }
    }
}

/// The patches of a tree as the placement sees them (C-D51).
struct Outline {
    /// The real patches and all patches of every level, `0..=finest`.
    levels: Vec<LevelLoad>,
    /// The Morton keys of the real patches of every level, in increasing order.
    real: Vec<Vec<u64>>,
    /// Level, Morton key and role of every patch, in list order ([`patch_list`]).
    list: (Vec<u8>, Vec<u64>, Vec<u8>),
    /// The role ranges of every level in the list (`Derived::ranges`).
    ranges: Vec<[u64; 4]>,
    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    /// The own set of the tree (its finest level): the keys of that level are those of
    /// [`multi::OwnSet::cut_key`] wherever cuts are found or compared (`real`, [`Outline::level_by`]),
    /// and the curve takes the patches of the coarser levels with the rest of it.
    own: Option<multi::OwnSet>,
    // ==================== own set of a level: end
}

impl Outline {
    fn of(list: (Vec<u8>, Vec<u64>, Vec<u8>), ranges: Vec<[u64; 4]>, finest: u8, own: Option<multi::OwnSet>) -> Outline {
        let nl = usize::from(finest) + 1;
        // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
        let own = own.filter(|o| o.level() + 1 == nl && o.level() > 0);
        let ckey = |l: usize, key: u64| own.as_ref().map_or(key, |o| o.cut_key(l, key));
        // ==================== own set of a level: end
        let mut levels = vec![LevelLoad { real: 0, listed: 0 }; nl];
        let mut real = vec![Vec::new(); nl];
        for k in 0..list.0.len() {
            let l = usize::from(list.0[k]).min(nl - 1);
            levels[l].listed += 1;
            if list.2[k] == REAL {
                levels[l].real += 1;
                real[l].push(ckey(l, list.1[k]));
            }
        }
        for v in &mut real {
            if !v.is_sorted() {
                v.sort_unstable();
            }
        }
        Outline {
            levels,
            real,
            list,
            ranges,
            own,
        }
    }

    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    /// The key the cuts of level `l` order the patch `key` by.
    fn ckey(&self, l: usize, key: u64) -> u64 {
        self.own.as_ref().map_or(key, |o| o.cut_key(l, key))
    }
    // ==================== own set of a level: end

    /// Patches of the list.
    fn listed(&self) -> u64 {
        self.list.0.len() as u64
    }

    /// The patches of the levels above 0 along the curve of the finest level (C-D56).
    fn curve(&self) -> Curve {
        self.curve_of(1, self.levels.len() - 1)
    }

    /// [`Outline::curve`] of the patches of the levels `from..=to` alone (C-D95).
    ///
    /// With an own set (C-D96) the finest level is on the curve by the keys of
    /// [`multi::OwnSet::cut_key`]: the set and the rest of the level are two runs of it, the set
    /// at the end with `top` and at the start without, and the coarser levels lie along the
    /// rest (their ends take the top bit where the rest has it).
    fn curve_of(&self, from: usize, to: usize) -> Curve {
        let finest = self.levels.len() - 1;
        // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
        let rest_top = self.own.as_ref().map(|o| !o.top());
        // ==================== own set of a level: end
        let mut at: Vec<(u64, u64)> = Vec::new();
        for k in 0..self.list.0.len() {
            let l = usize::from(self.list.0[k]).min(finest);
            if l < from || l > to {
                continue;
            }
            let end = (u128::from(self.list.1[k]) + 1) << (3 * (finest - l));
            let mut end = u64::try_from(end).unwrap_or(u64::MAX);
            // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
            if let Some(rest_top) = rest_top {
                end = if l == finest {
                    self.ckey(l, self.list.1[k]) + 1
                } else if rest_top {
                    end | multi::OWN_TOP
                } else {
                    end
                };
            }
            // ==================== own set of a level: end
            let work = if self.list.2[k] == REAL { 1u64 << l } else { 0 };
            at.push((end, work));
        }
        at.sort_unstable_by_key(|a| a.0);
        let mut c = Curve {
            ends: Vec::new(),
            slots: vec![0],
            work: vec![0],
            finest,
            rest_top,
        };
        let (mut slots, mut work) = (0u64, 0u64);
        for (i, &(end, w)) in at.iter().enumerate() {
            slots += 1;
            work += w;
            if at.get(i + 1).is_none_or(|next| next.0 != end) {
                c.ends.push(end);
                c.slots.push(slots);
                c.work.push(work);
            }
        }
        c
    }

    /// The real patches and all patches of level 0 that each of `nd` devices owns by the cuts
    /// `keys` of the level.
    fn level0_by(&self, keys: &[u64], nd: usize) -> (Vec<u64>, Vec<u64>) {
        self.level_by(0, keys, nd)
    }

    /// The real patches and all patches of level `l` that each of `nd` devices owns by the
    /// cuts `keys` of the level.
    fn level_by(&self, l: usize, keys: &[u64], nd: usize) -> (Vec<u64>, Vec<u64>) {
        let finest = self.levels.len() - 1;
        let (mut real, mut listed) = (vec![0u64; nd], vec![0u64; nd]);
        for k in 0..self.list.0.len() {
            if usize::from(self.list.0[k]).min(finest) == l {
                let key = self.ckey(l, self.list.1[k]);
                let d = keys.iter().filter(|&&c| c <= key).count();
                listed[d] += 1;
                if self.list.2[k] == REAL {
                    real[d] += 1;
                }
            }
        }
        (real, listed)
    }

    /// The cuts of level 0 that give device `d` the `x[d]` real patches of the level that follow
    /// those of the devices before it in Morton order: cut `d` is the key of the first real
    /// patch past the devices `0..=d`, key 0 when they own none and the end when they own all.
    fn level0_cuts(&self, x: &[u64]) -> Vec<u64> {
        self.level_cuts(0, x)
    }

    /// [`Outline::level0_cuts`] of level `l`.
    fn level_cuts(&self, l: usize, x: &[u64]) -> Vec<u64> {
        let real = &self.real[l];
        let mut rank = 0u64;
        x[..x.len().saturating_sub(1)]
            .iter()
            .map(|&n| {
                rank += n;
                if rank == 0 { 0 } else { real.get(rank as usize).copied().unwrap_or(u64::MAX) }
            })
            .collect()
    }
}

/// The patches of the levels above 0 in the order of the curve of the finest level (C-D56).
/// The keys of a patch of level `l` end at `(key + 1) << 3 (finest - l)` on that curve, and one
/// cut `k` for every level (`k >> 3 (finest - l)` on level `l`) leaves below it exactly the
/// patches that end at or below `k`. So what a device owns between two cuts is a run of this
/// order: a patch, the patches it covers and those that cover it lie on the same device, except
/// the few a cut goes through.
struct Curve {
    /// The distinct ends, increasing.
    ends: Vec<u64>,
    /// `slots[i]`: the patches (every role) that end at or below `ends[i - 1]`; `slots[0]` is 0.
    slots: Vec<u64>,
    /// `work[i]`: the steps one level-0 step asks of the real patches among them, `2^l` for a
    /// patch of level `l`; `work[0]` is 0.
    work: Vec<u64>,
    /// The finest level of the tree.
    finest: usize,
    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    /// With an own set: whether the rest of the finest level, and the coarser levels with it,
    /// lie on the curve with the top bit (the set first) ([`Outline::curve_of`]).
    rest_top: Option<bool>,
    // ==================== own set of a level: end
}

impl Curve {
    /// The cuts of level `l`, for devices whose runs end at `runs` (the last one's at the end
    /// of the curve): nothing before a run that ends at 0, everything before one that ends at
    /// the end. A level's keys are those of the curve `3 (finest - l)` bits down; with an own
    /// set the finest level's are those of [`multi::OwnSet::cut_key`], and a run that ends in
    /// the set leaves the coarser levels after it (the set first) or before it (C-D96).
    fn cuts(&self, runs: &[usize], l: usize) -> Vec<u64> {
        let n = self.ends.len();
        let shift = 3 * (self.finest - l) as u32;
        runs[..runs.len().saturating_sub(1)]
            .iter()
            .map(|&j| match j {
                0 => 0,
                j if j == n => u64::MAX,
                j => {
                    let end = self.ends[j - 1];
                    match self.rest_top {
                        // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
                        Some(_) if l == self.finest => end,
                        Some(rest_top) if (end & multi::OWN_TOP != 0) != rest_top => {
                            if rest_top { 0 } else { u64::MAX }
                        }
                        Some(_) => (end & !multi::OWN_TOP) >> shift,
                        // ==================== own set of a level: end
                        None => end >> shift,
                    }
                }
            })
            .collect()
    }
}

/// The runs of `curve` the devices take by their pools alone (C-D77), `room[d]` slots on device
/// `d`: where the run of every device ends. From device 0 on each takes the longest run its
/// pool holds and the last device the rest. With `back`, where the last device is the faster
/// end, the devices take from the last one back instead, each the longest end of what is left
/// that its pool holds, when device 0 holds the rest. `None` when the pools do not hold the
/// curve.
fn pool_runs(curve: &Curve, room: &[u64], back: bool) -> Option<Vec<usize>> {
    let nd = room.len();
    let n = curve.ends.len();
    let mut runs = Vec::with_capacity(nd);
    let mut at = 0usize;
    for (d, &held) in room.iter().enumerate() {
        let fits = |j: usize| curve.slots[j] - curve.slots[at] <= held;
        let j = if d + 1 == nd {
            if !fits(n) {
                return None;
            }
            n
        } else {
            // the longest run that fits: `fits` holds up to its end and nowhere after
            let (mut lo, mut hi) = (at, n);
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                if fits(mid) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            lo
        };
        runs.push(j);
        at = j;
    }
    if back {
        let mut from_back = vec![n; nd];
        let mut at = n;
        for d in (1..nd).rev() {
            // the first start `j` whose run to `at` fits the pool: `fits` holds from it on
            let (mut lo, mut hi) = (0usize, at);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if curve.slots[at] - curve.slots[mid] <= room[d] {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            from_back[d - 1] = lo;
            at = lo;
        }
        if curve.slots[at] <= room[0] {
            runs = from_back;
        }
    }
    Some(runs)
}

/// How level 0 is placed ([`rule_p`]).
enum Level0<'a> {
    /// It keeps the cuts it has (the open boundaries keep their patches, C-D36).
    Kept(&'a Cuts),
    /// Each device takes this many of its real patches, in Morton order ([`level0_split`]).
    Given(&'a [u64]),
    /// Split by speed among the slots the finer levels leave.
    Free,
}

/// Where the patches of a tree go.
struct Owners {
    cuts: Cuts,
    /// The patches of the list each device owns by the cuts.
    owned: Vec<u64>,
}

/// `c` of level 0 on level `l`: 3 bits more a level, the end kept.
fn shifted_by(c: u64, l: usize) -> u64 {
    (0..l).fold(c, |c, _| shifted(c))
}

/// Rule P (C-D51 with C-D56): the cuts of the tree `o` on pools of `caps` slots for the patches
/// a device owns. The levels above 0 share one cut for each pair of neighbouring devices
/// ([`Curve`]): along the curve every device takes the run whose work (`2^l` steps for a real
/// patch of level `l`, the time of a level-0 step, `docs/DESIGN.md` 7.3) is its speed's share
/// of the work, none more patches than its pool holds; a device at its pool takes that and the
/// others share the rest. That is the shortest level-0 step `t` for which every device `d` in
/// turn can take `t speed[d]` of work: found by halving. Level 0 is placed as `level0` says
/// and its work counts against the time of its device. `None` when the patches do not fit.
///
/// With `by_pools` (C-D77) the levels above 0 go by the pools alone: the devices take the
/// curve from the end whose device is the faster, each as much as its pool holds, so no cut
/// goes through these levels while they fit one device.
///
/// With [`FineLevels::WallsFirst`] (C-D95) they go by the pools in two groups, each with a cut
/// of its own: first the levels `walls_from..`, those above the flow's (C-D92), which hold the
/// band at the walls and the steps down from it, then the levels of the flow in the slots that
/// are left. So the patches of the flow, however many the regrids make, take no slot of the
/// faster device from those at the walls, which cannot be computed away from their device. A
/// tree without a patch on the levels `walls_from..`, or without such levels, is placed by the
/// pools alone.
fn rule_p(
    o: &Outline,
    caps: &[u64],
    speed: &[f64],
    level0: Level0<'_>,
    fine: FineLevels,
    walls_from: usize,
) -> Result<Option<Owners>, SimError> {
    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    // the cuts order the keys of the tree's own set as its patch list does
    Ok(rule_p_keys(o, caps, speed, level0, fine, walls_from)?.map(|w| Owners {
        cuts: w.cuts.with_own(o.own.clone()),
        owned: w.owned,
    }))
}

// ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
/// The own set of a run (C-D96): with several devices and [`FineLevels::WallsFirst`], the
/// patches of the wall region on ℓ_w, the finest level. They are computed where their wall nodes
/// are (their part of the table does not move), so the cuts of ℓ_w take them apart from the rest
/// of the level: they lie at the end of the curve where the faster device is (`top` when that is
/// the last one) and that device takes them first, whatever level the flow's threshold ends at
/// (C-D92). `speed`: the speeds of the devices at the start; the set keeps its end through the
/// run.
fn own_set(setup: &Setup, config: &Config, speed: &[f64]) -> Result<Option<multi::OwnSet>, SimError> {
    let nd = speed.len();
    let Some(w) = &setup.walls else {
        return Ok(None);
    };
    if nd < 2 || config.devices.fine_levels != FineLevels::WallsFirst {
        return Ok(None);
    }
    let (lw, keys) = w.region_keys();
    if lw == 0 || lw != usize::from(setup.finest) || keys.is_empty() {
        return Ok(None);
    }
    let top = speed[nd - 1] > speed[0];
    Ok(Some(multi::OwnSet::new(lw, top, keys)?))
}
// ==================== own set of a level: end

/// [`rule_p`] before the own set joins its cuts.
fn rule_p_keys(
    o: &Outline,
    caps: &[u64],
    speed: &[f64],
    level0: Level0<'_>,
    fine: FineLevels,
    walls_from: usize,
) -> Result<Option<Owners>, SimError> {
    // ==================== own set of a level: end
    let by_pools = matches!(fine, FineLevels::Pools | FineLevels::WallsFirst);
    let nd = caps.len();
    let listed = o.listed();
    if nd <= 1 {
        let fits = caps.first().is_none_or(|&c| listed <= c);
        return Ok(fits.then(|| Owners {
            cuts: Cuts::single(),
            owned: vec![listed],
        }));
    }
    let nl = o.levels.len();
    let keys0: Option<Vec<u64>> = match level0 {
        Level0::Kept(c) => Some(c.level(0).to_vec()),
        Level0::Given(x) => Some(o.level0_cuts(x)),
        Level0::Free => None,
    };
    // ==================== every level by itself: begin (amr_pool.md 14.56, C-D88)
    if fine == FineLevels::Levels {
        return by_levels(o, caps, speed, keys0);
    }
    // ==================== every level by itself: end
    let (work0, listed0) = match &keys0 {
        Some(k) => o.level0_by(k, nd),
        None => (vec![0; nd], vec![0; nd]),
    };
    let mut room = Vec::with_capacity(nd);
    for d in 0..nd {
        let Some(r) = caps[d].checked_sub(listed0[d]) else {
            return Ok(None);
        };
        room.push(r);
    }
    // ==================== the levels of the walls first: begin (amr_pool.md 14.63, C-D95)
    if fine == FineLevels::WallsFirst && (2..nl).contains(&walls_from) {
        let walls = o.curve_of(walls_from, nl - 1);
        if !walls.ends.is_empty() {
            let flow = o.curve_of(1, walls_from - 1);
            // the faster end of the devices first, as by the pools alone
            let back = speed[nd - 1] > speed[0];
            let mut taken = vec![0u64; nd];
            let mut keys: Vec<Vec<u64>> = vec![Vec::new(); nl];
            for (group, levels) in [(&walls, walls_from..nl), (&flow, 1..walls_from)] {
                let Some(runs) = pool_runs(group, &room, back) else {
                    return Ok(None);
                };
                for d in 0..nd {
                    let slots = group.slots[runs[d]] - group.slots[if d == 0 { 0 } else { runs[d - 1] }];
                    taken[d] += slots;
                    room[d] -= slots;
                }
                for l in levels {
                    keys[l] = group.cuts(&runs, l);
                }
            }
            return level0_and_owners(o, caps, speed, keys0, &taken, keys, false);
        }
    }
    // ==================== the levels of the walls first: end
    let curve = o.curve();
    let n = curve.ends.len();
    let total: f64 = speed.iter().map(|s| s.max(0.0)).sum();
    let s = |d: usize| if total > 0.0 { speed[d].max(0.0) } else { 1.0 };
    // where the run of every device ends when a level-0 step may take `t` seconds
    let take = |t: f64| -> Option<Vec<usize>> {
        let mut at = 0usize;
        let mut ends = Vec::with_capacity(nd);
        for d in 0..nd {
            let budget = if t.is_infinite() { f64::INFINITY } else { (t * s(d) - work0[d] as f64).max(0.0) };
            let fits =
                |j: usize| curve.slots[j] - curve.slots[at] <= room[d] && (curve.work[j] - curve.work[at]) as f64 <= budget;
            let j = if d + 1 == nd {
                if !fits(n) {
                    return None;
                }
                n
            } else if budget <= 0.0 {
                // no time for the levels above 0: not their patches without work either
                at
            } else {
                // the longest run that fits: `fits` holds up to its end and nowhere after
                let (mut lo, mut hi) = (at, n);
                while lo < hi {
                    let mid = lo + (hi - lo).div_ceil(2);
                    if fits(mid) {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                lo
            };
            ends.push(j);
            at = j;
        }
        Some(ends)
    };
    // with all the time: the pools alone
    let Some(mut runs) = take(f64::INFINITY) else {
        return Ok(None);
    };
    let work_all = curve.work[n] as f64;
    let long = (0..nd)
        .filter(|&d| s(d) > 0.0)
        .map(|d| (work_all + work0[d] as f64) / s(d))
        .fold(0.0, f64::max);
    // ==================== fine levels by the pools: begin (amr_pool.md 14.48, C-D77)
    if by_pools {
        // `runs` fills the pools from device 0 on; from the last device back when that end is
        // the faster: the last device takes the longest end of the curve its pool holds
        if let Some(r) = pool_runs(&curve, &room, speed[nd - 1] > speed[0]) {
            runs = r;
        }
    } else
    // ==================== fine levels by the pools: end
    if let Some(r) = take(long) {
        runs = r;
        let (mut lo, mut hi) = (0.0f64, long);
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            match take(mid) {
                Some(r) => {
                    runs = r;
                    hi = mid;
                }
                None => lo = mid,
            }
        }
    }
    let fine: Vec<u64> = (0..nd)
        .map(|d| curve.slots[runs[d]] - curve.slots[if d == 0 { 0 } else { runs[d - 1] }])
        .collect();
    let mut keys: Vec<Vec<u64>> = vec![Vec::new(); nl];
    for (l, level) in keys.iter_mut().enumerate().skip(1) {
        *level = curve.cuts(&runs, l);
    }
    level0_and_owners(o, caps, speed, keys0, &fine, keys, n == 0)
}

/// The end of [`rule_p`], once the levels above 0 are placed: `keys[l]` holds their cuts for
/// `l >= 1` and device `d` takes `fine[d]` slots for them. Level 0 keeps the cuts `keys0`;
/// without them it is split by speed among the slots that remain. With `none`, a tree without
/// a patch above level 0, the cuts of those levels follow level 0. `None` when level 0 does
/// not fit.
fn level0_and_owners(
    o: &Outline,
    caps: &[u64],
    speed: &[f64],
    keys0: Option<Vec<u64>>,
    fine: &[u64],
    mut keys: Vec<Vec<u64>>,
    none: bool,
) -> Result<Option<Owners>, SimError> {
    let nd = caps.len();
    let nl = o.levels.len();
    let l0 = o.levels[0];
    let keys0 = match keys0 {
        Some(k) => k,
        None => {
            let room0: Vec<u64> = (0..nd).map(|d| l0.real_in(caps[d] - fine[d]).min(l0.real)).collect();
            let Some(x0) = place::split_by_speed(l0.real, &room0, speed) else {
                return Ok(None);
            };
            if l0.real == 0 && nl > 1 {
                // no patch of level 0 computes: its patches follow the cut of the levels above
                keys[1].iter().map(|&c| if c == u64::MAX { c } else { c >> 3 }).collect()
            } else {
                o.level0_cuts(&x0)
            }
        }
    };
    if none {
        // no patch above level 0: those the regrids make follow level 0
        for (l, level) in keys.iter_mut().enumerate().skip(1) {
            *level = keys0.iter().map(|&c| shifted_by(c, l)).collect();
        }
    }
    let listed0 = o.level0_by(&keys0, nd).1;
    keys[0] = keys0;
    Ok(Some(Owners {
        cuts: Cuts::new(nd as u32, keys)?,
        owned: (0..nd).map(|d| listed0[d] + fine[d]).collect(),
    }))
}

// ==================== every level by itself: begin (amr_pool.md 14.56, C-D88)
/// Rule P with every level by itself (C-D88): the real patches of a level, in Morton order, are
/// split by the speeds of the devices ([`place::split_by_speed`]), so every substep of the
/// level takes the devices the same time; the patches of one level all ask for the same work.
/// The finest level is placed first and the coarser ones in the slots that remain: where a
/// pool binds, it is the finer level that keeps its shares. `keys0`: the cuts of level 0 when
/// it keeps them or was given them (its patches then take their slots first), else level 0
/// is placed as the other levels, last. A level without real patches takes the cuts of the
/// nearest finer level with some (3 bits less a level), or of the nearest coarser one. The
/// cuts differ from level to level: between them a patch and the patch that covers it lie on
/// different devices. `None` when the patches do not fit.
fn by_levels(
    o: &Outline,
    caps: &[u64],
    speed: &[f64],
    keys0: Option<Vec<u64>>,
) -> Result<Option<Owners>, SimError> {
    let nd = caps.len();
    let nl = o.levels.len();
    let mut room = caps.to_vec();
    let mut owned = vec![0u64; nd];
    let mut keys: Vec<Option<Vec<u64>>> = vec![None; nl];
    // the patches of level `l` by the cuts `k` take their slots; false when a pool is short
    let mut take = |l: usize, k: &[u64], room: &mut [u64]| -> bool {
        let (_, listed) = o.level_by(l, k, nd);
        for d in 0..nd {
            match room[d].checked_sub(listed[d]) {
                Some(r) => room[d] = r,
                None => return false,
            }
            owned[d] += listed[d];
        }
        true
    };
    let first = if let Some(k0) = keys0 {
        if !take(0, &k0, &mut room) {
            return Ok(None);
        }
        keys[0] = Some(k0);
        1
    } else {
        0
    };
    for l in (first..nl).rev() {
        let level = o.levels[l];
        if level.real == 0 {
            continue;
        }
        let holds: Vec<u64> = (0..nd)
            .map(|d| level.real_in(room[d]).min(level.real))
            .collect();
        let Some(x) = place::split_by_speed(level.real, &holds, speed) else {
            return Ok(None);
        };
        let k = o.level_cuts(l, &x);
        if !take(l, &k, &mut room) {
            return Ok(None);
        }
        keys[l] = Some(k);
    }
    // the levels without real patches: from the finer side first, then from the coarser one
    for l in (0..nl.saturating_sub(1)).rev() {
        if keys[l].is_none()
            && let Some(finer) = &keys[l + 1]
        {
            let k: Vec<u64> = finer
                .iter()
                .map(|&c| if c == u64::MAX { c } else { c >> 3 })
                .collect();
            if !take(l, &k, &mut room) {
                return Ok(None);
            }
            keys[l] = Some(k);
        }
    }
    for l in 1..nl {
        if keys[l].is_none()
            && let Some(coarser) = &keys[l - 1]
        {
            let k: Vec<u64> = coarser.iter().map(|&c| shifted(c)).collect();
            if !take(l, &k, &mut room) {
                return Ok(None);
            }
            keys[l] = Some(k);
        }
    }
    let Some(keys) = keys.into_iter().collect::<Option<Vec<_>>>() else {
        // no level has a real patch: device 0 takes the list
        let cuts = Cuts::new(nd as u32, vec![vec![u64::MAX; nd - 1]; nl])?;
        let mut owned = vec![0u64; nd];
        owned[0] = o.listed();
        return Ok((o.listed() <= caps[0]).then_some(Owners { cuts, owned }));
    };
    Ok(Some(Owners {
        cuts: Cuts::new(nd as u32, keys)?,
        owned,
    }))
}
// ==================== every level by itself: end

/// The outline of the tree of `main`, as it is or, with `change`, as the change its marks ask
/// for leaves it, found on `trial` (which becomes that tree; `main` is only read), with the
/// mark of the group pool. `None` when a node pool of fixed size does not hold the tree.
fn outline_on<E: PoolDev>(main: &E, trial: &mut E, tbox: &TreeBox, finest: u8, change: bool) -> Result<Option<(Outline, u64)>, KernelError> {
    trial.copy_nodes_from(main)?;
    let made = (|| {
        if change {
            tree::restructure(trial)?;
        }
        let d = tree::derive_lists(trial, tbox)?;
        let list = patch_list(trial, &d)?;
        Ok((list, d.ranges))
    })();
    match made {
        Ok((list, ranges)) => Ok(Some((Outline::of(list, ranges, finest, trial.own().cloned()), trial.hwm(PoolKind::Groups)?))),
        Err(e) if tree::groups_full(&e).is_some() => Ok(None),
        Err(e) => Err(e),
    }
}

/// The real patches of level 0 each device owns when level 0 keeps its cuts through the run
/// (open boundaries, C-D36), on pools of `caps` slots (C-D51): the slots the finer levels will
/// take are left free first, split by speed as Rule P will split them (what they take now, or
/// the part of the pools the regrids aim at when that is more), and level 0 is split by speed
/// among the slots that remain. `None` when the patches do not fit.
fn level0_split(o: &Outline, caps: &[u64], rule: &Rule) -> Option<Vec<u64>> {
    let l0 = o.levels[0];
    let fine_now: u64 = o.levels[1..].iter().map(|l| l.listed).sum();
    let total = caps.iter().fold(0u64, |a, &c| a.saturating_add(c));
    let goal = rule
        .budget
        .map_or(0, |b| ((rule.target_fraction * b.min(total) as f64) as u64).saturating_sub(l0.listed));
    let fine = fine_now.max(goal).min(total.saturating_sub(l0.listed));
    let room: Vec<u64> = caps.iter().map(|&c| c.min(fine)).collect();
    // ==================== fine levels by the pools: begin (amr_pool.md 14.48, C-D77)
    let f = if (rule.fine_by_pools || rule.fine_walls_first) && caps.len() > 1 {
        // as Rule P will place them: the faster end of the devices first, each to its pool
        let nd = caps.len();
        let back = rule.speed[nd - 1] > rule.speed[0];
        let mut f = vec![0u64; nd];
        let mut left = fine;
        for k in 0..nd {
            let d = if back { nd - 1 - k } else { k };
            f[d] = room[d].min(left);
            left -= f[d];
        }
        if left > 0 {
            return None;
        }
        f
    } else {
        place::split_by_speed(fine, &room, &rule.speed)?
    };
    // ==================== fine levels by the pools: end
    let room0: Vec<u64> = caps
        .iter()
        .zip(&f)
        .map(|(&c, &taken)| l0.real_in(c.saturating_sub(taken)).min(l0.real))
        .collect();
    place::split_by_speed(l0.real, &room0, &rule.speed)
}
// ==================== placement: end

/// The fields of `ex` with every slot of its pool at the free stream `df`, `a_inf`.
fn free_stream_box<E: PoolDev>(ex: &mut E, s: &Setup, storage: Storage, df: &[f64; Q], a_inf: f64) -> Result<E::CompStepFields, SimError> {
    let mut host = CompStepFields::new_aa(ex.capacity(PoolKind::Slots)?);
    let mut bits = [0u64; Q];
    cell::encode(storage, df, &mut bits)?;
    for patch in host.f[0].as_chunks_mut::<{ Q * PATCH_CELLS }>().0 {
        for (row, &b) in patch.as_chunks_mut::<PATCH_CELLS>().0.iter_mut().zip(&bits) {
            row.fill(b);
        }
    }
    host.comp.a.fill(a_inf);
    // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
    // the model at its free stream far from every wall: its step is part of the speed
    if s.sa() {
        if s.sst() {
            host.comp.enable_sst();
        } else {
            host.comp.enable_sa();
        }
        let n = host.comp.nt.len() / PATCH_CELLS;
        stream_rows(&mut host, &s.params[0], n);
    }
    // ==================== turbulence: end
    Ok(ex.upload(&host)?)
}

/// The level-0 cell updates per second of `ex` stepping a periodic box of
/// [`MEASURE_PATCHES`]³ level-0 patches at the free stream `df`, `a_inf` with the case's
/// level-0 parameters and storage, one level (C-D39).
///
/// The speed is that of the fastest window once the windows have stopped getting faster
/// (C-D78): a device that was idle runs below its speed at first (the first window of a GPU
/// gave half of it), and whatever else disturbs a window only makes it slower. Returns the
/// speed, the speed of the first window and the number of windows.
fn speed_of<E: PoolDev>(mut ex: E, s: &Setup, storage: Storage, df: &[f64; Q], a_inf: f64) -> Result<(f64, f64, u32), SimError> {
    let tbox = TreeBox {
        n0: [MEASURE_PATCHES; 3],
        periodic: [true; 3],
    };
    tree::load(&mut ex, &level0_forest(tbox)?)?;
    let d = tree::derive(&mut ex, &tbox)?;
    let mut f = free_stream_box(&mut ex, s, storage, df, a_inf)?;
    let mut ms = CompMultiStep::new(&mut ex, &mut f, &d, &s.params[..1], 0)?;
    ms.step(&mut ex, &mut f)?;
    ms.sync(&mut ex, &mut f)?;
    let cells = d.n_patches() as f64 * PATCH_CELLS as f64;
    // ==================== settled speeds: begin (amr_pool.md 14.48, C-D78)
    let mut window = || -> Result<f64, SimError> {
        let t0 = Instant::now();
        let mut steps = 0u32;
        while steps < 2 || t0.elapsed() < MEASURE_TIME {
            ms.step(&mut ex, &mut f)?;
            ms.sync(&mut ex, &mut f)?;
            steps += 1;
        }
        Ok(f64::from(steps) * cells / t0.elapsed().as_secs_f64())
    };
    let since = Instant::now();
    let first = window()?;
    let (mut best, mut windows, mut settled) = (first, 1u32, 0u32);
    while settled < MEASURE_SETTLED && since.elapsed() < MEASURE_LIMIT {
        let v = window()?;
        windows += 1;
        if v > best * (1.0 + MEASURE_GAIN) {
            settled = 0;
        } else {
            settled += 1;
        }
        best = best.max(v);
    }
    Ok((best, first, windows))
    // ==================== settled speeds: end
}

// ==================== start benchmark: begin (docs/spec/load_queue.md, Q-D10)
/// Chunks the box of [`lane_rates`] has at least: the first of a window finds every set of the
/// buffer idle, the ones after it do not.
const LANE_CHUNKS: f64 = 4.0;
/// [`lane_rates`] shares the patches of its box this many times at most, and stops when the
/// share moved by no more than this part of them.
const LANE_ROUNDS: u32 = 4;
const LANE_STAYS: u64 = 50;

/// What the benchmark of a lane measured in the windows of one length.
#[derive(Clone, Copy, Debug)]
struct LaneRates {
    /// Bytes per second into the buffer and back, at the pace of a buffer whose sets are all at
    /// work.
    ways: [f64; 2],
    /// Seconds a window takes before that, with a full first chunk (Q-D25).
    lead: f64,
    /// Cell updates per second of the home's passes while the buffer works beside it (Q-D25).
    home: f64,
    /// Cells per second the home fills in ghosts while the buffer works, and restricts (Q-D23).
    other: Option<[f64; 2]>,
}

impl LaneRates {
    /// The costs of a buffer of `slots` slots for the rows `rows`.
    fn cost(&self, rows: TransitRows, slots: u64) -> place::TransitCost {
        place::TransitCost {
            up: rows.up_bytes() as f64 / self.ways[0],
            down: rows.down_bytes() as f64 / self.ways[1],
            lead: self.lead,
            slots,
        }
    }
}

/// The mean of the rates of several lanes.
fn mean_rates(all: &[[LaneRates; 2]]) -> [LaneRates; 2] {
    let mean = |f: &dyn Fn(&[LaneRates; 2]) -> f64| all.iter().map(f).sum::<f64>() / all.len().max(1) as f64;
    [0, 1].map(|k| LaneRates {
        ways: [0, 1].map(|w| mean(&|r| r[k].ways[w])),
        lead: mean(&|r| r[k].lead),
        home: mean(&|r| r[k].home),
        other: all
            .iter()
            .all(|r| r[k].other.is_some())
            .then(|| [0, 1].map(|w| mean(&|r| r[k].other.map_or(0.0, |o| o[w])))),
    })
}

/// [`place::HomeCost`] of the rates [`LaneRates::other`].
fn home_cost(other: Option<[f64; 2]>) -> Option<place::HomeCost> {
    other.map(|r| r.map(|v| PATCH_CELLS as f64 / v)).map(|[ghost, child]| place::HomeCost { ghost, child })
}

/// What the plan `p` says of the ends `e` of its windows: its rings, its loads and the home's
/// other work.
fn plan_ends(e: &mut place::TransitHome, p: &lbm_pool::transit::TransitPlan, home: Option<place::HomeCost>) {
    let each = |v: u64| v as f64 / p.moved().max(1) as f64;
    (e.ring, e.loaded, e.back, e.twice) = (p.ring.len() as u64, each(p.loaded()), each(p.back()), each(p.twice()));
    // (the ghosts of a level are filled once for two steps of it)
    e.beside = home.map_or(0.0, |c| {
        let (ghosts, kids) = p.home_work();
        ghosts as f64 * c.ghost * e.steps as f64 / 2.0 + kids as f64 * c.child
    });
}

/// The rates of the lane `lane` and a line for the log: a home `ex` of its own with at least
/// [`LANE_CHUNKS`] chunks of the lane's buffer at the free stream. The patches are a refined
/// cube, stepped in the windows of the finest level, or with `one` a box of level 0 alone,
/// stepped in those of the other levels, one step each (Q-D7). `speeds`: the cell updates per
/// second of the home and of the devices of the buffers, each by itself.
///
/// First every patch is computed in the buffer in every window. The rate of a way is the bytes
/// over that way's part of the time of the chunks: rows packed and sent, and on the way back the
/// passes waited for and the rows put into their places, so that the two ways together are the
/// whole time after the first chunk. On the refined cube also what a home in host memory does in
/// a window beside its passes (Q-D23): ghosts filled while the buffer works, and fine cells
/// restricted. Then the patches are shared by these values and both are at work, as in the
/// windows of the run: they use the same host memory, so each is slower than by itself. What
/// they reach there counts, and the share is worked out again from it until it stays
/// ([`LANE_ROUNDS`] times at most, Q-D25).
///
/// The fastest window counts, once the windows stop getting faster (as for the speeds, C-D78).
#[allow(clippy::too_many_arguments)]
fn lane_rates<E: PoolDev + Send>(
    mut ex: E,
    lane: &mut Lane,
    s: &Setup,
    storage: Storage,
    df: &[f64; Q],
    a_inf: f64,
    one: bool,
    speeds: (f64, &[f64]),
) -> Result<(LaneRates, String), SimError>
where
    E::CompStepFields: Send,
{
    let slots = lane.capacity();
    let patches = LANE_CHUNKS * (lane.execs.len() as u64 * slots) as f64 / place::transit_loaded(slots);
    // the box and the patches that may move
    let (forest, n) = if one {
        let side = patches.cbrt().ceil().max(3.0) as u32;
        let forest = level0_forest(TreeBox {
            n0: [side; 3],
            periodic: [true; 3],
        })?;
        (forest, u64::from(side).pow(3))
    } else {
        // the refined cube and a layer of level-0 patches around it
        let side = (patches / 8.0).cbrt().ceil().max(2.0) as u32;
        let tbox = TreeBox {
            n0: [side + 2; 3],
            periodic: [true; 3],
        };
        let mut leaves = [Vec::new(), Vec::new()];
        for z in 0..side + 2 {
            for y in 0..side + 2 {
                for x in 0..side + 2 {
                    let at = [x, y, z];
                    if at.iter().all(|&v| (1..=side).contains(&v)) {
                        leaves[1].extend((0..8u32).map(|c| tree::morton_encode([0, 1, 2].map(|a| 2 * at[a] + (c >> a & 1)))));
                    } else {
                        leaves[0].push(tree::morton_encode(at));
                    }
                }
            }
        }
        leaves.iter_mut().for_each(|v| v.sort_unstable());
        (Forest::from_leaves(tbox, &leaves, &[])?, 8 * u64::from(side).pow(3))
    };
    tree::load(&mut ex, &forest)?;
    let d = tree::derive(&mut ex, &forest.tbox)?;
    let nl = d.n_levels();
    let mut f = free_stream_box(&mut ex, s, storage, df, a_inf)?;
    let ms = CompMultiStep::new(&mut ex, &mut f, &d, &s.params[..nl], nl as u8 - 1)?;
    let mut dev = CompDevice { ex, f, ms, hook: comp_devices::NoHook };
    dev.ms.set_reflux(Reflux::MassMomentum);
    let mut devs: [&mut dyn CompStepDevice; 1] = [&mut dev];
    let links = comp_devices::links(&mut devs)?;
    comp_devices::restrict_all(&mut devs, &links)?;
    let home = std::mem::replace(&mut lane.home, 0);
    let out = lane_rates_of(&mut devs, &links, lane, nl, n, speeds);
    lane.release();
    lane.home = home;
    out
}

/// The fastest window of a lane.
struct LaneWindow {
    /// Seconds to the end of both ends of it.
    time: f64,
    /// The home's: to the end of its passes, and the ghosts filled while the buffer works.
    open: f64,
    ghosts: f64,
    ways: [f64; 2],
    lead: f64,
}

/// The windows of the finest level of `devs[0]` with the lane's plan, until they stop getting
/// faster: the fastest, and what the first took and how many there were.
fn lane_windows(devs: &mut [&mut dyn CompStepDevice; 1], links: &comp_devices::CompLinks, lane: &mut Lane) -> Result<(LaneWindow, f64, u32), SimError> {
    let level = lane.plans().len() - 1;
    let two = lane.plan().steps == 2;
    let mut window = || -> Result<LaneWindow, SimError> {
        // the times the steps keep are those of this box: none are left for the run
        comp_devices::take_times();
        // level 0 alone: a step at each parity
        for _ in 0..if two { 1 } else { 2 } {
            comp_devices::step_transit(devs, links, std::slice::from_mut(lane))?;
        }
        let t = comp_devices::take_times().transit;
        let at = t.levels.get(level).copied().unwrap_or_default();
        let count = at.windows.max(1) as f64;
        // (a buffer takes part in a window for `wall / windows` seconds)
        let each = t.windows.max(1) as f64;
        // the chunks after the first come at the pace of a buffer whose sets are all at work
        let lead = if t.moved > t.first_moved {
            (t.first - t.first_moved as f64 * (t.wall - t.first) / (t.moved - t.first_moved) as f64).max(0.0)
        } else {
            0.0
        };
        // two threads may share the work of the two ways (load_queue.md Q-D16): each way gets
        // its part of the time the chunks took together
        let all = t.fill + t.load + t.compute + t.back;
        let ways = [t.fill + t.load, t.compute + t.back].map(|w| w / all * (t.wall - lead));
        Ok(LaneWindow {
            time: (at.open / count).max(t.wall / each),
            open: at.open / count,
            ghosts: t.ghosts / count,
            ways: [t.bytes_up as f64 / ways[0], t.bytes_down as f64 / ways[1]],
            lead: lead / each,
        })
    };
    let since = Instant::now();
    let mut best = window()?;
    let (first, mut windows, mut settled) = (best.time, 1u32, 0u32);
    while settled < MEASURE_SETTLED && since.elapsed() < MEASURE_LIMIT {
        let w = window()?;
        windows += 1;
        settled = if w.time < best.time / (1.0 + MEASURE_GAIN) { 0 } else { settled + 1 };
        if w.time < best.time {
            best = w;
        }
    }
    Ok((best, first, windows))
}

/// [`lane_rates`] on its box: `devs[0]` with `nl` levels and `n` patches of the finest one.
fn lane_rates_of(
    devs: &mut [&mut dyn CompStepDevice; 1],
    links: &comp_devices::CompLinks,
    lane: &mut Lane,
    nl: usize,
    n: u64,
    speeds: (f64, &[f64]),
) -> Result<(LaneRates, String), SimError> {
    // the buffers' devices have no patches of their own here
    let own: Vec<(u64, f64)> = speeds.1.iter().map(|&s| (0, s)).collect();
    let rows = lane.rows();
    let mut most = vec![0; nl];
    most[nl - 1] = u64::MAX;
    comp_devices::plan_lane_levels(devs, links, lane, &most, 0)?;
    let (moved, loaded, chunks, steps) = (lane.plan().moved(), lane.plan().loaded(), lane.plan().chunks.len(), lane.plan().steps);
    if moved == 0 {
        return Err(SimError::Invalid("the benchmark of the transit buffer moves no patch".into()));
    }
    let (ghosts, kids) = lane.plan().home_work();
    let kids = kids + lane.plan().covers.len() as u64;
    let (w, first, windows) = lane_windows(devs, links, lane)?;
    let mut rates = LaneRates {
        ways: w.ways,
        lead: w.lead,
        home: speeds.0,
        other: None,
    };
    let us = |s: f64| s / moved as f64 * 1e6;
    let mut line = format!(
        "transit buffer on a box of {moved} moved patches, windows of {} ({loaded} loaded, {chunks} chunks; docs/spec/load_queue.md Q-D10): {:.2} GB/s into it, {:.2} GB/s back with its passes, {:.2} us a moved patch (the fastest of {windows} measurements; the first took {:.2} us a patch)",
        if steps == 1 { "one step" } else { "two steps" },
        w.ways[0] * 1e-9,
        w.ways[1] * 1e-9,
        us(w.time),
        us(first)
    );
    // the home's other work: the whole restriction of the box, by itself
    if ghosts > 0 && kids > 0 && w.ghosts > 0.0 {
        let mut restrict = f64::INFINITY;
        for _ in 0..=MEASURE_SETTLED {
            let t0 = Instant::now();
            comp_devices::restrict_all(devs, links)?;
            restrict = restrict.min(t0.elapsed().as_secs_f64());
        }
        let cells = |n: u64, s: f64| (n * PATCH_CELLS as u64) as f64 / s;
        let [g, r] = [cells(ghosts, w.ghosts), cells(kids, restrict)];
        rates.other = Some([g, r]);
        line += &format!(
            "; the home beside it (Q-D23): {:.2} M ghost cells/s filled ({ghosts} patches), {:.2} M cells/s restricted ({kids} patches)",
            g * 1e-6,
            r * 1e-6
        );
    }
    // both at work (Q-D25)
    let other = home_cost(rates.other);
    let mut x = moved;
    for round in 1..=LANE_ROUNDS {
        let mut e = place::TransitHome {
            steps,
            n_home: n,
            s_home: rates.home,
            ring: 0,
            loaded: 1.0,
            back: 0.0,
            twice: 0.0,
            cost: Some(rates.cost(rows, lane.capacity())),
            beside: 0.0,
        };
        plan_ends(&mut e, lane.plan(), other);
        let share = place::transit_shares(&[e], &own)[0];
        if share == 0 || share >= n || (round > 1 && share.abs_diff(x) <= n / LANE_STAYS) {
            break;
        }
        x = share;
        most[nl - 1] = x;
        comp_devices::plan_lane_levels(devs, links, lane, &most, 0)?;
        let at = lane.plan().moved();
        if at == 0 {
            break;
        }
        let (w, _, _) = lane_windows(devs, links, lane)?;
        plan_ends(&mut e, lane.plan(), other);
        let passes = w.open - e.beside;
        if passes <= 0.0 {
            break;
        }
        rates.home = ((n - at + e.ring) * (steps * PATCH_CELLS) as u64) as f64 / passes;
        (rates.ways, rates.lead) = (w.ways, w.lead);
        line += &format!(
            "; {at} moved and {} at home (Q-D25): {:.2} GB/s into the buffer, {:.2} GB/s back, {:.0} ms before its pace, the home {:.2} M cell updates/s, {:.0} ms for both ends ({:.0} ms the home's)",
            n - at,
            w.ways[0] * 1e-9,
            w.ways[1] * 1e-9,
            w.lead * 1e3,
            rates.home * 1e-6,
            w.time * 1e3,
            w.open * 1e3
        );
    }
    Ok((rates, line))
}
// ==================== start benchmark: end

// ==================== the pools of a run: begin (amr_pool.md 14.39, C-D49 to C-D53)
/// A device before its step: the tree of the run, the trial tree and, once the tree is
/// derived, the fields.
struct Raw<E: PoolDev> {
    ex: E,
    trial: E,
    f: Option<E::CompStepFields>,
}

enum RawDev {
    Cpu(Raw<CpuTree>),
    Gpu(Raw<GpuTree>),
}

/// `$body` with `$r` the trees of whichever device `$dev` is.
macro_rules! on_raw {
    ($dev:expr, $r:ident => $body:expr) => {
        match $dev {
            RawDev::Cpu($r) => $body,
            RawDev::Gpu($r) => $body,
        }
    };
}

fn raw_of<E: PoolDev>(mut ex: E, threads: usize, forest: &Forest, own: &Option<multi::OwnSet>) -> Result<Raw<E>, SimError> {
    tree::load(&mut ex, forest)?;
    let mut trial = ex.trial(threads)?;
    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    ex.set_own(own.clone())?;
    trial.set_own(own.clone())?;
    // ==================== own set of a level: end
    Ok(Raw { ex, trial, f: None })
}

/// The trees of the devices `kinds` loaded with `forest`, each with its trial tree and the own
/// set `own` (C-D96), and the outline of the tree with the nodes it has once its ghost groups
/// are made. The forest ends here: the host holds no copy of the tree while the pools are made.
fn load_devs(
    setup: &Setup,
    threads: usize,
    kinds: &[PoolDevice],
    forest: Forest,
    own: Option<multi::OwnSet>,
) -> Result<(Vec<RawDev>, Outline, u64), SimError> {
    let mut raws = Vec::with_capacity(kinds.len());
    for &kind in kinds {
        raws.push(match kind {
            PoolDevice::Gpu(index) => RawDev::Gpu(raw_of(GpuTree::new(index, 1, 1)?, threads, &forest, &own)?),
            PoolDevice::Cpu | PoolDevice::CpuNode(_) => RawDev::Cpu(raw_of(kind.cpu_tree(threads)?, threads, &forest, &own)?),
        });
    }
    drop(forest);
    let Some(first) = raws.first_mut() else {
        return Err(SimError::Invalid("the pool has no devices".into()));
    };
    let (o, groups) = on_raw!(first, r => outline_on(&r.ex, &mut r.trial, &setup.tbox, setup.finest, false))?
        .ok_or_else(|| SimError::Invalid("the first grid does not fit a new tree".into()))?;
    Ok((raws, o, groups * tree::CHILDREN))
}

/// The memory free on each GPU of `kinds` now (`None` for the other devices).
fn gpu_free(kinds: &[PoolDevice]) -> Result<Vec<Option<u64>>, SimError> {
    kinds
        .iter()
        .map(|&k| match k {
            PoolDevice::Gpu(index) => Ok(Some(lbm_kernels::gpu::gpu_info(index)?.free_bytes as u64)),
            PoolDevice::Cpu | PoolDevice::CpuNode(_) => Ok(None),
        })
        .collect()
}

/// The bytes each device may take for its pool and the growth of its trees (C-D49), asked
/// when the trees are loaded: a GPU what is free on it, at most `devices.balance.gpu_memory_gb`
/// less what the run took since `free0`; the host `devices.balance.host_memory_gb` less what
/// the process holds, or the physical memory free now, shared evenly by the devices in host
/// memory. The system counts what the process takes on a device with memory of its own
/// against the commit of the process as well (measured, `amr_pool.md` 14.39.4), so all
/// devices together take no more than the commit the system has left. `wall_bytes` (the bytes
/// the bodies' table took on the host) are left free for every device in host memory for its
/// part of the walls and once more on the host for the pieces a regrid cuts the parts from;
/// `wall_own` (the bytes of the wall level of the whole table, C-D79) on every device with
/// memory of its own; then the reserve ([`place::reserve`]). Returns the bytes of every
/// device and the reserve left for a device in host memory (0 without one).
fn rooms(
    config: &Config,
    kinds: &[PoolDevice],
    threads: usize,
    free0: &[Option<u64>],
    wall_bytes: u64,
    wall_own: u64,
    notes: &mut Vec<String>,
) -> Result<(Vec<u64>, u64), SimError> {
    let gib = (1u64 << 30) as f64;
    let balance = &config.devices.balance;
    let host = place::host_memory();
    // the devices with memory of their own: what each may still take of it
    let mut own: Vec<Option<u64>> = Vec::with_capacity(kinds.len());
    for (d, &kind) in kinds.iter().enumerate() {
        own.push(match kind {
            PoolDevice::Gpu(index) => {
                let free = lbm_kernels::gpu::gpu_info(index)?.free_bytes as u64;
                Some(match balance.gpu_memory_gb {
                    Some(gb) => {
                        let used = free0.get(d).copied().flatten().unwrap_or(free).saturating_sub(free);
                        free.min(((gb * gib) as u64).saturating_sub(used))
                    }
                    None => free,
                })
            }
            PoolDevice::Cpu | PoolDevice::CpuNode(_) => None,
        });
    }
    let mut mirrored = own.iter().flatten().fold(0u64, |a, &r| a.saturating_add(r));
    if let Some(m) = host
        && mirrored > m.commit_free
    {
        let part = m.commit_free as f64 / mirrored as f64;
        for r in own.iter_mut().flatten() {
            *r = (*r as f64 * part) as u64;
        }
        notes.push(format!(
            "memory (amr_pool.md 14.39, C-D49): the system has {:.2} GiB of commit left and counts the memory of every device against it; the devices with memory of their own take that much and not the {:.2} GiB free on them (a larger page file lifts this)",
            m.commit_free as f64 / gib,
            mirrored as f64 / gib
        ));
        mirrored = own.iter().flatten().fold(0u64, |a, &r| a.saturating_add(r));
    }
    let n_host = own.iter().filter(|r| r.is_none()).count() as u64;
    let mut host_each = 0u64;
    if n_host > 0 {
        let by_limit = match (balance.host_memory_gb, host) {
            (Some(gb), Some(m)) => ((gb * gib) as u64).saturating_sub(m.committed),
            (Some(gb), None) => (gb * gib) as u64,
            (None, Some(m)) => m.available,
            (None, None) => {
                return Err(SimError::Invalid(
                    "the memory of the host is not known on this system: set devices.balance.host_memory_gb".into(),
                ));
            }
        };
        let room = match host {
            Some(m) => {
                let by_commit = m.commit_free.saturating_sub(mirrored);
                if by_commit < by_limit {
                    notes.push(format!(
                        "memory of the host (amr_pool.md 14.39, C-D49): the system has {:.2} GiB of commit left and counts the {:.2} GiB the other devices may take against it as well; that leaves {:.2} GiB for the devices in host memory, less than the {:.2} GiB of their limit (a larger page file lifts this)",
                        m.commit_free as f64 / gib,
                        mirrored as f64 / gib,
                        by_commit as f64 / gib,
                        by_limit as f64 / gib
                    ));
                }
                by_limit.min(by_commit)
            }
            None => by_limit,
        };
        host_each = room.saturating_sub(wall_bytes.saturating_mul(n_host + 1)) / n_host;
    }
    let mut out = Vec::with_capacity(kinds.len());
    for (d, &kind) in kinds.iter().enumerate() {
        // ==================== wall level bytes (amr_pool.md 14.49, C-D79): a device with
        // memory of its own leaves the bytes of its wall level, a device in host memory had
        // the host's count taken from `host_each`
        let walls_here = if own[d].is_some() { wall_own } else { wall_bytes };
        let room = match own[d] {
            Some(r) => r.saturating_sub(wall_own),
            None => host_each,
        };
        let left = room.saturating_sub(place::reserve(room));
        notes.push(format!(
            "memory of {} (amr_pool.md 14.39, C-D49): {:.2} GiB for its pool and trees ({:.2} GiB free of its limit{}, {:.2} GiB of them kept in reserve)",
            kind.name(threads),
            left as f64 / gib,
            room as f64 / gib,
            if walls_here > 0 {
                format!(" after {:.2} GiB left for the walls", walls_here as f64 / gib)
            } else {
                String::new()
            },
            (room - left) as f64 / gib
        ));
        out.push(left);
    }
    Ok((out, if n_host > 0 { place::reserve(host_each) } else { 0 }))
}

/// Makes the pools of fixed size whole and holds the trees at their size (C-D49, C-D52): the
/// data slots of both trees of a device with a fixed pool, the node groups of every tree when
/// the trees are sized.
fn size_trees(raws: &mut [RawDev], rule: &Rule) -> Result<(), SimError> {
    for (d, raw) in raws.iter_mut().enumerate() {
        on_raw!(raw, r => {
            for ex in [&mut r.ex, &mut r.trial] {
                if let Some(n) = rule.nodes {
                    ex.grow(PoolKind::Groups, n.div_ceil(tree::CHILDREN))?;
                    ex.fix_groups(true);
                }
                if rule.fixed[d] {
                    ex.grow(PoolKind::Slots, rule.caps[d])?;
                    ex.fix_slots(true);
                }
            }
        });
    }
    Ok(())
}

/// The cuts of the first grid (C-D51): Rule P on the pools and speeds of `rule`, level 0 split
/// once for the whole run with open boundaries ([`level0_split`]). Every device whose pool the
/// whole list could overfill rehearses its first derive on its trial tree; one that is above
/// its pool leaves the slots it held beyond those of its own patches free in the next round
/// (C-D52).
fn first_cuts(setup: &Setup, raws: &mut [RawDev], o: &Outline, rule: &Rule) -> Result<Cuts, SimError> {
    let nd = raws.len();
    let tbox = setup.tbox;
    let listed = o.listed();
    let open = nd > 1 && setup.has_open();
    let mut over = vec![0u64; nd];
    let mut rounds: Vec<String> = Vec::new();
    for round in 0..PLACE_ROUNDS {
        let caps = rule.caps_less(&over);
        let x0 = if open {
            let Some(x0) = level0_split(o, &caps, rule) else {
                rounds.push(format!("round {round}: level 0 does not fit pools of {caps:?} slots"));
                break;
            };
            Some(x0)
        } else {
            None
        };
        let level0 = x0.as_deref().map_or(Level0::Free, Level0::Given);
        let Some(sp) = rule_p(o, &caps, &rule.speed, level0, rule.fine(), rule.walls_from)? else {
            rounds.push(format!("round {round}: the patches do not fit pools of {caps:?} slots"));
            break;
        };
        let cuts = sp.cuts;
        let mut fit = true;
        for (d, raw) in raws.iter_mut().enumerate() {
            let cap = rule.caps[d];
            if listed <= cap {
                continue;
            }
            let at = if nd > 1 { Placement::new(d as u32, cuts.clone())? } else { Placement::single() };
            let r = on_raw!(raw, r => multi::rehearse_first(&mut r.ex, &mut r.trial, &tbox, at))?;
            if r.peak > cap {
                fit = false;
                rounds.push(format!("round {round}: device {d} owns {} patches and holds {} in its pool of {cap}", sp.owned[d], r.peak));
                // the slots it held beyond its own patches stay free in the next round. A
                // round that is above the pool all the same gave up as many patches as it was
                // above it, and they came back as copies (they lie next to the patches it
                // kept): it gives up four times more with every round, a clump whose inside
                // is no copy (14.39.4)
                let copies = r.peak.saturating_sub(sp.owned[d]);
                over[d] = over[d].max(copies) + if round == 0 { 0 } else { (r.peak - cap) << (2 * round) };
            }
        }
        if fit {
            return Ok(cuts);
        }
    }
    Err(SimError::Invalid(format!(
        "the first grid of {listed} patches does not fit the pools of the devices ({} data slots) (amr_pool.md 14.39, C-D49): lower amr.max_level, or give the devices more memory (devices.balance.gpu_memory_gb, devices.balance.host_memory_gb) ({})",
        rule.caps.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(" + "),
        rounds.join("; ")
    )))
}

/// Every device at its place among `cuts`: its tree derived (every device the same patch
/// list, which is that of the outline `o`), its fields at the slots of its pool (zeros, every
/// cell fluid, E none). Returns the derived lists and where the patches live.
fn derive_devs(setup: &Setup, raws: &mut [RawDev], cuts: &Cuts, o: Outline) -> Result<(Derived, Layout), SimError> {
    let nd = raws.len();
    let mut first: Option<Derived> = None;
    let mut slot = Vec::with_capacity(nd);
    for (d, raw) in raws.iter_mut().enumerate() {
        let der = on_raw!(raw, r => {
            let at = if nd > 1 { Placement::new(d as u32, cuts.clone())? } else { Placement::single() };
            r.ex.set_placement(at)?;
            let der = tree::derive(&mut r.ex, &setup.tbox).map_err(|e| match tree::pool_full(&e) {
                Some(short) => SimError::Invalid(format!(
                    "device {d}: the first grid needs {short} data slots more than its pool holds (amr_pool.md 14.39, C-D49)"
                )),
                None => e.into(),
            })?;
            let cap = r.ex.capacity(PoolKind::Slots)?;
            r.f = Some(r.ex.fields(cap, setup.sa(), setup.sst())?);
            slot.push(r.ex.get_list(List::PatchSlots, 0, der.n_patches())?);
            der
        });
        match &first {
            None => first = Some(der),
            Some(a) if *a != der => {
                return Err(SimError::Invalid(format!("device {d} derived another patch list than device 0 from one forest")));
            }
            Some(_) => {}
        }
    }
    let der = first.ok_or_else(|| SimError::Invalid("the pool has no devices".into()))?;
    if der.ranges != o.ranges {
        return Err(SimError::Invalid("the devices derived another patch list than the trial tree of device 0".into()));
    }
    let layout = Layout::new(o.list, cuts, slot)?;
    Ok((der, layout))
}

// ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
/// Whether `rows` name a field of the Spalart-Allmaras model.
fn sa_rows(rows: &[CompRows]) -> bool {
    rows.iter().any(|r| matches!(r, CompRows::Nt | CompRows::Dist))
}

/// Whether `rows` name a field of the k-omega SST model.
fn sst_rows(rows: &[CompRows]) -> bool {
    rows.iter().any(|r| matches!(r, CompRows::Sst | CompRows::Mt))
}

/// The free stream of the model of `p0` (the parameters of level 0) in the first `n` slots of
/// `host`, which has the model's fields: `nu~`, or `k` and `omega` with no `S F2`
/// (turbulence.md 14.6).
fn stream_rows(host: &mut CompStepFields, p0: &CompParams, n: usize) {
    let (nt, omega) = model_stream(p0);
    host.comp.nt[..n * PATCH_CELLS].fill(nt);
    if let Some(omega) = omega {
        for rows in host.comp.sst[..2 * n * PATCH_CELLS].as_chunks_mut::<{ 2 * PATCH_CELLS }>().0 {
            rows[comp::SST_OMEGA * PATCH_CELLS..][..PATCH_CELLS].fill(omega);
            rows[comp::SST_SF * PATCH_CELLS..][..PATCH_CELLS].fill(0.0);
        }
    }
}

/// Writes packed rows to slots of a device: `(device, slots, packed)`.
type PutRows<'a> = dyn FnMut(usize, &[u64], &[u8]) -> Result<(), SimError> + 'a;

/// The wall distance of the Spalart-Allmaras model in every patch every device holds
/// ([`WallPlan::cell_distances`]), a piece of [`PIECE_PATCHES`] at a time: `put(d, slots,
/// packed)` writes the packed rows `[CompRows::Dist]` of the slots `slots` on device `d`. The
/// data move of a regrid does not carry the distance (it is the caller's, as the cell flags),
/// and a slot may have held another patch before: every patch gets it at the start and after a
/// restore, and after a regrid every patch a device holds in another slot than in the layout
/// `since` of before the regrid, or did not hold then (C-D97: the distance is a function of the
/// patch alone and only this function, the moves of a patch between devices and the load
/// movement write its rows, so a patch that stays in its slot keeps it). Without bodies nothing
/// is written: the fields keep the far distance they were made with. Returns the patches
/// written.
fn wall_distances(walls: Option<&WallPlan>, layout: &Layout, since: Option<&Layout>, put: &mut PutRows<'_>) -> Result<u64, SimError> {
    let Some(w) = walls else {
        return Ok(0);
    };
    // ==================== kept wall distances: begin (amr_pool.md 14.65, C-D97)
    let before = since.and_then(|old| places_before(old, layout).map(|at| (old, at)));
    // whether device `d` gets the distance of patch `k`: it holds the patch, and held it in
    // another slot or not at all before
    let fresh = |d: usize, k: usize| {
        let s = layout.slot[d][k];
        s != u64::MAX && before.as_ref().is_none_or(|(old, at)| at[k] == usize::MAX || old.slot[d][at[k]] != s)
    };
    let devices = layout.slot.len();
    let at: Vec<usize> = (0..layout.len()).filter(|&k| (0..devices).any(|d| fresh(d, k))).collect();
    // ==================== kept wall distances: end
    let mut dist = vec![0f32; at.len().min(PIECE_PATCHES) * PATCH_CELLS];
    for piece in at.chunks(PIECE_PATCHES) {
        let patches: Vec<(u8, [u32; 3])> = piece.iter().map(|&k| (layout.level[k], Geo::coords(layout.level[k], layout.key[k]))).collect();
        let dist = &mut dist[..piece.len() * PATCH_CELLS];
        w.cell_distances(&patches, dist);
        for (d, slot) in layout.slot.iter().enumerate() {
            let mut slots = Vec::new();
            let mut packed: Vec<f32> = Vec::new();
            for (j, &k) in piece.iter().enumerate() {
                if fresh(d, k) {
                    slots.push(slot[k]);
                    packed.extend_from_slice(&dist[j * PATCH_CELLS..(j + 1) * PATCH_CELLS]);
                }
            }
            if !slots.is_empty() {
                put(d, &slots, bytemuck::cast_slice(&packed))?;
            }
        }
    }
    Ok(at.len() as u64)
}

// ==================== kept wall distances: begin (amr_pool.md 14.65, C-D97)
/// For every patch of `new` its place in the list of `old` by level and key (`usize::MAX`: `old`
/// has no such patch). `None` when the two are of different devices or `old` lists a patch
/// twice: then nothing is taken as known of what the slots hold.
fn places_before(old: &Layout, new: &Layout) -> Option<Vec<usize>> {
    use rayon::prelude::*;
    if old.slot.len() != new.slot.len() {
        return None;
    }
    let name = |l: &Layout, i: usize| (l.level[i], l.key[i]);
    let mut order: Vec<usize> = (0..old.len()).collect();
    order.par_sort_unstable_by_key(|&i| name(old, i));
    if order.windows(2).any(|w| name(old, w[0]) == name(old, w[1])) {
        return None;
    }
    Some(
        (0..new.len())
            .into_par_iter()
            .map(|k| order.binary_search_by_key(&name(new, k), |&i| name(old, i)).map_or(usize::MAX, |j| order[j]))
            .collect(),
    )
}
// ==================== kept wall distances: end

/// [`wall_distances`] of every patch on devices that have their fields and no step yet.
fn raw_distances(setup: &Setup, raws: &mut [RawDev], layout: &Layout) -> Result<(), SimError> {
    wall_distances(setup.walls.as_ref(), layout, None, &mut |d, slots, packed| {
        on_raw!(&mut raws[d], r => {
            let Raw { ex, f, .. } = r;
            let Some(f) = f.as_mut() else {
                return Err(SimError::Invalid(format!("device {d} has no fields yet")));
            };
            ex.comp_scatter(f, &[CompRows::Dist], slots, packed)?;
        });
        Ok(())
    })
    .map(|_| ())
}

/// The model of `p0` (the parameters of level 0) at its free stream in every patch of the list
/// on every device that holds it ([`stream_rows`]).
fn fill_far(raws: &mut [RawDev], layout: &Layout, p0: &CompParams) -> Result<(), SimError> {
    let all: Vec<usize> = (0..layout.len()).collect();
    let rows: &[CompRows] = if comp::is_sst(p0.sa) { &[CompRows::Nt, CompRows::Sst] } else { &[CompRows::Nt] };
    fill_pieces(raws, layout, &all, rows, &mut |piece, host| {
        stream_rows(host, p0, piece.len());
        Ok(())
    })
}
// ==================== turbulence: end

/// Writes the rows `rows` of the patches `at` (list positions) on every device that holds
/// them, a piece of [`PIECE_PATCHES`] at a time (C-D53: no host copy of the fields):
/// `make(piece, host)` puts the rows of patch `piece[j]` into slot `j` of `host`.
fn fill_pieces(
    raws: &mut [RawDev],
    layout: &Layout,
    at: &[usize],
    rows: &[CompRows],
    make: &mut dyn FnMut(&[usize], &mut CompStepFields) -> Result<(), SimError>,
) -> Result<(), SimError> {
    let mut host = CompStepFields::new_aa(at.len().min(PIECE_PATCHES) as u64);
    if sa_rows(rows) {
        host.comp.enable_sa();
    }
    if sst_rows(rows) {
        host.comp.enable_sst();
    }
    for piece in at.chunks(PIECE_PATCHES) {
        make(piece, &mut host)?;
        for (d, raw) in raws.iter_mut().enumerate() {
            let (mut from, mut to) = (Vec::new(), Vec::new());
            for (j, &k) in piece.iter().enumerate() {
                let s = layout.slot[d][k];
                if s != u64::MAX {
                    from.push(j as u64);
                    to.push(s);
                }
            }
            if from.is_empty() {
                continue;
            }
            let packed = host.take_rows(rows, &from)?;
            on_raw!(raw, r => {
                let Raw { ex, f, .. } = r;
                let Some(f) = f.as_mut() else {
                    return Err(SimError::Invalid(format!("device {d} has no fields yet")));
                };
                ex.comp_scatter(f, rows, &to, &packed)?;
            });
        }
    }
    Ok(())
}

/// A device's pool from its filled fields: the cells inside the bodies masked, the open
/// boundaries, the step; with `parities` (a checkpoint) the levels take them.
fn started<E: PoolDev>(raw: Raw<E>, d: &Derived, s: &Setup, parities: Option<&[u8]>) -> Result<Pool<E>, SimError> {
    let Raw { mut ex, trial, f } = raw;
    let mut f = f.ok_or_else(|| SimError::Invalid("a device without fields".into()))?;
    // ==================== wall band: begin (amr_pool.md 14.36, C-D46)
    // the cells inside the bodies beyond the band masked before the step checks its patches:
    // the real patches beside the holes are all masked (C1)
    if let Some(w) = &s.walls {
        let (bits, cells) = w.interior_mask(&mut ex, d)?;
        ex.comp_mask_or(&mut f, &bits, &cells)?;
    }
    // ==================== wall band: end
    let open = if s.has_open() {
        Some(PoolOpen::new(&mut ex, &mut f, &s.tbox, d, &s.faces, &s.absorbing, &s.matched, &s.open_params)?)
    } else {
        None
    };
    let mut ms = CompMultiStep::new(&mut ex, &mut f, d, &s.params, s.finest)?;
    ms.set_reflux(Reflux::MassMomentum);
    if let Some(p) = parities {
        ms.restore_parities(p)?;
    }
    Ok(Pool {
        dev: CompDevice {
            ex,
            f,
            ms,
            hook: (open, None),
        },
        trial,
    })
}

/// The devices from their filled fields (C-D38): every device's open boundaries and step, the
/// lists between the devices, the covered patches from their children (not with `parities`, a
/// checkpoint: the levels take them and the covered patches stay as they were written), and
/// the walls at the free stream.
fn start_devs(setup: &Setup, raws: Vec<RawDev>, d: &Derived, parities: Option<&[u8]>) -> Result<(Vec<Dev>, CompLinks), SimError> {
    let mut devs = Vec::with_capacity(raws.len());
    for raw in raws {
        devs.push(match raw {
            RawDev::Cpu(r) => Dev::Cpu(started(r, d, setup, parities)?),
            RawDev::Gpu(r) => Dev::Gpu(started(r, d, setup, parities)?),
        });
    }
    let links = comp_devices::links(&mut dyns(&mut devs))?;
    if parities.is_none() {
        comp_devices::restrict_all(&mut dyns(&mut devs), &links)?;
    }
    // ==================== compressible pool walls: begin (amr_pool.md 14.26, 14.32)
    if let Some(w) = &setup.walls {
        make_walls(w, &mut devs, None, &mut Vec::new(), &mut Vec::new())?;
    }
    // ==================== compressible pool walls: end
    Ok((devs, links))
}

/// The rows `rows` of every patch a device holds for its steps without owning it, from the
/// device that owns it, a piece at a time: afterwards a copy holds what its owner holds.
/// `n_patches` patches in the list.
fn copy_rows(devs: &mut [Dev], n_patches: u64, rows: &[CompRows]) -> Result<(), SimError> {
    let nd = devs.len();
    let mut dy = dyns(devs);
    for from in 0..nd {
        for to in 0..nd {
            if from == to {
                continue;
            }
            let (a, b) = (from as u32, to as u32);
            let send = dy[from].peer_slots(0, n_patches, a, b, multi::NEED_STEP)?;
            let recv = dy[to].peer_slots(0, n_patches, a, b, multi::NEED_STEP)?;
            if send.len() != recv.len() {
                return Err(SimError::Invalid(format!(
                    "device {from} lists {} patches device {to} holds of it, which lists {}",
                    send.len(),
                    recv.len()
                )));
            }
            for (s, r) in send.chunks(PIECE_PATCHES).zip(recv.chunks(PIECE_PATCHES)) {
                let packed = dy[from].gather(rows, s)?;
                dy[to].scatter(rows, r, &packed)?;
            }
        }
    }
    Ok(())
}

/// The cell flags of every copy from the owner of its patch (the bodies' cells, 14.36), so
/// that a patch has the same flags on every device that holds it: after the walls are made,
/// and after the cuts moved, when a device holds copies it did not hold before (C-D51). The
/// flags come without the wall mask; `comp_mask_clear` makes them fluid again all the same.
fn copy_flags(devs: &mut [Dev], n_patches: u64) -> Result<(), SimError> {
    copy_rows(devs, n_patches, &[CompRows::Flags])
}
// ==================== the pools of a run: end

// ==================== compressible pool walls: begin (amr_pool.md 14.32)
/// The walls of every device made anew (`pool_wall.rs`, the order of 14.32 C-D41 8): each
/// device's piece, the wall exchange of all pieces, each device's part with the table nodes'
/// state `state` (the free stream without). `seconds` gets what every device took: to cut its
/// piece, of that for its wall columns, to attach its part and to set the state.
fn make_walls(
    plan: &WallPlan,
    devs: &mut [Dev],
    state: Option<&WallState>,
    times: &mut Vec<(&'static str, f64)>,
    seconds: &mut Vec<[f64; 4]>,
) -> Result<(), SimError> {
    // ==================== regrid times: begin (amr_pool.md 14.44)
    let (mut split, mut attach, mut set) = (0.0, 0.0, 0.0);
    let mut clock = Instant::now();
    seconds.clear();
    // ==================== regrid times: end
    let mut pieces = Vec::with_capacity(devs.len());
    for d in devs.iter_mut() {
        let piece = on_pool!(d, p => plan.piece(&mut p.dev.ex, &p.dev.ms))?;
        let took = clock.elapsed().as_secs_f64();
        clock = Instant::now();
        split += took;
        seconds.push([took, piece.columns_seconds(), 0.0, 0.0]);
        pieces.push(piece);
    }
    let parts = wall_parts(&pieces.iter().collect::<Vec<_>>())?;
    let exchange = clock.elapsed().as_secs_f64();
    for (((d, piece), part), took) in devs.iter_mut().zip(&pieces).zip(parts).zip(seconds.iter_mut()) {
        on_pool!(d, p => {
            let CompDevice { ex, f, ms, hook } = &mut p.dev;
            clock = Instant::now();
            let mut w = plan.attach_device(ex, f, ms, piece, part)?;
            took[2] = clock.elapsed().as_secs_f64();
            attach += took[2];
            clock = Instant::now();
            if let Some(s) = state {
                w.set_state(ex, f, ms, s)?;
            }
            took[3] = clock.elapsed().as_secs_f64();
            set += took[3];
            hook.1 = Some(w);
        });
    }
    // a device's part marks the cells of other devices' patches only as far as its wall
    // stages and passes read them; every copy takes the flags its owner has, so that a patch
    // has the same cell flags wherever it is held (14.39)
    clock = Instant::now();
    if devs.len() > 1 {
        let n = on_pool!(&devs[0], p => p.dev.ms.derived().n_patches());
        copy_flags(devs, n)?;
    }
    // ==================== regrid times: begin (amr_pool.md 14.44)
    times.extend([
        ("walls: split the table", split),
        ("walls: exchange", exchange),
        ("walls: attach", attach),
        ("walls: state", set),
        ("walls: flags", clock.elapsed().as_secs_f64()),
    ]);
    // ==================== regrid times: end
    Ok(())
}

// ==================== wall forces: begin (amr_pool.md 14.34)
/// The wall values of the table nodes a device owns, with the nodes of the whole table
/// (`None` without walls).
#[allow(clippy::type_complexity)]
fn own_walls<E: PoolDev>(p: &mut Pool<E>) -> Result<Option<(usize, Vec<(u32, NodeWall, NodeWallValues)>)>, KernelError> {
    let CompDevice { ex, f, ms, hook } = &mut p.dev;
    match &mut hook.1 {
        Some(w) => Ok(Some((w.nodes(), w.walls_own(ex, f, ms)?))),
        None => Ok(None),
    }
}

/// The force the fluid exerts on the bodies (`[output.forces]`, `amr_pool.md` 14.34).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyForces {
    /// N.
    pub force: [f64; 3],
    /// N m, about `output.forces.moment_point`.
    pub moment: [f64; 3],
    /// Drag along the free stream, lift along z × the free stream, and the pitching moment
    /// about z, positive nose up (−M_z), over the dynamic pressure, the reference area and
    /// (the moment) the reference length.
    pub drag: f64,
    pub lift: f64,
    pub pitch: f64,
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The free stream direction of `config` (+x without one), the lift direction z × it, the
/// dynamic pressure in Pa and the reference area in m^2 of the coefficients.
fn coefficient_frame(config: &Config) -> ([f64; 3], [f64; 3], f64, f64) {
    let v = config.frame.free_stream;
    let n = dot(v, v).sqrt();
    let along = if n > 0.0 { v.map(|x| x / n) } else { [1.0, 0.0, 0.0] };
    let l = cross([0.0, 0.0, 1.0], along);
    let ln = dot(l, l).sqrt();
    let lift = if ln > 0.0 { l.map(|x| x / ln) } else { [0.0, 1.0, 0.0] };
    let q = 0.5 * config.fluid.density * config.reference.velocity * config.reference.velocity;
    let area = config
        .output
        .forces
        .reference_area
        .unwrap_or(config.reference.length * (config.domain.max[2] - config.domain.min[2]));
    (along, lift, q, area)
}
// ==================== wall forces: end

/// The table nodes a device owns, with the nodes of the whole table (`None` without walls).
fn own_state<E: PoolDev>(p: &mut Pool<E>) -> Result<Option<(usize, (Vec<u32>, WallState))>, KernelError> {
    let CompDevice { ex, f, ms, hook } = &mut p.dev;
    match &mut hook.1 {
        Some(w) => Ok(Some((w.nodes(), w.state_own(ex, f, ms)?))),
        None => Ok(None),
    }
}

/// Which cells of the slots of a view are solid and which hold first nodes, one word per slot.
struct Marks {
    solid: Vec<u64>,
    first: Vec<u64>,
}

impl Marks {
    fn new(slots: usize) -> Self {
        Marks {
            solid: vec![0; slots],
            first: vec![0; slots],
        }
    }

    /// Slot `from` of a device's marks into slot `to`.
    fn take(&mut self, m: &WallMarks, from: usize, to: usize) {
        for c in 0..PATCH_CELLS {
            match m.kind(from, c) {
                WallCell::Solid => self.solid[to] |= 1 << c,
                WallCell::First => self.first[to] |= 1 << c,
                WallCell::None => {}
            }
        }
    }

    fn kind(&self, slot: usize, c: usize) -> WallCell {
        let bit = |v: &[u64]| v.get(slot).is_some_and(|w| w >> c & 1 == 1);
        if bit(&self.solid) {
            WallCell::Solid
        } else if bit(&self.first) {
            WallCell::First
        } else {
            WallCell::None
        }
    }
}
// ==================== compressible pool walls: end

/// One regrid's outcome.
struct Regridded {
    plan: plan::Plan,
    /// The search settings of the plan: the cell budget as the regrid lowered it.
    cfg: PlanConfig,
    before: Derived,
    after: Derived,
    moved: u64,
    fallback: u64,
    /// Patches the cuts moved between the devices, when they moved (C-D51).
    recut: Option<u64>,
    /// Times the cell budget was lowered for the patches to fit the pools (C-D52).
    lowered: u32,
    /// The patches did not fit and the mesh stayed as it was (C-D52).
    held: bool,
    /// The device whose pool was the most short when the patches did not fit, with the slots
    /// it would have held at once.
    short: Option<(usize, u64)>,
    /// The rounds of the placement and the first lowering (C-D82).
    searched: Searched,
    /// Level, Morton key and role of every patch of the new list, when the placement read
    /// them.
    list: Option<(Vec<u8>, Vec<u64>, Vec<u8>)>,
}

// ==================== placement: begin (amr_pool.md 14.39, C-D51, C-D52)
/// What a placement found ([`CompPoolRun::place`]).
enum Placed {
    /// The cuts with which every device holds the regrid in its pool.
    Fit(Cuts),
    /// The patches do not fit the pools, by about `lack` slots; `at` is the device whose
    /// rehearsal was the most above its pool, with the slots it held at once. `go_on` holds
    /// the slots to leave free on every device from which the search goes on once the tree
    /// has `lack` patches fewer (C-D82, [`go_on_from`]); `None` when `lack` counts no slots
    /// (a tree or a rehearsal did not come about).
    Short {
        lack: u64,
        at: Option<(usize, u64)>,
        go_on: Option<Vec<u64>>,
    },
}

/// The decision of a regrid and where its patches go ([`CompPoolRun::decide_and_place`]).
struct Decision {
    plan: plan::Plan,
    cfg: PlanConfig,
    /// The cuts of the new tree when they differ from the present ones.
    to: Option<Cuts>,
    /// The patches of the new tree (`None` when the mesh stays as it is).
    outline: Option<Outline>,
    lowered: u32,
    held: bool,
    /// [`Regridded::short`].
    short: Option<(usize, u64)>,
    /// [`Regridded::searched`].
    searched: Searched,
}
// ==================== placement: end

impl CompPoolRun {
    /// Builds the case of `config` at the free stream, every level-0 patch a leaf (spec 18.2).
    /// `owner` picks the devices ([`PoolDevice::of_run`], C-D37); the patches are placed on them
    /// by their memory and their measured speeds (`amr_pool.md` 14.39).
    // ==================== compressible pool walls: begin (amr_pool.md 14.26)
    pub fn new(config: &Config, owner: Owner, cpu_threads: Option<usize>) -> Result<CompPoolRun, SimError> {
        Self::new_in(config, owner, cpu_threads, Path::new("."))
    }

    /// As [`CompPoolRun::new`], with the surface files of `[[geometry]]` relative to `config_dir`:
    /// the bodies take the wall stages on the finest level (`amr_pool.md` 14.26).
    pub fn new_in(config: &Config, owner: Owner, cpu_threads: Option<usize>, config_dir: &Path) -> Result<CompPoolRun, SimError> {
        Self::new_on(config, &PoolDevice::of_run(owner, config)?, None, cpu_threads, config_dir)
    }
    // ==================== compressible pool walls: end

    /// As [`CompPoolRun::new_in`] on `devices`, placed by `shares` when given
    /// ([`Placing::Shares`]: device `d` takes the share `shares[d]` of every level) and else by
    /// the memory and the measured speeds of the devices ([`Placing::Measured`]).
    pub fn new_on(
        config: &Config,
        devices: &[PoolDevice],
        shares: Option<&[f64]>,
        cpu_threads: Option<usize>,
        config_dir: &Path,
    ) -> Result<CompPoolRun, SimError> {
        Self::new_placed(config, devices, shares.map_or(Placing::Measured, Placing::Shares), cpu_threads, config_dir)
    }

    /// As [`CompPoolRun::new_in`] on `devices`, the patches placed by `placing` (`amr_pool.md`
    /// 14.39): every device does the same work on the patches Rule P gives it, at the start and
    /// again at every regrid (C-D48, C-D51). A matched layer runs on one device (C-D27).
    pub fn new_placed(
        config: &Config,
        devices: &[PoolDevice],
        placing: Placing<'_>,
        cpu_threads: Option<usize>,
        config_dir: &Path,
    ) -> Result<CompPoolRun, SimError> {
        let Some(comp_config) = &config.compressible else {
            return Err(SimError::Invalid("the configuration has no [compressible] table".into()));
        };
        config.validate()?;
        if config.max_level() == 0 {
            return Err(SimError::Invalid(
                "amr.max_level is 0: the single-level run (`lbm_sim::comp::run`) runs this case (spec 18.1)".into(),
            ));
        }
        if devices.is_empty() {
            return Err(SimError::Invalid("the pool has no devices".into()));
        }
        // the CPU devices on NUMA nodes share the threads (14.53)
        let threads = cpu_threads.unwrap_or_else(|| config.devices.resolved_cpu_threads()).max(1);
        let on_nodes = devices.iter().filter(|d| matches!(d, PoolDevice::CpuNode(_))).count();
        let threads = threads.checked_div(on_nodes).map_or(threads, |t| t.max(1));
        let numa_notes = numa_notes(devices, threads)?;
        let nd = devices.len();
        let given = match placing {
            Placing::Measured => None,
            Placing::Shares(s) => Some((s, None)),
            Placing::Given { speeds, slots } => Some((speeds, Some(slots))),
        };
        if let Some((s, slots)) = given {
            let total: f64 = s.iter().sum();
            if s.len() != nd || slots.is_some_and(|v| v.len() != nd) {
                return Err(SimError::Invalid(format!("{} shares for {nd} devices", s.len())));
            }
            if !(total > 0.0) || s.iter().any(|&w| !(w >= 0.0) || !w.is_finite()) {
                return Err(SimError::Invalid(format!("the devices' shares {s:?} are no shares")));
            }
        }
        let units = CompUnits::new(config, comp_config);
        let storage = crate::sim::storage_of(config)?;
        let reference = reference_params(config, comp_config, &units);
        let p0 = kernel_params(&reference, storage)?;
        let mut p0 = match comp_config.arithmetic {
            CompArithmetic::Fp64 => p0,
            CompArithmetic::Int64 => p0.with_int_arithmetic(),
        };
        // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
        // the Spalart-Allmaras model without shielding, or as a DDES (T-D2): nu~ is stored in
        // the lattice units of level 0 on every level, and the start and the far field of open
        // faces hold SA_FREE_STREAM times the viscosity of the reference state
        let sa = match config.turbulence.model {
            TurbulenceModel::Subgrid => comp::SA_OFF,
            TurbulenceModel::Sa => comp::SA_RANS,
            TurbulenceModel::SaDdes => comp::SA_DDES,
            TurbulenceModel::Sst => comp::SA_SST,
            TurbulenceModel::SstDdes => comp::SA_SST_DDES,
        };
        if comp::is_sst(sa) {
            // the k-omega SST model (turbulence.md 14.3): k and omega of the free stream from the
            // reference velocity and length, and the floor of the cross diffusion, in the
            // lattice units of level 0. omega and S F2 are stored in the time units of level 0
            // on every level, as nu~ is in its units
            let stream = lbm_wall::sst::Ambient::of_stream(
                units.lattice_velocity,
                config.reference.length / units.dx0,
                SST_CD_MIN / units.density * units.dt0 * units.dt0,
            );
            if !(stream.k > 0.0 && stream.omega > 0.0 && stream.omega.is_finite() && stream.cd_min > 0.0) {
                return Err(SimError::Invalid(format!(
                    "turbulence.model = \"{}\": the free stream of the model needs reference.velocity and reference.length above zero \
                     (k {:e}, omega {:e} in lattice units; docs/spec/turbulence.md 14.3)",
                    config.turbulence.model.name(),
                    stream.k,
                    stream.omega
                )));
            }
            p0.sa = sa;
            p0.sa_scale = 1.0;
            (p0.sst_k, p0.sst_omega, p0.sst_cd) = (stream.k, stream.omega, stream.cd_min);
        } else if sa != comp::SA_OFF {
            p0.sa = sa;
            p0.sa_scale = 1.0;
            p0.sa_far = SA_FREE_STREAM * p0.nu;
        }
        // ==================== turbulence: end
        let finest = config.max_level();
        let mut params = (0..=usize::from(finest))
            .map(|l| comp_level_params(&p0, l))
            .collect::<Result<Vec<_>, _>>()?;
        // ==================== wall columns: begin (docs/spec/wall_column.md)
        // no stress memory in the cells under the columns, which lie on the finest level
        if config.turbulence.wall_columns
            && let Some(p) = params.last_mut()
        {
            p.sigma_dist = COLUMN_HEIGHT;
        }
        // ==================== wall columns: end
        let faces = kernel_faces(config, &units)?;
        let (absorbing, matched) = kernel_layers(config);
        if nd > 1 && !matched.is_empty() {
            return Err(SimError::Invalid(format!(
                "a matched layer (kind = \"pml\") runs on one device (amr_pool.md 14.29, C-D27), the pool has {} ({}); use kind = \"sponge\", or one device ({}=gpu)",
                nd,
                devices.iter().map(|d| d.name(0)).collect::<Vec<_>>().join(", "),
                crate::device::OWNER_ENV
            )));
        }
        let n = config.level0_cells().map(|v| v as usize);
        if n.iter().any(|&v| v == 0 || v % PATCH_N as usize != 0) {
            return Err(SimError::Invalid(format!(
                "the box of {n:?} cells is no whole number of 4-cell patches along every axis"
            )));
        }
        let periodic = [0, 1, 2].map(|a| faces[2 * a].is_periodic());
        // the start-up ramp and the schedule (spec 19): the faces and layers of step 0, and the
        // fluid at the free stream the frame starts from
        let commands = CompCommands::new(config, &units)?;
        let open_params = commands.open_params(0)?;
        let free = commands.initial_velocity();
        let lattice = lbm_ref::Lattice::<f64>::new();
        let df = lbm_comp::equilibrium(&lattice, 1.0, &free, units.theta);
        if p0.int_arithmetic() {
            let goal = commands.target_velocity();
            let dg = lbm_comp::equilibrium(&lattice, 1.0, &goal, units.theta);
            if let Some(q) = (0..Q).find(|&q| df[q].abs().max(dg[q].abs()) > r5_limit(q)) {
                return Err(SimError::Invalid(format!(
                    "compressible.arithmetic = \"int64\": the free stream (theta {}, lattice velocity {:?}) has a stored value {:.4} in direction {q}, above its limit {} (R5, spec 17.9); use arithmetic = \"fp64\" for this case",
                    units.theta, goal, dg[q].abs().max(df[q].abs()), r5_limit(q)
                )));
            }
            // ==================== compressible int64: begin (spec 19.2)
            super::check_int_accel(&commands)?;
            // ==================== compressible int64: end
        }
        let a_inf = lbm_comp::thermo::entropy_of(1.0, units.theta, units.gamma);
        // ==================== compressible initial: begin (spec 20.3)
        let start = super::initial::open(config, config_dir, &units)?;
        let mut initial_summary = Vec::new();
        // ==================== compressible initial: end
        // ==================== placement: begin (amr_pool.md 14.39, C-D49)
        // the memory before the run takes any: what the bodies' table takes on the host is left
        // free on every device
        let measured = matches!(placing, Placing::Measured);
        let free0 = if measured { gpu_free(devices)? } else { vec![None; nd] };
        let commit0 = place::host_memory().map(|m| m.committed);
        // ==================== placement: end
        // ==================== start times: begin (amr_pool.md 14.47)
        // the seconds of the stages of the start, for the log
        let mut start_times: Vec<(&'static str, f64)> = Vec::new();
        let mut start_since = Instant::now();
        let mut lap = |name: &'static str| {
            start_times.push((name, start_since.elapsed().as_secs_f64()));
            start_since = Instant::now();
        };
        // ==================== start times: end
        // ==================== compressible pool walls: begin (amr_pool.md 14.26)
        let walls = WallPlan::build(
            config,
            config_dir,
            &reference,
            &params[usize::from(finest)],
            storage,
            finest,
            n,
            periodic,
            &df,
            a_inf,
            match commands.target_velocity().iter().map(|v| v * v).sum::<f64>().sqrt() {
                v if v > 0.0 => v,
                _ => (units.gamma * units.theta / 3.0).sqrt(),
            },
        )?;
        // ==================== compressible pool walls: end
        lap("walls");
        let wall_times: Vec<(&'static str, f64)> = walls.as_ref().map(|w| w.build_times().to_vec()).unwrap_or_default();
        let wall_bytes = match (commit0, place::host_memory()) {
            // (the mesh of the wall columns is there once, their tables and rows on every
            // device, docs/spec/wall_column.md)
            (Some(before), Some(now)) if walls.is_some() => {
                let (mesh, each) = walls.as_ref().map_or(Ok((0, 0)), |w| w.column_bytes())?;
                now.committed.saturating_sub(before).saturating_sub(mesh) + each
            }
            _ => 0,
        };
        // ==================== wall level bytes: begin (amr_pool.md 14.49, C-D79)
        // what the wall level of the whole table takes on a device with memory of its own:
        // counted from the table, not taken from what the host measured
        let wall_own = match &walls {
            Some(w) => w.level_bytes()?,
            None => 0,
        };
        // ==================== wall level bytes: end
        let mut setup = Setup {
            tbox: tree_box(n, periodic),
            params,
            reference,
            finest,
            faces,
            absorbing,
            matched,
            open_params,
            // ==================== compressible pool walls: begin (amr_pool.md 14.26)
            walls,
            // ==================== compressible pool walls: end
        };
        let geo = Geo {
            n,
            pad: [0, 1, 2].map(|a| if periodic[a] { 0 } else { PATCH_N }),
        };
        // the speeds: given, or each device's on a box of one level (C-D39)
        let mut speed_notes: Vec<String> = Vec::new();
        let bench = &config.devices.benchmark;
        let speed = match given {
            Some((s, _)) => s.to_vec(),
            None if nd == 1 => vec![1.0],
            // ==================== start benchmark: begin (docs/spec/load_queue.md, Q-D10)
            None if !bench.enabled => {
                if bench.speeds.len() != nd {
                    return Err(SimError::Invalid(format!(
                        "devices.benchmark.speeds has {} values for the {nd} devices of the run ({})",
                        bench.speeds.len(),
                        devices.iter().map(|d| d.name(threads)).collect::<Vec<_>>().join(", ")
                    )));
                }
                bench.speeds.iter().map(|v| v * 1e6).collect()
            }
            // ==================== start benchmark: end
            None => {
                let mut speeds = Vec::with_capacity(nd);
                for &d in devices {
                    let (speed, first, windows) = match d {
                        PoolDevice::Gpu(index) => speed_of(GpuTree::new(index, 1, 1)?, &setup, storage, &df, a_inf)?,
                        PoolDevice::Cpu => speed_of(d.cpu_tree(threads)?, &setup, storage, &df, a_inf)?,
                        PoolDevice::CpuNode(node) => {
                            // measured on its node: the threads of the passes inherit the binding
                            let _bound = lbm_pool::numa::bind_thread(node).ok();
                            speed_of(d.cpu_tree(threads)?, &setup, storage, &df, a_inf)?
                        }
                    };
                    // ==================== settled speeds: begin (amr_pool.md 14.48, C-D78)
                    speed_notes.push(format!(
                        "{} {:.1} M cell updates/s (the fastest of {windows} windows of {:.1} s; the first gave {:.1} M)",
                        d.name(threads),
                        speed * 1e-6,
                        MEASURE_TIME.as_secs_f64(),
                        first * 1e-6
                    ));
                    // ==================== settled speeds: end
                    speeds.push(speed);
                }
                speeds
            }
        };
        lap("speeds of the devices");
        // ==================== compressible pool walls: begin (amr_pool.md 14.26)
        // refined around the bodies down to the finest level
        let forest = match &mut setup.walls {
            Some(w) => w.forest(
                &setup.tbox,
                config.amr.buffer_width.min(254) as u8,
                threads,
                &setup.faces,
                &setup.absorbing,
                &setup.matched,
            )?,
            None => level0_forest(setup.tbox)?,
        };
        // ==================== compressible pool walls: end
        lap("first grid");
        // ==================== placement: begin (amr_pool.md 14.39)
        // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
        let own = own_set(&setup, config, &speed)?;
        let own_note = own.as_ref().map(|o| {
            format!(
                "the {} patches of the wall region on level {} are placed apart from the rest of the level, at the end of device {} (amr_pool.md 14.64, C-D96)",
                o.keys().len(),
                o.level(),
                if o.top() { devices.len() - 1 } else { 0 }
            )
        });
        // ==================== own set of a level: end
        let (mut raws, outline, nodes) = load_devs(&setup, threads, devices, forest, own)?;
        lap("trees");
        let budget = if config.regrid_interval(0) > 0 {
            config.cell_limit(setup.cell_bytes()).map(|b| b / PATCH_CELLS as u64)
        } else {
            None
        };
        let slot_bytes = place::slot_bytes(setup.cell_bytes());
        let target_fraction = lbm_mesh::regrid::Tuning::from_quality(config.amr.quality).target_fraction;
        let mut notes = numa_notes;
        // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
        notes.extend(own_note);
        // ==================== own set of a level: end
        // ==================== settled speeds: begin (amr_pool.md 14.48, C-D78)
        if !speed_notes.is_empty() {
            notes.push(format!("speeds on a box of one level (amr_pool.md 14.48, C-D78): {}", speed_notes.join("; ")));
        }
        // ==================== settled speeds: end
        // ==================== load movement: begin (amr_pool.md 14.40.4)
        let mut lane: Option<TransitSize> = None;
        // ==================== load movement: end
        // ==================== side rows (amr_pool.md 14.50, C-D81)
        let mut side = SideRoom::None;
        let mut rule = match given {
            None => {
                if wall_bytes > 0 {
                    notes.push(format!(
                        "walls (amr_pool.md 14.39, C-D49; 14.49, C-D79): the wall level of the whole table takes {:.2} GiB on a device with memory of its own, which is left free there; the table of the bodies takes {:.2} GiB on the host; as much is left free for every device in host memory for its part of it, and once more on the host for the pieces of a regrid",
                        wall_own as f64 / (1u64 << 30) as f64,
                        wall_bytes as f64 / (1u64 << 30) as f64
                    ));
                }
                let (bytes, host_reserve) = rooms(config, devices, threads, &free0, wall_bytes, wall_own, &mut notes)?;
                // ==================== load movement: begin (amr_pool.md 14.40.4)
                // the pools the memory alone gives say which device waits and how many patches
                // of the finest level the other may come to hold: the lane is sized for those,
                // and its memory leaves the pools
                if nd > 1 {
                    let alone = Rule::sized(speed.clone(), bytes.clone(), &outline, nodes, &setup.tbox, budget, target_fraction, slot_bytes, &mut Vec::new());
                    lane = TransitSize::of(&alone, &outline, devices, setup.transit_rows());
                }
                let bytes = match &lane {
                    Some(t) => {
                        notes.push(t.note(devices, threads));
                        // ==================== side rows (amr_pool.md 14.50, C-D81)
                        if t.homes.iter().any(|&h| devices[h].is_cpu()) {
                            side = SideRoom::Free { reserve: host_reserve };
                        }
                        t.less(bytes, devices)
                    }
                    None => bytes,
                };
                // ==================== load movement: end
                let rule = Rule::sized(speed, bytes, &outline, nodes, &setup.tbox, budget, target_fraction, slot_bytes, &mut notes);
                // every device holds the whole tree twice; one whose memory ends there cannot
                // take part
                if let Some(d) = rule.caps.iter().position(|&c| c == 0) {
                    return Err(SimError::Invalid(format!(
                        "the memory of {} holds no patch beside its trees: give it more memory (devices.balance.gpu_memory_gb, devices.balance.host_memory_gb) or run without it (amr_pool.md 14.39, C-D49). {}",
                        devices[d].name(threads),
                        notes.join(". ")
                    )));
                }
                rule
            }
            Some((_, slots)) => Rule {
                box_speed: speed.clone(),
                follow: None,
                speed,
                measured: false,
                caps: slots.map_or_else(|| vec![NO_CAP; nd], <[u64]>::to_vec),
                fixed: vec![slots.is_some(); nd],
                nodes: None,
                overhead: vec![0; nd],
                budget,
                target_fraction,
                fine_by_pools: false,
                fine_by_levels: false,
                fine_walls_first: false,
                walls_from: 0,
            },
        };
        // ==================== fine levels by the pools: begin (amr_pool.md 14.48, C-D77)
        rule.fine_by_pools = config.devices.fine_levels == FineLevels::Pools;
        rule.fine_by_levels = config.devices.fine_levels == FineLevels::Levels;
        // ==================== fine levels by the pools: end
        // ==================== the levels of the walls first: begin (amr_pool.md 14.63, C-D95)
        rule.fine_walls_first = config.devices.fine_levels == FineLevels::WallsFirst;
        rule.walls_from = usize::from(flow_level(config)) + 1;
        // ==================== the levels of the walls first: end
        // ==================== speeds from the steps: begin (amr_pool.md 14.55, C-D87)
        let balance = &config.devices.balance;
        rule.follow = (rule.measured && balance.enabled && nd > 1).then_some(balance.tolerance);
        // ==================== speeds from the steps: end
        // ==================== load movement: begin (amr_pool.md 14.40)
        // the buffer before the pools are made whole: its device holds both
        let transit = match lane {
            Some(t) => {
                let mut transit = Transit::new(devices, threads, &t.homes, &t.buffers, t.slots, None, t.rows)?;
                transit.side = side;
                // ==================== start benchmark: begin (docs/spec/load_queue.md, Q-D10)
                // of every lane: [two steps, one step]
                let of_buffers: Vec<f64> = t.buffers.iter().map(|&b| rule.speed[b]).collect();
                transit.rates = if bench.enabled {
                    let mut all = Vec::with_capacity(transit.lanes.len());
                    for lane in &mut transit.lanes {
                        let h = lane.home;
                        let speeds = (rule.speed[h], &of_buffers[..]);
                        let mut of = |one: bool| -> Result<LaneRates, SimError> {
                            let (v, line) = match devices[h] {
                                PoolDevice::Gpu(index) => lane_rates(GpuTree::new(index, 1, 1)?, lane, &setup, storage, &df, a_inf, one, speeds)?,
                                PoolDevice::Cpu => lane_rates(devices[h].cpu_tree(threads)?, lane, &setup, storage, &df, a_inf, one, speeds)?,
                                PoolDevice::CpuNode(node) => {
                                    let _bound = lbm_pool::numa::bind_thread(node).ok();
                                    lane_rates(devices[h].cpu_tree(threads)?, lane, &setup, storage, &df, a_inf, one, speeds)?
                                }
                            };
                            notes.push(line);
                            Ok(v)
                        };
                        all.push([of(false)?, of(true)?]);
                    }
                    Some(all)
                } else {
                    let other = bench.fill_ghosts.zip(bench.restrict).map(|(g, r)| [g * 1e6, r * 1e6]);
                    let lead = bench.buffer_start.unwrap_or(0.0);
                    bench.to_buffer.zip(bench.from_buffer).map(|(up, down)| {
                        let [up1, down1] = [bench.to_buffer_one_step.unwrap_or(up), bench.from_buffer_one_step.unwrap_or(down)];
                        let of = |&h: &usize| {
                            let home = bench.beside_buffer.map_or(rule.speed[h], |v| v * 1e6);
                            [
                                LaneRates {
                                    ways: [up * 1e9, down * 1e9],
                                    lead: lead * 1e-3,
                                    home,
                                    other,
                                },
                                LaneRates {
                                    ways: [up1 * 1e9, down1 * 1e9],
                                    lead: bench.buffer_start_one_step.unwrap_or(lead) * 1e-3,
                                    home: bench.beside_buffer_one_step.map_or(home, |v| v * 1e6),
                                    other: None,
                                },
                            ]
                        };
                        t.homes.iter().map(of).collect()
                    })
                };
                // what goes to a device at once, by its speed and the way to it (Q-D18)
                for (i, lane) in transit.lanes.iter_mut().enumerate() {
                    let way = transit.rates.as_ref().map(|r| r[i][0].ways[0]);
                    lane.execs.iter_mut().zip(&of_buffers).for_each(|(e, &s)| e.set_pieces(Pieces::of(s, way)));
                }
                // the values in the form of the case file
                let list: Vec<String> = rule.speed.iter().map(|v| format!("{:.2}", v * 1e-6)).collect();
                let mut ways = String::new();
                // (the mean of the lanes)
                if let Some([two, one]) = transit.rates.as_deref().map(mean_rates) {
                    let mut add = |key: &str, v: f64| ways += &format!("\n{key} = {v:.2}");
                    for (r, of) in [(&two, ""), (&one, "_one_step")] {
                        add(&format!("to_buffer{of}"), r.ways[0] * 1e-9);
                        add(&format!("from_buffer{of}"), r.ways[1] * 1e-9);
                        add(&format!("buffer_start{of}"), r.lead * 1e3);
                        add(&format!("beside_buffer{of}"), r.home * 1e-6);
                    }
                    if let Some([g, r]) = two.other {
                        add("fill_ghosts", g * 1e-6);
                        add("restrict", r * 1e-6);
                    }
                }
                notes.push(format!(
                    "the patches are shared by these values until the run ends (docs/spec/load_queue.md Q-D10); to start with them and without the benchmark:\n[devices.benchmark]\nenabled = false\nspeeds = [{}]{ways}",
                    list.join(", ")
                ));
                // ==================== start benchmark: end
                Some(transit)
            }
            None => None,
        };
        // ==================== load movement: end
        lap("memory and pools");
        size_trees(&mut raws, &rule)?;
        let cuts = first_cuts(&setup, &mut raws, &outline, &rule)?;
        lap("cuts");
        let (derived, layout) = derive_devs(&setup, &mut raws, &cuts, outline)?;
        lap("patch lists");
        rule.overhead = layout.copies();
        // every real patch of the box at the free stream (spec 18.2), then the state of
        // [initial] over it (spec 20.3); boundary patches stay as the fields were made (the
        // open stages write their cells)
        let mut bits = [0u64; Q];
        cell::encode(storage, &df, &mut bits)?;
        let at: Vec<usize> = layout
            .with_role(REAL)
            .filter(|&k| !(layout.level[k] == 0 && !geo.in_box(layout.key[k])))
            .collect();
        // ==================== compressible initial: begin (spec 20.3)
        let mut totals = super::initial::FitTotals::default();
        // ==================== compressible initial: end
        fill_pieces(&mut raws, &layout, &at, &[CompRows::F(0), CompRows::A], &mut |piece, host| {
            fill_free_stream(&bits, a_inf, piece.len(), host);
            // ==================== compressible initial: begin (spec 20.3)
            if let Some(src) = &start {
                fill_initial(&geo, storage, p0.int_arithmetic(), src, &reference, &layout, piece, host, &mut totals)?;
            }
            // ==================== compressible initial: end
            Ok(())
        })?;
        // ==================== compressible initial: begin (spec 20.3)
        if let Some(src) = &start {
            initial_summary = vec![src.source_line(), src.cells_line(&totals)];
        }
        // ==================== compressible initial: end
        // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
        // nu~ at its free stream in every patch of the list (the cells of [initial] too: its
        // file holds no nu~), and the wall distance of every patch
        if setup.sa() {
            fill_far(&mut raws, &layout, &setup.params[0])?;
            raw_distances(&setup, &mut raws, &layout)?;
        }
        // ==================== turbulence: end
        lap("first state");
        let (mut devs, links) = start_devs(&setup, raws, &derived, None)?;
        lap("devices (fields, links, walls)");
        // ==================== start times: begin (amr_pool.md 14.47)
        {
            let list = |t: &[(&'static str, f64)]| t.iter().map(|(n, s)| format!("{n} {s:.1}")).collect::<Vec<_>>().join(", ");
            let total: f64 = start_times.iter().map(|t| t.1).sum();
            let mut line = format!("start (amr_pool.md 14.47): {total:.1} s ({})", list(&start_times));
            if !wall_times.is_empty() {
                line += &format!("; of the walls: {}", list(&wall_times));
            }
            notes.push(line);
        }
        // ==================== start times: end
        let slots = devs
            .iter_mut()
            .map(|d| on_pool!(d, p => p.dev.ex.capacity(PoolKind::Slots)))
            .collect::<Result<Vec<_>, _>>()?;
        if measured {
            // what the run holds now, beside what was counted for it
            let gib = (1u64 << 30) as f64;
            let mut held: Vec<String> = Vec::new();
            for (d, now) in gpu_free(devices)?.into_iter().enumerate() {
                if let (Some(now), Some(Some(before))) = (now, free0.get(d)) {
                    held.push(format!("{} {:.2} GiB ({:.2} GiB free)", devices[d].name(threads), before.saturating_sub(now) as f64 / gib, now as f64 / gib));
                    // ==================== full device: begin (amr_pool.md 14.49, C-D80)
                    // a device without room for one more data slot is full: the driver puts
                    // what did not fit in host memory and every pass crawls (measured: no
                    // step in 23 minutes). The count of bytes missed more than the reserve.
                    if now < slot_bytes {
                        return Err(SimError::Invalid(format!(
                            "{} is out of its own memory after the start: the run holds {:.2} GiB of it and {:.2} GiB is free. The driver puts what does not fit in host memory, which is many times slower, so the run stops here. Give the run less of the device with devices.balance.gpu_memory_gb, or free its memory from other programs (amr_pool.md 14.49, C-D80)",
                            devices[d].name(threads),
                            before.saturating_sub(now) as f64 / gib,
                            now as f64 / gib
                        )));
                    }
                    // ==================== full device: end
                }
            }
            if let Some(m) = place::host_memory() {
                held.push(format!("the process {:.2} GiB of host memory", m.committed as f64 / gib));
            }
            if !held.is_empty() {
                notes.push(format!("memory held after the start (amr_pool.md 14.39): {}", held.join(", ")));
            }
        }
        // ==================== placement: end
        let real_patches = layout.real_patches(&geo);
        let mut run = CompPoolRun {
            units,
            storage,
            setup,
            geo,
            dx0: config.domain.dx0,
            min: config.domain.min,
            commands,
            kinds: devices.to_vec(),
            rule,
            speeds_moved: false,
            cuts,
            devs,
            links,
            layout: Arc::new(layout),
            threads,
            step: 0,
            regrids: 0,
            recuts: 0,
            lowered: 0,
            held: 0,
            // ==================== regrid times: begin (amr_pool.md 14.44)
            regrid_stages: Vec::new(),
            // ==================== regrid times: end
            // ==================== kept walls: begin (amr_pool.md 14.44, C-D72)
            // LBM_NEW_WALLS makes every regrid split the walls anew: to time that (14.44)
            keep_walls: std::env::var_os("LBM_NEW_WALLS").is_none(),
            walls_kept: 0,
            walls_why: Vec::new(),
            walls_seconds: Vec::new(),
            // ==================== kept walls: end
            // ==================== kept wall distances: begin (amr_pool.md 14.65, C-D97)
            keep_distances: true,
            distance_patches: 0,
            // ==================== kept wall distances: end
            previous: None,
            real_patches,
            slots,
            // ==================== compressible initial: begin (spec 20.3)
            initial_summary,
            // ==================== compressible initial: end
            notes,
            // ==================== load movement: begin (amr_pool.md 14.40)
            transit,
            // ==================== load movement: end
        };
        // ==================== load movement: begin (amr_pool.md 14.40)
        if let Some(line) = run.plan_transit()? {
            run.notes.push(line);
        }
        // ==================== load movement: end
        // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
        if run.setup.sst() {
            let p0 = &run.setup.params[0];
            run.notes.push(format!(
                "turbulence: k-omega SST model {} (docs/spec/turbulence.md 14), free stream k = 1e-6 U^2 and omega = 5 U / L \
                 (eddy viscosity {:.3} nu), {} B per cell",
                if p0.sa == comp::SA_SST_DDES { "as a DDES with the aligned shielding" } else { "without shielding" },
                p0.sst_k / p0.sst_omega / p0.nu,
                run.setup.cell_bytes()
            ));
        } else if run.setup.sa() {
            run.notes.push(format!(
                "turbulence: Spalart-Allmaras model {} (docs/spec/turbulence.md), nu~ of the free stream {SA_FREE_STREAM} nu, {} B per cell",
                if run.setup.params[0].sa == comp::SA_DDES { "as a DDES with the aligned shielding" } else { "without shielding" },
                run.setup.cell_bytes()
            ));
        }
        // ==================== turbulence: end
        Ok(run)
    }

    // ==================== load movement: begin (amr_pool.md 14.40)
    /// Plans the lanes for the present patch list (after the start, every regrid and every
    /// restore): how many patches of every level of the homes move in a window of the level, so
    /// that all devices end it together by the values of the start (load_queue.md Q-D8, Q-D10,
    /// Q-D27), fewer when the rows that wait during a window would not fit the free slots of the
    /// home's pool and the host memory free now (C-D64, C-D81). Returns lines for the log.
    fn plan_transit(&mut self) -> Result<Option<String>, SimError> {
        let Some(t) = self.transit.as_mut() else {
            return Ok(None);
        };
        let homes = t.homes();
        let levels = on_pool!(&self.devs[0], p => p.dev.ms.derived().n_levels());
        // the real patches of every level on every device
        let mut n = vec![vec![0u64; self.kinds.len()]; levels];
        for k in self.layout.with_role(REAL) {
            n[usize::from(self.layout.level[k])][usize::from(self.layout.owner[k])] += 1;
        }
        // ==================== start benchmark: begin (docs/spec/load_queue.md, Q-D10)
        // all devices end a window together, by the speeds and the costs of the start
        let rule = &self.rule;
        let buffers: Vec<Vec<(u64, f64)>> = n.iter().map(|n| t.buffers.iter().map(|&b| (n[b], rule.speed[b])).collect()).collect();
        let rows = self.setup.transit_rows();
        // by level, then by lane
        let mut ends: Vec<Vec<place::TransitHome>> = n
            .iter()
            .enumerate()
            .map(|(l, n)| {
                let steps = if l > 0 && l + 1 == levels { 2 } else { 1 };
                let of = |(i, &h): (usize, &usize)| {
                    let rates = t.rates.as_ref().map(|r| r[i][2 - steps]);
                    place::TransitHome {
                        steps,
                        n_home: n[h],
                        s_home: rates.map_or(rule.speed[h], |r| r.home),
                        ring: 0,
                        loaded: place::transit_loaded(t.slots),
                        back: 0.0,
                        twice: 0.0,
                        cost: rates.map(|r| r.cost(rows, t.slots)),
                        beside: 0.0,
                    }
                };
                homes.iter().enumerate().map(of).collect()
            })
            .collect();
        let by = match (t.fixed, &t.rates) {
            (Some(_), _) => "given",
            (None, Some(_)) => "by the speeds of the devices and the buffers' ways (load_queue.md Q-D10)",
            (None, None) => "by the speeds of the devices",
        };
        let mut asked: Vec<Vec<u64>> = ends
            .iter()
            .zip(&buffers)
            .map(|(e, b)| t.fixed.map_or_else(|| place::transit_shares(e, b), |x| vec![x; e.len()]))
            .collect();
        // ==================== start benchmark: end
        // ==================== side rows: begin (amr_pool.md 14.50, C-D81)
        // the memory of the old plans' side rows is free before the host is asked
        t.lanes.iter_mut().for_each(Lane::release);
        let side = t.side.bytes() / homes.len() as u64;
        let of_lane = |asked: &[Vec<u64>], i: usize| -> Vec<u64> { asked.iter().map(|a| a[i]).collect() };
        for (i, lane) in t.lanes.iter_mut().enumerate() {
            comp_devices::plan_lane_levels(&mut dyns(&mut self.devs), &self.links, lane, &of_lane(&asked, i), side)?;
        }
        // ==================== start benchmark: begin (docs/spec/load_queue.md, Q-D10)
        // once more with the rings and the loads the plans themselves have
        if let (None, Some(rates)) = (t.fixed, &t.rates) {
            let mut again = vec![false; homes.len()];
            for (l, (ends, asked)) in ends.iter_mut().zip(&mut asked).enumerate() {
                // (a lane that moves nothing has one empty plan)
                let plans: Vec<_> = t.lanes.iter().map(|lane| lane.plans().get(l).filter(|p| p.moved() > 0)).collect();
                for (i, (e, p)) in ends.iter_mut().zip(&plans).enumerate() {
                    if let Some(p) = p {
                        plan_ends(e, p, home_cost(rates[i][0].other));
                    }
                }
                let x = place::transit_shares(ends, &buffers[l]);
                for (i, p) in plans.iter().enumerate() {
                    let Some(p) = p else { continue };
                    // more than the last plan found to move is no new plan
                    let moved = p.moved();
                    if x[i] < moved || (x[i] > asked[i] && !p.short && moved == asked[i]) {
                        asked[i] = x[i];
                        again[i] = true;
                    }
                }
            }
            for (i, lane) in t.lanes.iter_mut().enumerate().filter(|(i, _)| again[*i]) {
                lane.release();
                comp_devices::plan_lane_levels(&mut dyns(&mut self.devs), &self.links, lane, &of_lane(&asked, i), side)?;
            }
        }
        // ==================== start benchmark: end
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let on = names(&self.kinds, &t.buffers, self.threads);
        let mut out = Vec::new();
        for (i, lane) in t.lanes.iter().enumerate() {
            let outside = match (lane.side_bytes(), lane.side_refused()) {
                (0, 0) => String::new(),
                (0, refused) => format!(". The host did not give the {:.2} GiB for rows outside the pool, so fewer patches move", gib(refused)),
                (held, _) => format!(
                    ". Outside the pool rows wait in {:.2} GiB of host memory, held until the next regrid ({:.2} GiB of it could be taken, amr_pool.md 14.50)",
                    gib(held),
                    gib(side)
                ),
            };
            // ==================== side rows: end
            let mut lines = String::new();
            for (l, p) in lane.plans().iter().enumerate().rev().filter(|&(l, p)| asked[l][i] > 0 && p.candidates > 0) {
                lines += &format!(
                    "\n  level {l}: {} of {} patches ({} asked for, {} may move{}), {} chunks with {} patches loaded ({} computed twice; {} and {} interface patches), {} ghosts and covered patches come back, the home computes {} again, fills {} ghosts and restricts {} patches in a window; {} rows wait, {} outside the pool",
                    p.moved(),
                    p.candidates,
                    asked[l][i],
                    p.eligible,
                    if p.short { ", fewer for the rows that wait to fit their places" } else { "" },
                    p.chunks.len(),
                    p.loaded(),
                    p.twice(),
                    p.ifaces.len(),
                    p.coarse.len(),
                    p.back(),
                    p.ring.len(),
                    p.home_work().0,
                    p.home_work().1,
                    p.waiting(),
                    p.side_rows(),
                );
            }
            out.push(format!(
                "load movement (amr_pool.md 14.40, load_queue.md Q-D2, Q-D7, Q-D26): patches of {} are computed on {on} in every window, in buffers of {} slots, their number {by}; {} slots of the pool hold no patch{outside}{lines}",
                self.kinds[lane.home].name(self.threads),
                t.slots,
                lane.plan().free,
            ));
        }
        Ok(Some(out.join("\n")))
    }

    /// Load movement between two devices of the run whatever its memory asks for (the tests;
    /// `amr_pool.md` 14.40): patches of every level of device `home` are computed in a buffer of
    /// `slots` slots on device `buffer`, at most `moved` of a level in a window (`None`: as many
    /// as end the windows of both devices together, load_queue.md Q-D10). The state stays that
    /// of one device, bit for bit. Returns the lines of the plan.
    pub fn set_transit(&mut self, home: usize, buffer: usize, slots: u64, moved: Option<u64>) -> Result<Option<String>, SimError> {
        self.set_transits(&[home], &[buffer], slots, moved)
    }

    /// [`CompPoolRun::set_transit`] from every device of `homes` to a buffer on every device of
    /// `buffers` (load_queue.md Q-D27).
    pub fn set_transits(&mut self, homes: &[usize], buffers: &[usize], slots: u64, moved: Option<u64>) -> Result<Option<String>, SimError> {
        let nd = self.kinds.len();
        if homes.iter().chain(buffers).any(|&d| d >= nd) {
            return Err(SimError::Invalid(format!("load movement from devices {homes:?} to devices {buffers:?} of {nd} devices")));
        }
        for mut old in self.transit.take().into_iter().flat_map(|t| t.lanes) {
            // the roles of the old plan leave its home
            comp_devices::plan_lane(&mut dyns(&mut self.devs), &self.links, &mut old, 0, 0)?;
        }
        self.transit = Some(Transit::new(&self.kinds, self.threads, homes, buffers, slots, moved, self.setup.transit_rows())?);
        self.plan_transit()
    }

    // ==================== side rows: begin (amr_pool.md 14.50, C-D81)
    /// The bytes of host memory the rows that wait during a window may take outside the
    /// home's pool, whatever the host has free (the tests; `None`: free slots only), and the
    /// lane planned anew. Returns the line of the plan (`None` without a lane).
    pub fn set_transit_side(&mut self, bytes: Option<u64>) -> Result<Option<String>, SimError> {
        if let Some(t) = self.transit.as_mut() {
            t.side = bytes.map_or(SideRoom::None, SideRoom::Bytes);
        }
        self.plan_transit()
    }

    /// The rows of the lanes' plans of the finest level that wait outside the homes' pools, kept
    /// and held, and the bytes of host memory the lanes hold for the rows of every level (`None`
    /// without a lane).
    pub fn transit_side(&self) -> Option<[u64; 3]> {
        let of = |lane: &Lane| [lane.plan().side_kept, lane.plan().side_held, lane.side_bytes()];
        Some(sum_of(self.transit.as_ref()?.lanes.iter().map(of)))
    }
    // ==================== side rows: end

    /// The lanes' plans of the present patch list for the finest level: the patches computed in
    /// the buffer in every window, those loaded for them, the chunks, the patches that may move,
    /// the rows that wait during a window (in free slots of the home and outside its pool,
    /// [`CompPoolRun::transit_side`]), and those free slots (`None` without a lane).
    pub fn transit_plan(&self) -> Option<[u64; 6]> {
        let of = |lane: &Lane| {
            let p = lane.plan();
            [p.moved(), p.loaded(), p.chunks.len() as u64, p.eligible, p.waiting(), p.free]
        };
        Some(sum_of(self.transit.as_ref()?.lanes.iter().map(of)))
    }

    /// The patches of every level computed in the buffers in a window of the level, and those
    /// the homes own (`None` without a lane).
    pub fn transit_levels(&self) -> Option<Vec<[u64; 2]>> {
        let lanes = &self.transit.as_ref()?.lanes;
        let levels = lanes.iter().map(|l| l.plans().len()).max()?;
        let of = |l: usize| sum_of(lanes.iter().filter_map(|lane| lane.plans().get(l)).map(|p| [p.moved(), p.candidates]));
        Some((0..levels).map(of).collect())
    }
    // ==================== load movement: end

    /// Cells of the box at level 0.
    pub fn box_cells(&self) -> [usize; 3] {
        self.geo.n
    }

    pub fn step(&mut self) -> Result<(), SimError> {
        self.apply_commands()?;
        // ==================== load movement: begin (amr_pool.md 14.40)
        match &mut self.transit {
            Some(t) => comp_devices::step_transit(&mut dyns(&mut self.devs), &self.links, &mut t.lanes)?,
            None => comp_devices::step(&mut dyns(&mut self.devs), &self.links)?,
        }
        // ==================== load movement: end
        self.step += 1;
        Ok(())
    }

    /// Puts the commanded values of the present step into effect (spec 19.2): the body force
    /// of the frame on every level, the face values and the layers' targets, on every device.
    /// A second call changes nothing.
    fn apply_commands(&mut self) -> Result<(), SimError> {
        self.commands.advance(self.step)?;
        let accel = self.commands.accel(self.step)?;
        let op = self.commands.open_params(self.step)?;
        for d in self.devs.iter_mut() {
            on_pool!(d, p => {
                p.dev.ms.set_force(&Force::uniform(accel))?;
                if let Some(o) = &mut p.dev.hook.0 {
                    o.set_params(&op)?;
                }
            });
        }
        Ok(())
    }

    /// The start-up ramp and the schedule.
    pub fn commands(&self) -> &CompCommands {
        &self.commands
    }

    // ==================== compressible initial: begin (spec 20.3)
    /// The log lines of `[initial]`: the points taken and how the cells of all levels got
    /// their values (empty without one).
    pub fn initial_summary(&self) -> &[String] {
        &self.initial_summary
    }
    // ==================== compressible initial: end

    pub fn step_count(&self) -> u64 {
        self.step
    }

    /// Simulated time in s.
    pub fn time(&self) -> f64 {
        self.step as f64 * self.units.dt0
    }

    pub fn units(&self) -> &CompUnits {
        &self.units
    }

    /// Levels present now.
    pub fn levels(&self) -> usize {
        self.real_patches.len()
    }

    /// Real patches per level (boundary patches not included).
    pub fn real_patches(&self) -> &[u64] {
        &self.real_patches
    }

    // ==================== kept walls: begin (amr_pool.md 14.44, C-D72)
    /// Whether the regrids keep the walls' parts when they would be split from the same cuts
    /// and slots (C-D72, on by default; off to compare with the parts made anew).
    pub fn set_keep_walls(&mut self, keep: bool) {
        self.keep_walls = keep;
    }

    /// Regrids that kept the walls' parts (C-D72).
    pub fn walls_kept(&self) -> u64 {
        self.walls_kept
    }

    // ==================== kept wall distances: begin (amr_pool.md 14.65, C-D97)
    /// Whether the regrids write the wall distance only where a device holds a patch in another
    /// slot than before (C-D97, on by default; off to compare with every distance written anew).
    pub fn set_keep_distances(&mut self, keep: bool) {
        self.keep_distances = keep;
    }

    /// The patches whose wall distance the last regrid wrote (C-D97).
    pub fn distance_patches(&self) -> u64 {
        self.distance_patches
    }
    // ==================== kept wall distances: end

    /// The wall-clock seconds of the stages of the last regrid, in their order (14.44).
    pub fn regrid_stages(&self) -> &[(&'static str, f64)] {
        &self.regrid_stages
    }
    // ==================== kept walls: end

    /// Regrids done since the start of the case.
    pub fn regrids(&self) -> u64 {
        self.regrids
    }

    /// The devices, in the order of the cuts.
    pub fn devices(&self) -> &[PoolDevice] {
        &self.kinds
    }

    // ==================== placement: begin (amr_pool.md 14.39)
    /// What the patches are placed by: the level-0 cell updates per second measured on each
    /// device, or the shares given (C-D39, C-D51).
    pub fn speeds(&self) -> &[f64] {
        &self.rule.speed
    }

    /// The data slots of each device's pool now.
    pub fn pool_slots(&self) -> &[u64] {
        &self.slots
    }

    /// Whether the pool of each device was made whole at the start and never grows (C-D49).
    pub fn pools_fixed(&self) -> &[bool] {
        &self.rule.fixed
    }

    /// Patches of the present list each device owns.
    pub fn owned_patches(&self) -> Vec<u64> {
        let mut n = vec![0u64; self.kinds.len()];
        for &o in &self.layout.owner {
            n[usize::from(o)] += 1;
        }
        n
    }

    // ==================== fine levels by the pools: begin (amr_pool.md 14.48, C-D77)
    /// Patches above level 0 of the present list each device owns.
    pub fn owned_above_level_0(&self) -> Vec<u64> {
        let mut n = vec![0u64; self.kinds.len()];
        for (&o, &l) in self.layout.owner.iter().zip(&self.layout.level) {
            if l > 0 {
                n[usize::from(o)] += 1;
            }
        }
        n
    }
    // ==================== fine levels by the pools: end

    // ==================== the levels of the walls first: begin (amr_pool.md 14.63, C-D95)
    /// Patches of the present list each device owns on every level: `[device][level]`.
    pub fn owned_by_level(&self) -> Vec<Vec<u64>> {
        let mut n = vec![vec![0u64; self.levels()]; self.kinds.len()];
        for (&o, &l) in self.layout.owner.iter().zip(&self.layout.level) {
            n[usize::from(o)][usize::from(l)] += 1;
        }
        n
    }
    // ==================== the levels of the walls first: end

    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    /// The patches of the own set (the wall region, C-D96) each device owns, and those the set
    /// holds; `None` without one.
    pub fn owned_of_own_set(&self) -> Option<(Vec<u64>, u64)> {
        let set = self.cuts.own()?;
        let mut n = vec![0u64; self.kinds.len()];
        for k in 0..self.layout.owner.len() {
            if usize::from(self.layout.level[k]) == set.level() && set.contains(self.layout.key[k]) {
                n[usize::from(self.layout.owner[k])] += 1;
            }
        }
        Some((n, set.keys().len() as u64))
    }
    // ==================== own set of a level: end

    /// Patches of the present list each device holds a slot for: its own and its copies of
    /// other devices'.
    pub fn held_patches(&self) -> Vec<u64> {
        self.layout
            .slot
            .iter()
            .map(|s| s.iter().filter(|&&v| v != u64::MAX).count() as u64)
            .collect()
    }

    /// Regrids that moved the cuts between the devices (C-D51).
    pub fn recuts(&self) -> u64 {
        self.recuts
    }

    /// Regrids that lowered their cell budget for the patches to fit the pools, and those
    /// among them that left the mesh as it was (C-D52).
    pub fn back_offs(&self) -> (u64, u64) {
        (self.lowered, self.held)
    }
    // ==================== placement: end

    /// Whether a GPU steps patches.
    pub fn on_gpu(&self) -> bool {
        self.kinds.iter().any(|k| matches!(k, PoolDevice::Gpu(_)))
    }

    pub fn device_name(&self) -> String {
        self.kinds.iter().map(|k| k.name(self.threads)).collect::<Vec<_>>().join(" + ")
    }

    pub fn int_arithmetic(&self) -> bool {
        self.setup.params[0].int_arithmetic()
    }

    /// The parity of every level.
    pub fn parities(&self) -> Vec<u8> {
        on_pool!(&self.devs[0], p => (0..p.dev.ms.derived().n_levels()).map(|l| p.dev.ms.parity(l)).collect())
    }

    /// The range record of every device together (14.18).
    pub fn range_record(&mut self) -> Result<u32, SimError> {
        Ok(comp_devices::range_record(&mut dyns(&mut self.devs))?)
    }

    /// The open boundaries' counters of the box (zeros without open faces).
    pub fn counters(&mut self) -> Result<Counters, SimError> {
        Ok(self.open_snapshot()?.map(|s| counters_of(&s)).unwrap_or_default())
    }

    /// The open boundaries' integrals and counters of the whole tables: the devices' parts
    /// joined (`None` without open faces).
    fn open_snapshot(&mut self) -> Result<Option<OpenSnapshot>, SimError> {
        let mut parts = Vec::with_capacity(self.devs.len());
        for d in self.devs.iter_mut() {
            let s = on_pool!(d, p => match &mut p.dev.hook.0 {
                Some(o) => Some(o.snapshot(&mut p.dev.ex, &mut p.dev.f)?),
                None => None,
            });
            match s {
                Some(s) => parts.push(s),
                None => return Ok(None),
            }
        }
        let tables: Vec<_> = self
            .devs
            .iter()
            .map(|d| on_pool!(d, p => p.dev.hook.0.as_ref().map(|o| (o.tables().clone(), o.part().clone()))))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| SimError::Invalid("open boundaries on some devices only".into()))?;
        let refs: Vec<_> = tables.iter().zip(&parts).map(|((_, part), s)| (part, s)).collect();
        Ok(Some(join_snapshots(&tables[0].0, &refs)?))
    }

    // ==================== pieces of the patch list: begin (amr_pool.md 14.39, C-D53)
    /// The rows `what.rows` of the patches `at` (list positions) as the outputs, samples and
    /// checkpoints read them (C-D40), without a host copy of the fields: `visit` gets the
    /// patches a piece of [`PIECE_PATCHES`] at a time, in the order of `at`, every patch from
    /// the device that owns it. With `what.current` M of every patch is brought to the present
    /// state first, and the table nodes of the bodies at that state are returned in table order
    /// with ℓ_w.
    fn pieces(
        &mut self,
        what: Read<'_>,
        at: &[usize],
        visit: &mut dyn FnMut(&Piece<'_>) -> Result<(), SimError>,
    ) -> Result<Option<(Vec<NodeValues>, usize)>, SimError> {
        if what.current {
            comp_devices::current(&mut dyns(&mut self.devs), &self.links)?;
        }
        let layout = self.layout.clone();
        // ==================== compressible pool walls: begin (amr_pool.md 14.26, 14.32)
        // the table nodes at the present state, from their owners
        let mut nodes = None;
        if what.current {
            let mut fresh: Vec<Vec<(u32, NodeValues)>> = Vec::with_capacity(self.devs.len());
            let mut table = None;
            for d in self.devs.iter_mut() {
                on_pool!(d, p => {
                    let CompDevice { ex, f, ms, hook } = &mut p.dev;
                    match &mut hook.1 {
                        Some(w) => {
                            let (_, own) = w.state_own(ex, f, ms)?;
                            // M of the masked cells as the macroscopic pass of the other cells of
                            // ℓ_w gives it: u = kick(w) with the level's force (force.md 2.3)
                            let force = *ms.force(w.level());
                            w.refresh_nodes(&own, &force);
                            fresh.push(w.fresh().to_vec());
                            table = Some((w.nodes(), w.level()));
                        }
                        None => fresh.push(Vec::new()),
                    }
                });
            }
            if let Some((n, level)) = table {
                let parts: Vec<&[(u32, NodeValues)]> = fresh.iter().map(|v| &v[..]).collect();
                nodes = Some((join_fresh(n, &parts)?, level));
            }
        }
        let bodies = what.walls && on_pool!(&self.devs[0], p => p.dev.hook.1.is_some());
        // ==================== compressible pool walls: end
        // the kernel tables of the devices and their slots back to list positions
        let mut tables: Vec<Vec<i64>> = Vec::new();
        let mut back: Vec<Vec<i64>> = Vec::new();
        if what.neighbours {
            for (o, d) in self.devs.iter_mut().enumerate() {
                let t = on_pool!(d, p => {
                    let ex = &mut p.dev.ex;
                    let slots = ex.hwm(PoolKind::Slots)?;
                    ex.get_table(Table::Nbr, 0, slots * NBR as u64)?
                });
                let mut b = vec![-1i64; t.len() / NBR];
                for (k, &s) in layout.slot[o].iter().enumerate() {
                    if s != u64::MAX
                        && let Some(e) = b.get_mut(s as usize)
                    {
                        *e = k as i64;
                    }
                }
                tables.push(t);
                back.push(b);
            }
        }
        let mut host = CompStepFields::new_aa(at.len().min(PIECE_PATCHES) as u64);
        if sa_rows(what.rows) {
            host.comp.enable_sa();
        }
        if sst_rows(what.rows) {
            host.comp.enable_sst();
        }
        for chunk in at.chunks(PIECE_PATCHES) {
            let n = chunk.len();
            let mut pos: Vec<usize> = chunk.to_vec();
            let mut nbr: Vec<i64> = Vec::new();
            if what.neighbours {
                let mut local: HashMap<usize, i64> = pos.iter().enumerate().map(|(j, &k)| (k, j as i64)).collect();
                nbr = vec![-1; n * NBR];
                for j in 0..n {
                    let (o, s) = layout.home(pos[j]);
                    for i in 0..NBR {
                        let ns = tables[o].get(s as usize * NBR + i).copied().unwrap_or(-1);
                        if ns < 0 {
                            continue;
                        }
                        let g = back[o].get(ns as usize).copied().unwrap_or(-1);
                        if g < 0 {
                            continue;
                        }
                        nbr[j * NBR + i] = *local.entry(g as usize).or_insert_with(|| {
                            pos.push(g as usize);
                            pos.len() as i64 - 1
                        });
                    }
                }
            }
            if host.n_slots() < pos.len() as u64 {
                host.grow(pos.len() as u64);
            }
            let mut marks = bodies.then(|| Marks::new(pos.len()));
            for (o, d) in self.devs.iter_mut().enumerate() {
                let (mut from, mut to) = (Vec::new(), Vec::new());
                for (j, &k) in pos.iter().enumerate() {
                    if usize::from(layout.owner[k]) == o {
                        from.push(layout.slot[o][k]);
                        to.push(j as u64);
                    }
                }
                if from.is_empty() {
                    continue;
                }
                on_pool!(d, p => {
                    let CompDevice { ex, f, ms, hook } = &mut p.dev;
                    let packed = ex.comp_gather(f, what.rows, &from)?;
                    host.put_rows(what.rows, &to, &packed)?;
                    drop(packed);
                    // ==================== compressible pool walls: begin (amr_pool.md 14.26, 14.32)
                    if let (Some(m), Some(w)) = (&mut marks, &hook.1) {
                        // the masked cells of the piece's own patches from the present state
                        let own: Vec<usize> = (0..from.len()).filter(|&i| (to[i] as usize) < n).collect();
                        let masked: Vec<usize> = own.iter().copied().filter(|&i| w.masked(from[i] as usize)).collect();
                        if !masked.is_empty() {
                            let slots: Vec<u64> = masked.iter().map(|&i| from[i]).collect();
                            let there: Vec<u64> = masked.iter().map(|&i| to[i]).collect();
                            let packed = ex.comp_gather(f, &MASKED_ROWS, &slots)?;
                            host.put_rows(&MASKED_ROWS, &there, &packed)?;
                            let force = *ms.force(w.level());
                            for (&s, &t) in slots.iter().zip(&there) {
                                w.refresh_slot(s as usize, &mut host, t as usize, &force);
                            }
                        }
                        for i in own {
                            m.take(w.marks_ref(), from[i] as usize, to[i] as usize);
                        }
                    }
                    // ==================== compressible pool walls: end
                });
            }
            visit(&Piece {
                layout: &layout,
                at: &pos,
                n,
                host: &host,
                nbr: &nbr,
                marks: marks.as_ref(),
            })?;
        }
        Ok(nodes)
    }

    /// The list positions of the real patches; with `boxed` without the level-0 patches of the
    /// boundary layer.
    fn real_positions(&self, boxed: bool) -> Vec<usize> {
        let (layout, geo) = (&self.layout, &self.geo);
        layout
            .with_role(REAL)
            .filter(|&k| !(boxed && layout.level[k] == 0 && !geo.in_box(layout.key[k])))
            .collect()
    }
    // ==================== pieces of the patch list: end

    /// The state of the box cells of level 0 after an even number of steps, in the order of
    /// the cells `x + n_x (y + n_y z)`: raw F, A, E (the comparison with the single level,
    /// spec 18.8 P1). Refuses an odd step (AA swapped layout) and a refined grid.
    pub fn level0_state(&mut self) -> Result<(Vec<u64>, Vec<f64>, Vec<i64>), SimError> {
        if self.step % 2 == 1 || self.levels() != 1 {
            return Err(SimError::Invalid("level0_state: an even step on one level only".into()));
        }
        let geo = self.geo;
        self.apply_commands()?;
        let n = geo.n;
        let cells = n[0] * n[1] * n[2];
        let (mut f, mut a, mut e) = (vec![0u64; cells * Q], vec![0.0; cells], vec![0i64; cells]);
        let at = self.real_positions(true);
        self.pieces(Read::current(&[CompRows::F(0), CompRows::A, CompRows::E]), &at, &mut |p| {
            let host = p.host;
            for s in 0..p.n {
                let c0 = Geo::coords(0, p.layout.key[p.at[s]]);
                for c in 0..PATCH_CELLS {
                    let x: [usize; 3] = std::array::from_fn(|ax| {
                        (i64::from(c0[ax]) * PATCH_N - geo.pad[ax] + ((c >> (2 * ax)) & 3) as i64) as usize
                    });
                    let i = x[0] + n[0] * (x[1] + n[1] * x[2]);
                    for q in 0..Q {
                        f[i * Q + q] = host.f[0][(s * Q + q) * PATCH_CELLS + c];
                    }
                    a[i] = host.comp.a[s * PATCH_CELLS + c];
                    e[i] = host.comp.e[s * PATCH_CELLS + c];
                }
            }
            Ok(())
        })?;
        Ok((f, a, e))
    }

    /// The raw state of every real patch at an even step (every level at parity 0), sorted by
    /// level and Morton key: F, A, E and the energy remainders (spec 18.8 P3, P4 compare runs
    /// with it; the slots a patch has and the devices do not enter).
    pub fn patch_states(&mut self) -> Result<Vec<PatchState>, SimError> {
        if self.step % 2 == 1 {
            return Err(SimError::Invalid("patch_states: an even step only".into()));
        }
        self.apply_commands()?;
        let at = self.real_positions(true);
        let mut out = Vec::with_capacity(at.len());
        let (sa, sst) = (self.setup.sa(), self.setup.sst());
        let rows: &[CompRows] = if sst {
            &[CompRows::F(0), CompRows::State, CompRows::Nt, CompRows::Sst]
        } else if sa {
            &[CompRows::F(0), CompRows::State, CompRows::Nt]
        } else {
            &[CompRows::F(0), CompRows::State]
        };
        self.pieces(Read::current(rows), &at, &mut |p| {
            let host = p.host;
            for s in 0..p.n {
                let k = p.at[s];
                let cells = s * PATCH_CELLS..(s + 1) * PATCH_CELLS;
                out.push(PatchState {
                    level: p.layout.level[k],
                    key: p.layout.key[k],
                    f: host.f[0][s * Q * PATCH_CELLS..(s + 1) * Q * PATCH_CELLS].to_vec(),
                    a: host.comp.a[cells.clone()].iter().map(|v| v.to_bits()).collect(),
                    e: host.comp.e[cells.clone()].to_vec(),
                    r: host.comp.r[cells.clone()].to_vec(),
                    nt: if sa { host.comp.nt[cells].iter().map(|v| v.to_bits()).collect() } else { Vec::new() },
                    sst: if sst {
                        host.comp.sst[2 * s * PATCH_CELLS..2 * (s + 1) * PATCH_CELLS].iter().map(|v| v.to_bits()).collect()
                    } else {
                        Vec::new()
                    },
                });
            }
            Ok(())
        })?;
        out.sort_by_key(|p| (p.level, p.key));
        Ok(out)
    }

    // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
    /// The wall distance of the Spalart-Allmaras model in every real patch as the devices hold
    /// it: level, Morton key and `[64]` distances in cells of the level, sorted by level and
    /// key; empty without the model (the tests compare it with the bodies' own distance and
    /// between devices).
    pub fn wall_distance_states(&mut self) -> Result<Vec<(u8, u64, Vec<f32>)>, SimError> {
        if !self.setup.sa() {
            return Ok(Vec::new());
        }
        self.apply_commands()?;
        let at = self.real_positions(true);
        let mut out = Vec::with_capacity(at.len());
        self.pieces(Read::rows(&[CompRows::Dist]), &at, &mut |p| {
            for s in 0..p.n {
                let k = p.at[s];
                out.push((p.layout.level[k], p.layout.key[k], p.host.comp.dist[s * PATCH_CELLS..(s + 1) * PATCH_CELLS].to_vec()));
            }
            Ok(())
        })?;
        out.sort_by_key(|p| (p.0, p.1));
        Ok(out)
    }

    // ==================== kept wall distances: begin (amr_pool.md 14.65, C-D97)
    /// The patches whose wall distance on a device that holds them is not the one of their cell
    /// centres ([`WallPlan::cell_distances`]) to the bit, counted once for every device, over
    /// every patch of the list, copies and ghosts too: 0 at the start and after any regrid (the
    /// tests' check of C-D97). 0 without the model or without bodies.
    pub fn wall_distance_faults(&mut self) -> Result<u64, SimError> {
        if !self.setup.sa() {
            return Ok(0);
        }
        self.apply_commands()?;
        let layout = self.layout.clone();
        let Some(w) = self.setup.walls.as_ref() else {
            return Ok(0);
        };
        let mut dy = dyns(&mut self.devs);
        let all: Vec<usize> = (0..layout.len()).collect();
        let mut want = vec![0f32; all.len().min(PIECE_PATCHES) * PATCH_CELLS];
        let mut faults = 0u64;
        for piece in all.chunks(PIECE_PATCHES) {
            let patches: Vec<(u8, [u32; 3])> =
                piece.iter().map(|&k| (layout.level[k], Geo::coords(layout.level[k], layout.key[k]))).collect();
            let want = &mut want[..piece.len() * PATCH_CELLS];
            w.cell_distances(&patches, want);
            for (d, slot) in layout.slot.iter().enumerate() {
                let held: Vec<usize> = (0..piece.len()).filter(|&j| slot[piece[j]] != u64::MAX).collect();
                if held.is_empty() {
                    continue;
                }
                let slots: Vec<u64> = held.iter().map(|&j| slot[piece[j]]).collect();
                let packed = dy[d].gather(&[CompRows::Dist], &slots)?;
                for (got, &j) in packed.as_chunks::<{ 4 * PATCH_CELLS }>().0.iter().zip(&held) {
                    let want = &want[j * PATCH_CELLS..(j + 1) * PATCH_CELLS];
                    let same = got.as_chunks::<4>().0.iter().zip(want).all(|(g, v)| *g == v.to_ne_bytes());
                    faults += u64::from(!same);
                }
            }
        }
        Ok(faults)
    }
    // ==================== kept wall distances: end
    // ==================== turbulence: end

    // ==================== k-omega SST: begin (docs/spec/turbulence.md 14.6)
    /// `k` and `omega` of the k-omega SST model from the `nu~` of the Spalart-Allmaras model
    /// that a restore left in the row of `k` (a file of that model, turbulence.md 14.6). With
    /// the eddy viscosity `nu_t = nu~ f_v1` of the file and the strain rate `S` of the present
    /// state a fluid cell takes `omega = max(omega_amb, S / sqrt(beta*))`, where the production
    /// of `k` equals its dissipation, and `k = max(k_amb, nu_t omega)`: the eddy viscosity of
    /// the first step is that of the file wherever the file's is above the free stream's.
    /// `S F2` starts at zero. The cells without fluid hold the free stream, as the table nodes
    /// do: the wall stage gives the nodes that see a wall their values in the first step, and
    /// the step fills the ghosts. Returns the fluid cells and those whose `omega` is above the
    /// free stream's.
    fn sst_from_nu_tilde(&mut self) -> Result<(u64, u64), SimError> {
        // patches of a pass: their values go to the devices before the next are read
        const CHUNK: usize = 2048;
        let p0 = self.setup.params[0];
        let par = self.setup.reference;
        let (k_amb, w_amb) = (p0.sst_k, p0.sst_omega * p0.sa_scale);
        let per_strain = 1.0 / lbm_wall::sst::BETA_STAR.sqrt();
        let layout = self.layout.clone();
        let at: Vec<usize> = (0..layout.len()).filter(|&k| layout.role[k] != GHOST).collect();
        let read = [CompRows::M, CompRows::Flags, CompRows::Nt];
        let write = [CompRows::Nt, CompRows::Sst];
        let mut made = CompStepFields::new_aa(at.len().min(CHUNK) as u64);
        made.comp.enable_sst();
        let (mut cells, mut above) = (0u64, 0u64);
        for (i, chunk) in at.chunks(CHUNK).enumerate() {
            // M of the present state once: the rows written here are not among those it is made of
            let what = Read {
                rows: &read,
                current: i == 0,
                walls: false,
                neighbours: true,
            };
            let mut done = 0usize;
            self.pieces(what, chunk, &mut |p| {
                let host = p.host;
                let m_of = |slot: usize, row: usize, c: usize| host.comp.m[(slot * M_ROWS + row) * PATCH_CELLS + c];
                let fluid = |slot: usize, c: usize| host.comp.flags.get(slot * PATCH_CELLS + c).copied().unwrap_or(FLAG_INACTIVE) == 0;
                // the neighbour of cell `c` of `slot` one cell along `d` (-1 or +1) on axis `a`
                let neighbour = |slot: usize, c: usize, a: usize, d: i64| -> Neighbor<f64> {
                    let mut x = [(c & 3) as i64, ((c >> 2) & 3) as i64, (c >> 4) as i64];
                    x[a] += d;
                    let mut s = slot;
                    if x[a] < 0 || x[a] >= PATCH_N {
                        let mut off = [1usize; 3];
                        off[a] = if x[a] < 0 { 0 } else { 2 };
                        let k = off[0] + 3 * off[1] + 9 * off[2];
                        let ns = p.nbr.get(slot * NBR + k).copied().unwrap_or(-1);
                        if ns < 0 {
                            return Neighbor::Missing;
                        }
                        s = ns as usize;
                        x[a] = x[a].rem_euclid(PATCH_N);
                    }
                    let cn = (x[0] + 4 * x[1] + 16 * x[2]) as usize;
                    if !fluid(s, cn) {
                        return Neighbor::Missing;
                    }
                    Neighbor::Fluid {
                        drho: m_of(s, 0, cn),
                        u: [m_of(s, 1, cn), m_of(s, 2, cn), m_of(s, 3, cn)],
                    }
                };
                for slot in 0..p.n {
                    let j = done + slot;
                    // the strain rate in the time units of level 0, as omega is stored
                    let scale = f64::from(p.layout.level[p.at[slot]]).exp2();
                    for c in 0..PATCH_CELLS {
                        let (mut k, mut w) = (k_amb, w_amb);
                        if fluid(slot, c) {
                            let (rho, theta) = (1.0 + m_of(slot, 0, c), m_of(slot, COMP_M_THETA, c));
                            let u = [m_of(slot, 1, c), m_of(slot, 2, c), m_of(slot, 3, c)];
                            let minus: [Neighbor<f64>; 3] = std::array::from_fn(|a| neighbour(slot, c, a, -1));
                            let plus: [Neighbor<f64>; 3] = std::array::from_fn(|a| neighbour(slot, c, a, 1));
                            let g = velocity_gradient(&u, &minus, &plus);
                            let mut s2 = 0.0;
                            for a in 0..3 {
                                for b in 0..3 {
                                    let s = 0.5 * (g[a][b] + g[b][a]);
                                    s2 += s * s;
                                }
                            }
                            let strain = (2.0 * s2).sqrt() * scale;
                            let nu = lbm_comp::thermo::kinematic_viscosity(&par, rho, theta);
                            let nu_t = lbm_comp::sa::eddy_viscosity(lbm_comp::sa::floor0(host.comp.nt[slot * PATCH_CELLS + c]), nu);
                            if strain.is_finite() && nu_t.is_finite() {
                                w = w_amb.max(strain * per_strain);
                                k = k_amb.max(nu_t * w);
                            }
                            cells += 1;
                            above += u64::from(w > w_amb);
                        }
                        made.comp.nt[j * PATCH_CELLS + c] = k;
                        made.comp.sst[(2 * j + comp::SST_OMEGA) * PATCH_CELLS + c] = w;
                        made.comp.sst[(2 * j + comp::SST_SF) * PATCH_CELLS + c] = 0.0;
                    }
                }
                done += p.n;
                Ok(())
            })?;
            // to every device that holds the patch
            let mut dy = dyns(&mut self.devs);
            for (d, slot) in layout.slot.iter().enumerate() {
                let (mut from, mut to) = (Vec::new(), Vec::new());
                for (j, &k) in chunk.iter().enumerate() {
                    if slot[k] != u64::MAX {
                        from.push(j as u64);
                        to.push(slot[k]);
                    }
                }
                if !from.is_empty() {
                    let packed = made.take_rows(&write, &from)?;
                    dy[d].scatter(&write, &to, &packed)?;
                }
            }
        }
        Ok((cells, above))
    }
    // ==================== k-omega SST: end

    /// Mass, momentum and total energy of the real fluid cells of every level in level-0 cell
    /// volumes (spec 18.6), with the temperature range and the largest Mach number.
    pub fn sample(&mut self) -> Result<CompSample, SimError> {
        let (gamma, finest, step, time) = (self.units.gamma, u32::from(self.setup.finest), self.step, self.time());
        self.apply_commands()?;
        // the velocity at the time of the step (docs/spec/force.md 3.1)
        let tvs = self.time_velocities();
        let mut mass = CompensatedSum::default();
        let mut momentum = [CompensatedSum::default(); 3];
        let mut energy: i128 = 0;
        let mut s = CompSample {
            step,
            time,
            theta_min: f64::INFINITY,
            theta_max: f64::NEG_INFINITY,
            finite: true,
            ..CompSample::default()
        };
        let at = self.real_positions(false);
        let rows = [CompRows::M, CompRows::Flags, CompRows::E, CompRows::R];
        // the masked cells of the bodies take M from the present state (the macroscopic pass
        // skips them)
        let what = Read { walls: true, ..Read::current(&rows) };
        let nodes = self.pieces(what, &at, &mut |p| {
            let host = p.host;
            for slot in 0..p.n {
                let k = p.at[slot];
                let l = u32::from(p.layout.level[k]);
                let vol = (-3.0 * f64::from(l)).exp2();
                let n_l = 1i128 << (3 * (finest - l));
                let tv = &tvs[(l as usize).min(tvs.len() - 1)];
                let origin = Geo::coords(p.layout.level[k], p.layout.key[k]).map(|v| v as i32);
                for c in 0..PATCH_CELLS {
                    let i = slot * PATCH_CELLS + c;
                    if host.comp.flags[i] != 0 {
                        continue;
                    }
                    let m = |row: usize| host.comp.m[(slot * M_ROWS + row) * PATCH_CELLS + c];
                    let (drho, u, theta) = (m(0), tv.at_cell(origin, c as u32, [m(1), m(2), m(3)]), m(COMP_M_THETA));
                    let rho = 1.0 + drho;
                    if !(rho > 0.0 && theta > 0.0 && rho.is_finite() && theta.is_finite()) || u.iter().any(|v| !v.is_finite()) {
                        s.finite = false;
                        continue;
                    }
                    mass.add(vol * drho);
                    for a in 0..3 {
                        momentum[a].add(vol * rho * u[a]);
                    }
                    s.theta_min = s.theta_min.min(theta);
                    s.theta_max = s.theta_max.max(theta);
                    let speed = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
                    s.mach_max = s.mach_max.max(speed / (gamma * theta / 3.0).sqrt());
                    let e = host.comp.e[i];
                    if e == ENERGY_NONE {
                        s.cells_without_energy += 1;
                    } else {
                        energy += i128::from(e) * n_l + i128::from(host.comp.r[i]);
                    }
                }
            }
            Ok(())
        })?;
        // ==================== compressible pool walls: begin (amr_pool.md 14.26)
        // the table nodes with their fluid volumes; their stored energies are V E
        if let Some((nodes, level)) = &nodes {
            let ns = node_sums(nodes, *level, finest as usize, gamma);
            for (dm, dj) in &ns.terms {
                mass.add(*dm);
                for a in 0..3 {
                    momentum[a].add(dj[a]);
                }
            }
            energy += ns.energy;
            s.cells_without_energy += ns.without_energy;
            s.theta_min = s.theta_min.min(ns.theta_min);
            s.theta_max = s.theta_max.max(ns.theta_max);
            s.mach_max = s.mach_max.max(ns.mach_max);
            s.finite &= ns.finite;
        }
        // ==================== compressible pool walls: end
        s.mass = mass.value();
        s.momentum = momentum.map(|m| m.value());
        let n0 = (3.0 * f64::from(finest)).exp2();
        s.energy = energy as f64 / n0 * (-ENERGY_FRAC as f64).exp2();
        Ok(s)
    }

    /// The exact total energy `sum ((E + h) N_l + r)` of the real fluid cells (`amr_pool.md`
    /// 14.5, 13.8), `h = KE(rho, pend(w)) - KE(rho, w)` the level difference of the force the
    /// stored distributions carry (`docs/spec/force.md` 2.3, 0 without one): the regrids keep
    /// it with a body force. `None` while a cell has none, or while the distributions carry a
    /// force and level 0 holds the swapped layout of an odd step (AA, 14.16).
    pub fn energy_units(&mut self) -> Result<Option<i128>, SimError> {
        let finest = u32::from(self.setup.finest);
        self.apply_commands()?;
        // ==================== regrid E + h: begin (docs/spec/force.md 3)
        let params: Vec<CompParams> =
            on_pool!(&self.devs[0], p => (0..p.dev.ms.derived().n_levels()).map(|l| *p.dev.ms.params(l)).collect());
        let debt = params.iter().any(|p| p.force.prev != Force::NONE);
        if debt && self.parities().iter().any(|&p| p != 0) {
            return Ok(None);
        }
        let slots = if self.int_arithmetic() {
            Storage::Fx64 { frac: INT_BITS as u8 }
        } else {
            self.storage
        };
        // ==================== regrid E + h: end
        let mut rows = vec![CompRows::Flags, CompRows::E, CompRows::R];
        if debt {
            rows.push(CompRows::F(0));
        }
        let at = self.real_positions(false);
        let mut sum = 0i128;
        // a cell without energy: the sum is none
        let mut none = false;
        let (mut bits, mut f) = ([0u64; Q], [0.0f64; Q]);
        let nodes = self.pieces(Read::current(&rows), &at, &mut |p| {
            if none {
                return Ok(());
            }
            let host = p.host;
            for slot in 0..p.n {
                let k = p.at[slot];
                let l = usize::from(p.layout.level[k]);
                let n_l = 1i128 << (3 * (finest - u32::from(p.layout.level[k])));
                let origin = Geo::coords(p.layout.level[k], p.layout.key[k]).map(|v| v as i32);
                for c in 0..PATCH_CELLS {
                    let i = slot * PATCH_CELLS + c;
                    if host.comp.flags[i] != 0 {
                        continue;
                    }
                    if host.comp.e[i] == ENERGY_NONE {
                        none = true;
                        return Ok(());
                    }
                    // ==================== regrid E + h: begin (docs/spec/force.md 3)
                    let mut h = 0i64;
                    if debt {
                        // F at parity 0, the cell centre in the frame of the pool tree (force.md 5.2)
                        let prm = &params[l.min(params.len() - 1)];
                        for (q, b) in bits.iter_mut().enumerate() {
                            *b = host.f[0][(slot * Q + q) * PATCH_CELLS + c];
                        }
                        cell::decode(slots, &bits, &mut f)?;
                        let x = prm.force.centre(origin, c as u32);
                        h = comp::level::level_debt(prm, &f, &x)?;
                        if h == ENERGY_NONE {
                            none = true;
                            return Ok(());
                        }
                    }
                    // ==================== regrid E + h: end
                    sum += (i128::from(host.comp.e[i]) + i128::from(h)) * n_l + i128::from(host.comp.r[i]);
                }
            }
            Ok(())
        })?;
        if none {
            return Ok(None);
        }
        // ==================== compressible pool walls: begin (amr_pool.md 14.26)
        // `sum V E N_ℓw` of the table nodes (no regrid moves them: their h stays and is left out)
        if let Some((nodes, level)) = &nodes {
            let n_l = 1i128 << (3 * (finest as usize - level));
            for node in nodes {
                if node.e == ENERGY_NONE {
                    return Ok(None);
                }
                sum += i128::from(node.e) * n_l;
            }
        }
        // ==================== compressible pool walls: end
        Ok(Some(sum))
    }

    // ==================== output velocity V: begin (docs/spec/force.md 3.1)
    /// What turns the velocity of M of each level into the velocity at the time of the step:
    /// the levels' force steps, which the macroscopic passes of [`Self::pieces`] take (call
    /// after [`Self::apply_commands`]).
    fn time_velocities(&self) -> Vec<TimeVelocity> {
        on_pool!(&self.devs[0], p => (0..p.dev.ms.derived().n_levels()).map(|l| TimeVelocity::new(p.dev.ms.force(l))).collect())
    }
    // ==================== output velocity V: end

    /// The output values of the real patches of every level in SI units (spec 18.6), with the
    /// velocities at the time of the step (`docs/spec/force.md` 3.1). With `slice` (its plane
    /// and its drawing options) only the patches the plot of the slice needs and only the
    /// fields of `fields` (C-D53, C-D76: the image is the one of every patch); without the
    /// options every patch the plane cuts.
    fn outputs(&mut self, config: &Config, fields: &[Field], slice: Option<(Plane, Option<&lbm_io::SliceOptions>)>) -> Result<Outputs, SimError> {
        let plane = slice.map(|s| s.0);
        let (u, geo, dx0, min) = (self.units, self.geo, self.dx0, self.min);
        self.apply_commands()?;
        // the velocity at the time of the step (docs/spec/force.md 3.1)
        let tvs = self.time_velocities();
        let tv_of = |l: usize| tvs[l.min(tvs.len() - 1)];
        let positions = tvs.iter().any(|t| t.needs_position());
        let layout = self.layout.clone();
        let mut real: Vec<usize> = layout.with_role(REAL).collect();
        let mut patches = Vec::with_capacity(real.len());
        let mut hidden = Vec::with_capacity(real.len());
        for &k in &real {
            let l = i32::from(layout.level[k]);
            let dx = dx0 * (-f64::from(l)).exp2();
            let c = Geo::coords(l as u8, layout.key[k]);
            patches.push(PatchGeom {
                origin: [0, 1, 2].map(|a| min[a] + f64::from(c[a]) * PATCH_N as f64 * dx - geo.pad[a] as f64 * dx0),
                dx,
                level: l as u8,
            });
            hidden.push(l == 0 && !geo.in_box(layout.key[k]));
        }
        if let Some((plane, options)) = slice {
            // ==================== slice view: begin (amr_pool.md 14.46, C-D76)
            // the patches the plot shows (its window), not every patch the plane cuts; a plot
            // that shows none is drawn from the plane's patches as before (an empty canvas)
            let set = PatchSet::new(&patches).with_hidden(&hidden);
            let mut on = match options {
                Some(o) => lbm_io::slice::patches_in_view(&set, plane, o)?,
                None => Vec::new(),
            };
            if on.is_empty() {
                on = lbm_io::slice::patches_on_plane(&set, plane)?;
            }
            // ==================== slice view: end
            real = on.iter().map(|&j| real[j]).collect();
            patches = on.iter().map(|&j| patches[j]).collect();
            hidden = vec![false; real.len()];
        }
        let np = real.len();
        let len = np * PATCH_CELLS;
        // a slice computes the fields it draws
        let asked = |any: &[Field]| plane.is_none() || fields.iter().any(|f| any.contains(f));
        let sized = |asked: bool, per_cell: usize| vec![0.0; if asked { per_cell * len } else { 0 }];
        let mut flags = vec![FLAG_INACTIVE; len];
        let mut density = sized(asked(&[Field::Density]), 1);
        let mut pressure = sized(asked(&[Field::Pressure]), 1);
        let mut temperature = sized(asked(&[Field::Temperature]), 1);
        let mut mach = sized(plane.is_none(), 1);
        let mut velocity = sized(asked(&[Field::Velocity, Field::VelocityX, Field::VelocityY, Field::VelocityZ]), 3);
        let mut speed = sized(asked(&[Field::VelocityMagnitude]), 1);
        let vs = u.velocity_scale();
        let mut wanted = wanted_of(fields);
        // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
        // with the Spalart-Allmaras model nu~ comes from its field and the eddy viscosity is
        // the model's, `nu~ f_v1`: neither reads the neighbours. A run without the model has
        // no nu~.
        // (with the k-omega SST model k and omega come from their fields and the eddy
        // viscosity is `a1 k / max(a1 omega, S F2)`, turbulence.md 14.8; it has no nu~)
        let (sa, sst) = (self.setup.sa(), self.setup.sst());
        wanted.nu_tilde &= sa && !sst;
        wanted.turbulent_energy &= sst;
        wanted.specific_dissipation &= sst;
        let model_eddy = sa && wanted.eddy_viscosity;
        let model = wanted.nu_tilde || model_eddy || wanted.turbulent_energy || wanted.specific_dissipation;
        let nu0 = self.setup.params[0].nu;
        // what the neighbours of the cells are read for
        let from_gradient = Wanted {
            eddy_viscosity: wanted.eddy_viscosity && !sa,
            ..wanted
        };
        // ==================== turbulence: end
        let mut derived = LevelFields::new(np, wanted);
        let params: Option<RefParams> = match &config.compressible {
            Some(cc) if from_gradient.any() || (model_eddy && !sst) => Some(reference_params(config, cc, &u)),
            _ => None,
        };
        let reference: Option<&RefParams> = if from_gradient.any() { params.as_ref() } else { None };
        let rows: &[CompRows] = if model && sst {
            &[CompRows::M, CompRows::Flags, CompRows::Nt, CompRows::Sst]
        } else if model {
            &[CompRows::M, CompRows::Flags, CompRows::Nt]
        } else {
            &[CompRows::M, CompRows::Flags]
        };
        let what = Read {
            rows,
            current: true,
            walls: true,
            neighbours: reference.is_some(),
        };
        // patches of `real` the pieces before this one held
        let mut done = 0usize;
        self.pieces(what, &real, &mut |p| {
            let host = p.host;
            let m_of = |slot: usize, row: usize, c: usize| host.comp.m[(slot * M_ROWS + row) * PATCH_CELLS + c];
            // the origins of the slots for a force with a position part (the neighbours' included)
            let origin_of = |slot: usize| -> [i32; 3] {
                if !positions {
                    return [0; 3];
                }
                match p.at.get(slot) {
                    Some(&k) => Geo::coords(p.layout.level[k], p.layout.key[k]).map(|v| v as i32),
                    None => [0; 3],
                }
            };
            let v_of = |l: usize, slot: usize, c: usize| -> [f64; 3] {
                tv_of(l).at_cell(origin_of(slot), c as u32, [m_of(slot, 1, c), m_of(slot, 2, c), m_of(slot, 3, c)])
            };
            // the neighbour of cell `c` of `slot` (level `l`) one cell along `d` (-1 or +1) on axis `a`
            let neighbour = |l: usize, slot: usize, c: usize, a: usize, d: i64| -> Neighbor<f64> {
                let mut x = [(c & 3) as i64, ((c >> 2) & 3) as i64, (c >> 4) as i64];
                x[a] += d;
                let mut off = [1usize; 3];
                let mut s = slot;
                if x[a] < 0 || x[a] >= PATCH_N {
                    off[a] = if x[a] < 0 { 0 } else { 2 };
                    let k = off[0] + 3 * off[1] + 9 * off[2];
                    let ns = p.nbr.get(slot * NBR + k).copied().unwrap_or(-1);
                    if ns < 0 {
                        return Neighbor::Missing;
                    }
                    s = ns as usize;
                    x[a] = x[a].rem_euclid(PATCH_N);
                }
                let cn = (x[0] + 4 * x[1] + 16 * x[2]) as usize;
                if host.comp.flags.get(s * PATCH_CELLS + cn).copied().unwrap_or(FLAG_INACTIVE) != 0 {
                    return Neighbor::Missing;
                }
                Neighbor::Fluid {
                    drho: m_of(s, 0, cn),
                    u: v_of(l, s, cn),
                }
            };
            for slot in 0..p.n {
                let j = done + slot;
                if hidden[j] {
                    continue;
                }
                let l = i32::from(p.layout.level[p.at[slot]]);
                let (dx, dt) = (dx0 * (-f64::from(l)).exp2(), u.dt0 * (-f64::from(l)).exp2());
                for c in 0..PATCH_CELLS {
                    // ==================== compressible pool walls: begin (amr_pool.md 14.26)
                    // cells without fluid are solid; a first table node's cell shows the node
                    if host.comp.flags[slot * PATCH_CELLS + c] != 0 {
                        match p.marks.map_or(WallCell::None, |m| m.kind(slot, c)) {
                            WallCell::Solid => {
                                flags[j * PATCH_CELLS + c] = 1;
                                continue;
                            }
                            WallCell::First => {}
                            WallCell::None => continue,
                        }
                    }
                    // ==================== compressible pool walls: end
                    let i = j * PATCH_CELLS + c;
                    flags[i] = FLAG_FLUID;
                    let (drho, uu, theta) = (m_of(slot, 0, c), v_of(l as usize, slot, c), m_of(slot, COMP_M_THETA, c));
                    let rho = 1.0 + drho;
                    if !density.is_empty() {
                        density[i] = u.density * rho;
                    }
                    if !pressure.is_empty() {
                        pressure[i] = u.pressure_to_pa(rho * theta / 3.0);
                    }
                    if !temperature.is_empty() {
                        temperature[i] = u.temperature_of(theta);
                    }
                    let mut s2 = 0.0;
                    for a in 0..3 {
                        if !velocity.is_empty() {
                            velocity[(j * 3 + a) * PATCH_CELLS + c] = uu[a] * vs;
                        }
                        s2 += uu[a] * uu[a];
                    }
                    if !speed.is_empty() {
                        speed[i] = s2.sqrt() * vs;
                    }
                    if !mach.is_empty() {
                        mach[i] = s2.sqrt() / (u.gamma * theta / 3.0).sqrt();
                    }
                    if let Some(par) = reference {
                        let minus: [Neighbor<f64>; 3] = std::array::from_fn(|a| neighbour(l as usize, slot, c, a, -1));
                        let plus: [Neighbor<f64>; 3] = std::array::from_fn(|a| neighbour(l as usize, slot, c, a, 1));
                        let g = velocity_gradient(&uu, &minus, &plus);
                        let mut f = cell_fields(&g, theta, par);
                        if wanted.schlieren {
                            f.schlieren = schlieren(drho, &minus, &plus);
                        }
                        derived.set(j, c, &f.to_si(dx, dt));
                    }
                    // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
                    if model && sst {
                        // the stored k, and omega and S F2 in the time units of level 0 on every
                        // level (turbulence.md 14.8)
                        let k = host.comp.nt[slot * PATCH_CELLS + c];
                        let at = 2 * slot * PATCH_CELLS + c;
                        let (w, sf) = (host.comp.sst[at + comp::SST_OMEGA * PATCH_CELLS], host.comp.sst[at + comp::SST_SF * PATCH_CELLS]);
                        if wanted.turbulent_energy {
                            derived.turbulent_energy[i] = k * vs * vs;
                        }
                        if wanted.specific_dissipation {
                            derived.specific_dissipation[i] = w / u.dt0;
                        }
                        if model_eddy && (w > 0.0 || sf > 0.0) {
                            derived.eddy_viscosity[i] = lbm_comp::sst::eddy_viscosity(k, w, sf) * dx0 * dx0 / u.dt0;
                        }
                    } else if model {
                        // the stored nu~, in the lattice units of level 0 on every level
                        let nt = host.comp.nt[slot * PATCH_CELLS + c];
                        if wanted.nu_tilde {
                            derived.nu_tilde[i] = nt / nu0;
                        }
                        if let (true, Some(par)) = (model_eddy, &params) {
                            let nu = lbm_comp::thermo::kinematic_viscosity(par, rho, theta);
                            derived.eddy_viscosity[i] = lbm_comp::sa::eddy_viscosity(lbm_comp::sa::floor0(nt), nu) * dx0 * dx0 / u.dt0;
                        }
                    }
                    // ==================== turbulence: end
                }
            }
            done += p.n;
            Ok(())
        })?;
        Ok(Outputs {
            patches,
            hidden,
            flags,
            density,
            pressure,
            temperature,
            mach,
            velocity,
            speed,
            derived,
        })
    }

    pub fn write_volume(&mut self, config: &Config, path: &Path) -> Result<Vec<Field>, SimError> {
        let out = self.outputs(config, &config.output.vtk.fields, None)?;
        volume_of(&out, config, path, self.time(), self.step)
    }

    pub fn render_slice(&mut self, slice: &SliceConfig, config: &Config) -> Result<SliceImage, SimError> {
        let out = self.outputs(config, &[slice.field], Some((slice.plane(), Some(&slice.options(None)))))?;
        slice_of(&out, slice, self.time(), self.step)
    }

    /// Writes the slice data file `data` of the current step to `path` (spec 16.10): the
    /// patches its raster shows and the fields it lists, gathered once for all of them.
    pub fn write_slice_data(&mut self, data: &SliceDataConfig, config: &Config, path: &Path) -> Result<(SliceDataSummary, Vec<Field>), SimError> {
        let out = self.outputs(config, &data.fields, Some((data.plane(), Some(&data.options()))))?;
        slice_data_of(&out, data, path, self.time(), self.step)
    }

    // ==================== slice view: begin (amr_pool.md 14.46, C-D76)
    /// [`Self::render_slice`] from every patch the plane cuts, whatever the window shows (the
    /// way before C-D76): the image `render_slice` must give. A check, not for runs.
    pub fn render_slice_whole(&mut self, slice: &SliceConfig, config: &Config) -> Result<SliceImage, SimError> {
        let out = self.outputs(config, &[slice.field], Some((slice.plane(), None)))?;
        slice_of(&out, slice, self.time(), self.step)
    }

    /// The patches of the plot of `slice` and those its plane cuts (C-D76).
    pub fn slice_patches(&mut self, slice: &SliceConfig, config: &Config) -> Result<(usize, usize), SimError> {
        let view = self.outputs(config, &[Field::Level], Some((slice.plane(), Some(&slice.options(None)))))?;
        let whole = self.outputs(config, &[Field::Level], Some((slice.plane(), None)))?;
        Ok((view.patches.len(), whole.patches.len()))
    }
    // ==================== slice view: end

    // ------------------------------------------------------------------ regrids

    /// The regrid interval in level-0 steps (spec 18.4, P-D3): the first entry of
    /// `amr.regrid_interval`, doubled when odd; 0 for none.
    pub fn regrid_interval(config: &Config) -> u64 {
        let i = config.amr.regrid_interval.first().copied().unwrap_or(0);
        if i % 2 == 1 { 2 * i } else { i }
    }

    /// The indicator settings of `config` (spec 18.5).
    fn indicator_params(&self, config: &Config) -> IndicatorParams {
        let eps = config.compressible.as_ref().map_or(0.0, |c| c.amr.acoustic_threshold);
        let cells_per_wave = config.compressible.as_ref().map_or(16.0, |c| c.amr.cells_per_wave);
        // the free stream the ramp brings the fluid to
        let goal = self.commands.target_velocity();
        let speed = goal.iter().map(|v| v * v).sum::<f64>().sqrt();
        let [rho_weight, theta_weight] = flow_weights(config, &goal);
        IndicatorParams {
            amp_min: IndicatorParams::amp_for(eps, 1.0, speed),
            cells_per_wave,
            rho_weight,
            theta_weight,
            comp: self.setup.params[0],
        }
    }

    /// The search settings of `config` (spec 18.5).
    fn plan_config(&self, config: &Config) -> Result<PlanConfig, SimError> {
        let budget = config.cell_limit(self.setup.cell_bytes()).ok_or_else(|| {
            SimError::Invalid("the compressible run with refinement needs amr.max_cells or amr.memory_gb (spec 18.5)".into())
        })?;
        // ==================== placement: begin (amr_pool.md 14.39, C-D50)
        // the pools bound the budget of the user: what they hold beside the slots the devices
        // held beyond their own patches at the last placement
        let budget = self.rule.total().map_or(budget, |slots| {
            let over: u64 = self.rule.overhead.iter().sum();
            budget.min(slots.saturating_sub(over).saturating_mul(PATCH_CELLS as u64))
        });
        // ==================== placement: end
        let tuning = lbm_mesh::regrid::Tuning::from_quality(config.amr.quality);
        let decide = DecideOptions {
            max_level: self.setup.finest,
            min_level: 1,
            buffer: config.amr.buffer_width.min(254) as u8,
            // ==================== compressible pool walls: begin (amr_pool.md 14.26)
            locked: self.setup.has_open() || self.setup.walls.is_some(),
            // ==================== compressible pool walls: end
        };
        let mut cfg = PlanConfig::new(decide, budget);
        cfg.target_fraction = tuning.target_fraction;
        cfg.coarsen_ratio = merge_ratio(config);
        // ==================== light grid: begin (amr_pool.md 14.41, C-D67)
        // the least flow followed: a velocity change of `flow_threshold` U∞ across one cell is
        // η_u = flow_threshold U∞ / c_s (12.1, c_s = 1/√3); the budget bounds it from above
        cfg.refine_floor = flow_floor(config, &self.commands.target_velocity());
        // ==================== light grid: end
        cfg.flow_level = flow_level(config);
        Ok(cfg)
    }

    /// The indicator of every patch of the list (C-D41 3): each patch's from the device that
    /// owns it, computed there (14.39, C-D53: a device's indicator gives the patches it holds,
    /// the bits of one device for those it owns).
    fn indicator_values(&mut self, d: &Derived, ind: &IndicatorParams) -> Result<Vec<PatchIndicator>, SimError> {
        if self.devs.len() == 1 {
            return Ok(on_pool!(&mut self.devs[0], p => p.dev.ex.comp_indicate(&mut p.dev.f, d, ind))?);
        }
        let layout = self.layout.clone();
        let n = layout.len();
        if n as u64 != d.n_patches() {
            return Err(SimError::Invalid(format!("the layout has {n} patches, the tree {}", d.n_patches())));
        }
        let mut out = vec![plan::no_request(); n];
        for (o, dev) in self.devs.iter_mut().enumerate() {
            let v = on_pool!(dev, p => p.dev.ex.comp_indicate(&mut p.dev.f, d, ind))?;
            if v.len() != n {
                return Err(SimError::Invalid(format!("device {o} gave the indicator of {} patches of {n}", v.len())));
            }
            for k in 0..n {
                if usize::from(layout.owner[k]) == o {
                    out[k] = v[k];
                }
            }
        }
        Ok(out)
    }

    /// The thresholds of the flow times `max(1, d / length)`, d the distance of a patch from the
    /// walls (amr_pool.md 14.61, C-D93): the flow indicator of the patch over that factor, so
    /// that the plan compares, counts and records the weighted values. The acoustic demand is
    /// left as it is. Nothing without bodies.
    fn weigh_by_distance(&self, values: &mut [PatchIndicator], length: f64) -> Result<(), SimError> {
        let Some(walls) = &self.setup.walls else { return Ok(()) };
        if values.len() != self.layout.len() {
            return Err(SimError::Invalid(format!("{} indicator values of {} patches", values.len(), self.layout.len())));
        }
        let asked: Vec<usize> = (0..values.len()).filter(|&k| values[k].eta > 0.0).collect();
        let at: Vec<(u8, [u32; 3])> =
            asked.iter().map(|&k| (self.layout.level[k], Geo::coords(self.layout.level[k], self.layout.key[k]))).collect();
        for (k, d) in asked.into_iter().zip(walls.patch_distances(&at)) {
            values[k].eta /= (d / length).max(1.0);
        }
        Ok(())
    }

    // ==================== placement: begin (amr_pool.md 14.39, C-D51, C-D52)
    /// The most slots every device holds at once in the regrid of `before` to a tree of
    /// `listed` patches, after the recut to `to` (C-D52): a rehearsal on the trial tree of
    /// every device whose pool the old and the new patches together could overfill (`None`
    /// for the others). `Ok(None)` when a node pool of fixed size does not hold the tree of
    /// the rounds.
    fn rehearse(&mut self, before: &Derived, listed: u64, to: Option<&Cuts>) -> Result<Option<Vec<Option<u64>>>, SimError> {
        let tbox = self.setup.tbox;
        let np = before.n_patches();
        let mut peaks = Vec::with_capacity(self.devs.len());
        for (d, dev) in self.devs.iter_mut().enumerate() {
            if np.saturating_add(listed) <= self.rule.caps[d] {
                peaks.push(None);
                continue;
            }
            match on_pool!(dev, p => multi::rehearse(&mut p.dev.ex, &mut p.trial, &tbox, before, to)) {
                Ok(r) => peaks.push(Some(r.peak)),
                Err(e) if tree::groups_full(&e).is_some() => return Ok(None),
                Err(e) => return Err(e.into()),
            }
        }
        Ok(Some(peaks))
    }

    /// Where the patches of the coming tree `o` go (C-D51): Rule P on the pools and speeds,
    /// the cuts of its split, and a rehearsal of the regrid's slot rounds with the recut to
    /// those cuts when they differ from the present ones ([`CompPoolRun::rehearse`], C-D52).
    /// Every pool is counted less the copies its device holds now; a device whose peak is
    /// above its pool leaves what it held beyond its own patches free in the next round.
    /// When no round fits, the present cuts are tried: no patch changes its owner before the
    /// moves. `before` is the present tree, with the decision's marks on every device;
    /// `unchanged` says the marks change nothing: the present cuts stay (C-D74). With `start`
    /// the rounds begin with those slots left free, not with the copies of the present
    /// placement: the search goes on from where the one before stopped (C-D82). `short_by`
    /// takes the slots that were short in every round.
    fn place(
        &mut self,
        before: &Derived,
        o: &Outline,
        unchanged: bool,
        start: Option<&[u64]>,
        short_by: &mut Vec<u64>,
    ) -> Result<Placed, SimError> {
        // ==================== kept cuts: begin (amr_pool.md 14.44, C-D74)
        // marks that change nothing keep the cuts: the patches, the pools and the speeds are
        // those the present cuts were placed for and they fit. Placed again, a device at its
        // pool would take what its pool holds less the copies of the present cuts, which the
        // new cuts change again: the cuts moved a little at every such regrid (14.44), and
        // with them the walls of every device
        // ==================== speeds from the steps: begin (amr_pool.md 14.55, C-D87)
        // speeds that followed the steps since the cuts were placed are not those the cuts
        // were placed for: this regrid places again
        let moved = std::mem::take(&mut self.speeds_moved);
        // ==================== speeds from the steps: end
        if unchanged && !moved {
            return Ok(Placed::Fit(self.cuts.clone()));
        }
        // ==================== kept cuts: end
        let nd = self.devs.len();
        let listed = o.listed();
        // the open boundaries keep the cuts of level 0 (C-D36)
        let keep0 = (nd > 1 && self.setup.has_open()).then(|| self.cuts.clone());
        // ==================== first lowering by what was short: begin (amr_pool.md 14.51, C-D82)
        let mut over = start.map_or_else(|| self.rule.overhead.clone(), <[u64]>::to_vec);
        // the slots every device was above its pool in the round before the last and in the last
        let mut above = [vec![0u64; nd], vec![0u64; nd]];
        // whether `lack` counts slots: a round was rehearsed or the pools hold fewer than the list
        let mut counted = false;
        // ==================== first lowering by what was short: end
        // the slots left free for the copies of the present placement, not measured for this one
        let mut prior = over.iter().any(|&v| v > 0);
        let mut lack = 1u64;
        let mut at: Option<(usize, u64)> = None;
        // whether the present cuts were rehearsed
        let mut present = false;
        let mut round = 0;
        while round < PLACE_ROUNDS {
            let caps = self.rule.caps_less(&over);
            let level0 = keep0.as_ref().map_or(Level0::Free, Level0::Kept);
            let Some(sp) = rule_p(o, &caps, &self.rule.speed, level0, self.rule.fine(), self.rule.walls_from)? else {
                if prior {
                    over.iter_mut().for_each(|v| *v = 0);
                    prior = false;
                    continue;
                }
                let have = caps.iter().fold(0u64, |a, &c| a.saturating_add(c));
                counted |= listed > have;
                lack = lack.max(listed.saturating_sub(have));
                short_by.push(lack);
                break;
            };
            prior = false;
            round += 1;
            let cuts = sp.cuts;
            let to = (cuts != self.cuts).then_some(&cuts);
            if to.is_none() {
                present = true;
            }
            let Some(peaks) = self.rehearse(before, listed, to)? else {
                return Ok(Placed::Short { lack, at, go_on: None });
            };
            let mut more = 0u64;
            let mut worst: Option<(usize, u64, u64)> = None;
            let mut now = vec![0u64; nd];
            for (d, peak) in peaks.iter().enumerate() {
                let (Some(peak), cap) = (*peak, self.rule.caps[d]) else {
                    continue;
                };
                if peak > cap {
                    more += peak - cap;
                    now[d] = peak - cap;
                    over[d] = over[d].max(peak.saturating_sub(sp.owned[d]));
                    if worst.is_none_or(|(_, p, c)| peak - cap > p - c) {
                        worst = Some((d, peak, cap));
                    }
                }
            }
            short_by.push(more);
            if more == 0 {
                return Ok(Placed::Fit(cuts));
            }
            lack = more;
            counted = true;
            at = worst.map(|(d, p, _)| (d, p));
            above.swap(0, 1);
            above[1] = now;
        }
        if !present
            && let Some(peaks) = self.rehearse(before, listed, None)?
            && peaks.iter().zip(&self.rule.caps).all(|(p, &cap)| p.is_none_or(|p| p <= cap))
        {
            return Ok(Placed::Fit(self.cuts.clone()));
        }
        // ==================== a tree that shrinks at once: begin (amr_pool.md 14.59, C-D91)
        if listed < before.n_patches()
            && let Some(cuts) = self.place_present(before, listed, keep0.as_ref())?
        {
            short_by.push(0);
            return Ok(Placed::Fit(cuts));
        }
        // ==================== a tree that shrinks at once: end
        // ==================== first lowering by what was short: begin (amr_pool.md 14.51, C-D82)
        // after all its rounds the search goes on past what they would still have added; a
        // search the pools ended (no round left to rehearse) goes on from its slots as they are
        let go_on = counted.then(|| if round == PLACE_ROUNDS { go_on_from(over, &above[0], &above[1]) } else { over });
        // ==================== first lowering by what was short: end
        Ok(Placed::Short { lack, at, go_on })
    }

    // ==================== a tree that shrinks at once: begin (amr_pool.md 14.59, C-D91)
    /// Cuts for a regrid to a much smaller tree of `listed` patches that Rule P on that tree
    /// does not find. The patches change their owner while the present tree is still whole, so
    /// the cuts that fill the pools with the coming tree ask the faster device to hold a far
    /// longer run of the present one; and with the present cuts a pool that is full has no slot
    /// for the parents its merging children restrict to. So Rule P places the present tree, on
    /// pools that leave free what the rehearsals were short of; the next regrid fills the pools
    /// with the small tree. `None` when no round fits. `keep0` holds the cuts of level 0 that
    /// stay (C-D36).
    fn place_present(&mut self, before: &Derived, listed: u64, keep0: Option<&Cuts>) -> Result<Option<Cuts>, SimError> {
        let (tbox, finest) = (self.setup.tbox, self.setup.finest);
        let Some((o, _)) = on_pool!(&mut self.devs[0], p => outline_on(&p.dev.ex, &mut p.trial, &tbox, finest, false))? else {
            return Ok(None);
        };
        let mut over = self.rule.overhead.clone();
        for _ in 0..PLACE_ROUNDS {
            let caps = self.rule.caps_less(&over);
            let level0 = keep0.map_or(Level0::Free, Level0::Kept);
            let Some(sp) = rule_p(&o, &caps, &self.rule.speed, level0, self.rule.fine(), self.rule.walls_from)? else {
                return Ok(None);
            };
            let to = (sp.cuts != self.cuts).then_some(&sp.cuts);
            let Some(peaks) = self.rehearse(before, listed, to)? else {
                return Ok(None);
            };
            let mut fits = true;
            for (d, peak) in peaks.iter().enumerate() {
                if let Some(peak) = peak.filter(|&p| p > self.rule.caps[d]) {
                    fits = false;
                    over[d] = over[d].max(peak.saturating_sub(sp.owned[d]));
                }
            }
            if fits {
                return Ok(Some(sp.cuts));
            }
        }
        Ok(None)
    }
    // ==================== a tree that shrinks at once: end

    /// The decision of a regrid whose patches fit the pools, and where they go (C-D51, C-D52):
    /// the threshold search on device 0 and the same requests and decision on every other
    /// device (C-D41), the outline of the tree the marks lead to, its placement. When the
    /// patches do not fit, the cell budget is lowered and the search runs again: the first
    /// time by what was short alone, with the placement going on from where it stopped
    /// (C-D82), then to [`BACK_OFF`] of it at most; after [`BACK_OFFS`] of the latter no
    /// request is made and the mesh stays as it is, which fits. `values` holds the indicator
    /// of every patch of `before`; the locks are set.
    fn decide_and_place(
        &mut self,
        before: &Derived,
        values: &[PatchIndicator],
        cfg: &PlanConfig,
        previous: Option<PlanThresholds>,
    ) -> Result<Decision, SimError> {
        let tbox = self.setup.tbox;
        let finest = self.setup.finest;
        let np = before.n_patches();
        let mut cfg = *cfg;
        // ==================== the levels of the walls first: begin (amr_pool.md 14.63, C-D95)
        // the flow's finest level may change while the run is in progress (C-D92)
        self.rule.walls_from = usize::from(cfg.flow_level) + 1;
        // ==================== the levels of the walls first: end
        let mut tried: Option<plan::Plan> = None;
        let mut short: Option<(usize, u64)> = None;
        // ==================== first lowering by what was short: begin (amr_pool.md 14.51, C-D82)
        let mut searched = Searched::default();
        // the slots the search before left free, for the search after the first lowering
        let mut go_on: Option<Vec<u64>> = None;
        // times the budget was lowered, and those of them to `BACK_OFF` of it at most
        let (mut lowered, mut fixed) = (0u32, 0u32);
        // ==================== first lowering by what was short: end
        loop {
            let hold = fixed == BACK_OFFS;
            let pl = on_pool!(&mut self.devs[0], p => {
                let ex = &mut p.dev.ex;
                let mut v = ex.new_values(np)?;
                ex.write_values(&mut v, 0, values)?;
                if hold {
                    let Some(mut pl) = tried.take() else {
                        return Err(SimError::Invalid("regrid: nothing was planned before the mesh is held".into()));
                    };
                    ex.plan_mask(&mut v, 0, np)?;
                    ex.plan_seed(&v, 0, np, &HOLD)?;
                    pl.args = HOLD;
                    pl.decided = tree::decide(ex, before, &cfg.decide)?;
                    pl.cells_after = pl.cells_before;
                    let theta = previous.map_or(f64::INFINITY, |t| t.refine);
                    pl.thresholds = PlanThresholds {
                        refine: theta,
                        coarsen: if cfg.coarsen_ratio > 0.0 { theta * cfg.coarsen_ratio } else { 0.0 },
                        acoustic: pl.thresholds.acoustic,
                    };
                    pl
                } else {
                    plan::plan(ex, &mut p.trial, &tbox, before, &mut v, &cfg, previous)?
                }
            });
            for (dn, d) in self.devs.iter_mut().enumerate().skip(1) {
                on_pool!(d, p => {
                    let ex = &mut p.dev.ex;
                    let mut v = ex.new_values(np)?;
                    ex.write_values(&mut v, 0, &pl.values)?;
                    ex.plan_mask(&mut v, 0, np)?;
                    ex.plan_seed(&v, 0, np, &pl.args)?;
                    let decided = tree::decide(ex, before, &cfg.decide)?;
                    if decided != pl.decided {
                        return Err(SimError::Invalid(format!(
                            "regrid: device {dn} decided {decided:?}, device 0 {:?} (amr_pool.md 14.32, C-D41)",
                            pl.decided
                        )));
                    }
                });
            }
            if hold {
                if !pl.unchanged() {
                    return Err(SimError::Invalid(format!("regrid: no request was made and the decision is {:?}", pl.decided)));
                }
                return Ok(Decision {
                    plan: pl,
                    cfg,
                    to: None,
                    outline: None,
                    lowered,
                    held: true,
                    short,
                    searched,
                });
            }
            let outline = on_pool!(&mut self.devs[0], p => outline_on(&p.dev.ex, &mut p.trial, &tbox, finest, true))?;
            let mut rounds = Vec::new();
            let placed = match &outline {
                Some((o, _)) => self.place(before, o, pl.unchanged(), go_on.take().as_deref(), &mut rounds)?,
                None => Placed::Short {
                    lack: 1,
                    at: None,
                    go_on: None,
                },
            };
            searched.rounds.push(rounds);
            match placed {
                Placed::Fit(cuts) => {
                    return Ok(Decision {
                        plan: pl,
                        cfg,
                        to: (cuts != self.cuts).then_some(cuts),
                        outline: outline.map(|(o, _)| o),
                        lowered,
                        held: false,
                        short,
                        searched,
                    });
                }
                Placed::Short { lack: excess, at, go_on: next } => {
                    short = at.or(short);
                    let cells = PATCH_CELLS as u64;
                    let fewer = budget_less(pl.cells_after, excess, cfg.target_fraction);
                    // ==================== first lowering by what was short: begin (amr_pool.md 14.51, C-D82)
                    match next {
                        // the first time by what was short alone: the tree has that many patches
                        // fewer and the placement goes on from where it stopped
                        Some(over) if lowered == 0 && fewer < cfg.budget_cells => {
                            cfg.budget_cells = fewer.max(cells);
                            go_on = Some(over);
                            searched.by_lack = Some(excess);
                        }
                        _ => {
                            cfg.budget_cells = fewer.min((BACK_OFF * cfg.budget_cells as f64) as u64).max(cells);
                            fixed += 1;
                        }
                    }
                    lowered += 1;
                    // ==================== first lowering by what was short: end
                    tried = Some(pl);
                }
            }
        }
    }

    /// Moves the patches of the present tree to their owners by the cuts `new` (`amr_pool.md`
    /// 8.7), between the decision and the moves of a regrid: every device takes slots for the
    /// patches that come to it and for the copies it holds from now on, the rows go from the
    /// old owners to the new ones a piece at a time (the cell flags with them), the slots no
    /// longer held are released. With bodies the released slots are left clean (every cell
    /// fluid, no mask), the copies take their cell flags from their owners and the cells
    /// inside the bodies are masked on the slots that hold them now (the step checks its
    /// patches against that mask after the moves). Returns the patches moved.
    fn recut(&mut self, before: &Derived, new: Cuts) -> Result<u64, SimError> {
        let np = before.n_patches();
        let old = self.cuts.clone();
        for (d, dev) in self.devs.iter_mut().enumerate() {
            on_pool!(dev, p => {
                p.dev.ex.set_placement(Placement {
                    device: d as u32,
                    cuts: new.clone(),
                    old: Some(old.clone()),
                })?;
                multi::prepare_recut(&mut p.dev.ex, before)?;
                CompStepDevice::fit(&mut p.dev)?;
            });
        }
        let moved = comp_devices::recut_rows(&mut dyns(&mut self.devs), np, PIECE_PATCHES)?;
        for (d, dev) in self.devs.iter_mut().enumerate() {
            on_pool!(dev, p => {
                p.dev.ex.set_placement(Placement::new(d as u32, new.clone())?)?;
                multi::finish_recut(&mut p.dev.ex, before)?;
            });
        }
        self.cuts = new;
        // ==================== compressible pool walls: begin (amr_pool.md 14.36, 14.39)
        if let Some(w) = &self.setup.walls {
            for dev in self.devs.iter_mut() {
                on_pool!(dev, p => {
                    let CompDevice { ex, f, .. } = &mut p.dev;
                    // a slot that holds no patch now: no mask and every cell fluid, whatever
                    // the patch it held left there (the moves may give it to a new patch)
                    let keep: Vec<u64> = ex.live(PoolKind::Slots)?.iter().map(|&b| if b != 0 { u64::MAX } else { 0 }).collect();
                    ex.comp_mask_clear(f, &keep)?;
                });
            }
            copy_flags(&mut self.devs, np)?;
            for dev in self.devs.iter_mut() {
                on_pool!(dev, p => {
                    let (bits, cells) = w.interior_mask(&mut p.dev.ex, before)?;
                    p.dev.ex.comp_mask_or(&mut p.dev.f, &bits, &cells)?;
                });
            }
        }
        // ==================== compressible pool walls: end
        Ok(moved)
    }
    // ==================== placement: end

    /// One regrid on every device (spec 18.4; `amr_pool.md` 14.32, the order of C-D41; 14.39:
    /// the placement of the new tree and the recut before the moves).
    /// `far` is the distance from the walls from which the flow's thresholds grow (C-D93).
    fn regrid_devs(
        &mut self,
        ind: &IndicatorParams,
        far: Option<f64>,
        cfg: &PlanConfig,
        previous: Option<PlanThresholds>,
    ) -> Result<Regridded, SimError> {
        let tbox = self.setup.tbox;
        // ==================== regrid times: begin (amr_pool.md 14.44)
        self.regrid_stages.clear();
        let mut clock = Instant::now();
        macro_rules! stage {
            ($name:expr) => {{
                let now = Instant::now();
                self.regrid_stages.push(($name, (now - clock).as_secs_f64()));
                clock = now;
            }};
        }
        // ==================== regrid times: end
        // ==================== load movement: begin (amr_pool.md 14.40)
        // the plan was of the old patch list; the rows of its windows leave their memory to
        // the regrid
        if let Some(t) = &mut self.transit {
            for lane in &mut t.lanes {
                lane.release();
            }
        }
        // ==================== load movement: end
        // ==================== compressible pool walls: begin (amr_pool.md 14.32)
        // 1. the table nodes' state from their owners
        let wall_state = self.wall_state()?;
        // ==================== kept walls: begin (amr_pool.md 14.44, C-D72)
        // the parts stay through the regrid; what each was split from, to keep it at the end
        // when the new tree gives the same
        let mut inputs: Vec<Option<Vec<(u64, u32)>>> = Vec::with_capacity(self.devs.len());
        if let Some(w) = &self.setup.walls {
            for d in self.devs.iter_mut() {
                let i = on_pool!(d, p => {
                    let CompDevice { ex, ms, hook, .. } = &mut p.dev;
                    match &mut hook.1 {
                        Some(dw) => {
                            dw.regrid_begin(ms)?;
                            Some(w.split_inputs(ex, ms.derived())?)
                        }
                        None => None,
                    }
                });
                inputs.push(i);
            }
        }
        // ==================== kept walls: end
        stage!("wall state");
        // ==================== compressible pool walls: end
        // 2. the start: M of every level and the ghosts, across the devices
        for d in self.devs.iter_mut() {
            on_pool!(d, p => if let Some(o) = &mut p.dev.hook.0 {
                o.regrid_begin(&p.dev.ms)?;
            });
        }
        comp_devices::regrid_begin(&mut dyns(&mut self.devs), &self.links)?;
        let before = on_pool!(&self.devs[0], p => p.dev.ms.derived().clone());
        let np = before.n_patches();
        stage!("begin");
        // 3. the indicator from the owners
        let mut values = self.indicator_values(&before, ind)?;
        if let Some(length) = far {
            self.weigh_by_distance(&mut values, length)?;
        }
        stage!("indicator");
        // 4. the locks, the same nodes on every device
        for d in self.devs.iter_mut() {
            on_pool!(d, p => {
                if let Some(o) = &p.dev.hook.0 {
                    o.lock_band(&mut p.dev.ex)?;
                }
                // ==================== compressible pool walls: begin (amr_pool.md 14.32)
                if let Some(w) = &self.setup.walls {
                    w.lock_region(&mut p.dev.ex, &before)?;
                }
                // ==================== compressible pool walls: end
            });
        }
        stage!("locks");
        // 5. the search on device 0 and the same decision on every device, with a placement
        // that fits the pools (C-D51, C-D52); then the patches to their owners of the new tree
        let dec = self.decide_and_place(&before, &values, cfg, previous)?;
        drop(values);
        stage!("decide and place");
        let recut = match dec.to {
            Some(new) => Some(self.recut(&before, new)?),
            None => None,
        };
        stage!("recut");
        // 6. the move sources from their owners, the change, the moves, the level structure
        for d in self.devs.iter_mut() {
            on_pool!(d, p => {
                multi::prepare_moves(&mut p.dev.ex, &before)?;
                CompStepDevice::fit(&mut p.dev)?;
                p.dev.ex.save_rows()?;
            });
        }
        comp_devices::move_sources(&mut dyns(&mut self.devs), np)?;
        stage!("move sources");
        let mut after: Option<(Derived, Vec<u64>)> = None;
        for (dn, d) in self.devs.iter_mut().enumerate() {
            let dd = on_pool!(d, p => {
                tree::restructure(&mut p.dev.ex)?;
                let dd = tree::derive(&mut p.dev.ex, &tbox)?;
                let nodes = p.dev.ex.get_list(List::Patches, 0, dd.n_patches())?;
                (dd, nodes)
            });
            match &after {
                None => after = Some(dd),
                Some(a) if *a != dd => {
                    return Err(SimError::Invalid(format!("regrid: device {dn} derived another patch list than device 0")));
                }
                Some(_) => {}
            }
        }
        let (after, _) = after.expect("a device");
        stage!("restructure");
        if let Some(o) = &dec.outline
            && o.ranges != after.ranges
        {
            return Err(SimError::Invalid("regrid: the devices derived another patch list than the trial tree the patches were placed on".into()));
        }
        let (mut moved, mut fallback) = (0u64, 0u64);
        for d in self.devs.iter_mut() {
            on_pool!(d, p => {
                let CompDevice { ex, f, ms, .. } = &mut p.dev;
                let m = ms.regrid_move(ex, f, &after, true)?;
                tree::finish(ex)?;
                ms.prepare(ex, f, &after)?;
                moved += m.patches;
                fallback += m.fallback_cells;
            });
        }
        stage!("move and prepare");
        self.links = comp_devices::links(&mut dyns(&mut self.devs))?;
        stage!("links");
        comp_devices::restrict_all(&mut dyns(&mut self.devs), &self.links)?;
        stage!("restrict");
        // 7. the open boundaries kept their patches
        for d in self.devs.iter_mut() {
            on_pool!(d, p => if let Some(o) = &mut p.dev.hook.0 {
                o.regrid_end(&mut p.dev.ex, &p.dev.ms)?;
            });
        }
        stage!("open boundaries");
        // ==================== compressible pool walls: begin (amr_pool.md 14.32)
        // 8. the walls: kept when every device's part would be split from the same cuts and
        // slots (C-D72), else anew on the new tree with the state of 1: the old wall masks
        // cleared, the open boundaries' kept
        let mut kept = false;
        if let Some(w) = &self.setup.walls {
            // ==================== kept walls: begin (amr_pool.md 14.44, C-D72)
            let mut same = self.keep_walls && !inputs.is_empty() && inputs.iter().all(Option::is_some);
            self.walls_why.clear();
            self.walls_seconds.clear();
            if same {
                for (d, old) in self.devs.iter_mut().zip(&inputs) {
                    let now = on_pool!(d, p => w.split_inputs(&mut p.dev.ex, p.dev.ms.derived()))?;
                    let old = old.as_deref().unwrap_or(&[]);
                    let differ = |f: &dyn Fn(&(u64, u32), &(u64, u32)) -> bool| old.iter().zip(&now).filter(|(a, b)| f(a, b)).count() as u64;
                    let why = if old.len() == now.len() { (differ(&|a, b| a.0 != b.0), differ(&|a, b| a.1 != b.1)) } else { (u64::MAX, u64::MAX) };
                    same &= why == (0, 0);
                    self.walls_why.push(why);
                }
            }
            if same {
                for d in self.devs.iter_mut() {
                    on_pool!(d, p => {
                        let CompDevice { ex, f, ms, hook } = &mut p.dev;
                        if let Some(dw) = &mut hook.1 {
                            dw.regrid_end(ex, f, ms)?;
                        }
                    });
                }
                kept = true;
                self.walls_kept += 1;
            } else {
                // ==================== kept walls: end
                for d in self.devs.iter_mut() {
                    on_pool!(d, p => {
                        let CompDevice { ex, f, hook, .. } = &mut p.dev;
                        hook.1 = None;
                        let keep: &[u64] = hook.0.as_ref().map_or(&[], |o| o.mask());
                        ex.comp_mask_clear(f, keep)?;
                    });
                }
                make_walls(w, &mut self.devs, wall_state.as_ref(), &mut self.regrid_stages, &mut self.walls_seconds)?;
            }
        }
        stage!(if kept { "walls kept" } else { "walls (all)" });
        // ==================== compressible pool walls: end
        if recut.is_some() {
            // a copy a device holds since the recut has no rows of its own, and the exchanges
            // of a step bring F and M only where the passes read them (the wall stages read
            // A and E of the ring cells in copies, which their own exchange brings after a
            // step): every copy takes F, E, A and r from its owner, as after a restore
            // (14.39, C-D51)
            // (and nu~ of the Spalart-Allmaras model, turbulence.md 9.8; the wall distance of
            // every held patch follows in `regrid`)
            // (with the k-omega SST model omega and S F2 too, turbulence.md 14.8)
            let rows: &[CompRows] = if self.setup.sst() {
                &[CompRows::F(0), CompRows::State, CompRows::Nt, CompRows::Sst]
            } else if self.setup.sa() {
                &[CompRows::F(0), CompRows::State, CompRows::Nt]
            } else {
                &[CompRows::F(0), CompRows::State]
            };
            copy_rows(&mut self.devs, after.n_patches(), rows)?;
        }
        stage!("copies");
        // ==================== regrid times: begin (amr_pool.md 14.44)
        let _ = clock;
        // ==================== regrid times: end
        Ok(Regridded {
            plan: dec.plan,
            cfg: dec.cfg,
            before,
            after,
            moved,
            fallback,
            recut,
            lowered: dec.lowered,
            held: dec.held,
            short: dec.short,
            searched: dec.searched,
            list: dec.outline.map(|o| o.list),
        })
    }

    /// One regrid now (spec 18.4); records a line in `record` (`amr_indicator.csv`) when given.
    /// Returns a line for the log.
    pub fn regrid(&mut self, config: &Config, record: Option<&Path>) -> Result<String, SimError> {
        let ind = self.indicator_params(config);
        let cfg = self.plan_config(config)?;
        let previous = self.previous;
        let far = config.compressible.as_ref().and_then(|c| c.amr.threshold_distance);
        let r = self.regrid_devs(&ind, far, &cfg, previous)?;
        // ==================== regrid times: begin (amr_pool.md 14.44)
        let mut clock = Instant::now();
        // ==================== regrid times: end
        self.regrids += 1;
        self.recuts += u64::from(r.recut.is_some());
        self.lowered += u64::from(r.lowered > 0);
        self.held += u64::from(r.held);
        self.previous = Some(r.plan.thresholds);
        // where the patches of the new list live: the list is the one the placement read
        let mut slot = Vec::with_capacity(self.devs.len());
        for dev in self.devs.iter_mut() {
            slot.push(on_pool!(dev, p => p.dev.ex.get_list(List::PatchSlots, 0, r.after.n_patches()))?);
        }
        // ==================== kept wall distances: begin (amr_pool.md 14.65, C-D97)
        // where the patches lived before the regrid
        let before = Arc::clone(&self.layout);
        // ==================== kept wall distances: end
        self.layout = Arc::new(match r.list {
            Some(list) => Layout::new(list, &self.cuts, slot)?,
            None => Layout::of(&mut self.devs, &self.cuts)?,
        });
        // ==================== regrid times: begin (amr_pool.md 14.44)
        let now = Instant::now();
        self.regrid_stages.push(("layout", (now - clock).as_secs_f64()));
        clock = now;
        // ==================== regrid times: end
        // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
        // the wall distance of the model in the slots of the new list that hold another patch
        // than before (C-D97)
        if self.setup.sa() {
            {
                let since = self.keep_distances.then_some(&*before);
                let mut dy = dyns(&mut self.devs);
                let written = wall_distances(self.setup.walls.as_ref(), &self.layout, since, &mut |d, slots, packed| {
                    Ok(dy[d].scatter(&[CompRows::Dist], slots, packed)?)
                })?;
                self.distance_patches = written;
            }
            let now = Instant::now();
            self.regrid_stages.push(("wall distance", (now - clock).as_secs_f64()));
            clock = now;
        }
        // ==================== turbulence: end
        self.real_patches = self.layout.real_patches(&self.geo);
        self.rule.overhead = self.layout.copies();
        self.slots = self
            .devs
            .iter_mut()
            .map(|d| on_pool!(d, p => p.dev.ex.capacity(PoolKind::Slots)))
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(path) = record {
            let eps = config.compressible.as_ref().map_or(0.0, |c| c.amr.acoustic_threshold);
            let goal = self.commands.target_velocity();
            let speed = goal.iter().map(|v| v * v).sum::<f64>().sqrt();
            let rec = IndicatorRecord::new(&r.plan, &r.before, &r.cfg, eps, 0.5 * speed * speed, ind.cells_per_wave);
            plan::append_record(path, &rec, self.regrids, self.step).map_err(SimError::io(path.to_path_buf()))?;
        }
        let t = r.plan.thresholds;
        // ==================== placement: begin (amr_pool.md 14.39)
        let mut placed = String::new();
        let short = match r.short {
            Some((d, peak)) => format!(
                "; {} would have held {peak} patches at once in its pool of {}",
                self.kinds[d].name(self.threads),
                self.rule.caps[d]
            ),
            None => String::new(),
        };
        if r.held {
            placed.push_str(&format!(
                "; the patches did not fit the pools with the cell budget lowered {} times: the mesh stays as it is (C-D52{short})",
                r.lowered
            ));
        } else if r.lowered > 0 {
            // ==================== first lowering by what was short: begin (amr_pool.md 14.51, C-D82)
            let first = match r.searched.by_lack {
                Some(n) => format!(", the first time by the {n} slots that were short (C-D82),"),
                None => String::new(),
            };
            // ==================== first lowering by what was short: end
            placed.push_str(&format!(
                "; the cell budget was lowered {} times to {}{first} for the patches to fit the pools (C-D52{short})",
                r.lowered, r.plan.budget_cells
            ));
        }
        // ==================== first lowering by what was short: begin (amr_pool.md 14.51, C-D82)
        // the rounds of the placement, when one of them was short: a search ends with 0 when a
        // round fit; one that fit and does not end so took the present cuts
        if r.searched.rounds.iter().flatten().any(|&m| m > 0) {
            let each: Vec<String> = r
                .searched
                .rounds
                .iter()
                .map(|s| if s.is_empty() { "-".to_string() } else { s.iter().map(u64::to_string).collect::<Vec<_>>().join(", ") })
                .collect();
            let present = !r.held && r.searched.rounds.last().is_some_and(|s| s.last().is_some_and(|&m| m > 0));
            placed.push_str(&format!(
                "; slots short in the rounds of the placement: {}{}",
                each.join(" | "),
                if present { ", then the present cuts" } else { "" }
            ));
        }
        // ==================== first lowering by what was short: end
        if let Some(n) = r.recut {
            placed.push_str(&format!("; the cuts moved {n} patches between the devices (C-D51)"));
        }
        if self.kinds.len() > 1 || self.rule.fixed.iter().any(|&f| f) {
            let held = self.held_patches();
            let each: Vec<String> = self
                .kinds
                .iter()
                .enumerate()
                .map(|(d, k)| match self.rule.caps[d] {
                    NO_CAP => format!("{} {}", k.name(self.threads), held[d]),
                    cap => format!("{} {} of {cap}", k.name(self.threads), held[d]),
                })
                .collect();
            placed.push_str(&format!("; patches held: {}", each.join(", ")));
        }
        // ==================== placement: end
        // ==================== load movement: begin (amr_pool.md 14.40)
        if let Some(line) = self.plan_transit()? {
            placed.push_str(&format!("; {line}"));
        }
        // ==================== regrid times: begin (amr_pool.md 14.44)
        self.regrid_stages.push(("record and transit plan", clock.elapsed().as_secs_f64()));
        // ==================== regrid times: end
        // ==================== load movement: end
        Ok(format!(
            "regrid {} after step {}: real patches per level {:?}, {} refined and {} merged, {} patches moved ({} fallback cells), cells {} -> {} of {} (refine threshold {:.3e}, acoustic {:.3}{}){}",
            self.regrids,
            self.step,
            self.real_patches,
            r.plan.decided.refined,
            r.plan.decided.merged,
            r.moved,
            r.fallback,
            r.plan.cells_before,
            r.plan.cells_after,
            r.plan.budget_cells,
            t.refine,
            t.acoustic,
            if r.plan.acoustic_reduced {
                format!(", N_eff {:.1}", t.cells_per_wave(ind.cells_per_wave))
            } else {
                String::new()
            },
            placed
        ))
    }

    // ------------------------------------------------------------------ checkpoints

    fn meta(&self, case: &str, diverged: bool) -> serde_json::Value {
        let bits = |v: f64| format!("{:016x}", v.to_bits());
        json!({
            "writer": WRITER,
            "content": POOL_CONTENT_VERSION,
            "case": case,
            "layout": "aa",
            "parities": self.parities(),
            "storage": storage_json(self.storage),
            "arithmetic": if self.int_arithmetic() { "int64" } else { "fp64" },
            "dt0": self.units.dt0,
            "dt0_bits": bits(self.units.dt0),
            "theta_bits": bits(self.units.theta),
            "gamma_bits": bits(self.units.gamma),
            "cells": self.geo.n,
            "periodic": self.setup.tbox.periodic,
            "tree_box": self.setup.tbox.n0,
            "max_level": self.setup.finest,
            // (for the reader of the header: a file of either model continues with either,
            // turbulence.md 9.8)
            "turbulence": match self.setup.params[0].sa {
                comp::SA_OFF => TurbulenceModel::Subgrid,
                comp::SA_DDES => TurbulenceModel::SaDdes,
                comp::SA_SST => TurbulenceModel::Sst,
                comp::SA_SST_DDES => TurbulenceModel::SstDdes,
                _ => TurbulenceModel::Sa,
            }
            .name(),
            "regrids": self.regrids,
            "device": self.device_name(),
            // ==================== compressible pool walls: begin (amr_pool.md 14.26)
            "wall_nodes": self.wall_nodes(),
            // ==================== compressible pool walls: end
            "diverged": diverged,
            // the force the stored distributions of each level carry (docs/spec/force.md 3)
            "force_prev": self.force_prev_json(),
        })
    }

    /// The force the stored distributions of every level carry (levels 0 to the finest),
    /// as checkpoint headers keep it (docs/spec/force.md 3); every device has the same.
    fn force_prev_json(&self) -> serde_json::Value {
        let mut out = Vec::new();
        if let Some(d) = self.devs.first() {
            on_pool!(d, p => {
                for l in 0..=p.dev.ms.finest() as usize {
                    out.push(crate::checkpoint::force_bits(&p.dev.ms.force(l).prev));
                }
            });
        }
        serde_json::Value::Array(out)
    }

    /// The whole state into the rows of the patches' owners (`amr_pool.md` 14.16, 14.39). A
    /// level at parity 1 holds the value of a cell in the slots of the cell's neighbours, and
    /// what a device wrote there for its own cells after the last exchange (the covered
    /// cells, the refluxing correction) lies in its copies of other devices' patches: only
    /// that device reads it. The merge of the pushed values takes exactly the entries a
    /// device holds for its own cells from its copies to the owners, so the owners' rows are
    /// those of one device; no step reads them there, and the steps that follow are the
    /// same. Nothing on one device or with every level at parity 0.
    fn settle(&mut self) -> Result<(), SimError> {
        if self.devs.len() < 2 {
            return Ok(());
        }
        let parities = self.parities();
        for (l, &p) in parities.iter().enumerate() {
            if p == 1 {
                comp_devices::exchange(&mut dyns(&mut self.devs), &self.links, Exchange::Push(l))?;
            }
        }
        Ok(())
    }

    /// Writes the present state through `store` (spec 18.7; the sections of every device
    /// joined, 14.32 C-D42; after an odd step the owners take what their peers hold of their
    /// patches first, [`CompPoolRun::settle`]): the rows of every patch but the ghosts
    /// (14.54, C-D84), compressed with `checkpoint.compress` (C-D85).
    pub fn write_checkpoint(&mut self, store: &CheckpointStore, config: &Config, diverged: bool) -> Result<CheckpointInfo, SimError> {
        self.write_checkpoint_as(store, config, diverged, false)
    }

    /// The checkpoint as content version 1 wrote it (the rows of every patch, raw), for the
    /// tests of the reader of such files.
    #[doc(hidden)]
    pub fn write_checkpoint_v1(&mut self, store: &CheckpointStore, config: &Config) -> Result<CheckpointInfo, SimError> {
        self.write_checkpoint_as(store, config, false, true)
    }

    fn write_checkpoint_as(&mut self, store: &CheckpointStore, config: &Config, diverged: bool, v1: bool) -> Result<CheckpointInfo, SimError> {
        self.settle()?;
        let snapshot = self.open_snapshot()?;
        // ==================== compressible pool walls: begin (amr_pool.md 14.26)
        let wall_state = self.wall_state()?;
        // ==================== compressible pool walls: end
        let layout = self.layout.clone();
        let n = layout.len();
        let mut patches = Vec::with_capacity(3 * n);
        for k in 0..n {
            patches.extend([u64::from(layout.level[k]), layout.key[k], u64::from(layout.role[k])]);
        }
        // ==================== checkpoint rows: begin (amr_pool.md 14.54, C-D84, C-D85)
        // the rows of every patch but the ghosts of the levels at parity 0 (content version 1:
        // of every patch, raw)
        let parities = self.parities();
        let stored: Vec<usize> = (0..n).filter(|&k| v1 || stores_row(layout.role[k], parities.get(usize::from(layout.level[k])).copied().unwrap_or(0))).collect();
        let packed = config.checkpoint.compress && !v1;
        let mut meta = self.meta(&config.case.name, diverged);
        meta["content"] = json!(if v1 { 1 } else { POOL_CONTENT_VERSION });
        meta["compression"] = json!(if packed { "lbm-pack" } else { "none" });
        // ==================== wall columns: begin (docs/spec/wall_column.md)
        let columns = wall_state.as_ref().map(|w| &w.columns).filter(|c| !c.rows.is_empty());
        if let Some(c) = columns {
            // (the columns of the k-omega SST model hold other rows than those of the
            // Spalart-Allmaras model, turbulence.md 14.8)
            let model = if self.setup.sst() { "sst" } else { "sa" };
            meta["wall_columns"] = json!({ "numbers": c.rows.len(), "started": c.started, "model": model });
        }
        // ==================== wall columns: end
        let mut writer = store.begin(self.step, self.time(), meta)?;
        writer.write("pool/patches", &patches)?;
        drop(patches);
        // every section in list order, a piece of the list at a time from the patches' owners
        // (14.39, C-D53: no host copy of the fields)
        let cells = (stored.len() * PATCH_CELLS) as u64;
        {
            let nbr = packed.then(|| {
                let level = stored.iter().map(|&k| layout.level[k]).collect();
                let key = stored.iter().map(|&k| layout.key[k]).collect();
                (pool_pack::BackNeighbours::new(level, key), self.int_arithmetic())
            });
            let mut s = FSink::open(&mut writer, "pool/f", stored.len(), nbr)?;
            self.pieces(Read::rows(&[CompRows::F(0)]), &stored, &mut |p| s.write(&p.host.f[0][..p.n * Q * PATCH_CELLS]))?;
            s.finish()?;
        }
        {
            let mut s = WordSink::open(&mut writer, "pool/a", Dtype::F64, cells, packed)?;
            self.pieces(Read::rows(&[CompRows::A]), &stored, &mut |p| s.write(bytemuck::cast_slice(&p.host.comp.a[..p.n * PATCH_CELLS])))?;
            s.finish()?;
        }
        {
            let mut s = WordSink::open(&mut writer, "pool/e", Dtype::I64, cells, packed)?;
            self.pieces(Read::rows(&[CompRows::E]), &stored, &mut |p| s.write(bytemuck::cast_slice(&p.host.comp.e[..p.n * PATCH_CELLS])))?;
            s.finish()?;
        }
        {
            let mut s = WordSink::open(&mut writer, "pool/r", Dtype::U32, cells, packed)?;
            self.pieces(Read::rows(&[CompRows::R]), &stored, &mut |p| s.write(bytemuck::cast_slice(&p.host.comp.r[..p.n * PATCH_CELLS])))?;
            s.finish()?;
        }
        // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
        // nu~ of the Spalart-Allmaras model, of the same patches; the wall distance is made
        // anew from the bodies
        // (with the k-omega SST model the same row is its k, `pool/k`, and `pool/sst` holds
        // omega and S F2 of the same patches, turbulence.md 14.8)
        let sst = self.setup.sst();
        if self.setup.sa() {
            let name = if sst { "pool/k" } else { "pool/nt" };
            let mut s = WordSink::open(&mut writer, name, Dtype::F64, cells, packed)?;
            self.pieces(Read::rows(&[CompRows::Nt]), &stored, &mut |p| s.write(bytemuck::cast_slice(&p.host.comp.nt[..p.n * PATCH_CELLS])))?;
            s.finish()?;
        }
        if sst {
            let mut s = WordSink::open(&mut writer, "pool/sst", Dtype::F64, 2 * cells, packed)?;
            self.pieces(Read::rows(&[CompRows::Sst]), &stored, &mut |p| {
                s.write(bytemuck::cast_slice(&p.host.comp.sst[..2 * p.n * PATCH_CELLS]))
            })?;
            s.finish()?;
        }
        // ==================== turbulence: end
        drop(stored);
        // ==================== checkpoint rows: end
        let t: Vec<f64> = self.previous.map(|t| vec![t.refine, t.coarsen, t.acoustic]).unwrap_or_default();
        writer.write("pool/thresholds", &t)?;
        // ==================== compressible pool walls: begin (amr_pool.md 14.26)
        if let Some(w) = &wall_state {
            writer.write("pool/wall/f", &w.f)?;
            writer.write("pool/wall/a", &w.a)?;
            writer.write("pool/wall/e", &w.e)?;
            if !w.nt.is_empty() {
                writer.write(if sst { "pool/wall/k" } else { "pool/wall/nt" }, &w.nt)?;
            }
            if !w.sst[0].is_empty() {
                writer.write("pool/wall/omega", &w.sst[0])?;
                writer.write("pool/wall/sst_limit", &w.sst[1])?;
            }
        }
        // ==================== wall columns: begin (docs/spec/wall_column.md)
        // the rows of the columns (their number and whether they have started: in the header)
        if let Some(c) = columns {
            let mut s = WordSink::open(&mut writer, "pool/wall/columns", Dtype::F64, c.rows.len() as u64, packed)?;
            s.write(bytemuck::cast_slice(&c.rows))?;
            s.finish()?;
        }
        // ==================== wall columns: end
        // ==================== compressible pool walls: end
        if let Some(s) = &snapshot {
            for (name, values) in snapshot_f64(s) {
                if !values.is_empty() {
                    writer.write(&format!("pool/open/{name}"), values)?;
                }
            }
            for (name, values) in snapshot_i64(s) {
                if !values.is_empty() {
                    writer.write(&format!("pool/open/{name}"), values)?;
                }
            }
        }
        writer.write_text("config.toml", &config.to_toml_string()?)?;
        let keep = if diverged { usize::MAX } else { config.checkpoint.keep as usize };
        Ok(store.commit(writer, keep)?)
    }

    /// Replaces the state by the checkpoint at `path` (spec 18.7, P-D6): the tree from its
    /// leaves on the same devices and pools, placed anew by Rule P (14.39, C-D51), every
    /// patch's raw slots at its position on every device that holds it, the parities, the open
    /// boundaries' state, the table nodes and the last thresholds (14.32, C-D42: whatever
    /// devices wrote the file). The sections are read a piece of the patch list at a time
    /// (C-D53). A case with another box, faces, gas, time step, storage or finest level is
    /// refused and the state stays as it was. The devices of the state that is replaced leave
    /// before the new ones are made, because the memory does not hold both (C-D49): a file
    /// whose patches are refused after that (another patch list than its leaves give, stored
    /// values the integer path cannot continue, a grid that does not fit the pools) leaves the
    /// run without a state.
    pub fn restore(&mut self, path: &Path) -> Result<(), SimError> {
        let mismatch = |reason: String| SimError::CheckpointMismatch {
            path: path.to_path_buf(),
            reason,
        };
        let mut reader = CheckpointReader::open(path)?;
        let meta = reader.meta().clone();
        let version = meta["content"].as_u64().unwrap_or(0);
        if meta["writer"] != WRITER || !(POOL_CONTENT_OLDEST..=POOL_CONTENT_VERSION).contains(&version) {
            return Err(mismatch(format!(
                "written by `{}` with content version {}, this build reads {WRITER} versions {POOL_CONTENT_OLDEST} to {POOL_CONTENT_VERSION}",
                meta["writer"], meta["content"]
            )));
        }
        if meta["diverged"] == true {
            return Err(mismatch(
                "it holds a state that had diverged; delete the file to continue from the checkpoint before it".into(),
            ));
        }
        let now = self.meta("", false);
        for (key, what) in [
            ("layout", "distribution layout"),
            ("storage", "storage format"),
            ("dt0_bits", "time step"),
            ("theta_bits", "reference temperature ratio (compressible.theta)"),
            ("gamma_bits", "ratio of specific heats"),
            ("cells", "cells of the box"),
            ("periodic", "periodic axes"),
            ("tree_box", "level-0 patches"),
            ("max_level", "finest level (amr.max_level)"),
            // ==================== compressible pool walls: begin (amr_pool.md 14.26)
            ("wall_nodes", "table nodes of the bodies ([[geometry]])"),
            // ==================== compressible pool walls: end
        ] {
            if meta[key] != now[key] {
                return Err(mismatch(format!("its {what} is {}, the case has {}", meta[key], now[key])));
            }
        }
        let parities: Vec<u8> = meta["parities"]
            .as_array()
            .map(|v| v.iter().filter_map(|p| p.as_u64().map(|p| p as u8)).collect())
            .unwrap_or_default();
        let patches: Vec<u64> = reader.read_vec("pool/patches")?;
        if patches.len() % 3 != 0 {
            return Err(mismatch(format!("`pool/patches` holds {} values", patches.len())));
        }
        let n = patches.len() / 3;
        // ==================== checkpoint rows: begin (amr_pool.md 14.54, C-D84, C-D85)
        // the rows the file stores: of every patch (content version 1) or all but the ghosts,
        // raw or compressed
        let kept = |level: u8, role: u8| version == 1 || stores_row(role, parities.get(usize::from(level)).copied().unwrap_or(0));
        let stored_count = (0..n).filter(|&k| kept(patches[3 * k] as u8, patches[3 * k + 2] as u8)).count();
        // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
        // nu~ of the Spalart-Allmaras model: in the files of runs with the model; k, omega and
        // S F2 of the k-omega SST model: in the files of runs with that one (turbulence.md 14.8)
        let has_nt = reader.has_section("pool/nt") || reader.has_section(&pool_pack::packed_name("pool/nt"));
        let has_sst = (reader.has_section("pool/k") || reader.has_section(&pool_pack::packed_name("pool/k")))
            && (reader.has_section("pool/sst") || reader.has_section(&pool_pack::packed_name("pool/sst")));
        let sst = self.setup.sst();
        // the model's values the run takes from the file
        let held = if sst { has_sst } else { has_nt };
        let absent = |name: &str| match name {
            "pool/nt" => !has_nt,
            "pool/k" | "pool/sst" => !has_sst,
            _ => false,
        };
        // ==================== turbulence: end
        let sections = [
            ("pool/f", Q * PATCH_CELLS),
            ("pool/a", PATCH_CELLS),
            ("pool/e", PATCH_CELLS),
            ("pool/r", PATCH_CELLS),
            ("pool/nt", PATCH_CELLS),
            ("pool/k", PATCH_CELLS),
            ("pool/sst", 2 * PATCH_CELLS),
        ];
        for (name, per) in sections {
            if reader.has_section(&pool_pack::packed_name(name)) || absent(name) {
                continue;
            }
            let count = reader.section(name)?.count;
            if count != (stored_count * per) as u64 {
                return Err(mismatch(format!("`{name}` holds {count} values, not those of {stored_count} patches")));
            }
        }
        // ==================== checkpoint rows: end
        let t: Vec<f64> = reader.read_vec("pool/thresholds")?;
        // ==================== compressible pool walls: begin (amr_pool.md 14.26)
        let mut wall_state = match self.setup.walls {
            Some(_) => Some(WallState {
                f: reader.read_vec("pool/wall/f")?,
                a: reader.read_vec("pool/wall/a")?,
                e: reader.read_vec("pool/wall/e")?,
                // nu~ of the table nodes, of a file written with the model for a run with it
                // (k, omega and S F2 with the k-omega SST model)
                nt: if sst && has_sst && reader.has_section("pool/wall/k") {
                    reader.read_vec("pool/wall/k")?
                } else if self.setup.sa() && !sst && has_nt && reader.has_section("pool/wall/nt") {
                    reader.read_vec("pool/wall/nt")?
                } else {
                    Vec::new()
                },
                sst: if sst && has_sst && reader.has_section("pool/wall/omega") && reader.has_section("pool/wall/sst_limit") {
                    [reader.read_vec("pool/wall/omega")?, reader.read_vec("pool/wall/sst_limit")?]
                } else {
                    Default::default()
                },
                columns: ColumnState::default(),
            }),
            None => None,
        };
        if let Some(ws) = &wall_state {
            let nodes = self.wall_nodes().unwrap_or(0);
            // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
            if self.setup.sa() && ws.nt.len() != if held { nodes } else { 0 } {
                return Err(mismatch(format!(
                    "its table nodes hold {} values of the turbulence model, the bodies of the configuration have {nodes} table nodes",
                    ws.nt.len()
                )));
            }
            if sst && ws.sst.iter().any(|v| v.len() != ws.nt.len()) {
                return Err(mismatch(format!(
                    "its table nodes hold {} values of k, {} of omega and {} of S F2",
                    ws.nt.len(),
                    ws.sst[0].len(),
                    ws.sst[1].len()
                )));
            }
            // ==================== turbulence: end
            let want = [nodes * Q, nodes, nodes];
            let have = [ws.f.len(), ws.a.len(), ws.e.len()];
            if have != want {
                return Err(mismatch(format!(
                    "its table nodes hold {have:?} populations, A and E, the bodies of the configuration {want:?}"
                )));
            }
        }
        // ==================== compressible pool walls: end
        // ==================== wall columns: begin (docs/spec/wall_column.md)
        // the rows of the columns of a file written with them; without them they start anew
        let len = self.setup.walls.as_ref().map_or(0, |w| w.column_len());
        // (the columns of the other family of models hold other rows: they start anew too,
        // turbulence.md 14.8; a file without the name is of the Spalart-Allmaras model)
        let other_columns = len > 0 && meta.get("wall_columns").is_some_and(|v| (v["model"] == "sst") != sst);
        // (the rows of the k-omega SST model were made from those of the Spalart-Allmaras model)
        let mut columns_made = false;
        // The rows of the file in the order of the columns that stand, `now` numbers. A file
        // written before the rule of the turning wall holds the columns the rule takes away too:
        // their rows are left out (wall_column.md 3.8).
        let mut columns_fewer = false;
        let mut rows_of = |numbers: &serde_json::Value, now: usize, nu_tilde: bool| -> Result<Vec<f64>, SimError> {
            let walls = self.setup.walls.as_ref();
            let earlier = walls.map_or(0, |w| w.column_len_earlier(nu_tilde));
            let read = match numbers.as_u64() {
                Some(v) if v == now as u64 => now,
                Some(v) if v == earlier as u64 => earlier,
                _ => {
                    return Err(mismatch(format!(
                        "its wall columns hold {numbers} numbers, those of the configuration {now} ({earlier} before the rule of the turning wall)"
                    )));
                }
            };
            let mut rows = vec![0.0f64; read];
            let mut s =
                WordSource::open(&mut reader, "pool/wall/columns", Dtype::F64, read as u64).map_err(|e| mismatch(e.to_string()))?;
            s.fill(bytemuck::cast_slice_mut(&mut rows))?;
            s.finish()?;
            match walls {
                Some(w) if read != now => {
                    columns_fewer = true;
                    w.columns_from_earlier(&rows).map_err(mismatch)
                }
                _ => Ok(rows),
            }
        };
        let columns = match meta.get("wall_columns") {
            Some(v) if len > 0 && !other_columns => ColumnState {
                rows: rows_of(&v["numbers"], len, false)?,
                started: v["started"] == true,
            },
            // ==================== k-omega SST: begin (docs/spec/turbulence.md 14.6)
            // columns of the Spalart-Allmaras model in a run with the k-omega SST model: the
            // velocity of their rows stays, k and omega come from nu~ and the shear
            Some(v) if other_columns && sst => {
                let Some(walls) = self.setup.walls.as_ref() else {
                    return Err(mismatch("wall columns without bodies".into()));
                };
                let rows = rows_of(&v["numbers"], walls.column_len_nu_tilde(), true)?;
                columns_made = true;
                ColumnState { rows: walls.columns_from_nu_tilde(&rows).map_err(mismatch)?, started: v["started"] == true }
            }
            // ==================== k-omega SST: end
            _ => ColumnState::default(),
        };
        let columns_anew = len > 0 && columns.rows.is_empty();
        if let Some(ws) = &mut wall_state {
            ws.columns = columns;
        }
        // ==================== wall columns: end
        // the leaves of every level and the place of every patch in the file
        let mut leaves: Vec<Vec<u64>> = Vec::new();
        let mut at: BTreeMap<(u8, u64, u8), usize> = BTreeMap::new();
        for k in 0..n {
            let (l, key, role) = (patches[3 * k] as u8, patches[3 * k + 1], patches[3 * k + 2] as u8);
            if role == REAL {
                if leaves.len() <= usize::from(l) {
                    leaves.resize(usize::from(l) + 1, Vec::new());
                }
                leaves[usize::from(l)].push(key);
            }
            at.insert((l, key, role), k);
        }
        drop(patches);
        if leaves.len() > usize::from(self.setup.finest) + 1 || parities.len() != leaves.len() {
            return Err(mismatch(format!(
                "{} levels with parities {parities:?} for the finest level {}",
                leaves.len(),
                self.setup.finest
            )));
        }
        for l in &mut leaves {
            l.sort_unstable();
        }
        // ==================== wall columns: begin (docs/spec/wall_column.md)
        // a regrid keeps the patches around the bodies and does not make them (C-D24), so the
        // grid of a file written without columns can lack some
        if let Some(w) = self.setup.walls.as_ref().filter(|_| len > 0) {
            let (missing, all) = w.missing_patches(leaves.get(usize::from(self.setup.finest)).map_or(&[][..], |l| &l[..]));
            if missing > 0 {
                return Err(mismatch(format!(
                    "its grid lacks {missing} of the {all} patches around the bodies that turbulence.wall_columns reads (it was written without \
                     the columns): start from step 0, or continue without them (docs/spec/wall_column.md 5)"
                )));
            }
        }
        // ==================== wall columns: end
        // ==================== wall band: begin (amr_pool.md 14.36, C-D46)
        // the positions inside the bodies stay absent
        let holes = self.setup.walls.as_ref().map_or(&[][..], |w| w.holes());
        let forest = Forest::from_leaves(self.setup.tbox, &leaves, holes).map_err(|err| mismatch(err.to_string()))?;
        // ==================== wall band: end
        drop(leaves);
        // the open boundaries' state, sized by the present tables
        let mut snapshot = self.open_snapshot()?;
        if let Some(s) = &mut snapshot {
            for (name, values) in snapshot_f64_mut(s) {
                if !values.is_empty() {
                    reader.read_into(&format!("pool/open/{name}"), values)?;
                }
            }
            for (name, values) in snapshot_i64_mut(s) {
                if !values.is_empty() {
                    reader.read_into(&format!("pool/open/{name}"), values)?;
                }
            }
        }
        // the force the stored distributions of each level carry (docs/spec/force.md 3): the
        // header's per level, or the commanded one for a file without them
        let mut notes = Vec::new();
        let step = reader.step();
        let commanded = Force::uniform(self.commands.accel_before(step)?);
        let mut prevs = Vec::new();
        for l in 0..=self.setup.finest as usize {
            let stored = meta.get("force_prev").map(|v| v.get(l));
            let stored = match stored {
                Some(None) => return Err(mismatch(format!("its header holds no body force for level {l}"))),
                Some(Some(v)) => Some(v),
                None => None,
            };
            let want = commanded.at_level(l);
            prevs.push(crate::checkpoint::checkpoint_force_prev(stored, &want, &format!("level {l}"), &mut notes).map_err(mismatch)?);
        }
        let now = Force::uniform(self.commands.accel_of(step)?);
        // ==================== placement: begin (amr_pool.md 14.39, C-D49, C-D53)
        // the old devices leave; the new ones on the same pools, placed anew
        // ==================== load movement: begin (amr_pool.md 14.40)
        if let Some(t) = &mut self.transit {
            for lane in &mut t.lanes {
                lane.release();
            }
        }
        // ==================== load movement: end
        self.devs.clear();
        let (mut raws, outline, _) = load_devs(&self.setup, self.threads, &self.kinds, forest, self.cuts.own().cloned())?;
        let mut rule = self.rule.clone();
        size_trees(&mut raws, &rule)?;
        let cuts = first_cuts(&self.setup, &mut raws, &outline, &rule)?;
        let (derived, layout) = derive_devs(&self.setup, &mut raws, &cuts, outline)?;
        rule.overhead = layout.copies();
        // the list position of every patch of the file
        if layout.len() != n {
            return Err(mismatch(format!("it holds {n} patches, the tree of its leaves {}", layout.len())));
        }
        let mut order = vec![usize::MAX; n];
        for k in 0..n {
            let Some(&j) = at.get(&(layout.level[k], layout.key[k], layout.role[k])) else {
                return Err(mismatch(format!(
                    "the rebuilt tree has a patch at level {} key {} that the file does not",
                    layout.level[k], layout.key[k]
                )));
            };
            order[j] = k;
        }
        drop(at);
        if order.contains(&usize::MAX) {
            return Err(mismatch("it holds a patch twice".into()));
        }
        // ==================== checkpoint rows: begin (amr_pool.md 14.54, C-D84)
        // the list positions of the stored rows in the order of the file; the ghost slots keep
        // the values of fresh fields (F 0, A 0, E none, r 0), which the step writes before it
        // reads them
        let order: Vec<usize> = order.into_iter().filter(|&k| kept(layout.level[k], layout.role[k])).collect();
        let cells = (order.len() * PATCH_CELLS) as u64;
        // ==================== checkpoint rows: end
        // every section in the order of the file, a piece at a time
        let int = self.int_arithmetic();
        let mut outside = 0u64;
        {
            let mut s = FSource::open(&mut reader, "pool/f", order.len()).map_err(|e| mismatch(e.to_string()))?;
            fill_pieces(&mut raws, &layout, &order, &[CompRows::F(0)], &mut |piece, host| {
                let f = &mut host.f[0][..piece.len() * Q * PATCH_CELLS];
                s.fill(f)?;
                if int {
                    // the values written into F between steps (fixedpoint.md 9, spec 17.10)
                    for (j, &k) in piece.iter().enumerate() {
                        if layout.role[k] != REAL {
                            continue;
                        }
                        for q in 0..Q {
                            let limit = r5_limit(q);
                            let row = &f[(j * Q + q) * PATCH_CELLS..(j * Q + q + 1) * PATCH_CELLS];
                            outside += row.iter().filter(|&&raw| (raw as i64 as f64 * (-60f64).exp2()).abs() > limit).count() as u64;
                        }
                    }
                }
                Ok(())
            })?;
            s.finish()?;
        }
        if outside > 0 {
            return Err(mismatch(format!(
                "{outside} of its stored values are above their R5 limits; the integer path cannot continue it (spec 17.10)"
            )));
        }
        {
            let mut s = WordSource::open(&mut reader, "pool/a", Dtype::F64, cells).map_err(|e| mismatch(e.to_string()))?;
            fill_pieces(&mut raws, &layout, &order, &[CompRows::A], &mut |piece, host| {
                s.fill(bytemuck::cast_slice_mut(&mut host.comp.a[..piece.len() * PATCH_CELLS]))
            })?;
            s.finish()?;
        }
        {
            let mut s = WordSource::open(&mut reader, "pool/e", Dtype::I64, cells).map_err(|e| mismatch(e.to_string()))?;
            fill_pieces(&mut raws, &layout, &order, &[CompRows::E], &mut |piece, host| {
                s.fill(bytemuck::cast_slice_mut(&mut host.comp.e[..piece.len() * PATCH_CELLS]))
            })?;
            s.finish()?;
        }
        {
            let mut s = WordSource::open(&mut reader, "pool/r", Dtype::U32, cells).map_err(|e| mismatch(e.to_string()))?;
            fill_pieces(&mut raws, &layout, &order, &[CompRows::R], &mut |piece, host| {
                s.fill(bytemuck::cast_slice_mut(&mut host.comp.r[..piece.len() * PATCH_CELLS]))
            })?;
            s.finish()?;
        }
        // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
        if self.setup.sa() {
            // the free stream in every patch first: the slots the file does not store (the
            // step writes them before it reads them) and all of them for a file written
            // without the model, where the model starts anew
            fill_far(&mut raws, &layout, &self.setup.params[0])?;
            if held {
                let name = if sst { "pool/k" } else { "pool/nt" };
                let mut s = WordSource::open(&mut reader, name, Dtype::F64, cells).map_err(|e| mismatch(e.to_string()))?;
                fill_pieces(&mut raws, &layout, &order, &[CompRows::Nt], &mut |piece, host| {
                    s.fill(bytemuck::cast_slice_mut(&mut host.comp.nt[..piece.len() * PATCH_CELLS]))
                })?;
                s.finish()?;
                if sst {
                    let mut s = WordSource::open(&mut reader, "pool/sst", Dtype::F64, 2 * cells).map_err(|e| mismatch(e.to_string()))?;
                    fill_pieces(&mut raws, &layout, &order, &[CompRows::Sst], &mut |piece, host| {
                        s.fill(bytemuck::cast_slice_mut(&mut host.comp.sst[..2 * piece.len() * PATCH_CELLS]))
                    })?;
                    s.finish()?;
                }
            } else if sst && has_nt {
                // a file of the Spalart-Allmaras model: its nu~ into the row of k, from which
                // the end of the restore makes k and omega (turbulence.md 14.6)
                let mut s = WordSource::open(&mut reader, "pool/nt", Dtype::F64, cells).map_err(|e| mismatch(e.to_string()))?;
                fill_pieces(&mut raws, &layout, &order, &[CompRows::Nt], &mut |piece, host| {
                    s.fill(bytemuck::cast_slice_mut(&mut host.comp.nt[..piece.len() * PATCH_CELLS]))
                })?;
                s.finish()?;
            } else {
                let theirs = meta["turbulence"].as_str().unwrap_or("subgrid");
                notes.push(format!(
                    "the checkpoint holds no {} (it was written with turbulence.model = \"{theirs}\"): the model starts at its free stream in \
                     every cell (turbulence.md {})",
                    if sst { "k and omega" } else { "nu~" },
                    if sst { "14.6" } else { "9.8" }
                ));
            }
            raw_distances(&self.setup, &mut raws, &layout)?;
        }
        // ==================== turbulence: end
        drop(order);
        let (mut devs, links) = start_devs(&self.setup, raws, &derived, Some(&parities))?;
        // ==================== placement: end
        // before anything that reads the levels' forces (the table nodes' state)
        for d in devs.iter_mut() {
            on_pool!(d, p => {
                p.dev.ms.set_force_prev(&prevs)?;
                p.dev.ms.set_force(&now)?;
            });
        }
        if let Some(s) = &snapshot {
            for d in devs.iter_mut() {
                on_pool!(d, p => if let Some(o) = &mut p.dev.hook.0 {
                    o.restore_whole(&mut p.dev.ex, &mut p.dev.f, s)?;
                });
            }
        }
        // ==================== compressible pool walls: begin (amr_pool.md 14.26, 14.32)
        // ==================== wall columns: begin (docs/spec/wall_column.md)
        if columns_fewer {
            notes.push(
                "the checkpoint was written before the rule of the turning wall: the columns the rule takes away are left out, the walls under \
                 them go on with the wall law (wall_column.md 3.8)"
                    .to_string(),
            );
        }
        if columns_made {
            notes.push(
                "the wall columns of the checkpoint are those of the Spalart-Allmaras model: the velocity of their rows stays, k and omega of the \
                 rows start from nu~ and the shear (turbulence.md 14.6)"
                    .to_string(),
            );
        } else if columns_anew && other_columns {
            notes.push(
                "the wall columns of the checkpoint are those of another turbulence model: they start anew from the cells (turbulence.md 14.8)"
                    .to_string(),
            );
        } else if columns_anew {
            notes.push(
                "the checkpoint holds no wall columns (it was written without turbulence.wall_columns): they start anew from the cells (wall_column.md)"
                    .to_string(),
            );
        }
        // ==================== wall columns: end
        if let Some(ws) = &wall_state {
            for d in devs.iter_mut() {
                on_pool!(d, p => {
                    let CompDevice { ex, f, ms, hook } = &mut p.dev;
                    if let Some(w) = &mut hook.1 {
                        w.set_state(ex, f, ms, ws)?;
                    }
                });
            }
        }
        // ==================== compressible pool walls: end
        // the record belonged to the state that was replaced
        comp_devices::clear_range_record(&mut dyns(&mut devs))?;
        self.slots = devs
            .iter_mut()
            .map(|d| on_pool!(d, p => p.dev.ex.capacity(PoolKind::Slots)))
            .collect::<Result<Vec<_>, _>>()?;
        self.devs = devs;
        self.links = links;
        self.rule = rule;
        self.cuts = cuts;
        self.real_patches = layout.real_patches(&self.geo);
        self.layout = Arc::new(layout);
        self.previous = (t.len() == 3).then(|| PlanThresholds {
            refine: t[0],
            coarsen: t[1],
            acoustic: t[2],
        });
        self.regrids = meta["regrids"].as_u64().unwrap_or(0);
        self.step = reader.step();
        self.notes.extend(notes);
        // the ramp and the schedule of the configuration, brought to the step (spec 19.3)
        self.commands.rewind();
        self.apply_commands()?;
        // ==================== k-omega SST: begin (docs/spec/turbulence.md 14.6)
        // a file of the Spalart-Allmaras model in a run with the k-omega SST model
        if sst && !has_sst && has_nt {
            let (cells, above) = self.sst_from_nu_tilde()?;
            self.notes.push(format!(
                "the checkpoint holds nu~ of the Spalart-Allmaras model (turbulence.model = \"{}\"): k and omega of the k-omega SST model start from \
                 its eddy viscosity and the strain rate of the flow in {cells} cells, {above} of them with omega above the free stream's \
                 (turbulence.md 14.6)",
                meta["turbulence"].as_str().unwrap_or("sa")
            ));
        }
        // ==================== k-omega SST: end
        // ==================== load movement: begin (amr_pool.md 14.40)
        if let Some(line) = self.plan_transit()? {
            self.notes.push(line);
        }
        // ==================== load movement: end
        Ok(())
    }

    /// Bytes of the fields of the devices of one kind.
    fn memory_bytes(&self, gpu: bool) -> u64 {
        self.kinds
            .iter()
            .zip(&self.slots)
            .filter(|(k, _)| matches!(k, PoolDevice::Gpu(_)) == gpu)
            .map(|(_, &s)| s * PATCH_CELLS as u64 * self.setup.cell_bytes())
            .sum()
    }

    fn host_memory_bytes(&self) -> u64 {
        self.memory_bytes(false)
    }

    fn gpu_memory_bytes(&self) -> u64 {
        self.memory_bytes(true)
    }

    /// One line on the devices for the log (`amr_pool.md` 14.39): each device's speed, its
    /// pool, and the patches of the present list it owns and holds.
    pub fn devices_summary(&self) -> String {
        let total: f64 = self.rule.speed.iter().sum();
        let owned = self.owned_patches();
        let held = self.held_patches();
        let parts: Vec<String> = self
            .kinds
            .iter()
            .enumerate()
            .map(|(d, k)| {
                let speed = if self.rule.measured {
                    format!("{:.1} M cell updates/s on a box of one level", self.rule.speed[d] * 1e-6)
                } else {
                    format!("share {:.1} %", 100.0 * self.rule.speed[d] / total)
                };
                let pool = match self.rule.caps[d] {
                    NO_CAP => "a pool that grows".to_string(),
                    cap if self.rule.fixed[d] => format!("a pool of {cap} data slots"),
                    cap => format!("memory for {cap} data slots"),
                };
                format!("{} ({speed}; {pool}; owns {} patches, holds {})", k.name(self.threads), owned[d], held[d])
            })
            .collect();
        // ==================== fine levels by the pools: begin (amr_pool.md 14.48, C-D77)
        if self.rule.fine_by_pools {
            return format!(
                "devices: {}; the patches are placed at every regrid: the levels >= 1 by the pools alone, the faster device first (devices.fine_levels = \"pools\", amr_pool.md 14.48, C-D77), level 0 by the pools and speeds (C-D51)",
                parts.join(", ")
            );
        }
        // ==================== fine levels by the pools: end
        // ==================== the levels of the walls first: begin (amr_pool.md 14.63, C-D95)
        if self.rule.fine_walls_first {
            return format!(
                "devices: {}; the patches are placed at every regrid: the levels >= 1 by the pools alone, the faster device first, the levels above the flow's (from level {} on) before those of the flow (devices.fine_levels = \"walls_first\", amr_pool.md 14.63, C-D95), level 0 by the pools and speeds (C-D51)",
                parts.join(", "),
                self.rule.walls_from
            );
        }
        // ==================== the levels of the walls first: end
        // ==================== every level by itself: begin (amr_pool.md 14.56, C-D88)
        if self.rule.fine_by_levels {
            return format!(
                "devices: {}; the patches are placed at every regrid: every level by itself, its real patches by the speeds, the finest level first (devices.fine_levels = \"levels\", amr_pool.md 14.56, C-D88)",
                parts.join(", ")
            );
        }
        // ==================== every level by itself: end
        format!(
            "devices: {}; the patches are placed by the pools and speeds at every regrid, levels >= 1 by one cut (amr_pool.md 14.39, C-D51, C-D56)",
            parts.join(", ")
        )
    }

    // ==================== speeds from the steps: begin (amr_pool.md 14.55, C-D87)
    /// The cell updates of a level-0 step each device owns: 64 cells of every real patch,
    /// `2^level` times.
    fn owned_work(&self) -> Vec<f64> {
        let mut work = vec![0.0f64; self.kinds.len()];
        for k in self.layout.with_role(REAL) {
            work[usize::from(self.layout.owner[k])] +=
                (PATCH_CELLS as u64 * (1u64 << self.layout.level[k])) as f64;
        }
        work
    }

    /// Lets the speeds the patches are placed by follow the steps (C-D87). `busy`: the seconds
    /// of a level-0 step each device spent in its passes, their waits for its own queued work,
    /// its hooks and the packing and unpacking of the exchanges: all but the waits for other
    /// devices. When the busiest device with work is busier than the least busy one by more
    /// than the tolerance, the speed of a device becomes its work over its busy time, and that
    /// of a device without work its speed on the box times the mean of that ratio over the
    /// others. Rule P (C-D51, C-D56) then gives every device the work of the same time at the
    /// next regrid. Returns the part of the log line.
    fn follow_steps(&mut self, busy: &[f64]) -> String {
        let Some(tolerance) = self.rule.follow else {
            return String::new();
        };
        let work = self.owned_work();
        let active: Vec<usize> = (0..busy.len())
            .filter(|&d| work[d] > 0.0 && busy[d] > 0.0)
            .collect();
        if active.len() < 2 {
            return String::new();
        }
        let most = active.iter().map(|&d| busy[d]).fold(0.0, f64::max);
        let least = active
            .iter()
            .map(|&d| busy[d])
            .fold(f64::INFINITY, f64::min);
        if most <= least * (1.0 + tolerance) {
            return String::new();
        }
        let mut ratio = 0.0;
        for &d in &active {
            self.rule.speed[d] = work[d] / busy[d];
            ratio += self.rule.speed[d] / self.rule.box_speed[d];
        }
        ratio /= active.len() as f64;
        self.speeds_moved = true;
        for d in 0..busy.len() {
            if !active.contains(&d) {
                self.rule.speed[d] = self.rule.box_speed[d] * ratio;
            }
        }
        let speeds: Vec<String> = self
            .kinds
            .iter()
            .enumerate()
            .map(|(d, k)| {
                format!(
                    "{} {:.2} M (busy {:.3} s)",
                    k.name(self.threads),
                    self.rule.speed[d] * 1e-6,
                    busy[d]
                )
            })
            .collect();
        format!(
            "; speeds from the steps (amr_pool.md 14.55, C-D87: the busiest device {:.0} % above the least busy), cell updates/s for the next placement: {}",
            100.0 * (most / least - 1.0),
            speeds.join(", ")
        )
    }
    // ==================== speeds from the steps: end

    // ==================== device timers: begin (amr_pool.md 14.33)
    /// One line on the host time of the level-0 steps since the last call, device by device
    /// (`lbm_pool::comp_devices::take_times`): seconds per level-0 step in the passes (a GPU
    /// only queues there), the waits for each device's queued work, its hooks (walls, open
    /// boundaries), packing and unpacking of the exchanges, the waits for the rows of other
    /// devices (14.38); then the seconds per level-0 step of
    /// each level. The exchanges of samples between the steps count too; those of a regrid do
    /// not (`between_steps` logs the times before every regrid and the time of the regrid).
    pub fn step_times(&mut self) -> Option<String> {
        let t = lbm_pool::comp_devices::take_times();
        if t.steps == 0 {
            return None;
        }
        let n = t.steps as f64;
        let get = |v: &[f64], d: usize| v.get(d).copied().unwrap_or(0.0) / n;
        // ==================== speeds from the steps: begin (amr_pool.md 14.55, C-D87)
        let busy: Vec<f64> = (0..self.kinds.len())
            .map(|d| {
                get(&t.run, d)
                    + get(&t.sync, d)
                    + get(&t.hooks, d)
                    + get(&t.gather, d)
                    + get(&t.scatter, d)
            })
            .collect();
        let followed = self.follow_steps(&busy);
        // ==================== speeds from the steps: end
        let devices: Vec<String> = self
            .kinds
            .iter()
            .enumerate()
            .map(|(d, k)| {
                format!(
                    "{}: pass {:.3}, sync {:.3}, hooks {:.3}, pack {:.3}, unpack {:.3}, waits for other devices {:.3}",
                    k.name(self.threads),
                    get(&t.run, d),
                    get(&t.sync, d),
                    get(&t.hooks, d),
                    get(&t.gather, d),
                    get(&t.scatter, d),
                    get(&t.wait, d)
                )
            })
            .collect();
        let levels: Vec<String> = t.level.iter().enumerate().map(|(l, s)| format!("{l}: {:.3}", s / n)).collect();
        // ==================== load movement: begin (amr_pool.md 14.40)
        // the windows of the lane: a part of the line
        let mut lane = String::new();
        if let Some(tr) = &self.transit {
            let w = &t.transit;
            if w.windows > 0 {
                let nw = w.windows as f64;
                let by_level: Vec<String> = w
                    .levels
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| v.windows > 0)
                    .map(|(l, v)| {
                        let of = v.windows as f64;
                        format!(
                            "{l}: {:.0} windows of {:.0} patches ({:.0} loaded), open {:.3}, wait {:.3}",
                            of / n,
                            v.moved as f64 / of,
                            v.loaded as f64 / of,
                            v.open / n,
                            v.wait / n
                        )
                    })
                    .collect();
                lane = format!(
                    "; load movement (14.40): {:.0} windows (by level {}), {:.0} patches a window ({:.0} loaded), {:.1} MB to the buffer and {:.1} MB back; {}: rows kept {:.3}, windows open {:.3}, waits for the buffer {:.3}, rows put back {:.3}; the buffer on {}: rows packed {:.3}, loaded {:.3}, passes and the way back {:.3}, rows put home {:.3}, together {:.3}",
                    nw / n,
                    by_level.join("; "),
                    w.moved as f64 / nw,
                    w.loaded as f64 / nw,
                    w.bytes_up as f64 / n * 1e-6,
                    w.bytes_down as f64 / n * 1e-6,
                    names(&self.kinds, &tr.homes(), self.threads),
                    w.snapshot / n,
                    w.open / n,
                    w.wait / n,
                    w.commit / n,
                    names(&self.kinds, &tr.buffers, self.threads),
                    w.fill / n,
                    w.load / n,
                    w.compute / n,
                    w.back / n,
                    w.wall / n
                );
            }
        }
        // ==================== load movement: end
        // the operations one by one (LBM_STEP_OPS, a diagnosis)
        let mut ops = t.ops;
        ops.sort_by_key(|&((d, l, _), _)| (d, l));
        let mut by_op = String::new();
        let mut at = None;
        for ((d, l, kind), s) in ops {
            if at != Some((d, l)) {
                by_op += &format!("\n  {} level {l}:", self.kinds[d].name(self.threads));
                at = Some((d, l));
            }
            by_op += &format!(" {kind} {:.3},", s / n);
        }
        // ==================== wall stage seconds: begin (amr_pool.md 14.65)
        // what of the devices' hooks the kernels of the wall columns and the other wall stages took
        // (a device whose kernels run in the background counts the seconds to start them; walls
        // made anew at a regrid count from zero, and the run logs the times before every regrid)
        let mut walls = String::new();
        for (d, dev) in self.devs.iter_mut().enumerate() {
            if let Some(s) = on_pool!(dev, p => p.dev.hook.1.as_mut().map(|w| w.take_stage_seconds())) {
                let lead = if walls.is_empty() { "; of the hooks," } else { ";" };
                walls += &format!("{lead} device {d}: wall columns {:.3}, other wall stages {:.3}", s[0] / n, s[1] / n);
            }
        }
        // ==================== wall stage seconds: end
        Some(format!(
            "step times (s per level-0 step over {} steps, amr_pool.md 14.33): {:.3} in all; {}; {} exchanges ({:.1} MB); by level {}{lane}{walls}{by_op}{followed}",
            t.steps,
            t.total / n,
            devices.join("; "),
            (t.messages as f64 / n).round(),
            t.bytes as f64 / n * 1e-6,
            levels.join(", ")
        ))
    }
    // ==================== device timers: end

    // ==================== wall forces: begin (amr_pool.md 14.34)
    /// The wall values of every table node in table order, each from the device that owns it
    /// (`None` without bodies).
    pub fn wall_values(&mut self) -> Result<Option<Vec<(NodeWall, NodeWallValues)>>, SimError> {
        let mut all = Vec::new();
        let mut nodes = None;
        for d in self.devs.iter_mut() {
            if let Some((n, own)) = on_pool!(d, p => own_walls(p))? {
                nodes = Some(n);
                all.extend(own);
            }
        }
        let Some(n) = nodes else {
            return Ok(None);
        };
        all.sort_by_key(|x| x.0);
        if all.len() != n || all.iter().enumerate().any(|(i, x)| x.0 as usize != i) {
            return Err(SimError::Invalid(format!("the devices own {} of the {n} table nodes, not each once", all.len())));
        }
        Ok(Some(all.into_iter().map(|(_, g, v)| (g, v)).collect()))
    }

    /// The force on the bodies after the last step (`[output.forces]`): the momentum the table
    /// nodes gave their walls in the last step of ℓ_w (`wall.md` 6), summed in table order,
    /// per unit time; the moment of each node's part at the centroid of its wall. `None`
    /// without bodies.
    pub fn forces(&mut self, config: &Config) -> Result<Option<BodyForces>, SimError> {
        let Some(nodes) = self.wall_values()? else {
            return Ok(None);
        };
        let u = &self.units;
        // momentum per step of ℓ_w in the lattice units of ℓ_w, to N: rho dx^4 / dt^2 of ℓ_w
        let lw = i32::from(self.setup.finest);
        let scale = u.density * u.dx0.powi(4) / (u.dt0 * u.dt0) / 4f64.powi(lw);
        let p = config.output.forces.moment_point;
        let mut f = [CompensatedSum::default(); 3];
        let mut m = [CompensatedSum::default(); 3];
        for (g, v) in &nodes {
            let fb = v.exchange.map(|x| x * scale);
            let r = [0, 1, 2].map(|a| g.centroid[a] - p[a]);
            let mo = cross(r, fb);
            for a in 0..3 {
                f[a].add(fb[a]);
                m[a].add(mo[a]);
            }
        }
        let (force, moment) = (f.map(|s| s.value()), m.map(|s| s.value()));
        let (along, lift, q, area) = coefficient_frame(config);
        Ok(Some(BodyForces {
            force,
            moment,
            drag: dot(force, along) / (q * area),
            lift: dot(force, lift) / (q * area),
            pitch: -moment[2] / (q * area * config.reference.length),
        }))
    }

    /// The wall of the bodies to `path` (`[output.surface]`, a `.vtp` file): one triangle per
    /// table node with wall, equilateral, of the node's wall area, in the plane normal to its
    /// wall area vector at the centroid of its wall, counter-clockwise seen from the fluid; the
    /// fields of `output.surface.fields` per triangle. `heat_flux` is not computed (the walls
    /// are adiabatic) and is left out. Returns the triangles written, `None` without bodies.
    pub fn write_surface(&mut self, config: &Config, path: &Path) -> Result<Option<(usize, Vec<SurfaceField>)>, SimError> {
        let Some(nodes) = self.wall_values()? else {
            return Ok(None);
        };
        let u = &self.units;
        let lw = i32::from(self.setup.finest);
        let dx = u.dx0 / 2f64.powi(lw);
        let nu_ref = u.lattice_viscosity0 * 2f64.powi(lw);
        let (along, _, q, _) = coefficient_frame(config);
        let mut points: Vec<[f64; 3]> = Vec::new();
        let mut pressure = Vec::new();
        let mut shear: Vec<[f64; 3]> = Vec::new();
        let mut cf = Vec::new();
        let mut y_plus = Vec::new();
        let mut temperature = Vec::new();
        let mut wall_y = Vec::new();
        let mut area_vector: Vec<[f64; 3]> = Vec::new();
        let mut element: Vec<i32> = Vec::new();
        for (k, (g, v)) in nodes.iter().enumerate() {
            let a = dot(g.area_vector, g.area_vector).sqrt();
            if !(a > 0.0) {
                continue;
            }
            let n = g.area_vector.map(|x| x / a);
            // two directions in the wall: e1 x e2 = n
            let helper = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let e1 = {
                let c = cross(helper, n);
                let l = dot(c, c).sqrt();
                c.map(|x| x / l)
            };
            let e2 = cross(n, e1);
            // an equilateral triangle of area a: circumradius sqrt(4 a / sqrt 3) / sqrt 3
            let r = (4.0 * a / 3f64.sqrt()).sqrt() / 3f64.sqrt();
            for j in 0..3 {
                let t = 2.0 * std::f64::consts::PI * j as f64 / 3.0;
                points.push([0, 1, 2].map(|i| g.centroid[i] + r * (t.cos() * e1[i] + t.sin() * e2[i])));
            }
            let p = u.pressure_to_pa(v.rho * v.theta / 3.0);
            pressure.push(p);
            let tau = v.tau_w * u.pressure_scale();
            shear.push(v.t_dir.map(|x| x * tau));
            let sign = if dot(v.t_dir, along) < 0.0 { -1.0 } else { 1.0 };
            cf.push(sign * tau.abs() / q);
            let nu = if v.nu_w > 0.0 { v.nu_w } else { nu_ref };
            y_plus.push(g.wall_y / dx * v.u_tau / nu);
            temperature.push(u.temperature_of(if v.theta_w > 0.0 { v.theta_w } else { v.theta }));
            wall_y.push(g.wall_y);
            area_vector.push(g.area_vector);
            element.push(i32::try_from(k).unwrap_or(i32::MAX));
        }
        let level = vec![f64::from(lw); pressure.len()];
        let cp: Vec<f64> = pressure.iter().map(|p| p / q).collect();
        let mesh = SurfaceMesh::new(&points);
        let mut arrays = Vec::new();
        let mut written = Vec::new();
        for &field in &config.output.surface.fields {
            let name = field.name();
            let array = match field {
                SurfaceField::Pressure => SurfaceArray::per_triangle(name, &pressure),
                SurfaceField::PressureCoefficient => SurfaceArray::per_triangle(name, &cp),
                SurfaceField::WallShearStress => SurfaceArray::per_triangle_vectors(name, &shear),
                SurfaceField::SkinFrictionCoefficient => SurfaceArray::per_triangle(name, &cf),
                SurfaceField::YPlus => SurfaceArray::per_triangle(name, &y_plus),
                SurfaceField::Temperature => SurfaceArray::per_triangle(name, &temperature),
                SurfaceField::WallDistance => SurfaceArray::per_triangle(name, &wall_y),
                SurfaceField::AreaVector => SurfaceArray::per_triangle_vectors(name, &area_vector),
                SurfaceField::Level => SurfaceArray::per_triangle(name, &level),
                SurfaceField::Element => SurfaceArray::per_triangle(name, &element),
                SurfaceField::HeatFlux => continue,
            };
            arrays.push(array);
            written.push(field);
        }
        let options = VtpOptions {
            compression: config.output.surface.compress.then_some(1),
            time: Some(self.time()),
            step: Some(self.step),
            ..VtpOptions::default()
        };
        write_vtp(path, &mesh, &arrays, &options).map_err(|e| SimError::Invalid(format!("{}: {e}", path.display())))?;
        Ok(Some((pressure.len(), written)))
    }
    // ==================== wall forces: end

    // ==================== compressible pool walls: begin (amr_pool.md 14.26, 14.32)
    /// The populations, A and E of the table nodes of the bodies, in table order, each from
    /// the device that owns it (`None` without bodies).
    pub fn wall_state(&mut self) -> Result<Option<WallState>, SimError> {
        let mut parts = Vec::with_capacity(self.devs.len());
        let mut nodes = 0;
        for d in self.devs.iter_mut() {
            if let Some((n, own)) = on_pool!(d, p => own_state(p))? {
                nodes = n;
                parts.push(own);
            }
        }
        if parts.is_empty() {
            return Ok(None);
        }
        let mut state = join_state(nodes, &parts)?;
        // ==================== wall columns: begin (docs/spec/wall_column.md)
        let mut columns = Vec::with_capacity(self.devs.len());
        let mut len = 0;
        for d in self.devs.iter_mut() {
            let own = on_pool!(d, p => match &mut p.dev.hook.1 {
                Some(w) => w.columns_own(&mut p.dev.ex, &mut p.dev.f)?,
                None => None,
            });
            if let Some((n, own)) = own {
                len = n;
                columns.push(own);
            }
        }
        if len > 0 {
            state.columns = join_columns(len, &columns)?;
        }
        // ==================== wall columns: end
        Ok(Some(state))
    }

    // ==================== own exchange peers: begin (amr_pool.md 14.45, C-D75)
    /// `[from][to]`: the hooks of device `from` have rows of their own exchanges (the walls')
    /// for device `to` ([`CompStepDevice::hook_sends`]): the devices that wait for each other
    /// at the walls' exchange of the next step.
    pub fn hook_peers(&mut self) -> Vec<Vec<bool>> {
        let devs = dyns(&mut self.devs);
        let n = devs.len();
        devs.iter().map(|d| (0..n).map(|to| d.hook_sends(to as u32)).collect()).collect()
    }
    // ==================== own exchange peers: end

    /// One line on the bodies for the log, `None` without bodies.
    pub fn bodies_summary(&self) -> Option<String> {
        let lines: Vec<String> = self
            .devs
            .iter()
            .filter_map(|d| on_pool!(d, p => p.dev.hook.1.as_ref().map(|w| w.describe())))
            .chain(self.setup.walls.as_ref().and_then(|w| w.describe_columns()))
            .collect();
        (!lines.is_empty()).then(|| lines.join("; "))
    }

    // ==================== wall band: begin (amr_pool.md 14.36, C-D46)
    /// The absent positions of the tree of device 0, per level: the inside of the bodies beyond
    /// their band.
    pub fn absent_positions(&mut self) -> Result<Vec<u64>, SimError> {
        on_pool!(&mut self.devs[0], p => {
            let mut out: Vec<u64> = Vec::new();
            tree::for_nodes(&mut p.dev.ex, |_, nodes| {
                for i in 0..nodes.state.len() {
                    if nodes.state[i] == tree::ABSENT {
                        let l = usize::from(nodes.level[i]);
                        if out.len() <= l {
                            out.resize(l + 1, 0);
                        }
                        out[l] += 1;
                    }
                }
                Ok(false)
            })?;
            Ok(out)
        })
    }
    // ==================== wall band: end

    /// Table nodes of the bodies, `None` without bodies.
    fn wall_nodes(&self) -> Option<usize> {
        on_pool!(&self.devs[0], p => p.dev.hook.1.as_ref().map(|w| w.nodes()))
    }
    // ==================== compressible pool walls: end
}

/// The first `n` slots of `host` at the free stream of raw slots `bits` and entropy variable
/// `a_inf` (spec 18.2): the rows F and A of a piece of real patches of the box. E and the
/// remainders stay as the fields were made (none, zero).
fn fill_free_stream(bits: &[u64; Q], a_inf: f64, n: usize, host: &mut CompStepFields) {
    for s in 0..n {
        for c in 0..PATCH_CELLS {
            for (q, &b) in bits.iter().enumerate() {
                host.f[0][(s * Q + q) * PATCH_CELLS + c] = b;
            }
            host.comp.a[s * PATCH_CELLS + c] = a_inf;
        }
    }
}

// ==================== compressible initial: begin (spec 20.3)
/// Writes the state of `[initial]` over the free stream `fill_free_stream` left in a piece:
/// slot `j` of `host` holds the real patch `piece[j]` of the list, and every patch gets the
/// file's fit at its own spacing ([`super::initial::InitialSource::fit`], the differences of
/// its first collision at that spacing, which reads the neighbours of the cells from the file,
/// not from the piece); the start then makes the covered patches from their children
/// (`restrict_all`) and the walls take their cells (`amr_pool.md` 14.26). Cells outside the
/// box (`n0 2^l` cells of level `l`) keep the free stream. E stays unset: the first
/// macroscopic pass makes it from A (spec 20.2). `totals` gathers what the log says.
#[allow(clippy::too_many_arguments)]
fn fill_initial(
    geo: &Geo,
    storage: Storage,
    int: bool,
    src: &super::initial::InitialSource,
    reference: &RefParams,
    layout: &Layout,
    piece: &[usize],
    host: &mut CompStepFields,
    totals: &mut super::initial::FitTotals,
) -> Result<(), SimError> {
    let mut levels: Vec<u8> = piece.iter().map(|&k| layout.level[k]).collect();
    levels.sort_unstable();
    levels.dedup();
    let mut bits = [0u64; Q];
    for l in levels {
        let scale = 1i64 << l;
        let size: [i64; 3] = std::array::from_fn(|a| geo.n[a] as i64 * scale);
        let mut cells = Vec::new();
        let mut at = Vec::new();
        for (s, &k) in piece.iter().enumerate() {
            if layout.level[k] != l {
                continue;
            }
            let c0 = Geo::coords(l, layout.key[k]);
            for c in 0..PATCH_CELLS {
                let x: [i64; 3] = std::array::from_fn(|ax| {
                    i64::from(c0[ax]) * PATCH_N + ((c >> (2 * ax)) & 3) as i64 - geo.pad[ax] * scale
                });
                if (0..3).any(|ax| x[ax] < 0 || x[ax] >= size[ax]) {
                    continue;
                }
                cells.push(x.map(|v| v as i32));
                at.push((s, c));
            }
        }
        if cells.is_empty() {
            continue;
        }
        let fit = src.fit(l, &cells, &super::initial::level_params(reference, l))?;
        for (i, &(s, c)) in at.iter().enumerate() {
            if int {
                if let Some(q) = (0..Q).find(|&q| fit.df[i][q].abs() > r5_limit(q)) {
                    return Err(SimError::Invalid(format!(
                        "compressible.arithmetic = \"int64\": the state of [initial] in cell {:?} of level {l} has a stored value {:.4} in direction {q}, above its limit {} (R5, spec 17.9); use arithmetic = \"fp64\" for this start",
                        cells[i],
                        fit.df[i][q],
                        r5_limit(q)
                    )));
                }
            }
            cell::encode(storage, &fit.df[i], &mut bits)?;
            for (q, &b) in bits.iter().enumerate() {
                host.f[0][(s * Q + q) * PATCH_CELLS + c] = b;
            }
            host.comp.a[s * PATCH_CELLS + c] = fit.a[i];
        }
        totals.merge(&fit.totals);
    }
    Ok(())
}
// ==================== compressible initial: end

impl CompCase for CompPoolRun {
    fn step(&mut self) -> Result<(), SimError> {
        CompPoolRun::step(self)
    }
    fn step_count(&self) -> u64 {
        self.step
    }
    fn time(&self) -> f64 {
        CompPoolRun::time(self)
    }
    fn units(&self) -> &CompUnits {
        &self.units
    }
    fn cells_per_level(&self) -> Vec<u64> {
        self.real_patches.iter().map(|p| p * PATCH_CELLS as u64).collect()
    }
    fn cell_updates(&self) -> f64 {
        self.real_patches
            .iter()
            .enumerate()
            .map(|(l, p)| (p * PATCH_CELLS as u64) as f64 * (l as f64).exp2())
            .sum()
    }
    fn device_name(&self) -> String {
        CompPoolRun::device_name(self)
    }
    fn host_memory_bytes(&self) -> u64 {
        CompPoolRun::host_memory_bytes(self)
    }
    fn gpu_memory_bytes(&self) -> Result<u64, SimError> {
        Ok(CompPoolRun::gpu_memory_bytes(self))
    }
    fn int_arithmetic(&self) -> bool {
        CompPoolRun::int_arithmetic(self)
    }
    fn range_record(&mut self) -> Result<u32, SimError> {
        CompPoolRun::range_record(self)
    }
    fn sample(&mut self) -> Result<CompSample, SimError> {
        CompPoolRun::sample(self)
    }
    fn counters(&mut self) -> Result<Counters, SimError> {
        CompPoolRun::counters(self)
    }
    fn write_volume(&mut self, config: &Config, path: &Path) -> Result<Vec<Field>, SimError> {
        CompPoolRun::write_volume(self, config, path)
    }
    fn render_slice(&mut self, slice: &SliceConfig, config: &Config) -> Result<SliceImage, SimError> {
        CompPoolRun::render_slice(self, slice, config)
    }
    fn write_slice_data(&mut self, data: &SliceDataConfig, config: &Config, path: &Path) -> Result<(SliceDataSummary, Vec<Field>), SimError> {
        CompPoolRun::write_slice_data(self, data, config, path)
    }
    fn write_checkpoint(&mut self, store: &CheckpointStore, config: &Config, diverged: bool) -> Result<CheckpointInfo, SimError> {
        CompPoolRun::write_checkpoint(self, store, config, diverged)
    }
    fn take_notes(&mut self) -> Vec<String> {
        std::mem::take(&mut self.notes)
    }
    fn step_times(&mut self) -> Option<String> {
        CompPoolRun::step_times(self)
    }
    fn forces(&mut self, config: &Config) -> Result<Option<BodyForces>, SimError> {
        CompPoolRun::forces(self, config)
    }
    fn write_surface(&mut self, config: &Config, path: &Path) -> Result<Option<(usize, Vec<SurfaceField>)>, SimError> {
        CompPoolRun::write_surface(self, config, path)
    }
    fn restore(&mut self, path: &Path) -> Result<(), SimError> {
        CompPoolRun::restore(self, path)
    }
    fn flush(&mut self) -> Result<(), SimError> {
        Ok(())
    }
    fn describe(&self, config: &Config) -> Vec<String> {
        let units = &self.units;
        let n = self.geo.n;
        let mut lines = vec![format!(
            "compressible case `{}` on the AMR pool: {} x {} x {} level-0 cells, levels 0 to {}, on the {}, dx0 = {} m, dt0 = {:e} s",
            config.case.name,
            n[0],
            n[1],
            n[2],
            self.setup.finest,
            self.device_name(),
            units.dx0,
            units.dt0
        )];
        if self.kinds.len() > 1 || self.rule.fixed.iter().any(|&f| f) {
            lines.push(self.devices_summary());
        }
        lines.push(describe_gas(config, units));
        let interval = Self::regrid_interval(config);
        let ind = self.indicator_params(config);
        // ==================== placement: begin (amr_pool.md 14.39, C-D50)
        let budget = config.cell_limit(self.setup.cell_bytes());
        let pools = self.rule.total().map(|s| s.saturating_mul(PATCH_CELLS as u64));
        let bound = match (budget, pools) {
            (Some(b), Some(p)) if p < b => format!(" (the pools of the devices hold {p} cells: every regrid plans for what they hold, amr_pool.md 14.39)"),
            _ => String::new(),
        };
        // ==================== placement: end
        lines.push(format!(
            "regrids every {} level-0 steps, cell budget {}{}, acoustic threshold {} of the dynamic pressure at {} cells per wavelength (spec 18.4, 18.5)",
            interval,
            budget.map_or("none".to_string(), |b| b.to_string()),
            bound,
            config.compressible.as_ref().map_or(0.0, |c| c.amr.acoustic_threshold),
            ind.cells_per_wave
        ));
        lines.push(thresholds_summary(config, &self.commands.target_velocity()));
        // ==================== compressible pool walls: begin (amr_pool.md 14.26)
        if let Some(b) = self.bodies_summary() {
            lines.push(format!("bodies: {b}"));
        }
        // ==================== compressible pool walls: end
        lines
    }
    fn between_steps(&mut self, config: &Config, layout: &OutputLayout, log: &mut dyn FnMut(String)) -> Result<(), SimError> {
        let interval = Self::regrid_interval(config);
        if interval > 0 && due(self.step, interval) {
            // the device times of the steps since the last regrid or sample (amr_pool.md 14.33)
            if let Some(times) = self.step_times() {
                log(times);
            }
            let started = std::time::Instant::now();
            let path = layout.root().join("amr_indicator.csv");
            let line = self.regrid(config, Some(&path))?;
            log(line);
            // ==================== regrid times: begin (amr_pool.md 14.44)
            let stages: Vec<String> = self.regrid_stages.iter().map(|(n, t)| format!("{n} {t:.2}")).collect();
            log(format!("regrid {} took {:.1} s ({})", self.regrids, started.elapsed().as_secs_f64(), stages.join(", ")));
            if self.walls_why.iter().any(|&w| w != (0, 0)) {
                let why: Vec<String> = self
                    .walls_why
                    .iter()
                    .enumerate()
                    .map(|(d, &(s, o))| format!("device {d}: {s} region patches with another slot, {o} with another owner"))
                    .collect();
                // (what every device took, to see which part of the walls costs the time)
                let took: Vec<String> = self
                    .walls_seconds
                    .iter()
                    .enumerate()
                    .map(|(d, t)| format!("device {d} {:.2} ({:.2} of it the wall columns), {:.2}, {:.2}", t[0], t[1], t[2], t[3]))
                    .collect();
                // (the columns every device solves: a copy under a column has the device solve it)
                let columns: Vec<String> = self
                    .devs
                    .iter()
                    .enumerate()
                    .filter_map(|(d, dev)| {
                        let c = on_pool!(dev, p => p.dev.hook.1.as_ref().and_then(|w| w.describe_columns()));
                        c.map(|c| format!("; device {d}: {c}"))
                    })
                    .collect();
                log(format!(
                    "regrid {}: the walls were made anew ({}); seconds to cut the part, attach it and set its state: {}{}",
                    self.regrids,
                    why.join("; "),
                    took.join("; "),
                    columns.concat()
                ));
            }
            // ==================== regrid times: end
            // its exchanges are not those of a step
            lbm_pool::comp_devices::take_times();
        }
        Ok(())
    }
}

// ==================== placement: begin (amr_pool.md 14.39, C-D51)
#[cfg(test)]
mod placement_tests {
    use super::place::LevelLoad;
    use super::{COVERED, Cuts, FineLevels, GHOST, Level0, Outline, REAL, rule_p};
    use lbm_pool::multi::OwnSet;

    fn listed(patches: &[(u8, u64, u8)], finest: u8) -> Outline {
        let mut list = (Vec::new(), Vec::new(), Vec::new());
        for &(l, key, role) in patches {
            list.0.push(l);
            list.1.push(key);
            list.2.push(role);
        }
        Outline::of(list, Vec::new(), finest, None)
    }

    /// The patch list of a tree whose finest level is 2: level 0 with the real keys 0 to 7
    /// without key 3, which is covered; level 1 with the eight children of key 3 and four
    /// ghosts; no patch on level 2.
    fn outline() -> Outline {
        let mut patches: Vec<(u8, u64, u8)> = [0, 1, 2, 4, 5, 6, 7].iter().map(|&k| (0, k, REAL)).collect();
        patches.push((0, 3, COVERED));
        patches.extend((24..32).map(|k| (1, k, REAL)));
        patches.extend([16, 17, 32, 33].iter().map(|&k| (1, k, GHOST)));
        listed(&patches, 2)
    }

    /// Three levels with patches: level 0 as in [`outline`], level 1 with the children of key
    /// 3, two of them (26, 27) covered by their children on level 2.
    fn deep() -> Outline {
        let mut patches: Vec<(u8, u64, u8)> = [0, 1, 2, 4, 5, 6, 7].iter().map(|&k| (0, k, REAL)).collect();
        patches.push((0, 3, COVERED));
        patches.extend((24..32).map(|k| (1, k, if k == 26 || k == 27 { COVERED } else { REAL })));
        patches.extend((208..224).map(|k| (2, k, REAL)));
        listed(&patches, 2)
    }

    fn cut(o: &Outline, caps: &[u64], speed: &[f64], level0: Level0<'_>) -> Option<(Cuts, Vec<u64>)> {
        rule_p(o, caps, speed, level0, FineLevels::Speed, 0).expect("rule P").map(|s| (s.cuts, s.owned))
    }

    // ==================== every level by itself: begin (amr_pool.md 14.56, C-D88)
    /// C-D88: every level is split by the speeds by itself. The real patches of each level go
    /// 3 : 1 to the two devices, so the cut of a level is not that of the level above it
    /// shifted; a pool that binds leaves the finest level its share and takes less of the
    /// coarser ones; level 0 keeps cuts it was given.
    #[test]
    fn every_level_by_itself_takes_its_share_of_the_speeds() {
        let o = deep();
        let by = |caps: &[u64], speed: &[f64], level0: Level0<'_>| {
            rule_p(&o, caps, speed, level0, FineLevels::Levels, 0)
                .expect("rule P")
                .map(|s| (s.cuts, s.owned))
        };
        let real_of = |cuts: &Cuts, l: usize| o.level_by(l, cuts.level(l), 2).0;
        let (cuts, owned) = by(&[100, 100], &[3.0, 1.0], Level0::Free).expect("the patches fit");
        // level 2: 16 real patches, 12 and 4; level 1: 6 real, 5 and 1 (4.5 and 1.5, the larger
        // remainder first); level 0: 7 real, 5 and 2
        assert_eq!(real_of(&cuts, 2), [12, 4]);
        assert_eq!(real_of(&cuts, 1), [5, 1]);
        assert_eq!(real_of(&cuts, 0), [5, 2]);
        assert_eq!(owned.iter().sum::<u64>(), o.listed());
        // the cut of level 1 is not that of level 2 three bits down: the levels are cut apart
        assert_ne!(cuts.level(1)[0], cuts.level(2)[0] >> 3);
        // equal speeds: halves on every level
        let (cuts, _) = by(&[100, 100], &[1.0, 1.0], Level0::Free).expect("the patches fit");
        assert_eq!(real_of(&cuts, 2), [8, 8]);
        assert_eq!(real_of(&cuts, 1), [3, 3]);
        // a pool of 14 slots on the faster device: the finest level keeps what the pool holds
        // of its share, the coarser levels go to the other device
        let (cuts, owned) = by(&[14, 100], &[3.0, 1.0], Level0::Free).expect("the patches fit");
        assert_eq!(real_of(&cuts, 2), [12, 4]);
        assert!(owned[0] <= 14, "{owned:?}");
        assert_eq!(owned.iter().sum::<u64>(), o.listed());
        // level 0 keeps the cuts it was given
        let (kept, _) =
            cut(&o, &[100, 100], &[1.0, 1.0], Level0::Given(&[3, 4])).expect("the patches fit");
        let (cuts, _) = by(&[100, 100], &[3.0, 1.0], Level0::Kept(&kept)).expect("the patches fit");
        assert_eq!(cuts.level(0), kept.level(0));
        assert_eq!(real_of(&cuts, 2), [12, 4]);
        // pools too small for the list
        assert!(by(&[10, 10], &[3.0, 1.0], Level0::Free).is_none());
    }
    // ==================== every level by itself: end

    // ==================== fine levels by the pools: begin (amr_pool.md 14.48, C-D77)
    fn cut_by_pools(o: &Outline, caps: &[u64], speed: &[f64], level0: Level0<'_>) -> Option<(Cuts, Vec<u64>)> {
        rule_p(o, caps, speed, level0, FineLevels::Pools, 0).expect("rule P").map(|s| (s.cuts, s.owned))
    }

    /// C-D77: by the pools alone the faster end of the devices takes every patch above level
    /// 0 that its pool holds, whatever the speeds say of the work, and level 0 keeps its
    /// cuts; a pool too small for them leaves the rest of the curve to the other device.
    #[test]
    fn by_the_pools_the_levels_above_0_stay_on_the_faster_end() {
        let o = deep();
        // level 0: three real patches and the covered one on device 0, four on device 1
        let (kept, _) = cut(&o, &[100, 100], &[1.0, 1.0], Level0::Given(&[3, 4])).expect("the patches fit");
        // by speed the cut goes through level 2 (`the_levels_above_0_share_one_cut`)
        let (by_speed, _) = cut(&o, &[100, 100], &[3.0, 1.0], Level0::Kept(&kept)).expect("the patches fit");
        assert!(by_speed.level(2)[0] > 208 && by_speed.level(2)[0] < 224);
        // device 0 the faster: all 24 patches above level 0 on it
        let (cuts, owned) = cut_by_pools(&o, &[100, 100], &[3.0, 1.0], Level0::Kept(&kept)).expect("the patches fit");
        assert_eq!(cuts.level(0), &[4]);
        assert_eq!((cuts.level(1), cuts.level(2)), (&[u64::MAX][..], &[u64::MAX][..]));
        assert_eq!(owned, vec![4 + 24, 4]);
        // device 1 the faster: all on device 1
        let (cuts, owned) = cut_by_pools(&o, &[100, 100], &[1.0, 3.0], Level0::Kept(&kept)).expect("the patches fit");
        assert_eq!((cuts.level(1), cuts.level(2)), (&[0u64][..], &[0u64][..]));
        assert_eq!(owned, vec![4, 4 + 24]);
        // the pool of the faster device holds 4 + 10 patches. Device 0 takes the first nine of
        // the curve (24, 25 and seven children of 26: the last child and 26 itself end at the
        // same place, and the two would make eleven); device 1 the last ten (the patches 28 to
        // 31, 27 covered, the last five children of 27)
        let (cuts, owned) = cut_by_pools(&o, &[14, 100], &[3.0, 1.0], Level0::Kept(&kept)).expect("the patches fit");
        assert_eq!(owned, vec![4 + 9, 4 + 15]);
        assert_eq!(cuts.level(2), &[215]);
        let (cuts, owned) = cut_by_pools(&o, &[100, 14], &[1.0, 3.0], Level0::Kept(&kept)).expect("the patches fit");
        assert_eq!(owned, vec![4 + 14, 4 + 10]);
        assert_eq!(cuts.owner(1, 28), 1);
        assert_eq!(cuts.owner(1, 24), 0);
        // neither pool holds them
        assert!(cut_by_pools(&o, &[10, 10], &[3.0, 1.0], Level0::Kept(&kept)).is_none());
    }
    // ==================== fine levels by the pools: end

    // ==================== the levels of the walls first: begin (amr_pool.md 14.63, C-D95)
    /// C-D95: with the levels of the walls first the faster end of the devices takes the
    /// levels above the flow's before those of the flow. In [`deep`] with the flow's finest
    /// level 1, the 16 patches of level 2 go first and the 8 of level 1 take what is left;
    /// pools that hold everything, or no level above the flow's, give the cuts of the pools
    /// alone.
    #[test]
    fn the_levels_above_the_flow_s_take_the_pools_first() {
        let o = deep();
        let by = |caps: &[u64], speed: &[f64], walls_from: usize, level0: Level0<'_>| {
            rule_p(&o, caps, speed, level0, FineLevels::WallsFirst, walls_from)
                .expect("rule P")
                .map(|s| (s.cuts, s.owned))
        };
        // level 0: three real patches and the covered one on device 0, four on device 1
        let (kept, _) = cut(&o, &[100, 100], &[1.0, 1.0], Level0::Given(&[3, 4])).expect("the patches fit");
        // pools that hold everything: all 24 patches above level 0 on the faster device
        let (cuts, owned) = by(&[100, 100], &[3.0, 1.0], 2, Level0::Kept(&kept)).expect("the patches fit");
        assert_eq!((cuts.level(1), cuts.level(2)), (&[u64::MAX][..], &[u64::MAX][..]));
        assert_eq!(owned, vec![4 + 24, 4]);
        // the pool of the faster device holds 4 + 10 patches: the first ten of level 2 (208 to
        // 217) and none of level 1. By the pools alone it took 24, 25 and seven of level 2
        let (cuts, owned) = by(&[14, 100], &[3.0, 1.0], 2, Level0::Kept(&kept)).expect("the patches fit");
        assert_eq!(cuts.level(2), &[218]);
        assert_eq!(cuts.level(1), &[0]);
        assert_eq!(owned, vec![4 + 10, 4 + 6 + 8]);
        // the last device the faster: the last ten of level 2 (214 to 223), level 1 on device 0
        let (cuts, owned) = by(&[100, 14], &[1.0, 3.0], 2, Level0::Kept(&kept)).expect("the patches fit");
        assert_eq!(cuts.level(2), &[214]);
        assert_eq!(cuts.level(1), &[u64::MAX]);
        assert_eq!(owned, vec![4 + 6 + 8, 4 + 10]);
        // a pool that holds level 2 and three more patches: the first three of level 1 (24, 25
        // and 26; 27 lies on the other device, away from the patches it covers)
        let (cuts, owned) = by(&[4 + 16 + 3, 100], &[3.0, 1.0], 2, Level0::Kept(&kept)).expect("the patches fit");
        assert_eq!((cuts.level(1), cuts.level(2)), (&[27u64][..], &[u64::MAX][..]));
        assert_eq!(owned, vec![4 + 16 + 3, 4 + 5]);
        // no level above the flow's (the flow refines to the finest level) and no level of the
        // flow above 0: by the pools alone
        for walls_from in [0, 1, 3] {
            assert_eq!(
                by(&[14, 100], &[3.0, 1.0], walls_from, Level0::Kept(&kept)),
                cut_by_pools(&o, &[14, 100], &[3.0, 1.0], Level0::Kept(&kept)),
                "walls from level {walls_from}"
            );
        }
        // neither pool holds them
        assert!(by(&[10, 10], &[3.0, 1.0], 2, Level0::Kept(&kept)).is_none());
    }

    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    /// [`deep`] with the own set `own` on level 2, its patch list as the tree lists it: on
    /// level 2 the rest and the set apart, the set second with `top`.
    fn deep_own(own: &[u64], top: bool) -> Outline {
        let mut patches: Vec<(u8, u64, u8)> = [0, 1, 2, 4, 5, 6, 7].iter().map(|&k| (0, k, REAL)).collect();
        patches.push((0, 3, COVERED));
        patches.extend((24..32).map(|k| (1, k, if k == 26 || k == 27 { COVERED } else { REAL })));
        let (set, rest): (Vec<u64>, Vec<u64>) = (208..224).partition(|k| own.contains(k));
        let level2 = if top { [rest, set].concat() } else { [set, rest].concat() };
        patches.extend(level2.into_iter().map(|k| (2, k, REAL)));
        let set = OwnSet::new(2, top, own.to_vec()).unwrap();
        Outline::of(listed(&patches, 2).list, Vec::new(), 2, Some(set))
    }

    /// The owners of the patches of `o` by `cuts`, in list order, never fall within a level and
    /// role (the patches a device owns are one range of the list, `multi::owned_ranges`).
    fn assert_ranges(o: &Outline, cuts: &Cuts) {
        let (level, key, role) = &o.list;
        for k in 1..level.len() {
            if level[k] == level[k - 1] && role[k] == role[k - 1] {
                let (a, b) = (cuts.owner(usize::from(level[k - 1]), key[k - 1]), cuts.owner(usize::from(level[k]), key[k]));
                assert!(a <= b, "patch {k} (level {}, key {}) on device {b} after one on device {a}", level[k], key[k]);
            }
        }
    }

    /// C-D96: the wall region of the finest level (the own set) lies at the end of the curve
    /// where the faster device is, which takes it first, though no level lies above the flow's
    /// (C-D95 places such a tree by the pools alone). Every placement keeps the patches of a
    /// device one range of the list.
    #[test]
    fn the_wall_region_takes_the_pool_of_the_faster_device_first() {
        let own = [209, 213, 218, 222];
        let by = |o: &Outline, caps: &[u64], speed: &[f64], fine: FineLevels, level0: Level0<'_>| {
            rule_p(o, caps, speed, level0, fine, 3).expect("rule P").map(|s| (s.cuts, s.owned))
        };
        let o = deep_own(&own, true);
        let (kept, _) = cut(&o, &[100, 100], &[1.0, 1.0], Level0::Given(&[3, 4])).expect("the patches fit");
        // the last device the faster, its pool 4 + 4: the set alone. The cut of level 2 is the
        // end of the curve before the set (level-1 key 31), that of level 1 key 32
        let (cuts, owned) = by(&o, &[100, 8], &[1.0, 3.0], FineLevels::WallsFirst, Level0::Kept(&kept)).expect("the patches fit");
        assert_eq!((cuts.level(1), cuts.level(2)), (&[32u64][..], &[256u64][..]));
        assert_eq!(owned, vec![4 + 8 + 12, 4 + 4]);
        assert!(own.iter().all(|&k| cuts.owner(2, k) == 1));
        assert!((208..224).filter(|k| !own.contains(k)).all(|k| cuts.owner(2, k) == 0));
        assert!(cuts.own().is_some_and(|s| s.top() && s.keys() == own));
        assert_ranges(&o, &cuts);
        // a pool of 4 + 6: the set and the last two patches before it (level-1 keys 30, 31)
        let (cuts, owned) = by(&o, &[100, 10], &[1.0, 3.0], FineLevels::WallsFirst, Level0::Kept(&kept)).expect("the patches fit");
        assert_eq!((cuts.level(1), cuts.level(2)), (&[30u64][..], &[240u64][..]));
        assert_eq!(owned, vec![4 + 6 + 12, 4 + 4 + 2]);
        assert_ranges(&o, &cuts);
        // the set first when device 0 is the faster: it takes the set, level 1 and the rest of
        // level 2 go to device 1
        let o = deep_own(&own, false);
        let (kept, _) = cut(&o, &[100, 100], &[1.0, 1.0], Level0::Given(&[3, 4])).expect("the patches fit");
        let (cuts, owned) = by(&o, &[8, 100], &[3.0, 1.0], FineLevels::WallsFirst, Level0::Kept(&kept)).expect("the patches fit");
        assert_eq!((cuts.level(1), cuts.level(2)), (&[0u64][..], &[223u64][..]));
        assert_eq!(owned, vec![4 + 4, 4 + 8 + 12]);
        assert!(own.iter().all(|&k| cuts.owner(2, k) == 0));
        assert_ranges(&o, &cuts);
        // the other rules give ranges of the list too, and the cuts carry the set
        for top in [false, true] {
            let o = deep_own(&own, top);
            for fine in [FineLevels::Speed, FineLevels::Pools, FineLevels::Levels, FineLevels::WallsFirst] {
                for speed in [[1.0, 1.0], [3.0, 1.0], [1.0, 3.0]] {
                    let (cuts, _) = by(&o, &[100, 100], &speed, fine, Level0::Free).expect("the patches fit");
                    assert!(cuts.own().is_some_and(|s| s.top() == top), "{fine:?}");
                    assert_ranges(&o, &cuts);
                }
            }
        }
    }
    // ==================== own set of a level: end
    // ==================== the levels of the walls first: end

    #[test]
    fn the_outline_counts_every_level() {
        let o = outline();
        assert_eq!(
            o.levels,
            vec![LevelLoad { real: 7, listed: 8 }, LevelLoad { real: 8, listed: 12 }, LevelLoad { real: 0, listed: 0 }]
        );
        assert_eq!(o.real[0], vec![0, 1, 2, 4, 5, 6, 7]);
        assert_eq!(o.listed(), 20);
        // the levels above 0 on the curve of level 2: the ghosts 16 and 17, the real 24 to 31
        // (two steps each in a step of level 0), the ghosts 32 and 33
        let c = o.curve();
        assert_eq!(c.ends, vec![136, 144, 200, 208, 216, 224, 232, 240, 248, 256, 264, 272]);
        assert_eq!(c.slots, (0..=12).collect::<Vec<u64>>());
        assert_eq!(c.work, vec![0, 0, 0, 2, 4, 6, 8, 10, 12, 14, 16, 16, 16]);
        assert_eq!(o.level0_by(&[4], 2), (vec![3, 4], vec![4, 4]));
        assert_eq!(o.level0_cuts(&[5, 2]), vec![6]);
        assert_eq!(o.level0_cuts(&[0, 7]), vec![0]);
        assert_eq!(o.level0_cuts(&[7, 0]), vec![u64::MAX]);
    }

    /// Rule P (C-D51, C-D56): the device three times as fast takes three quarters of the work
    /// above level 0 (12 of 16 steps: the real patches 24 to 29) and of level 0.
    #[test]
    fn the_work_is_split_by_speed() {
        let o = outline();
        let (cuts, owned) = cut(&o, &[100, 100], &[3.0, 1.0], Level0::Free).expect("the patches fit");
        assert_eq!(cuts.level(0), &[6]);
        assert_eq!(cuts.level(1), &[30]);
        assert_eq!(cuts.level(2), &[240]);
        // the patches 0, 1, 2, 4, 5 and the covered 3; the ghosts 16, 17 and six real patches
        assert_eq!(owned, vec![6 + 8, 2 + 4]);
    }

    /// One cut for the levels above 0 (C-D56): a patch and those that cover it are on the same
    /// device, but for the one patch of a level the cut goes through.
    #[test]
    fn the_levels_above_0_share_one_cut() {
        let o = deep();
        // 76 steps above level 0; device 0 takes the first 40: the patches 24 and 25, the
        // children of 26 and the first child of 27
        let (cuts, owned) = cut(&o, &[100, 100], &[1.0, 1.0], Level0::Free).expect("the patches fit");
        assert_eq!(cuts.level(2), &[217]);
        assert_eq!(cuts.level(1), &[27]);
        assert_eq!(cuts.level(0), &[5]);
        assert_eq!(owned, vec![5 + 12, 3 + 12]);
        for child in 208..224u64 {
            let same = cuts.owner(2, child) == cuts.owner(1, child >> 3);
            assert_eq!(same, child != 216, "child {child}");
        }
    }

    /// A device at its pool takes what the pool holds and no more, and the other the rest.
    #[test]
    fn a_pool_bounds_the_run_of_its_device() {
        let o = outline();
        let (cuts, owned) = cut(&o, &[5, 20], &[3.0, 1.0], Level0::Free).expect("the patches fit");
        assert_eq!(cuts.level(1), &[27]);
        assert_eq!(cuts.level(2), &[216]);
        // no slot is left for level 0
        assert_eq!(cuts.level(0), &[0]);
        assert_eq!(owned, vec![5, 8 + 7]);
        assert!(cut(&o, &[3, 3], &[3.0, 1.0], Level0::Free).is_none());
    }

    /// Level 0 keeps its cuts when asked (C-D36), and its work counts in the time of a step:
    /// 3 and 4 steps on level 0, so 8 and 8 of the 16 above give 11 and 12.
    #[test]
    fn level_0_keeps_its_cuts_when_asked() {
        let o = outline();
        let (kept, _) = cut(&o, &[100, 100], &[1.0, 5.0], Level0::Given(&[3, 4])).expect("the patches fit");
        assert_eq!(kept.level(0), &[4]);
        let (cuts, owned) = cut(&o, &[100, 100], &[1.0, 1.0], Level0::Kept(&kept)).expect("the patches fit");
        assert_eq!(cuts.level(0), &[4]);
        assert_eq!(cuts.level(1), &[28]);
        assert_eq!(cuts.level(2), &[224]);
        assert_eq!(owned, vec![4 + 6, 4 + 6]);
        // a pool that does not hold the level-0 patches of its device
        assert!(cut(&o, &[3, 100], &[1.0, 1.0], Level0::Kept(&kept)).is_none());
    }

    #[test]
    fn a_device_without_speed_owns_nothing() {
        let o = outline();
        let (cuts, owned) = cut(&o, &[100, 100], &[0.0, 1.0], Level0::Free).expect("the patches fit");
        assert_eq!((cuts.level(0), cuts.level(1), cuts.level(2)), (&[0u64][..], &[0u64][..], &[0u64][..]));
        assert_eq!(owned, vec![0, 20]);
        // whatever patches the regrids make there
        assert_eq!(cuts.owner(0, 3), 1);
        let (cuts, owned) = cut(&o, &[100, 100], &[1.0, 0.0], Level0::Free).expect("the patches fit");
        assert_eq!(owned, vec![20, 0]);
        assert_eq!((cuts.level(0), cuts.level(1), cuts.level(2)), (&[u64::MAX][..], &[u64::MAX][..], &[u64::MAX][..]));
        assert_eq!(cuts.owner(1, 63), 0);
    }

    /// A tree of level 0 alone: the levels the regrids make follow its cuts.
    #[test]
    fn the_levels_without_patches_follow_level_0() {
        let patches: Vec<(u8, u64, u8)> = (0..8).map(|k| (0, k, REAL)).collect();
        let o = listed(&patches, 2);
        let (cuts, owned) = cut(&o, &[100, 100], &[1.0, 1.0], Level0::Free).expect("the patches fit");
        assert_eq!(cuts.level(0), &[4]);
        assert_eq!(cuts.level(1), &[32]);
        assert_eq!(cuts.level(2), &[256]);
        assert_eq!(owned, vec![4, 4]);
    }

    #[test]
    fn one_device_has_no_cuts() {
        let o = outline();
        assert_eq!(cut(&o, &[20], &[1.0], Level0::Free), Some((Cuts::single(), vec![20])));
        assert!(cut(&o, &[19], &[1.0], Level0::Free).is_none());
    }

    /// A plane wave that enters through an open face from the first step: the regrids follow it.
    /// (A uniform flow stays uniform to the last place and gives a regrid nothing to refine.)
    const WAVE: &str = r#"
[case]
name = "comp_wave_hold"
output_dir = "runs/place/hold_unit"
[reference]
length = 0.16
velocity = 100.0
sound_speed = 340.0
[fluid]
viscosity = 1.5e-5
[domain]
min = [0.0, 0.0, 0.0]
max = [0.48, 0.16, 0.16]
dx0 = 0.01
periodic = [false, true, true]
[frame]
free_stream = [100.0, 0.0, 0.0]
[boundary.xmin]
type = "far_field"
[boundary.xmin.layer]
kind = "sponge"
thickness = 0.04
attenuation = 1.25
[boundary.xmax]
type = "pressure_outlet"
pressure = 0.0
[[schedule]]
key = "boundary.xmax.pressure"
start = 0.0
value = 3000.0
duration = 0.0
[amr]
max_level = 2
max_cells = 400000
regrid_interval = [4]
[run]
max_steps = 1000
[compressible]
theta = 0.55
"#;

    /// The first lowering of a regrid's cell budget goes by what was short alone (C-D82), on
    /// the numbers of the main run's regrid of 2026-12-11 (budget 228,369,280 cells, target
    /// 0.9 of it, 7 slots short in the last round): the budget loses a few hundred cells where
    /// C-D52 took a tenth, and its target is the plan less 7 patches.
    #[test]
    fn the_first_lowering_takes_what_was_short() {
        use super::{BACK_OFF, PATCH_CELLS, budget_less};
        let cells = PATCH_CELLS as u64;
        let (budget, fraction) = (228_369_280u64, 0.9f64);
        let target = (fraction * budget as f64) as u64;
        assert_eq!(target, 205_532_352);
        // a plan a few patches under its target, as the search leaves it
        let cells_after = target - 3 * cells;
        let lower = budget_less(cells_after, 7, fraction);
        assert!(lower < budget && budget - lower < 1000, "{lower}");
        assert!(lower > (BACK_OFF * budget as f64) as u64);
        let lower_target = (fraction * lower as f64) as u64;
        assert!(lower_target <= cells_after - 7 * cells && cells_after - 7 * cells - lower_target <= 1, "{lower_target}");
        // nothing below zero
        assert_eq!(budget_less(100, 7, fraction), 0);
    }

    /// Where the search of a placement goes on after its rounds (C-D82): past the rest of the
    /// series its last two rounds show, for the devices that came closer to their pools.
    #[test]
    fn the_search_goes_on_past_what_its_rounds_would_add() {
        use super::go_on_from;
        // 35 slots above the pool, then 7: r = 1/5, the rounds to come add 7/5 + 7/25 + ... = 7/4
        assert_eq!(go_on_from(vec![1000, 50], &[35, 0], &[7, 0]), vec![1002, 50]);
        // 1590, then 564: 564^2 / 1026 = 310.03; a device that was not above its pool before
        // the last round has no series
        assert_eq!(go_on_from(vec![1000, 50], &[1590, 0], &[564, 3]), vec![1311, 50]);
        // rounds that came no closer say nothing
        assert_eq!(go_on_from(vec![1000, 50], &[5, 9], &[5, 12]), vec![1000, 50]);
        // within its pool in the last round
        assert_eq!(go_on_from(vec![1000, 50], &[5, 9], &[0, 0]), vec![1000, 50]);
        // no overflow
        assert_eq!(go_on_from(vec![u64::MAX - 1], &[u64::MAX], &[u64::MAX - 1]), vec![u64::MAX]);
    }

    /// The last resort of a regrid whose patches fit no placement (C-D52): after the cell
    /// budget was lowered by what was short (C-D82) and then [`BACK_OFFS`](super::BACK_OFFS)
    /// times more no request is made, the mesh stays as it is and the run goes on. The pools of the test hold every mesh of the case;
    /// after the first regrid the test halves what the placement counts of them
    /// (`Rule::caps`), below what the devices hold, so that every regrid that changes the
    /// mesh comes out short.
    #[test]
    fn a_regrid_that_fits_no_placement_holds_the_mesh() {
        use super::{CompPoolRun, Config, Placing, PoolDevice};
        let config = Config::from_toml_str(WAVE).expect("valid case");
        let slots = [900u64, 900];
        let placing = Placing::Given {
            speeds: &[1.0, 1.0],
            slots: &slots,
        };
        let mut run = CompPoolRun::new_placed(&config, &[PoolDevice::Cpu; 2], placing, Some(2), std::path::Path::new(".")).expect("devices");
        let quarter = |run: &mut CompPoolRun| {
            for _ in 0..4 {
                run.step().expect("step");
            }
            run.regrid(&config, None).expect("regrid")
        };
        let line = quarter(&mut run);
        let refined = run.real_patches().to_vec();
        assert!(refined.len() > 1 && refined[1] > 0, "the first regrid refines: {line}");
        assert_eq!(run.back_offs(), (0, 0), "{line}");
        let (held, recuts) = (run.held_patches(), run.recuts());
        for (cap, h) in run.rule.caps.iter_mut().zip(&held) {
            *cap = h / 2;
        }
        for k in 1..=2u64 {
            let line = quarter(&mut run);
            assert!(line.contains("the mesh stays as it is"), "{line}");
            assert!(line.contains(&format!("lowered {} times", super::BACK_OFFS + 1)), "{line}");
            assert_eq!(run.real_patches(), refined, "{line}");
            assert_eq!(run.held_patches(), held, "{line}");
            assert_eq!(run.back_offs(), (k, k), "{line}");
            assert_eq!(run.recuts(), recuts, "{line}");
        }
        let sample = run.sample().expect("sample");
        assert!(sample.mass.is_finite() && sample.mass > 0.0, "mass {}", sample.mass);
    }

    // ==================== a tree that shrinks at once: begin (amr_pool.md 14.59, C-D91)
    /// Thresholds raised in a run whose fast device is full merge most of the fine patches in
    /// one regrid. The cuts that fill the pools with the small tree ask that device for a long
    /// run of the present one, and the present cuts leave it no slot for the parents of what
    /// merges. The regrid goes by cuts of the present tree and gives the mesh and the state of
    /// the run with room; before C-D91 it held the mesh. The test leaves the fast device a few
    /// slots beside what it holds and the slow one too few for the whole tree (`Rule::caps`).
    #[test]
    fn a_tree_that_shrinks_at_once_finds_its_place() {
        use super::{CompPoolRun, Config, Placing, PoolDevice};
        let mut config = Config::from_toml_str(WAVE).expect("valid case");
        config.devices.fine_levels = lbm_io::config::FineLevels::Pools;
        let mut coarse = config.clone();
        let amr = &mut coarse.compressible.as_mut().expect("table").amr;
        (amr.flow_threshold, amr.merge_ratio, amr.acoustic_threshold) = (0.5, Some(0.49), 0.0);
        let slots = [1200u64, 9000];
        let grown = || {
            let placing = Placing::Given {
                speeds: &[3.0, 1.0],
                slots: &slots,
            };
            let mut run = CompPoolRun::new_placed(&config, &[PoolDevice::Cpu; 2], placing, Some(2), std::path::Path::new(".")).expect("devices");
            for _ in 0..2 {
                for _ in 0..4 {
                    run.step().expect("step");
                }
                run.regrid(&config, None).expect("regrid");
            }
            run
        };
        let shrink = |run: &mut CompPoolRun| {
            for _ in 0..4 {
                run.step().expect("step");
            }
            let line = run.regrid(&coarse, None).expect("regrid");
            for _ in 0..2 {
                run.step().expect("step");
            }
            (line, run.real_patches().to_vec(), run.sample().expect("sample"))
        };
        let mut roomy = grown();
        let full = roomy.real_patches().to_vec();
        let (_, small, want) = shrink(&mut roomy);
        let fine = |mesh: &[u64]| mesh[1..].iter().sum::<u64>();
        assert!(3 * fine(&small) < fine(&full), "most of the fine patches merge: {full:?} to {small:?}");
        let mut tight = grown();
        let held = tight.held_patches();
        tight.rule.caps = vec![held[0] + 4, held[1] + 200];
        let (line, mesh, got) = shrink(&mut tight);
        assert_eq!(tight.back_offs(), (0, 0), "{line}");
        assert_eq!(mesh, small, "{line}");
        assert_eq!((got.mass.to_bits(), got.energy.to_bits()), (want.mass.to_bits(), want.energy.to_bits()), "{line}");
    }
    // ==================== a tree that shrinks at once: end

    /// The first lowering of a regrid whose mesh is at its budget (C-D82), on two devices with
    /// pools of fixed size. The budget of the case has the 2144 patches the second regrid asks
    /// for as its target (0.9 of it); the rehearsal of that regrid comes out some slots short
    /// and the budget goes down by those slots alone: to more than the [`BACK_OFF`] of it that
    /// C-D52 kept at most. The patches fit with that budget and the run goes on.
    #[test]
    fn a_regrid_short_by_a_little_lowers_its_budget_by_that() {
        use super::{BACK_OFF, CompPoolRun, Config, PATCH_CELLS, Placing, PoolDevice};
        let config = Config::from_toml_str(&WAVE.replace("max_cells = 400000", "max_cells = 152463\nquality = 1.0")).expect("valid case");
        let slots = [1500u64, 1500];
        let placing = Placing::Given {
            speeds: &[1.0, 1.0],
            slots: &slots,
        };
        let mut run = CompPoolRun::new_placed(&config, &[PoolDevice::Cpu; 2], placing, Some(2), std::path::Path::new(".")).expect("devices");
        let quarter = |run: &mut CompPoolRun| {
            for _ in 0..4 {
                run.step().expect("step");
            }
            let budget = run.plan_config(&config).expect("plan").budget_cells;
            (budget, run.regrid(&config, None).expect("regrid"))
        };
        let (_, line) = quarter(&mut run);
        assert_eq!(run.back_offs(), (0, 0), "{line}");
        let (budget, line) = quarter(&mut run);
        assert_eq!(budget, 152463, "{line}");
        assert_eq!(run.back_offs(), (1, 0), "{line}");
        let number = |key: &str| -> u64 {
            let rest = line.split(key).nth(1).unwrap_or_else(|| panic!("no '{key}' in: {line}"));
            rest.chars().take_while(char::is_ascii_digit).collect::<String>().parse().expect("a number")
        };
        let lowered = number("the cell budget was lowered 1 times to ");
        let lack = number(", the first time by the ");
        assert!(line.contains(" slots that were short (C-D82)"), "{line}");
        assert!(lack > 0, "{line}");
        assert!(lowered < budget, "{line}");
        // what C-D52 alone kept at most
        assert!(lowered > (BACK_OFF * budget as f64) as u64, "{line}");
        // the lowered budget has the plan less the slots that were short as its target: the
        // plan was within a patch of the target of the whole budget
        let target = |b: u64| (0.9 * b as f64) as u64;
        let less = target(budget) - target(lowered);
        let cells = PATCH_CELLS as u64;
        assert!(less >= lack * cells && less < (lack + 1) * cells, "{line}");
        // the search after the lowering went on and fit in a round
        assert!(line.contains("; slots short in the rounds of the placement: "), "{line}");
        assert!(line.split("; slots short in the rounds of the placement: ").nth(1).is_some_and(|r| r.split(';').next().is_some_and(|r| r.trim_end().ends_with("| 0"))), "{line}");
        let (_, line) = quarter(&mut run);
        assert_eq!(run.back_offs(), (1, 0), "{line}");
        let sample = run.sample().expect("sample");
        assert!(sample.mass.is_finite() && sample.mass > 0.0, "mass {}", sample.mass);
    }

    /// The rate at which the state of patches leaves a device for the host and comes back
    /// (`amr_pool.md` 14.39.3): the rows F, E, A and r of pieces of patches, gathered on each
    /// device and scattered there again, as the exchanges and the recut move them. `--ignored`:
    /// a measurement, not a check; it needs the GPU.
    #[test]
    #[ignore]
    fn the_rate_of_patches_between_a_device_and_the_host() {
        use super::{CompPoolRun, CompRows, Config, PoolDevice, dyns};
        use std::time::Instant;
        if !lbm_kernels::gpu_count().is_ok_and(|n| n > 0) {
            println!("no GPU");
            return;
        }
        let text = WAVE.replace("dx0 = 0.01", "dx0 = 0.002").replace("max_cells = 400000", "max_cells = 4000000");
        let config = Config::from_toml_str(&text).expect("valid case");
        let devices = [PoolDevice::Gpu(0), PoolDevice::Cpu];
        let mut run = CompPoolRun::new_on(&config, &devices, Some(&[0.5, 0.5]), Some(48), std::path::Path::new(".")).expect("devices");
        let held = run.held_patches();
        println!("patches held: {held:?}");
        let rows = [CompRows::F(0), CompRows::State];
        let mib = (1u64 << 20) as f64;
        for (d, name) in ["GPU", "CPU"].into_iter().enumerate() {
            for n in [512u64, 2048, 8192] {
                if n > held[d] {
                    continue;
                }
                let slots: Vec<u64> = (0..n).collect();
                let mut dy = dyns(&mut run.devs);
                dy[d].sync().expect("sync");
                let reps = (65536 / n).max(4);
                let mut packed = dy[d].gather(&rows, &slots).expect("gather");
                let t0 = Instant::now();
                for _ in 0..reps {
                    packed = dy[d].gather(&rows, &slots).expect("gather");
                }
                let out = t0.elapsed().as_secs_f64() / reps as f64;
                let t1 = Instant::now();
                for _ in 0..reps {
                    dy[d].scatter(&rows, &slots, &packed).expect("scatter");
                }
                dy[d].sync().expect("sync");
                let back = t1.elapsed().as_secs_f64() / reps as f64;
                let bytes = packed.len() as f64;
                println!(
                    "RATE {name}: {n} patches ({:.1} MiB, {:.0} B per patch): out {:.2} ms ({:.0} MiB/s, {:.2} us per patch), back {:.2} ms ({:.0} MiB/s, {:.2} us per patch)",
                    bytes / mib,
                    bytes / n as f64,
                    out * 1e3,
                    bytes / mib / out,
                    out * 1e6 / n as f64,
                    back * 1e3,
                    bytes / mib / back,
                    back * 1e6 / n as f64
                );
            }
        }
    }
}
// ==================== placement: end

// ==================== thresholds by variable: begin (amr_pool.md 14.58, C-D90)
#[cfg(test)]
mod threshold_tests {
    use super::{flow_floor, flow_weights, merge_ratio};
    use lbm_io::Config;

    fn case(amr: &str) -> Config {
        let text = format!(
            r#"
[case]
name = "box"
[reference]
length = 1.0
velocity = 102.0
sound_speed = 340.0
[fluid]
density = 1.2
viscosity = 1.5e-5
[domain]
min = [0.0, 0.0, 0.0]
max = [0.16, 0.08, 0.08]
dx0 = 0.01
periodic = [false, true, true]
[frame]
free_stream = [102.0, 0.0, 0.0]
[boundary.xmin]
type = "far_field"
[boundary.xmax]
type = "far_field"
[compressible]
theta = 0.55
[compressible.amr]
{amr}
"#
        );
        Config::from_toml_str(&text).expect("valid")
    }

    /// Each variable reaches the floor of the flow indicator at its own threshold; without the
    /// keys the weights are 1 and the merge ratio is that of `amr.quality`.
    #[test]
    fn a_variable_reaches_the_floor_at_its_threshold() {
        let goal = [0.152, 0.0, 0.0];
        let c = case("flow_threshold = 0.02");
        assert_eq!(flow_weights(&c, &goal), [1.0; 2]);
        assert_eq!(merge_ratio(&c), lbm_mesh::regrid::Tuning::from_quality(c.amr.quality).coarsen_ratio);

        let c = case("flow_threshold = 0.02\ndensity_threshold = 0.013\ntemperature_threshold = 0.0\nmerge_ratio = 0.35");
        let floor = flow_floor(&c, &goal);
        let [rho, theta] = flow_weights(&c, &goal);
        assert!((rho * 0.013 / floor - 1.0).abs() < 1e-15);
        assert_eq!(theta, 0.0);
        assert_eq!(merge_ratio(&c), 0.35);
        assert_eq!(flow_weights(&case(""), &goal), [1.0; 2]);
    }
}
// ==================== thresholds by variable: end
