//! Bodies in a compressible case (`[[geometry]]` with `[compressible]`): the compressible
//! wall stages of the kernels (`docs/spec/wall_kernel.md` 8.9, W4b) on the level of
//! [`crate::comp::CompRun`].
//!
//! The surfaces are cut by the lattice of the level in a box around them: the bodies'
//! bounding box and [`MARGIN`] cells of plain fluid on every side, or the whole axis where
//! the case is periodic and the bodies span it. `lbm_wall::CompWallSim` builds the nodes of
//! that box ([`crate::wall::FINE_CELLS`]^3 sub-cells per cell) and its kernel table as a
//! part of the level: the table nodes, the ring cells around them, the links, the energy
//! lists and the wall mask, which also holds the cells without fluid (the compressible
//! passes have no solid cells and must skip them). The cells beyond the box are regular
//! cells of the level.
//!
//! The wall stages run inside [`CompRun::step`](crate::comp::CompRun::step), each after the
//! pass of the level and the stages of the open faces at the same point: MACRO,
//! WALL_FUNCTION, COLLIDE, REFLECT and GATHER after the macroscopic pass, FLUX after the
//! collision pass, ENERGY after the flux pass, SWAP after the swap of the level. The open
//! faces and their layers act on other cells: the box keeps away from every face that is
//! not periodic, its boundary layer and its layers.
//!
//! The level is in the AA pattern: the populations of every table node live in the node
//! buffers of the wall stages; A and E of a first node in the level, of a secondary node (the
//! second and later nodes of a cell a thin body splits) in the wall stages. A checkpoint
//! keeps the populations, A and E of all table nodes. The macroscopic pass between steps
//! (output, sums) leaves the masked cells alone: [`CompWalls::refresh`] computes their
//! values from the state on the host.
//!
//! The populations of the table nodes are slots of the level's storage (spec 8.10): on the
//! integer path the table nodes compute in fp64 on the decoded slots and record R5 of the
//! values they store in the level's range word, the ring cells take the integer cell
//! functions. [`WallState`] holds the decoded populations; the checkpoint keeps the raw slots.
//!
//! Refused (spec 8.9, decision D8): the entropy-only energy, free-slip surfaces, surfaces of
//! different models, and bodies near a face that is not periodic.

use std::path::Path;

use lbm_comp::CompParams as RefParams;
use lbm_comp::thermo;
use lbm_core::{PATCH_CELLS, PATCH_N, Q};
use lbm_geom::{GridFrame, Surface, SurfaceOptions, vec3};
use lbm_io::Config;
use lbm_io::config::Face as ConfigFace;
use lbm_kernels::comp::{
    self, COMP_M, COMP_M_A, COMP_M_RPOW, COMP_M_THETA, CompLevel, ENERGY_NONE, GpuCompLevel,
};
use lbm_kernels::comp_open::PaddedBox;
use lbm_kernels::wall_comp::{
    CpuCompWall, GpuCompWall, LBM_WALL_COMP_BUF_A, LBM_WALL_COMP_BUF_E, LBM_WALL_COMP_BUF_F,
    LBM_WALL_COMP_STAGE_COLLIDE, LBM_WALL_COMP_STAGE_ENERGY, LBM_WALL_COMP_STAGE_FLUX,
    LBM_WALL_COMP_STAGE_GATHER, LBM_WALL_COMP_STAGE_MACRO, LBM_WALL_COMP_STAGE_REFLECT,
    LBM_WALL_COMP_STAGE_SWAP, LBM_WALL_COMP_STAGE_WALL_FUNCTION, LbmWallCompParams,
    LbmWallCompTable,
};
use lbm_kernels::{Storage, cell};
use lbm_wall::sim::comp::CompKernelTable;
use lbm_kernels::force::ForceStep;
use lbm_wall::{AxisKind, CellFrame, CompWallSim, Face as BoxFace, KernelTable, WallGeometry, WallSim};

use crate::error::SimError;
use crate::time_velocity::TimeVelocity;
use crate::wall::{FINE_CELLS, ffi_table, load_bodies, surface_rule};

/// Cells of plain fluid between the bodies' bounding box and the faces of the box of wall
/// nodes. The ring cells lie up to two cells beyond the wall nodes, which lie within one cell
/// of a cut cell; the masked cells and their neighbours must stay inside the box, and its
/// boundary layer one more cell out.
pub const MARGIN: i64 = 5;

/// The points of a step where the wall stages run.
pub(crate) const AFTER_MACRO: &[i32] = &[
    LBM_WALL_COMP_STAGE_MACRO,
    LBM_WALL_COMP_STAGE_WALL_FUNCTION,
    LBM_WALL_COMP_STAGE_COLLIDE,
    LBM_WALL_COMP_STAGE_REFLECT,
    LBM_WALL_COMP_STAGE_GATHER,
];
pub(crate) const AFTER_COLLIDE: &[i32] = &[LBM_WALL_COMP_STAGE_FLUX];
pub(crate) const AFTER_FLUX: &[i32] = &[LBM_WALL_COMP_STAGE_ENERGY];
pub(crate) const AFTER_SWAP: &[i32] = &[LBM_WALL_COMP_STAGE_SWAP];

/// The bodies of the level before the device exists.
pub(crate) struct CompWallPlan {
    table: KernelTable,
    comp: CompKernelTable,
    /// The wall mask of the level: the table's and the box's boundary patches.
    mask: Vec<u64>,
    /// Level slots of the cells of the box without fluid.
    solid: Vec<usize>,
    box_cells: [usize; 3],
    /// The level's storage: the populations of the table nodes are its slots.
    storage: Storage,
}

/// The level that holds the state: the host level on the CPU, the device level on the GPU.
pub(crate) enum WallLevel<'a> {
    Cpu(&'a mut CompLevel),
    Gpu(&'a mut GpuCompLevel),
}

enum Handle {
    Cpu(CpuCompWall),
    Gpu(GpuCompWall),
}

/// The values of a table node computed on the host (see [`CompWalls::refresh`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct NodeValues {
    /// Fluid volume in cells.
    pub volume: f64,
    /// `drho, u, theta, A, rho^(gamma - 1)`, as the stored macroscopic values.
    pub m: [f64; COMP_M],
    /// Stored total energy `V E` (or [`ENERGY_NONE`]).
    pub e: i64,
    // ==================== output velocity V: begin (docs/spec/force.md 3.1)
    /// The velocity at the time of the step, `V = u - a_now(x, u) / 2` at the node's cell
    /// centre: the one the sums and outputs show.
    pub velocity: [f64; 3],
    // ==================== output velocity V: end
}

/// The populations, entropy variables and stored energies of the table nodes, in table order.
/// The populations are decoded from the slots of the level's storage (the bits of fp64
/// slots; Fx64 slots lose their lowest bits above `2^-7`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WallState {
    pub f: Vec<f64>,
    pub a: Vec<f64>,
    pub e: Vec<i64>,
    /// The stored `nu~` of the Spalart-Allmaras model per table node, in the lattice units of
    /// level 0 (`docs/spec/turbulence.md` 9.5); empty without the model. With the k-omega SST
    /// model its `k`.
    pub nt: Vec<f64>,
    /// `omega` and `S F2` of the k-omega SST model per table node, in the time units of level 0
    /// (`docs/spec/turbulence.md` 14.8); empty without that model.
    pub sst: [Vec<f64>; 2],
    // ==================== wall columns: begin (docs/spec/wall_column.md)
    pub columns: ColumnState,
    // ==================== wall columns: end
}

// ==================== wall columns: begin (docs/spec/wall_column.md)
/// The state of the wall columns between steps.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ColumnState {
    /// The rows of every column of the whole walls; empty: the columns start anew.
    pub rows: Vec<f64>,
    /// They have had their first step.
    pub started: bool,
}
// ==================== wall columns: end

/// [`WallState`] with the populations as raw slots of the level's storage, as the checkpoint
/// keeps them (`docs/spec/wall_kernel.md` 8.10).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WallSlots {
    pub f: Vec<u64>,
    pub a: Vec<f64>,
    pub e: Vec<i64>,
}

/// The wall stages of the level.
pub(crate) struct CompWalls {
    handle: Handle,
    kappa: f64,
    b: f64,
    node_slot: Vec<i64>,
    volume: Vec<f64>,
    ring_slot: Vec<i64>,
    /// `[n * 3]`, `[n_ring * 3]`: the cells of the table nodes and ring cells in the frame of
    /// the patch origins (the positions of the body force, force.md 2.4).
    node_cell: Vec<i32>,
    ring_cell: Vec<i32>,
    /// Bits of the cells the sums over the box leave to the table nodes: first nodes and cells
    /// without fluid.
    skip: Vec<u64>,
    /// Bits of the cells without fluid (`[P]`, bit `c` of patch `p` for slot `64 p + c`).
    solid: Vec<u64>,
    n_secondary: usize,
    solid_cells: usize,
    box_cells: [usize; 3],
    storage: Storage,
    /// The table nodes at the last [`CompWalls::refresh`].
    fresh: Vec<NodeValues>,
}

impl CompWallPlan {
    /// Builds the bodies of `config` on the level of `bx`; `None` without `[[geometry]]`.
    /// Relative surface files are found in `config_dir`.
    pub(crate) fn build(
        config: &Config,
        config_dir: &Path,
        bx: &PaddedBox,
        reference: &RefParams,
        params: &comp::CompParams,
        storage: Storage,
    ) -> Result<Option<CompWallPlan>, SimError> {
        let Some(first) = config.geometry.first() else {
            return Ok(None);
        };
        if params.energy != comp::ENERGY_TOTAL {
            return Err(SimError::Unsupported(
                "[[geometry]] without the total energy: the compressible wall stages carry it (wall_kernel.md 8)".into(),
            ));
        }
        let rule = surface_rule(config, first.surface)?;
        let mesh = load_bodies(config, config_dir)?;

        // the box of wall nodes, in cells of the level from the lower corner of the domain
        let dx = config.domain.dx0;
        let origin = config.domain.min;
        let cells = bx.n().map(|v| v as i64);
        let periodic = bx.periodic();
        let bb = mesh.bounding_box();
        let (bmin, bmax) = ([bb.min.x, bb.min.y, bb.min.z], [bb.max.x, bb.max.y, bb.max.z]);
        let mut lo = [0i64; 3];
        let mut n = [0usize; 3];
        let mut axes = [AxisKind::Open; 3];
        for a in 0..3 {
            let c0 = ((bmin[a] - origin[a]) / dx).floor() as i64 - MARGIN;
            let c1 = ((bmax[a] - origin[a]) / dx).ceil() as i64 + MARGIN;
            if periodic[a] && c1 - c0 + 2 >= cells[a] {
                // the bodies span the periodic axis: the box takes all of it
                n[a] = cells[a] as usize;
                axes[a] = AxisKind::Periodic;
                continue;
            }
            if !periodic[a] {
                // the boundary layer of the box (c0 - 1 and c1) lies inside the domain and
                // outside the layers of the faces
                for side in 0..2 {
                    let face = ConfigFace::ALL[2 * a + side];
                    let keep = config
                        .face(face)
                        .layer()
                        .map_or(0, |layer| (layer.thickness / dx).ceil() as i64);
                    let clear = if side == 0 { c0 - 1 - keep } else { cells[a] - 1 - keep - c1 };
                    if clear < 0 {
                        return Err(SimError::Unsupported(format!(
                            "[[geometry]]: the bodies are too close to the {face:?} face: {} more cells are needed between them and the face{} (the box of compressible wall nodes keeps {MARGIN} cells and a boundary layer around them)",
                            -clear,
                            if keep > 0 { " and its layer" } else { "" }
                        )));
                    }
                }
            }
            lo[a] = c0;
            n[a] = (c1 - c0) as usize;
        }

        // nodes and tables of the box
        let surface = Surface::new(&mesh, SurfaceOptions::default());
        let corner = [0, 1, 2].map(|a| origin[a] + lo[a] as f64 * dx);
        let frame = GridFrame::new(vec3(corner[0], corner[1], corner[2]), dx);
        let geo = WallGeometry::from_surface(&surface, &frame, FINE_CELLS, n, axes, |_| [0.0; 3]);
        let faces = axes.map(|k| match k {
            AxisKind::Periodic => [BoxFace::Periodic; 2],
            // not looked at: the box is a part of the level
            AxisKind::Open => [BoxFace::Outflow; 2],
        });
        let sim = WallSim::new(geo, reference.base, faces, rule);
        let mut stepper = CompWallSim::new(sim, reference.clone());
        // the frame of the patch origins (force.md 2.4, F-D2): one boundary patch below an open
        // axis of the level
        stepper.set_cell_frame(CellFrame {
            lo,
            cells,
            periodic,
            pad: periodic.map(|p| if p { 0 } else { PATCH_N as i64 }),
        });
        let level_cell = |c: [i64; 3]| -> [i64; 3] {
            std::array::from_fn(|a| {
                let v = lo[a] + c[a];
                if periodic[a] { v.rem_euclid(cells[a]) } else { v }
            })
        };
        let slot_of = |c: [i64; 3]| -> Option<usize> {
            let (p, cell) = bx.locate(level_cell(c))?;
            bx.in_box(p).then_some(p * PATCH_CELLS + cell)
        };
        // every cell of the box and its boundary layer is a cell of the level's box
        let geo = stepper.wall_sim().geometry();
        let (blo, bhi) = WallGeometry::cell_range(n, axes);
        let mut solid = Vec::new();
        for z in blo[2]..bhi[2] {
            for y in blo[1]..bhi[1] {
                for x in blo[0]..bhi[0] {
                    let c = [x, y, z];
                    let slot = slot_of(c).ok_or_else(|| {
                        SimError::Invalid(format!(
                            "[[geometry]]: cell {:?} of the box of wall nodes is outside the domain",
                            level_cell(c)
                        ))
                    })?;
                    let inside = (0..3).all(|a| c[a] >= 0 && c[a] < n[a] as i64);
                    if inside && geo.nodes_of(c).is_empty() {
                        solid.push(slot);
                    }
                }
            }
        }
        let (mut table, mut ct) = stepper
            .kernel_table(|c| slot_of(c).map_or(-1, |s| s as i64))
            .map_err(|e| SimError::Unsupported(format!("[[geometry]] (compressible): {e}")))?;
        let n_patches = bx.n_patches();
        if ct.mask.len() > n_patches {
            return Err(SimError::Invalid(format!(
                "[[geometry]]: the wall mask has {} patches, the level {n_patches}",
                ct.mask.len()
            )));
        }
        table.n_patches = n_patches;
        ct.mask.resize(n_patches, 0);
        let mut mask = ct.mask.clone();
        if let Some(boundary) = bx.wall_mask() {
            for (m, b) in mask.iter_mut().zip(boundary) {
                *m |= b;
            }
        }
        Ok(Some(CompWallPlan {
            table,
            comp: ct,
            mask,
            solid,
            box_cells: n,
            storage,
        }))
    }

    /// Sets the wall mask of `host` (before its buffers go to a device), and gives the cells
    /// without fluid the stored values of the state at rest at `theta` (entropy variable `a`),
    /// which only the output reads.
    pub(crate) fn prepare(&self, host: &mut CompLevel, theta: f64, a: f64) -> Result<(), SimError> {
        host.set_wall_mask(Some(self.mask.clone()))?;
        let rest = rest_values(theta, a);
        let m = host.m_mut();
        for &s in &self.solid {
            let (p, c) = (s / PATCH_CELLS, s % PATCH_CELLS);
            for (k, v) in rest.iter().enumerate() {
                m[(p * COMP_M + k) * PATCH_CELLS + c] = *v;
            }
        }
        Ok(())
    }

    /// The wall stages on the device of `level` (GPU `gpu_index` for a GPU level), every table
    /// node at the populations `df`, entropy variable `a` and no total energy (as the cells of
    /// the level at the start).
    pub(crate) fn attach(
        self,
        level: WallLevel<'_>,
        gpu_index: i32,
        kp: &comp::CompParams,
        df: &[f64; Q],
        a: f64,
    ) -> Result<CompWalls, SimError> {
        let t = &self.table;
        let ffi = ffi_table(t);
        let cffi = ffi_comp_table(t, &self.comp);
        let n = t.len();
        // the slots of `df` in the level's storage, as the cells of the level hold them
        let mut node = [0u64; Q];
        cell::encode(self.storage, df, &mut node)?;
        let f: Vec<u64> = (0..n).flat_map(|_| node).collect();
        let av = vec![a; n];
        let ev = vec![ENERGY_NONE; n];
        let (kappa, b) = (t.law.kappa, t.law.b);
        let prm = LbmWallCompParams { comp: *kp, kappa, b };
        let handle = match level {
            WallLevel::Cpu(level) => {
                // SAFETY: the arrays of both tables are those of `self`, alive for the call; the
                // create function copies them.
                let mut w = unsafe { CpuCompWall::new(&ffi, &cffi, true) }?;
                w.set_slots(level, &prm, LBM_WALL_COMP_BUF_F, &f)?;
                w.set(level, &prm, LBM_WALL_COMP_BUF_A, &av)?;
                w.set_i64(level, &prm, LBM_WALL_COMP_BUF_E, &ev)?;
                Handle::Cpu(w)
            }
            WallLevel::Gpu(level) => {
                // SAFETY: as above.
                let mut w = unsafe { GpuCompWall::new(gpu_index, &ffi, &cffi, true) }?;
                w.set_slots(level, LBM_WALL_COMP_BUF_F, &f)?;
                w.set(level, LBM_WALL_COMP_BUF_A, &av)?;
                w.set_i64(level, LBM_WALL_COMP_BUF_E, &ev)?;
                Handle::Gpu(w)
            }
        };
        let mut solid = vec![0u64; self.mask.len()];
        for &s in &self.solid {
            solid[s / PATCH_CELLS] |= 1 << (s % PATCH_CELLS);
        }
        let mut skip = solid.clone();
        for &s in t.node_slot.iter().filter(|&&s| s >= 0) {
            skip[(s as usize) / PATCH_CELLS] |= 1 << ((s as usize) % PATCH_CELLS);
        }
        Ok(CompWalls {
            handle,
            kappa,
            b,
            node_slot: t.node_slot.clone(),
            volume: t.volume.clone(),
            ring_slot: self.comp.ring_slot.clone(),
            node_cell: t.node_cell.clone(),
            ring_cell: self.comp.ring_cell.clone(),
            skip,
            solid,
            n_secondary: t.n_secondary,
            solid_cells: self.solid.len(),
            box_cells: self.box_cells,
            storage: self.storage,
            fresh: Vec::new(),
        })
    }
}

/// The stored values of the state at rest at `theta` with density 1.
fn rest_values(theta: f64, a: f64) -> [f64; COMP_M] {
    let mut m = [0.0; COMP_M];
    m[COMP_M_THETA] = theta;
    m[COMP_M_A] = a;
    m[COMP_M_RPOW] = 1.0;
    m
}

fn wrong_device() -> SimError {
    SimError::Invalid("compressible wall stages: the level is on another device".into())
}

impl CompWalls {
    /// Table nodes and those of them in the secondary buffer.
    pub(crate) fn nodes(&self) -> (usize, usize) {
        (self.node_slot.len(), self.n_secondary)
    }

    /// One line on the bodies for the log.
    pub(crate) fn describe(&self) -> String {
        format!(
            "{} compressible wall nodes ({} secondary), {} ring cells, {} cells without fluid in a box of {} x {} x {} cells",
            self.node_slot.len(),
            self.n_secondary,
            self.ring_slot.len(),
            self.solid_cells,
            self.box_cells[0],
            self.box_cells[1],
            self.box_cells[2]
        )
    }

    fn params(&self, kp: &comp::CompParams) -> LbmWallCompParams {
        LbmWallCompParams {
            comp: *kp,
            kappa: self.kappa,
            b: self.b,
        }
    }

    /// Runs `stages` on the CPU level.
    pub(crate) fn cpu_stages(
        &mut self,
        level: &mut CompLevel,
        kp: &comp::CompParams,
        stages: &[i32],
    ) -> Result<(), SimError> {
        let prm = self.params(kp);
        let Handle::Cpu(w) = &mut self.handle else {
            return Err(wrong_device());
        };
        for &s in stages {
            w.stage(level, s, &prm)?;
        }
        Ok(())
    }

    /// Queues `stages` on the stream of the GPU level.
    pub(crate) fn gpu_stages(
        &mut self,
        level: &mut GpuCompLevel,
        kp: &comp::CompParams,
        stages: &[i32],
    ) -> Result<(), SimError> {
        let prm = self.params(kp);
        let Handle::Gpu(w) = &mut self.handle else {
            return Err(wrong_device());
        };
        for &s in stages {
            w.stage(level, s, &prm)?;
        }
        Ok(())
    }

    /// The populations (raw slots), A and E of the table nodes.
    pub(crate) fn slots(&mut self, level: WallLevel<'_>, kp: &comp::CompParams) -> Result<WallSlots, SimError> {
        let prm = self.params(kp);
        Ok(match (&mut self.handle, level) {
            (Handle::Cpu(w), WallLevel::Cpu(level)) => WallSlots {
                f: w.get_slots(level, &prm, LBM_WALL_COMP_BUF_F)?,
                a: w.get(level, &prm, LBM_WALL_COMP_BUF_A)?,
                e: w.get_i64(level, &prm, LBM_WALL_COMP_BUF_E)?,
            },
            (Handle::Gpu(w), WallLevel::Gpu(level)) => WallSlots {
                f: w.get_slots(level, LBM_WALL_COMP_BUF_F)?,
                a: w.get(level, LBM_WALL_COMP_BUF_A)?,
                e: w.get_i64(level, LBM_WALL_COMP_BUF_E)?,
            },
            _ => return Err(wrong_device()),
        })
    }

    /// Replaces the populations (raw slots), A and E of the table nodes (checked lengths).
    pub(crate) fn set_slots(
        &mut self,
        level: WallLevel<'_>,
        kp: &comp::CompParams,
        state: &WallSlots,
    ) -> Result<(), SimError> {
        let prm = self.params(kp);
        match (&mut self.handle, level) {
            (Handle::Cpu(w), WallLevel::Cpu(level)) => {
                w.set_slots(level, &prm, LBM_WALL_COMP_BUF_F, &state.f)?;
                w.set(level, &prm, LBM_WALL_COMP_BUF_A, &state.a)?;
                w.set_i64(level, &prm, LBM_WALL_COMP_BUF_E, &state.e)?;
            }
            (Handle::Gpu(w), WallLevel::Gpu(level)) => {
                w.set_slots(level, LBM_WALL_COMP_BUF_F, &state.f)?;
                w.set(level, LBM_WALL_COMP_BUF_A, &state.a)?;
                w.set_i64(level, LBM_WALL_COMP_BUF_E, &state.e)?;
            }
            _ => return Err(wrong_device()),
        }
        Ok(())
    }

    /// The populations (decoded), A and E of the table nodes.
    pub(crate) fn state(&mut self, level: WallLevel<'_>, kp: &comp::CompParams) -> Result<WallState, SimError> {
        let WallSlots { f: slots, a, e } = self.slots(level, kp)?;
        let mut f = vec![0.0; slots.len()];
        cell::decode(self.storage, &slots, &mut f)?;
        Ok(WallState { f, a, e, ..WallState::default() })
    }

    /// Level slot of every table node (`-1 - k` for node `k` of the secondary buffer).
    pub(crate) fn node_slots(&self) -> &[i64] {
        &self.node_slot
    }

    /// Lengths of the sections of a [`WallState`]: populations, A, E.
    pub(crate) fn state_lens(&self) -> [usize; 3] {
        let n = self.node_slot.len();
        [n * Q, n, n]
    }

    /// The stored values of the masked cells from the present state, as the macroscopic pass
    /// between steps gives those of the other cells (it skips the masked cells, and the MACRO
    /// stage would also rewrite A and E): ring cells into the M of `host`, which holds the
    /// state of the device, table nodes into [`CompWalls::fresh`] (and the M of first nodes).
    /// The next step rewrites the M of masked cells before it reads them. On the integer path
    /// the ring cells take the integer macroscopic pass of the level's cells (spec 8.10), the
    /// table nodes their fp64 values.
    pub(crate) fn refresh(
        &mut self,
        host: &mut CompLevel,
        nodes: &WallState,
        gamma: f64,
        kp: &comp::CompParams,
    ) -> Result<(), SimError> {
        let force = &kp.force;
        let mut fresh = Vec::with_capacity(self.node_slot.len());
        for (i, &s) in self.node_slot.iter().enumerate() {
            let f: [f64; Q] = std::array::from_fn(|q| nodes.f[i * Q + q]);
            let v = self.volume[i];
            let x = CellFrame::centre(&self.node_cell[3 * i..3 * i + 3], force.cell);
            let m = node_macros_at(&f, nodes.e[i], nodes.a[i], v, gamma, force, x);
            if s >= 0 {
                write_m(host, s as usize, &m);
            }
            fresh.push(NodeValues {
                volume: v,
                m,
                e: nodes.e[i],
                velocity: TimeVelocity::new(force).at(x, [m[1], m[2], m[3]]),
            });
        }
        for (r, &s) in self.ring_slot.iter().enumerate() {
            let s = s as usize;
            let (p, c) = (s / PATCH_CELLS, s % PATCH_CELLS);
            let x = CellFrame::centre(&self.ring_cell[3 * r..3 * r + 3], force.cell);
            let m = if kp.int_arithmetic() {
                let bits = host.f_src_bits();
                let df: [i64; Q] = std::array::from_fn(|q| bits[host.pre_slot(p, c, q)] as i64);
                int_macros(&comp::int::macro_cell_at(kp, &df, host.e()[s], host.a()[s], &x)?)
            } else {
                node_macros_at(&host.df(p, c), host.e()[s], host.a()[s], 1.0, gamma, force, x)
            };
            write_m(host, s, &m);
        }
        self.fresh = fresh;
        Ok(())
    }

    /// The table nodes at the last [`CompWalls::refresh`].
    pub(crate) fn fresh(&self) -> &[NodeValues] {
        &self.fresh
    }

    /// The cells without fluid, one word per patch of the level (bit `c` of patch `p` for the
    /// cell of slot `64 p + c`). Their stored values are the state at rest, not the flow's;
    /// every other cell, ring cells and cut cells included, has physical M after
    /// [`CompWalls::refresh`].
    pub(crate) fn solid_mask(&self) -> &[u64] {
        &self.solid
    }

    /// True for a cell the sums over the box leave to the table nodes.
    pub(crate) fn skipped(&self, patch: usize, cell: usize) -> bool {
        self.skip.get(patch).is_some_and(|m| m >> cell & 1 == 1)
    }
}

/// The stored values of the integer macroscopic pass of a cell, as `lbm/comp_int.h` writes M.
fn int_macros(mac: &comp::int::IntMacro) -> [f64; COMP_M] {
    let mut m = [0.0; COMP_M];
    m[0] = mac.drho_f;
    m[1..4].copy_from_slice(&mac.u_f);
    m[COMP_M_THETA] = mac.theta;
    m[COMP_M_A] = mac.a;
    m[COMP_M_RPOW] = mac.rpow;
    m
}

fn write_m(host: &mut CompLevel, s: usize, m: &[f64; COMP_M]) {
    let (p, c) = (s / PATCH_CELLS, s % PATCH_CELLS);
    let buf = host.m_mut();
    for (k, v) in m.iter().enumerate() {
        buf[(p * COMP_M + k) * PATCH_CELLS + c] = *v;
    }
}

/// The stored values of a node of volume `vol` with populations `f`, stored energy `e` and
/// entropy variable `a`, as the MACRO stage computes them: the temperature from the energy where
/// it gives a positive internal energy, else from A. With the body force of `force`
/// (`docs/spec/force.md` 2.3) the stored velocity is the collision velocity `u = kick(w)` of the
/// cell centre `x` (level-0 cells, read only with `LBM_FORCE_FIELD`), as the macroscopic pass of
/// the kernels gives it; the internal energy pairs `E` with `w = j / rho`.
pub(crate) fn node_macros_at(
    f: &[f64; Q],
    e: i64,
    a: f64,
    vol: f64,
    gamma: f64,
    force: &ForceStep,
    x: [f64; 3],
) -> [f64; COMP_M] {
    let (drho, j) = lbm_ref::mass_and_momentum(f);
    let rho = 1.0 + drho;
    let w = j.map(|v| v / rho);
    let (cp, cn) = force.fields(x);
    let u = force.kick(cp, cn, w);
    let rpow = thermo::rho_pow(rho, gamma);
    let mut theta = a * rpow;
    let mut a = a;
    if e != ENERGY_NONE {
        let rho_e = thermo::energy_to_f64(e) / vol - thermo::kinetic_energy(rho, &w);
        if rho_e > 0.0 {
            theta = thermo::theta_from_internal(rho, rho_e, gamma);
            a = theta / rpow;
        }
    }
    let mut m = [0.0; COMP_M];
    m[0] = drho;
    m[1..4].copy_from_slice(&u);
    m[COMP_M_THETA] = theta;
    m[COMP_M_A] = a;
    m[COMP_M_RPOW] = rpow;
    m
}

/// The compressible part of the table in the layout of the C ABI; borrows the arrays.
pub fn ffi_comp_table(t: &KernelTable, ct: &CompKernelTable) -> LbmWallCompTable {
    LbmWallCompTable {
        n_ring: ct.ring_slot.len() as i64,
        n_mixed: ct.mf_keep.len() as i64,
        n_links: ct.lk_a.len() as i64,
        n_behind: ct.lk_bh_ref.len() as i64,
        n_ahead: ct.lk_ah_ref.len() as i64,
        n_slots: ct.mx_node.len() as i64,
        n_items: ct.eg_item.len() as i64,
        volume: t.volume.as_ptr(),
        ring_slot: ct.ring_slot.as_ptr(),
        ring_face: ct.ring_face.as_ptr().cast(),
        mf_keep: ct.mf_keep.as_ptr(),
        mf_excl: ct.mf_excl.as_ptr().cast(),
        lk_a: ct.lk_a.as_ptr(),
        lk_b: ct.lk_b.as_ptr(),
        lk_q: ct.lk_q.as_ptr(),
        lk_o: ct.lk_o.as_ptr(),
        lk_bh_start: ct.lk_bh_start.as_ptr(),
        lk_bh_ref: ct.lk_bh_ref.as_ptr(),
        lk_bh_w: ct.lk_bh_w.as_ptr(),
        lk_ah_start: ct.lk_ah_start.as_ptr(),
        lk_ah_ref: ct.lk_ah_ref.as_ptr(),
        lk_ah_w: ct.lk_ah_w.as_ptr(),
        mx_start: ct.mx_start.as_ptr(),
        mx_node: ct.mx_node.as_ptr(),
        sf_slot: ct.sf_slot.as_ptr(),
        eg_start: ct.eg_start.as_ptr(),
        eg_item: ct.eg_item.as_ptr(),
        sa: ct.model_kind(),
        sa_class: ct.sa_class.as_ptr(),
        sa_ring: ct.sa_ring.as_ptr(),
        sa_dist: ct.sa_dist.as_ptr(),
        sa_full: ct.sa_full.as_ptr(),
    }
}
