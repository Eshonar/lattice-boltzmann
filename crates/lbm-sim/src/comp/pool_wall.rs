//! Bodies in a compressible case with refinement (`[[geometry]]` with `[compressible]` and
//! `amr.max_level > 0`): the compressible wall stages of the kernels
//! (`docs/spec/wall_kernel.md` 8.9) on the finest level of the pool of
//! [`super::pool::CompPoolRun`] (`docs/spec/amr_pool.md` 14.21, the run's side 14.26).
//!
//! - [`WallPlan`]: the bodies before the pool exists. The box of wall nodes lies in cells of the
//!   wall level ℓ_w, the finest level: the bodies' bounding box and
//!   [`MARGIN`](crate::comp_wall::MARGIN) cells of ℓ_w on every side, or the whole axis where
//!   the case is periodic and the bodies span it (as the single level, `crate::comp_wall`).
//!   `lbm_wall::CompWallSim` builds its nodes. The level-ℓ_w patches of the box and its boundary
//!   layer, one patch wider, must be real patches of ℓ_w (every wall patch and its 26
//!   neighbours, C-D24): [`WallPlan::forest`] refines them from level 0 with the tree's own
//!   decision, one level after the other, as regrids would (P-W2).
//! - [`PoolWalls`]: the wall stages on the pool ([`CompWalls`]), and what the run needs around
//!   them: the state of the table nodes for checkpoints, and the values of the masked cells for
//!   sums and outputs ([`PoolWalls::refresh_forced`], as `crate::comp_wall::CompWalls::refresh` of the
//!   single level).
//!
//! The run hangs them on its step (after the open boundaries), locks the wall patches and their
//! neighbours at every regrid and keeps the table nodes in its checkpoints (spec 14.26).

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use lbm_comp::CompParams as RefParams;
use lbm_core::{PATCH_CELLS, Q};
use lbm_geom::{Aabb, GridFrame, Surface, SurfaceOptions, vec3};
use lbm_io::Config;
use lbm_kernels::comp::{self, COMP_M, CompParams, ENERGY_NONE, INT_BITS};
use lbm_kernels::pool_open::PoolOpenTables;
use lbm_kernels::force::ForceStep;
use lbm_kernels::{KernelError, Storage, cell};
use lbm_mesh::PatchKey;
use lbm_pool::comp_open::{FACES, Face, Layer, OpenTables, PaddedBox};
use lbm_pool::comp_step::{CompMultiStep, CompStepFields, M_ROWS};
use lbm_pool::comp_wall::{
    CELL_AWAY, ColumnPart, ColumnRows, CompWallExec, CompWalls, LBM_WALL_COMP_BUF_A, LBM_WALL_COMP_BUF_E, LBM_WALL_COMP_BUF_F,
};
use lbm_kernels::wall_column::columns_bytes;
use lbm_kernels::wall_comp::{
    LBM_WALL_COMP_BUF_EXCHANGE, LBM_WALL_COMP_BUF_M, LBM_WALL_COMP_BUF_NT, LBM_WALL_COMP_BUF_NU_W, LBM_WALL_COMP_BUF_T_DIR, LBM_WALL_COMP_BUF_TAU_W,
    LBM_WALL_COMP_BUF_OMEGA, LBM_WALL_COMP_BUF_SF, LBM_WALL_COMP_BUF_THETA_W, LBM_WALL_COMP_BUF_U_TAU,
};
use lbm_pool::tree::{self, DecideOptions, Forest, List, Pool as PoolKind, TreeBox, TreeExec};
use lbm_pool::comp_move::SA_DIST_FAR;
use lbm_pool::{CpuTree, Split};
use lbm_wall::{
    AxisKind, CellFrame, ColumnFluid, ColumnMesh, ColumnOptions, CompWallSim, Face as BoxFace, Held, MenterSst, SaOuter, SaWallNodes,
    SpalartAllmaras, WallGeometry, WallRule, WallSim, WholeTable,
};
use lbm_wall::sst::Ambient;
use rayon::prelude::*;

use super::kernel_params;
use crate::comp_wall::{ColumnState, MARGIN, NodeValues, WallState, ffi_comp_table, node_macros_at};
use crate::error::SimError;
use crate::time_velocity::TimeVelocity;
use crate::wall::{FINE_CELLS, ffi_table, load_bodies, surface_rule};

/// Cells per patch edge.
const PATCH_N: i64 = 4;

// ==================== wall band: begin (amr_pool.md 14.36, C-D46)
/// The reach of the band of wall nodes (`WallGeometry::band_around`): the table nodes lie
/// within one cell of a cell the surface meets and their ring cells two more (`MARGIN`), and
/// every cell within the reach has its neighbours in the band, so the table of the band is the
/// table of the whole box.
const BAND_REACH: u32 = 3;
// ==================== solid ring: begin (amr_pool.md 14.43, C-D71)
/// How far, in cells of ℓ_w, the wall stages reach into the solid from a cell with fluid
/// (`lbm_wall::sim::comp::split`: the ring cells' faces read the 26 neighbours of the cell
/// beside them): a band patch with no cell with fluid within this many cells of its cells
/// needs no slot.
const SOLID_MARGIN: f64 = 2.0;
// ==================== solid ring: end
// ==================== wall band: end

const _: () = assert!(COMP_M == M_ROWS, "the node values are the rows of M");

// ==================== wall forces: begin (amr_pool.md 14.34)
/// Where a table node meets its wall, in m: the centroid of its wall, its wall area vector
/// (normal into the fluid, m^2) and the distance of the node from the wall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NodeWall {
    pub centroid: [f64; 3],
    pub area_vector: [f64; 3],
    pub wall_y: f64,
}

/// The wall values of a table node after the last step of ℓ_w, in the lattice units of ℓ_w
/// (`wall_kernel.md` 8): the momentum it gave its wall in that step (`wall.md` 6), the wall
/// stress of the wall function and its direction along the wall, u_τ, the viscosity and
/// temperature at the wall, and the node's density and temperature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NodeWallValues {
    pub exchange: [f64; 3],
    pub tau_w: f64,
    pub t_dir: [f64; 3],
    pub u_tau: f64,
    pub nu_w: f64,
    pub theta_w: f64,
    pub rho: f64,
    pub theta: f64,
}
// ==================== wall forces: end

// ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
/// `nu~ / nu` of the free stream of the Spalart-Allmaras model: the first state, the far field
/// of open faces and the table nodes of new walls (`docs/spec/turbulence.md` 2: 3, the value
/// of the fully turbulent form).
pub const SA_FREE_STREAM: f64 = 3.0;

// ==================== k-omega SST: begin (docs/spec/turbulence.md 14)
/// `CD_min` of the blending function of the k-omega SST model in kg m^-3 s^-2: Menter's 1e-10,
/// read in SI units (`docs/spec/turbulence.md` 14.3).
pub const SST_CD_MIN: f64 = 1.0e-10;

/// The stored free stream of the model of `p` (the parameters of a level): `nu~`, or with the
/// k-omega SST model `k`, and then `omega` in the time units of level 0 (`S F2` is zero there).
pub fn model_stream(p: &CompParams) -> (f64, Option<f64>) {
    if comp::is_sst(p.sa) { (p.sst_k, Some(p.sst_omega * p.sa_scale)) } else { (p.sa_far, None) }
}
// ==================== k-omega SST: end

/// The shifts of the copies of the bodies beyond periodic faces that a wall distance looks at:
/// one period back and forth along every periodic axis the bodies' box `bounds` does not
/// span, in every combination. Bodies that span an axis pass through its faces: their mesh
/// goes on beyond the faces and stands for its own copies there (`origin` and `length` are
/// the lower corner and the size of the domain, m).
fn body_images(origin: [f64; 3], length: [f64; 3], periodic: [bool; 3], bounds: ([f64; 3], [f64; 3])) -> Vec<[f64; 3]> {
    let free = [0, 1, 2].map(|a| {
        let tol = 1e-9 * length[a];
        periodic[a] && !(bounds.0[a] <= origin[a] + tol && bounds.1[a] >= origin[a] + length[a] - tol)
    });
    let mut out = Vec::new();
    for k in 0..27usize {
        let step = [k % 3, (k / 3) % 3, k / 9].map(|v| v as f64 - 1.0);
        if step == [0.0; 3] || (0..3).any(|a| step[a] != 0.0 && !free[a]) {
            continue;
        }
        out.push([0, 1, 2].map(|a| step[a] * length[a]));
    }
    out
}

/// The distance of `p` (m) from the surface of the bodies and from its copies shifted by
/// `images` ([`body_images`]), m.
fn body_distance(surface: &Surface, images: &[[f64; 3]], p: [f64; 3]) -> f64 {
    let mut d = surface.distance(vec3(p[0], p[1], p[2])).abs();
    for s in images {
        // a copy shifted by `s` is as far from `p` as the bodies are from `p - s`
        if let Some(hit) = surface.sample_within(vec3(p[0] - s[0], p[1] - s[1], p[2] - s[2]), d) {
            d = d.min(hit.distance.abs());
        }
    }
    d
}
// ==================== turbulence: end

// ==================== wall columns: begin (docs/spec/wall_column.md)
/// The cells of ℓ_w up to this height over the walls get their velocity from the wall columns.
pub const COLUMN_HEIGHT: f64 = 8.0;
/// The first row of the columns lies at this distance from the wall in wall units, for a
/// friction velocity of this part of the stream's speed.
const COLUMN_FIRST: f64 = 0.2;
const COLUMN_FRICTION: f64 = 0.04;
/// Growth of their rows.
const COLUMN_GROW: f64 = 1.3;
/// Patches around the band that are real patches of ℓ_w: the columns read cells up to the
/// height, the cell over it and the one beside that, all within two patches of the band.
const COLUMN_RING: i64 = 2;

/// A cell of the columns on ℓ_w: its patch (Morton key), the cell there and the table node of
/// the whole table it is (`u32::MAX`: no table node).
#[derive(Clone, Copy, Debug)]
struct ColumnAt {
    key: u64,
    at: u32,
    node: u32,
}

/// The wall columns of a plan.
struct PlanColumns {
    mesh: ColumnMesh,
    /// Its cells, in its order.
    cells: Vec<ColumnAt>,
}

/// The wall columns of a device, cut from its tree before the walls are made.
struct ColumnPiece {
    part: ColumnPart,
    /// The cell and the column of the whole walls that each of the part's is.
    cells: Vec<u32>,
    sites: Vec<u32>,
    /// The device owns the cell: it gives its values.
    mine: Vec<bool>,
    /// Cells and columns of the whole walls.
    whole: [usize; 2],
}

/// What of the columns' state a device holds ([`ColumnState`]).
struct ColumnHold {
    /// The column of the whole walls of each of the device's.
    sites: Vec<u32>,
    /// The device's columns whose rows it gives.
    own: Vec<u32>,
    row_len: usize,
    /// Numbers of the whole state.
    len: usize,
}

impl ColumnHold {
    fn new(p: &ColumnPiece, own: &[u32]) -> Self {
        let row_len = p.part.table.row_len();
        ColumnHold { sites: p.sites.clone(), own: own.to_vec(), row_len, len: p.whole[1] * row_len }
    }

    /// The rows the device gives, with the columns of the whole walls.
    fn get<E: CompWallExec>(
        &self,
        w: &mut CompWalls<E::CompWall>,
        ex: &mut E,
        f: &mut E::CompStepFields,
    ) -> Result<(Vec<u32>, ColumnState), KernelError> {
        let (rows, started) = w.column_rows(ex, f, &self.own)?.unwrap_or_default();
        Ok((self.own.iter().map(|&i| self.sites[i as usize]).collect(), ColumnState { rows, started }))
    }

    /// Gives every column of the device its rows from the state of the whole walls.
    fn set<E: CompWallExec>(
        &self,
        w: &mut CompWalls<E::CompWall>,
        ex: &mut E,
        f: &mut E::CompStepFields,
        state: &ColumnState,
    ) -> Result<(), KernelError> {
        let all: Vec<u32> = (0..self.sites.len() as u32).collect();
        if state.rows.is_empty() {
            return w.set_column_rows(ex, f, &all, &vec![0.0; all.len() * self.row_len], false);
        }
        if state.rows.len() != self.len {
            return Err(KernelError::invalid(format!("wall columns: a state of {} numbers for {}", state.rows.len(), self.len)));
        }
        // in pieces: the state is large
        for (ids, sites) in all.chunks(1 << 14).zip(self.sites.chunks(1 << 14)) {
            let row = |s: u32| &state.rows[s as usize * self.row_len..][..self.row_len];
            let rows: Vec<f64> = sites.iter().flat_map(|&s| row(s).iter().copied()).collect();
            w.set_column_rows(ex, f, ids, &rows, state.started)?;
        }
        Ok(())
    }
}

/// The state of the columns of the whole walls (`len` numbers) from what the devices give
/// ([`DeviceWalls::columns_own`]).
pub fn join_columns(len: usize, parts: &[(Vec<u32>, ColumnState)]) -> Result<ColumnState, SimError> {
    let mut out = ColumnState { rows: vec![0.0; len], started: parts.iter().any(|p| p.1.started) };
    for (sites, s) in parts {
        if sites.is_empty() {
            continue;
        }
        let n = s.rows.len() / sites.len();
        if s.started != out.started || s.rows.len() != n * sites.len() || sites.iter().any(|&k| (k as usize + 1) * n > len) {
            return Err(SimError::Invalid("wall columns: the devices do not hold one state".into()));
        }
        for (r, &k) in s.rows.chunks_exact(n).zip(sites) {
            out.rows[k as usize * n..][..n].copy_from_slice(r);
        }
    }
    Ok(out)
}

/// What the columns of the devices read of each other, and which device keeps each column
/// between steps: the first that solves it.
fn column_exchange(pieces: &[&ColumnPiece], parts: &mut [WallPart]) -> Result<(), SimError> {
    let Some(p0) = pieces.first() else {
        return Ok(());
    };
    const NONE: (u32, u32) = (u32::MAX, 0);
    // the device that gives each cell and each column, and its number there
    let (mut cell, mut site) = (vec![NONE; p0.whole[0]], vec![NONE; p0.whole[1]]);
    for (d, p) in pieces.iter().enumerate() {
        for (i, (&c, _)) in p.cells.iter().zip(&p.mine).enumerate().filter(|v| *v.1.1) {
            if std::mem::replace(&mut cell[c as usize], (d as u32, i as u32)) != NONE {
                return Err(SimError::Invalid(format!("[[geometry]]: two devices own cell {c} of the wall columns")));
            }
        }
        for (i, &s) in p.sites.iter().enumerate() {
            if p.part.table.ring[i] <= 2 && site[s as usize] == NONE {
                site[s as usize] = (d as u32, i as u32);
                parts[d].columns_own.push(i as u32);
            }
        }
    }
    let rows = |v: &mut Vec<ColumnRows>, peer: u32| match v.iter().position(|r| r.peer == peer) {
        Some(k) => k,
        None => {
            v.push(ColumnRows { peer, ..ColumnRows::default() });
            v.len() - 1
        }
    };
    for (d, p) in pieces.iter().enumerate() {
        let cells = p.cells.iter().zip(&p.mine).enumerate().filter(|v| !*v.1.1).map(|(i, v)| (i as u32, cell[*v.0 as usize], true));
        let away = p.sites.iter().enumerate().filter(|v| p.part.table.ring[v.0] > 2);
        for (i, (from, j), is_cell) in cells.chain(away.map(|(i, &s)| (i as u32, site[s as usize], false))) {
            if from == u32::MAX {
                return Err(SimError::Invalid(format!("[[geometry]]: no device has what the wall columns of device {d} read")));
            }
            let (to, at) = (rows(&mut parts[d].columns_recv, from), rows(&mut parts[from as usize].columns_send, d as u32));
            let (mine, theirs) = (&mut parts[d].columns_recv[to], i);
            if is_cell { mine.cells.push(theirs) } else { mine.sites.push(theirs) }
            let other = &mut parts[from as usize].columns_send[at];
            if is_cell { other.cells.push(j) } else { other.sites.push(j) }
        }
    }
    Ok(())
}

// ==================== wall columns: end

/// The bodies of the case before the pool exists.
pub struct WallPlan {
    // ==================== wall band: begin (amr_pool.md 14.36, C-D46)
    /// The walls' whole table on the box cells' own numbering (`wall_kernel.md` 8.11), taken
    /// at build: the stepper and its band are dropped (their nodes hold far more than the
    /// table), every device's part and the one device's table are split from it.
    whole: WholeTable,
    /// Where each table node of `whole` meets its wall: centroid and area vector in cells of
    /// the box (14.34).
    node_walls: Vec<([f64; 3], [f64; 3])>,
    // ==================== wall band: end
    /// ℓ_w, the finest level.
    level: usize,
    /// Box cell 0 is cell `lo` of ℓ_w (from the lower corner of the domain).
    lo: [i64; 3],
    /// Cells of the box.
    n: [usize; 3],
    /// Cells of the domain at ℓ_w.
    cells: [i64; 3],
    periodic: [bool; 3],
    /// ℓ_w cells of the boundary layer below the domain in the tree's coordinates.
    pad: [i64; 3],
    /// The tree coordinates of the ℓ_w patches that must be real patches of ℓ_w: the patches
    /// of the band and one patch around them (C-D24, C-D46), less those deep inside the bodies
    /// (holes, C-D70, C-D71).
    region: Vec<[u32; 3]>,
    /// The cells of the region without fluid, by ℓ_w patch (Morton key, cell bits): the band's
    /// cells without wall nodes and the cells inside the bodies beyond the band.
    solid: Vec<(u64, u64)>,
    // ==================== wall band: begin (amr_pool.md 14.36, C-D46)
    /// The cells of the region inside the bodies beyond the band, by ℓ_w patch: masked and
    /// `FLAG_INACTIVE` apart from the walls' table. Patch key, then the cells masked and the
    /// cells made `FLAG_INACTIVE`: the patches beside the holes of C-D70 and C-D71 are masked
    /// whole (all their cells end masked by the table or here, C1).
    interior: Vec<(u64, u64, u64)>,
    /// The positions inside the bodies left without patches, per level (sorted Morton keys),
    /// from [`WallPlan::forest`]: the same at every regrid and restart.
    holes: Vec<Vec<u64>>,
    /// Cells in `solid`, cells of the band (with its ghosts).
    solid_cells: usize,
    band_cells: usize,
    /// The lower corner of the domain, m, and the bodies' bounding box.
    origin: [f64; 3],
    bounds: ([f64; 3], [f64; 3]),
    surface: Arc<Surface>,
    // ==================== wall band: end
    // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
    /// The shifts of the bodies' copies beyond periodic faces that the wall distance of the
    /// Spalart-Allmaras model looks at ([`body_images`]).
    images: Vec<[f64; 3]>,
    // ==================== turbulence: end
    /// The free stream the table nodes start at: distributions and entropy variable.
    df: [f64; Q],
    /// The format of the F slots of ℓ_w (Fx64(60) on the integer path).
    slots: Storage,
    a_inf: f64,
    gamma: f64,
    // ==================== wall forces: begin (amr_pool.md 14.34)
    /// Cell size of ℓ_w and the lower corner of box cell 0, m.
    dx: f64,
    corner: [f64; 3],
    // ==================== wall forces: end
    // ==================== start times: begin (amr_pool.md 14.47)
    /// The seconds the stages of [`WallPlan::build`] took.
    times: Vec<(&'static str, f64)>,
    // ==================== start times: end
    // ==================== wall columns: begin (docs/spec/wall_column.md)
    columns: Option<PlanColumns>,
    // ==================== wall columns: end
}

// ==================== light grid: begin (amr_pool.md 14.41, C-D66)
/// The bodies on ℓ_w before their table: the box of wall nodes, the band and the region of ℓ_w
/// patches that must be real (the band patches and one patch around them, C-D24, C-D46, less
/// those around the band wholly inside the bodies, C-D70).
/// [`WallPlan::build`] starts from it, and the first grid of a case can be made from it alone
/// ([`WallRegion::forest`]) without the table, which takes most of the time and memory of a
/// start.
pub struct WallRegion {
    /// ℓ_w, the finest level.
    pub level: usize,
    /// Box cell 0 is cell `lo` of ℓ_w (from the lower corner of the domain).
    lo: [i64; 3],
    /// Cells of the box and the kind of its axes.
    n: [usize; 3],
    axes: [AxisKind; 3],
    /// Cells of the domain at ℓ_w.
    cells: [i64; 3],
    /// ℓ_w cells of the boundary layer below the domain in the tree's coordinates.
    pad: [i64; 3],
    /// Cell size of ℓ_w, the lower corner of the domain and of box cell 0, m.
    dx: f64,
    origin: [f64; 3],
    corner: [f64; 3],
    /// The bodies' bounding box, m.
    bounds: ([f64; 3], [f64; 3]),
    surface: Surface,
    frame: GridFrame,
    /// The cells of the band (`WallGeometry::band_around`), box numbering, sorted.
    band: Vec<u64>,
    /// The tree coordinates of the ℓ_w patches that must be real patches of ℓ_w.
    region: Vec<[u32; 3]>,
    // ==================== solid ring: begin (amr_pool.md 14.43, C-D71)
    /// The patches of `region` beside a patch of the band or around it that became a hole
    /// (sorted): masked whole from the start (C1).
    beside: Vec<[u32; 3]>,
    // ==================== solid ring: end
}

impl WallRegion {
    /// The bodies of `config` on level `level` of a domain of `n0` level-0 cells (periodic axes
    /// `periodic`); `None` without `[[geometry]]`. Refuses bodies whose box of wall nodes, band
    /// or region leaves the domain.
    pub fn build(
        config: &Config,
        config_dir: &Path,
        level: u8,
        n0: [usize; 3],
        periodic: [bool; 3],
    ) -> Result<Option<WallRegion>, SimError> {
        if config.geometry.is_empty() {
            return Ok(None);
        }
        let lw = usize::from(level);
        let s = (1u64 << lw) as f64;
        let mesh = load_bodies(config, config_dir)?;

        // the box of wall nodes, in cells of ℓ_w from the lower corner of the domain
        let dx = config.domain.dx0 / s;
        let origin = config.domain.min;
        let cells = n0.map(|v| (v as i64) << lw);
        let bb = mesh.bounding_box();
        let (bmin, bmax) = ([bb.min.x, bb.min.y, bb.min.z], [bb.max.x, bb.max.y, bb.max.z]);
        let mut lo = [0i64; 3];
        let mut n = [0usize; 3];
        let mut axes = [AxisKind::Open; 3];
        // ==================== wall columns: begin (docs/spec/wall_column.md)
        // the box holds the cells the columns read too: up to their height, the cell of their
        // tops and the one beside it
        let columns = config.turbulence.wall_columns;
        let margin = if columns { MARGIN.max(COLUMN_HEIGHT as i64 + 4) } else { MARGIN };
        // ==================== wall columns: end
        for a in 0..3 {
            let c0 = ((bmin[a] - origin[a]) / dx).floor() as i64 - margin;
            let c1 = ((bmax[a] - origin[a]) / dx).ceil() as i64 + margin;
            if periodic[a] && c1 - c0 + 2 >= cells[a] {
                // the bodies span the periodic axis: the box takes all of it
                n[a] = cells[a] as usize;
                axes[a] = AxisKind::Periodic;
                continue;
            }
            if !periodic[a] && (c0 - 1 < 0 || c1 + 1 > cells[a]) {
                return Err(SimError::Unsupported(format!(
                    "[[geometry]]: the box of compressible wall nodes ({margin} cells of level {lw} around the bodies and a boundary layer) leaves the domain along axis {a}"
                )));
            }
            lo[a] = c0;
            n[a] = (c1 - c0) as usize;
        }

        // the nodes of the band at ℓ_w: the cells within BAND_REACH + 1 cells of a cell the
        // surface meets, not every cell of the box (C-D46)
        let surface = Surface::new(&mesh, SurfaceOptions::default());
        let corner = [0, 1, 2].map(|a| origin[a] + lo[a] as f64 * dx);
        let frame = GridFrame::new(vec3(corner[0], corner[1], corner[2]), dx);
        let band = WallGeometry::band_around(&surface, &frame, n, axes, BAND_REACH);

        // the patches of ℓ_w in the tree's frame: a patch of padding on open axes
        let pad = periodic.map(|p| if p { 0 } else { PATCH_N << lw });
        let ext = [0, 1, 2].map(|a| (cells[a] + 2 * pad[a]) / PATCH_N);
        // the ℓ_w patches of the band (the slots of `WallGeometry::from_surface_band` are the
        // band's cells in its order, `slot_cell`), in the tree's frame before periodic axes wrap
        let (blo, bhi) = WallGeometry::cell_range(n, axes);
        let e = [0, 1, 2].map(|a| (bhi[a] - blo[a]) as u64);
        let mut band_patches: HashSet<[i64; 3]> = HashSet::new();
        for &key in &band {
            let c = [blo[0] + (key % e[0]) as i64, blo[1] + ((key / e[0]) % e[1]) as i64, blo[2] + (key / (e[0] * e[1])) as i64];
            let mut t = [0i64; 3];
            for a in 0..3 {
                let x = lo[a] + c[a];
                if !periodic[a] && !(0..cells[a]).contains(&x) {
                    return Err(SimError::Unsupported(format!(
                        "[[geometry]]: the band of compressible wall nodes of level {lw} leaves the domain along axis {a}"
                    )));
                }
                t[a] = x + pad[a];
            }
            band_patches.insert(t.map(|x| x.div_euclid(PATCH_N)));
        }
        let wrap = |p: [i64; 3]| -> Result<[u32; 3], SimError> {
            let mut q = p;
            for a in 0..3 {
                if periodic[a] {
                    q[a] = q[a].rem_euclid(ext[a]);
                } else if q[a] < 0 || q[a] >= ext[a] {
                    return Err(SimError::Unsupported(format!(
                        "[[geometry]]: the patches of level {lw} around the band of compressible wall nodes leave the domain along axis {a}"
                    )));
                }
            }
            Ok(q.map(|v| v as u32))
        };
        // the region: the band patches and one patch around them (C-D24: every cell of the band
        // is a table node or a ring cell, masked, and the wall stages read its neighbours to
        // four cells)
        let mut around: HashSet<[u32; 3]> = HashSet::with_capacity(2 * band_patches.len());
        for p in &band_patches {
            for o in 0..27i64 {
                around.insert(wrap([p[0] + o % 3 - 1, p[1] + (o / 3) % 3 - 1, p[2] + o / 9 - 1])?);
            }
        }
        // ==================== solid ring: begin (amr_pool.md 14.43, C-D70, C-D71)
        // ... except the patches that lie inside the bodies far enough from the walls:
        // - one around the band (no band cell) whose box does not meet the surface and whose
        //   centre is inside (the rule of `holes_of`): it holds no table node or ring cell;
        // - a band patch whose box, two cells wider on every side, does not meet the surface
        //   and whose centre is inside: its cells and those within two cells of them are solid,
        //   while the wall stages touch only cells with fluid and the solid cells within two
        //   cells of them (C-D71: the band's own solid cells deeper than that need no slot).
        // Their place is a hole. A hole has no cells, so no ghost and no refluxing face can
        // touch the wall stages there, which is what C-D24 asks of the neighbours
        // (`comp_wall::guard_of` lets them be absent)
        let band_set: HashSet<[u32; 3]> = band_patches.iter().map(|&p| wrap(p)).collect::<Result<_, _>>()?;
        // ==================== wall columns: begin (docs/spec/wall_column.md)
        // the patches of the columns' cells beyond those: fluid, so not beside a hole
        let mut beyond: HashSet<[u32; 3]> = HashSet::new();
        if columns {
            let m = 2 * COLUMN_RING + 1;
            for p in &band_patches {
                for o in 0..m * m * m {
                    let q = wrap([p[0] + o % m - COLUMN_RING, p[1] + (o / m) % m - COLUMN_RING, p[2] + o / (m * m) - COLUMN_RING])?;
                    if !around.contains(&q) {
                        beyond.insert(q);
                    }
                }
            }
        }
        // ==================== wall columns: end
        drop(band_patches);
        let w = PATCH_N as f64 * dx;
        let inside = |q: &[u32; 3], margin: f64| -> bool {
            let min = [0, 1, 2].map(|a| origin[a] + (i64::from(q[a]) * PATCH_N - pad[a]) as f64 * dx);
            let h = 1e-9 * w + margin * dx;
            let bx = Aabb {
                min: vec3(min[0] - h, min[1] - h, min[2] - h),
                max: vec3(min[0] + w + h, min[1] + w + h, min[2] + w + h),
            };
            !surface.intersects_box(&bx) && surface.distance(vec3(min[0] + 0.5 * w, min[1] + 0.5 * w, min[2] + 0.5 * w)) < 0.0
        };
        let candidates: Vec<[u32; 3]> = around.into_iter().collect();
        let keep: Vec<bool> = candidates
            .par_iter()
            .map(|q| if band_set.contains(q) { !inside(q, SOLID_MARGIN) } else { !inside(q, 0.0) })
            .collect();
        drop(band_set);
        let dropped: HashSet<[u32; 3]> = candidates.iter().zip(&keep).filter(|(_, k)| !**k).map(|(q, _)| *q).collect();
        let mut region: Vec<[u32; 3]> = candidates.iter().zip(&keep).filter(|(_, k)| **k).map(|(q, _)| *q).collect();
        drop(candidates);
        // the patches of the region beside a dropped one: all their cells end masked (solid,
        // table nodes or ring cells within two cells of the solid), and the step wants them
        // masked from its start (C1)
        let neighbour = |p: &[u32; 3], o: i64| -> Option<[u32; 3]> {
            let d = [o % 3 - 1, (o / 3) % 3 - 1, o / 9 - 1];
            let mut q = [0u32; 3];
            for a in 0..3 {
                let v = i64::from(p[a]) + d[a];
                let v = if periodic[a] {
                    v.rem_euclid(ext[a])
                } else if (0..ext[a]).contains(&v) {
                    v
                } else {
                    return None;
                };
                q[a] = v as u32;
            }
            Some(q)
        };
        let mut beside: Vec<[u32; 3]> = region
            .par_iter()
            .filter(|p| (0..27i64).any(|o| neighbour(p, o).is_some_and(|q| dropped.contains(&q))))
            .copied()
            .collect();
        drop(dropped);
        beside.sort_unstable();
        // ==================== solid ring: end
        // ==================== wall columns: begin (docs/spec/wall_column.md)
        let beyond: Vec<[u32; 3]> = beyond.into_iter().collect();
        region.extend(beyond.par_iter().filter(|q| !inside(q, 0.0)).copied().collect::<Vec<_>>());
        // ==================== wall columns: end
        region.sort_unstable_by_key(|c| [c[2], c[1], c[0]]);
        Ok(Some(WallRegion {
            level: lw,
            lo,
            n,
            axes,
            cells,
            pad,
            dx,
            origin,
            corner,
            bounds: (bmin, bmax),
            surface,
            frame,
            band,
            region,
            beside,
        }))
    }

    /// Cells of the band (with its ghosts).
    pub fn band_cells(&self) -> usize {
        self.band.len()
    }

    /// Patches of the region on ℓ_w.
    pub fn region_patches(&self) -> usize {
        self.region.len()
    }

    /// The signed distance of `x` (m) from the bodies' surface, negative inside.
    pub fn wall_distance(&self, x: [f64; 3]) -> f64 {
        self.surface.distance(vec3(x[0], x[1], x[2]))
    }

    /// The bodies' bounding box, m.
    pub fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        self.bounds
    }

    fn view(&self) -> RegionView<'_> {
        RegionView {
            level: self.level,
            region: &self.region,
            cells: self.cells,
            pad: self.pad,
            origin: self.origin,
            dx: self.dx,
            bounds: self.bounds,
            surface: &self.surface,
        }
    }

    /// The first grid ([`WallPlan::forest`]) and the positions inside the bodies it leaves
    /// without patches.
    pub fn forest(
        &self,
        tbox: &TreeBox,
        buffer: u8,
        threads: usize,
        faces: &[Face; FACES],
        absorbing: &[Layer],
        matched: &[Layer],
    ) -> Result<(Forest, Vec<Vec<u64>>), SimError> {
        first_forest(&self.view(), tbox, buffer, threads, faces, absorbing, matched)
    }
}

/// What the first grid reads of the bodies: the region of ℓ_w and where the bodies lie.
struct RegionView<'a> {
    level: usize,
    region: &'a [[u32; 3]],
    cells: [i64; 3],
    pad: [i64; 3],
    origin: [f64; 3],
    dx: f64,
    bounds: ([f64; 3], [f64; 3]),
    surface: &'a Surface,
}

/// The level-`l` patches the first grid refines, `l = 0 .. ℓ_w` (C-D66): the parents of the
/// region on ℓ_w − 1, and on every coarser level the parents of the next finer level's set
/// with `buffer` patches around them (26 neighbours, wrapped on periodic axes, cut at the
/// tree's box elsewhere). It is the mesh a regrid keeps when nothing asks for refinement: the
/// merges keep `buffer` parent patches around every refined patch (`tree::decide`, the
/// erosion), and on ℓ_w the band patches keep only their own groups (LOCK_BAND).
fn refined_sets(region: &[[u32; 3]], lw: usize, tbox: &TreeBox, buffer: u8) -> Vec<HashSet<[u32; 3]>> {
    let mut sets: Vec<HashSet<[u32; 3]>> = vec![HashSet::new(); lw];
    if lw == 0 {
        return sets;
    }
    sets[lw - 1] = region.iter().map(|c| c.map(|v| v >> 1)).collect();
    for l in (0..lw - 1).rev() {
        let ext = tbox.n0.map(|v| i64::from(v) << l);
        let mut cur: HashSet<[u32; 3]> = sets[l + 1].iter().map(|c| c.map(|v| v >> 1)).collect();
        for _ in 0..buffer {
            let mut next = HashSet::with_capacity(cur.len() * 2);
            for c in &cur {
                for o in 0..27i64 {
                    let mut q = [i64::from(c[0]) + o % 3 - 1, i64::from(c[1]) + (o / 3) % 3 - 1, i64::from(c[2]) + o / 9 - 1];
                    let mut inside = true;
                    for a in 0..3 {
                        if tbox.periodic[a] {
                            q[a] = q[a].rem_euclid(ext[a]);
                        } else if q[a] < 0 || q[a] >= ext[a] {
                            inside = false;
                        }
                    }
                    if inside {
                        next.insert(q.map(|v| v as u32));
                    }
                }
            }
            cur = next;
        }
        sets[l] = cur;
    }
    sets
}

/// The level-0 leaves of `tbox` refined around the bodies down to ℓ_w (P-W2, C-D66): on each
/// level `l < ℓ_w` the patches of [`refined_sets`] are the refinement seeds of the tree's
/// decision (no buffer of its own, the 2:1 closure), and the positions inside the bodies away
/// from the region are left without patches (C-D46). Refuses a region the decision does not
/// make, and refinement of the level-0 patches the open boundaries keep (C-D29: `faces` and the
/// layers as the run gives them to `CompOpen::new`). `threads` split the CPU tree's passes.
fn first_forest(
    r: &RegionView<'_>,
    tbox: &TreeBox,
    buffer: u8,
    threads: usize,
    faces: &[Face; FACES],
    absorbing: &[Layer],
    matched: &[Layer],
) -> Result<(Forest, Vec<Vec<u64>>), SimError> {
    let lw = r.level;
    let sets = refined_sets(r.region, lw, tbox, buffer);
    let mut ex = CpuTree::new(1, 1, Split::new(threads))?;
    tree::load(&mut ex, &level0_forest(tbox)?)?;
    let mut d = tree::derive(&mut ex, tbox)?;
    // the seeds carry the buffer already; no merges (no node asks for coarsening)
    let opts = DecideOptions {
        max_level: lw as u8,
        min_level: 1,
        buffer: 0,
        locked: false,
    };
    for (l, set) in sets.iter().enumerate() {
        let seeds: HashSet<u64> = set.iter().map(|c| PatchKey::new(l as u8, c[0], c[1], c[2]).morton()).collect();
        tree::for_nodes(&mut ex, |_, nodes| {
            for i in 0..nodes.state.len() {
                nodes.lock[i] = 0;
                let seed = nodes.state[i] == tree::REAL && usize::from(nodes.level[i]) == l && seeds.contains(&nodes.key[i]);
                nodes.dec[i] = if seed { tree::DEC_SEED } else { 0 };
            }
            Ok(true)
        })?;
        tree::decide(&mut ex, &d, &opts)?;
        tree::restructure(&mut ex)?;
        d = tree::derive(&mut ex, tbox)?;
        tree::finish(&mut ex)?;
    }
    let mut leaves: Vec<Vec<u64>> = vec![Vec::new(); d.n_levels()];
    for (l, rg) in d.ranges.iter().enumerate() {
        let real = ex.get_list(List::Patches, rg[0], rg[1] - rg[0])?;
        leaves[l] = tree::keys_of(&mut ex, &real)?;
    }
    let made: HashSet<u64> = leaves.get(lw).map(|v| v.iter().copied().collect()).unwrap_or_default();
    if let Some(c) = r.region.iter().find(|c| !made.contains(&PatchKey::new(lw as u8, c[0], c[1], c[2]).morton())) {
        return Err(SimError::Invalid(format!(
            "[[geometry]]: the refinement around the bodies did not make patch {c:?} of level {lw}"
        )));
    }
    check_open(tbox, &leaves[0], faces, absorbing, matched, lw, buffer)?;
    let holes = r.holes_of(&mut leaves)?;
    for l in &mut leaves {
        l.sort_unstable();
    }
    let forest = Forest::from_leaves(*tbox, &leaves, &holes)?;
    Ok((forest, holes))
}
// ==================== light grid: end

impl WallPlan {
    /// The bodies of `config` on level `level` of a domain of `n0` level-0 cells (periodic
    /// axes `periodic`); `None` without `[[geometry]]`. `reference` and `params` are the
    /// reference parameters of level 0 and the kernel parameters of `level`; the table nodes
    /// will start at the free stream `df`, `a_inf`. Relative surface files are found in
    /// `config_dir`. Every slot format and both arithmetics (`wall_kernel.md` 8.10, 9.0).
    /// Refuses what the wall stages leave out (an energy other than the total) and bodies whose
    /// box of wall nodes leaves the domain. `speed` is the speed of the stream in lattice units
    /// (of sound without one), for the first row of the wall columns
    /// (`turbulence.wall_columns`, `docs/spec/wall_column.md`).
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        config: &Config,
        config_dir: &Path,
        reference: &RefParams,
        params: &CompParams,
        storage: Storage,
        level: u8,
        n0: [usize; 3],
        periodic: [bool; 3],
        df: &[f64; Q],
        a_inf: f64,
        speed: f64,
    ) -> Result<Option<WallPlan>, SimError> {
        let Some(first) = config.geometry.first() else {
            return Ok(None);
        };
        // the F slots: Fx64(60) on the integer path (compressible.md 17), else the storage
        let slots = if params.int_arithmetic() {
            Storage::Fx64 { frac: INT_BITS as u8 }
        } else {
            storage
        };
        if params.energy != comp::ENERGY_TOTAL {
            return Err(SimError::Unsupported(
                "[[geometry]] without the total energy: the compressible wall stages carry it (wall_kernel.md 8)".into(),
            ));
        }
        let lw = usize::from(level);
        // the reference of the wall level: the viscosity of ℓ_w (lbm_pool's comp_level_params)
        let s = (1u64 << lw) as f64;
        let mut reference = reference.clone();
        reference.base.nu *= s;
        let mut want = kernel_params(&reference, storage)?;
        if params.int_arithmetic() {
            want = want.with_int_arithmetic();
        }
        // the body force is the run's, not the reference's: comp_level_params makes the step of
        // ℓ_w (cell 2^-ℓw, force.md 5.2) and the commands set it between steps
        want.force = params.force;
        // so is the Spalart-Allmaras model: the reference does not carry it, and the factor of
        // the stored nu~ doubles with the level also when the model is off (turbulence.md 9.5)
        want.sa = params.sa;
        want.sa_scale = params.sa_scale;
        want.sa_far = params.sa_far;
        // (and the free stream of the k-omega SST model, turbulence.md 14.8)
        (want.sst_k, want.sst_omega, want.sst_cd) = (params.sst_k, params.sst_omega, params.sst_cd);
        // and the height of the wall columns (docs/spec/wall_column.md)
        want.sigma_dist = params.sigma_dist;
        if want != *params {
            return Err(SimError::Invalid(format!(
                "[[geometry]]: the reference of level {lw} does not give the kernel parameters of the level"
            )));
        }
        let rule = surface_rule(config, first.surface)?;
        // ==================== start times: begin (amr_pool.md 14.47)
        let mut times: Vec<(&'static str, f64)> = Vec::new();
        let mut since = Instant::now();
        let mut lap = |name: &'static str| {
            times.push((name, since.elapsed().as_secs_f64()));
            since = Instant::now();
        };
        // ==================== start times: end
        // ==================== light grid: begin (amr_pool.md 14.41, C-D66)
        // the box, the band and the region of ℓ_w: what the first grid needs, before the table
        let Some(WallRegion {
            lo,
            n,
            axes,
            cells,
            pad,
            dx,
            origin,
            corner,
            bounds: (bmin, bmax),
            surface,
            frame,
            band,
            region,
            beside,
            ..
        }) = WallRegion::build(config, config_dir, level, n0, periodic)?
        else {
            return Ok(None);
        };
        // ==================== light grid: end
        // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
        // the surface is shared with the distance function of the reference stepper
        let surface = Arc::new(surface);
        let images = body_images(origin, [0, 1, 2].map(|a| cells[a] as f64 * dx), periodic, (bmin, bmax));
        let sa = params.sa != comp::SA_OFF;
        if sa && !matches!(rule, WallRule::WallModel { .. }) {
            return Err(SimError::Unsupported(
                "a turbulence model with transport equations (turbulence.model) needs surface = \"wall_model\" on the bodies (docs/spec/turbulence.md 4)"
                    .into(),
            ));
        }
        // the free stream of the k-omega SST model in the lattice units of ℓ_w (turbulence.md 14.3)
        let sst = comp::is_sst(params.sa).then_some(Ambient {
            k: params.sst_k,
            omega: params.sst_omega,
            cd_min: params.sst_cd,
        });
        // ==================== turbulence: end
        lap("bodies, band and region");

        // ==================== wall band: begin (amr_pool.md 14.36, C-D46)
        // the nodes of the band at ℓ_w: the cells within BAND_REACH + 1 cells of a cell the
        // surface meets, not every cell of the box
        let geo = WallGeometry::from_surface_band(&surface, &frame, FINE_CELLS, n, axes, band, |_| [0.0; 3]);
        // ==================== wall band: end
        lap("cut cells of the band");
        let faces = axes.map(|k| match k {
            AxisKind::Periodic => [BoxFace::Periodic; 2],
            // not looked at: the box is a part of the level
            AxisKind::Open => [BoxFace::Outflow; 2],
        });
        let mut sim = WallSim::new(geo, reference.base, faces, rule);
        lap("wall nodes");
        // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
        // the model of the run on the reference stepper, which gives the table its classes,
        // stencils and distances: no shielding, nu~ solved in the cells of the wall function
        // (T-D2, turbulence.md 4.1). The distance of a node is that of its centroid, in cells.
        if let Some(ambient) = sst {
            // the k-omega SST model: every node that sees a wall is given its values, the
            // others carry k and omega (turbulence.md 14.5)
            let (surface, images) = (surface.clone(), images.clone());
            sim.set_sst(Some(MenterSst {
                distance: Box::new(move |x: [f64; 3]| body_distance(&surface, &images, [0, 1, 2].map(|a| corner[a] + x[a] * dx)) / dx),
                ambient,
                // (the shielding of "sst-ddes" is the kernels': it changes no table)
                shield: None,
            }));
            lap("classes and distances of the model");
        } else if sa {
            let (surface, images) = (surface.clone(), images.clone());
            sim.set_spalart_allmaras(Some(SpalartAllmaras {
                distance: Box::new(move |x: [f64; 3]| body_distance(&surface, &images, [0, 1, 2].map(|a| corner[a] + x[a] * dx)) / dx),
                free_stream: SA_FREE_STREAM,
                outer: SaOuter::Rans,
                wall_nodes: SaWallNodes::Solved { model_eddy: false },
            }));
            lap("classes and distances of the model");
        }
        // ==================== turbulence: end
        let mut stepper = CompWallSim::new(sim, reference.clone());
        lap("faces and links");

        // the cells of the box in the frame of the pool tree, where the body force reads its
        // positions (force.md 5.2): domain cells of ℓ_w, a patch of padding on open axes
        stepper.set_cell_frame(CellFrame { lo, cells, periodic, pad });
        let geo = stepper.wall_sim().geometry();
        // ==================== wall band: begin (amr_pool.md 14.36, C-D46)
        // the cells of the region without fluid, patch by patch: the band's cells without
        // nodes (the walls' mask) and the cells beyond the band inside the bodies (masked
        // apart from the walls); a patch without band cells lies on one side of the walls
        let inside = |x: [f64; 3]| surface.distance(vec3(origin[0] + x[0] * dx, origin[1] + x[1] * dx, origin[2] + x[2] * dx)) < 0.0;
        let box_of = |x: [i64; 3]| {
            [0, 1, 2].map(|a| {
                let c = x[a] - lo[a];
                if periodic[a] {
                    // the image of the cell nearest the box
                    let h = (cells[a] - n[a] as i64) / 2;
                    (c + h).rem_euclid(cells[a]) - h
                } else {
                    c
                }
            })
        };
        let in_box = |b: [i64; 3]| (0..3).all(|a| (0..n[a] as i64).contains(&b[a]));
        // (patch key, cells without fluid, cells masked apart from the table, cells made
        // FLAG_INACTIVE apart from the table)
        let marks: Vec<(u64, u64, u64, u64)> = region
            .par_iter()
            .map(|t| {
                let key = PatchKey::new(lw as u8, t[0], t[1], t[2]).morton();
                // ==================== solid ring: begin (amr_pool.md 14.43, C-D71)
                let whole = if beside.binary_search(t).is_ok() { u64::MAX } else { 0 };
                // ==================== solid ring: end
                let mut cellv: Vec<(usize, [i64; 3], [i64; 3])> = Vec::with_capacity(PATCH_CELLS);
                for c in 0..PATCH_CELLS {
                    let x = [0, 1, 2].map(|a| i64::from(t[a]) * PATCH_N + ((c >> (2 * a)) & 3) as i64 - pad[a]);
                    // the boundary layer holds no body
                    if (0..3).all(|a| (0..cells[a]).contains(&x[a])) {
                        cellv.push((c, x, box_of(x)));
                    }
                }
                let (mut solid, mut interior) = (0u64, 0u64);
                if cellv.iter().all(|&(_, _, b)| geo.cell_slot(b).is_none()) {
                    let mid = [0, 1, 2].map(|a| (i64::from(t[a]) * PATCH_N - pad[a]) as f64 + 0.5 * PATCH_N as f64);
                    if inside(mid) {
                        for &(c, _, _) in &cellv {
                            interior |= 1 << c;
                        }
                    }
                    return (key, interior, interior | whole, interior);
                }
                for &(c, x, b) in &cellv {
                    if geo.cell_slot(b).is_some() {
                        if in_box(b) && geo.nodes_of(b).is_empty() {
                            solid |= 1 << c;
                        }
                    } else if inside(x.map(|v| v as f64 + 0.5)) {
                        interior |= 1 << c;
                    }
                }
                // ==================== solid ring: begin (amr_pool.md 14.43, C-D70)
                // a band patch wholly inside the bodies (its box does not meet the surface) may
                // lie beside a hole, and the step wants such a patch all masked from its start
                // (C1): every cell of it is solid (first nodes and cells without nodes, which the
                // walls' table makes FLAG_INACTIVE too), so the interior mask takes all of them
                let w = PATCH_N as f64 * dx;
                let min = [0, 1, 2].map(|a| origin[a] + (i64::from(t[a]) * PATCH_N - pad[a]) as f64 * dx);
                let h = 1e-9 * w;
                let bx = Aabb {
                    min: vec3(min[0] - h, min[1] - h, min[2] - h),
                    max: vec3(min[0] + w + h, min[1] + w + h, min[2] + w + h),
                };
                let mid = [0, 1, 2].map(|a| (i64::from(t[a]) * PATCH_N - pad[a]) as f64 + 0.5 * PATCH_N as f64);
                if !surface.intersects_box(&bx) && inside(mid) {
                    let all = cellv.iter().fold(0u64, |m, &(c, _, _)| m | 1 << c);
                    return (key, solid | interior, all, all);
                }
                // ==================== solid ring: end
                (key, solid | interior, interior | whole, interior)
            })
            .collect();
        let mut solid: Vec<(u64, u64)> = marks.iter().filter(|m| m.1 != 0).map(|m| (m.0, m.1)).collect();
        let mut interior: Vec<(u64, u64, u64)> = marks.iter().filter(|m| m.2 != 0).map(|m| (m.0, m.2, m.3)).collect();
        drop(marks);
        solid.sort_unstable();
        interior.sort_unstable();
        let solid_cells = solid.iter().map(|m| m.1.count_ones() as usize).sum();
        let band_cells = geo.n_slots();
        lap("cells without fluid");
        // the whole table and the walls of its nodes; the stepper and the band's nodes go
        let whole = stepper
            .whole_table()
            .map_err(|e| SimError::Unsupported(format!("[[geometry]] (compressible, level {lw}): {e}")))?;
        let node_walls = whole
            .table
            .node
            .iter()
            .map(|&b| {
                let node = &geo.nodes[b as usize];
                (node.wall_centroid, node.wall_vector)
            })
            .collect();
        // ==================== wall columns: begin (docs/spec/wall_column.md)
        let columns = if config.turbulence.wall_columns {
            let nu = stepper.params().base.nu;
            let opt = ColumnOptions {
                height: COLUMN_HEIGHT,
                first: COLUMN_FIRST * nu / (COLUMN_FRICTION * speed),
                grow: COLUMN_GROW,
                free_stream: SA_FREE_STREAM,
                sst,
            };
            let mesh = ColumnMesh::new(geo, ColumnFluid::Compressible(*stepper.params()), opt);
            let keys: HashSet<[u32; 3]> = region.iter().copied().collect();
            let cells = mesh
                .cells()
                .par_iter()
                .map(|c| {
                    let mut t = [0u32; 3];
                    let mut at = 0u32;
                    for a in 0..3 {
                        let x = lo[a] + i64::from(c.cell[a]);
                        let x = if periodic[a] { x.rem_euclid(cells[a]) } else { x } + pad[a];
                        t[a] = (x / PATCH_N) as u32;
                        at |= ((x % PATCH_N) as u32) << (2 * a);
                    }
                    if !keys.contains(&t) {
                        return Err(SimError::Invalid(format!(
                            "[[geometry]]: cell {:?} of the wall columns lies outside their patches",
                            c.cell
                        )));
                    }
                    let node = whole.table.table_of.get(c.node as usize).map_or(u32::MAX, |&i| u32::try_from(i).unwrap_or(u32::MAX));
                    Ok(ColumnAt { key: PatchKey::new(lw as u8, t[0], t[1], t[2]).morton(), at, node })
                })
                .collect::<Result<Vec<_>, _>>()?;
            drop(keys);
            Some(PlanColumns { mesh, cells })
        } else {
            None
        };
        // ==================== wall columns: end
        drop(stepper);
        // ==================== wall band: end
        lap("table");
        Ok(Some(WallPlan {
            whole,
            node_walls,
            level: lw,
            lo,
            n,
            cells,
            periodic,
            pad,
            region,
            solid,
            // ==================== wall band: begin (amr_pool.md 14.36, C-D46)
            interior,
            holes: Vec::new(),
            solid_cells,
            band_cells,
            origin,
            bounds: (bmin, bmax),
            surface,
            // ==================== wall band: end
            images,
            df: *df,
            slots,
            a_inf,
            gamma: params.gamma,
            // ==================== wall forces: begin (amr_pool.md 14.34)
            dx,
            corner,
            // ==================== wall forces: end
            times,
            columns,
        }))
    }

    // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
    /// The wall distance of the Spalart-Allmaras model in the cells of `patches` (the level and
    /// the tree coordinates of each), `[patches][64]` into `out` in cells of each patch's
    /// level, as the fields hold it: the distance of the cell centre from the surface of the
    /// bodies and its copies beyond periodic faces ([`body_images`]), at most
    /// [`SA_DIST_FAR`]. On the threads.
    pub fn cell_distances(&self, patches: &[(u8, [u32; 3])], out: &mut [f32]) {
        assert_eq!(out.len(), patches.len() * PATCH_CELLS, "cell_distances: one value per cell");
        let (surface, images): (&Surface, &[[f64; 3]]) = (&self.surface, &self.images);
        let (dx, lw, origin, pad) = (self.dx, self.level, self.origin, self.pad);
        out.par_chunks_mut(PATCH_CELLS).zip(patches.par_iter()).for_each(|(o, &(l, t))| {
            // cells of ℓ_w in a cell of the patch's level
            let s = (1u64 << lw.saturating_sub(usize::from(l))) as f64;
            for (c, v) in o.iter_mut().enumerate() {
                let p = [0, 1, 2].map(|a| {
                    let x = f64::from(t[a]) * PATCH_N as f64 + ((c >> (2 * a)) & 3) as f64 + 0.5;
                    origin[a] + (x * s - pad[a] as f64) * dx
                });
                let d = body_distance(surface, images, p) / (dx * s);
                *v = d.min(f64::from(SA_DIST_FAR)) as f32;
            }
        });
    }
    // ==================== turbulence: end

    /// The distance of the centre of each of `patches` (the level and the tree coordinates) from
    /// the bodies' surface and its copies beyond periodic faces, m. On the threads.
    pub fn patch_distances(&self, patches: &[(u8, [u32; 3])]) -> Vec<f64> {
        patches
            .par_iter()
            .map(|&(l, t)| {
                let s = (1u64 << self.level.saturating_sub(usize::from(l))) as f64;
                let p = [0, 1, 2].map(|a| {
                    let x = (f64::from(t[a]) + 0.5) * PATCH_N as f64;
                    self.origin[a] + (x * s - self.pad[a] as f64) * self.dx
                });
                body_distance(&self.surface, &self.images, p)
            })
            .collect()
    }

    // ==================== wall level bytes: begin (amr_pool.md 14.49, C-D79)
    /// The bytes the wall level of the whole table takes on a device with memory of its own
    /// (`lbm_kernels::wall_comp::comp_level_bytes`, one F buffer): the most a device's part
    /// takes, since a part is cut from the whole table.
    pub fn level_bytes(&self) -> Result<u64, SimError> {
        let t = ffi_table(&self.whole.table);
        let ct = ffi_comp_table(&self.whole.table, &self.whole.comp);
        // (and the wall columns of the whole walls with the list of their cells)
        let columns = match &self.columns {
            Some(c) => columns_bytes(&c.mesh.counts())? + 8 * c.cells.len() as u64,
            None => 0,
        };
        Ok(lbm_kernels::wall_comp::comp_level_bytes(&t, &ct, true)? + columns)
    }

    // ==================== wall columns: begin (docs/spec/wall_column.md)
    /// The bytes of host memory the mesh of the wall columns takes, once for all devices, and
    /// the most the columns of a device in host memory take there.
    pub fn column_bytes(&self) -> Result<(u64, u64), SimError> {
        let Some(c) = &self.columns else {
            return Ok((0, 0));
        };
        let n = c.mesh.counts();
        // (the host keeps what each column gives each cell, a GPU only for a part of them)
        let device = columns_bytes(&n)? + (16 * n.shares + 8 * n.cells) as u64;
        Ok((c.mesh.bytes() + std::mem::size_of_val(c.cells.as_slice()) as u64, device))
    }

    /// One line on the columns for the log.
    pub fn describe_columns(&self) -> Option<String> {
        self.columns.as_ref().map(|c| {
            let n = c.mesh.counts();
            format!(
                "wall columns (docs/spec/wall_column.md): {} columns of {} rows up to {} cells over the walls, {} cells under them and {} more at their tops; all of them on one device take {:.2} GiB of it",
                n.sites,
                n.rows,
                COLUMN_HEIGHT,
                n.under,
                n.cells - n.under,
                columns_bytes(&n).unwrap_or(0) as f64 / (1u64 << 30) as f64
            )
        })
    }

    /// How many of the patches around the bodies the sorted Morton keys `real` of level ℓ_w do
    /// not hold, and how many there are. The columns read cells in all of them.
    pub fn missing_patches(&self, real: &[u64]) -> (usize, usize) {
        let key = |c: &[u32; 3]| PatchKey::new(self.level as u8, c[0], c[1], c[2]).morton();
        let held = self.region.iter().filter(|c| real.binary_search(&key(c)).is_ok()).count();
        (self.region.len() - held, self.region.len())
    }

    /// Numbers in the state of the columns (0 without columns).
    pub fn column_len(&self) -> usize {
        self.columns.as_ref().map_or(0, |c| c.mesh.state_len())
    }

    /// Numbers in the state of the columns that stood before the rule of the turning wall
    /// (`docs/spec/wall_column.md` 3.8), with the lines of the Spalart-Allmaras model
    /// (`nu_tilde`) or those of the run's model.
    pub fn column_len_earlier(&self, nu_tilde: bool) -> usize {
        self.columns.as_ref().map_or(0, |c| c.mesh.state_len_earlier(if nu_tilde { 3 } else { c.mesh.lines() }))
    }

    /// The state of the columns from that of a file written before that rule
    /// ([`ColumnMesh::state_from_earlier`]).
    pub fn columns_from_earlier(&self, rows: &[f64]) -> Result<Vec<f64>, String> {
        match &self.columns {
            Some(c) => c.mesh.state_from_earlier(rows),
            None => Err("no wall columns".into()),
        }
    }

    // ==================== k-omega SST: begin (docs/spec/turbulence.md 14.6)
    /// Numbers in the state of the same columns when they solve the Spalart-Allmaras model.
    pub fn column_len_nu_tilde(&self) -> usize {
        self.columns.as_ref().map_or(0, |c| c.mesh.state_len_nu_tilde())
    }

    /// The state of the columns of the k-omega SST model from that of the same columns with the
    /// Spalart-Allmaras model ([`ColumnMesh::sst_state_from_nu_tilde`]).
    pub fn columns_from_nu_tilde(&self, rows: &[f64]) -> Result<Vec<f64>, String> {
        match &self.columns {
            Some(c) => c.mesh.sst_state_from_nu_tilde(rows),
            None => Err("no wall columns".into()),
        }
    }
    // ==================== k-omega SST: end

    /// The columns of a device that holds the patches `by_key` (slot by key) and the part `part`
    /// of the walls' table, and owns the patches for which `own` is true.
    fn column_part(
        &self,
        by_key: &HashMap<u64, u64>,
        part: &TablePart,
        own: impl Fn(u64) -> bool + Sync,
    ) -> Result<Option<ColumnPiece>, SimError> {
        let Some(c) = &self.columns else {
            return Ok(None);
        };
        // the part's node of each of the whole table's, and the ring cells the device collides
        // again for others
        let mut local = vec![u32::MAX; self.whole.len()];
        for (i, &g) in part.node_global.iter().enumerate() {
            local[g as usize] = i as u32;
        }
        let ring: HashSet<i64> = part.comp.ring_slot[part.ring_own..part.ring_col].iter().copied().collect();
        // how the device holds every cell, and where
        let found: Vec<(Held, i64)> = c
            .cells
            .par_iter()
            .enumerate()
            .map(|(i, q)| {
                let mine = own(q.key);
                // (at, stepped again for others)
                let at = if q.node == u32::MAX {
                    by_key.get(&q.key).map(|&s| {
                        let x = (s * PATCH_CELLS as u64) as i64 + i64::from(q.at);
                        (x, ring.contains(&x))
                    })
                } else {
                    let k = local[q.node as usize];
                    (k != u32::MAX).then_some((-1 - i64::from(k), (k as usize) < part.n_col))
                };
                match at {
                    Some((x, _)) if mine => Ok((Held::Own, x)),
                    None if mine => Err(SimError::Invalid(format!("[[geometry]]: the device does not hold its cell {i} of the wall columns"))),
                    // copies at the tops get nothing
                    Some((x, again)) if i < c.mesh.n_under() => Ok((if again { Held::Again } else { Held::Copy }, x)),
                    _ => Ok((Held::Away, CELL_AWAY)),
                }
            })
            .collect::<Result<_, SimError>>()?;
        let held: Vec<Held> = found.iter().map(|f| f.0).collect();
        let table_of = &self.whole.table.table_of;
        let node = |b: u32| {
            let g = usize::try_from(*table_of.get(b as usize)?).ok()?;
            Some(local[g]).filter(|&k| k != u32::MAX)
        };
        let split = c.mesh.split(&held, node);
        Ok(Some(ColumnPiece {
            part: ColumnPart {
                refs: split.cells.iter().map(|&i| found[i as usize].1).collect(),
                table: split.table,
                with_f: split.with_f,
                copies: split.copies,
            },
            mine: split.cells.iter().map(|&i| held[i as usize] == Held::Own).collect(),
            cells: split.cells,
            sites: split.sites,
            whole: [c.cells.len(), c.mesh.sites.len()],
        }))
    }
    // ==================== wall columns: end
    // ==================== wall level bytes: end

    // ==================== start times: begin (amr_pool.md 14.47)
    /// The seconds the stages of [`WallPlan::build`] took, in their order.
    pub fn build_times(&self) -> &[(&'static str, f64)] {
        &self.times
    }
    // ==================== start times: end

    /// The first grid: the level-0 leaves of `tbox` refined around the bodies down to ℓ_w
    /// ([`first_forest`], P-W2, C-D66), as a regrid with `buffer` keeps it when nothing asks for
    /// refinement. Refuses a region the decision does not make, and refinement of the level-0
    /// patches the open boundaries keep (C-D29: `faces` and the layers as the run gives them to
    /// `CompOpen::new`). `threads` split the CPU tree's passes.
    pub fn forest(
        &mut self,
        tbox: &TreeBox,
        buffer: u8,
        threads: usize,
        faces: &[Face; FACES],
        absorbing: &[Layer],
        matched: &[Layer],
    ) -> Result<Forest, SimError> {
        // ==================== light grid: begin (amr_pool.md 14.41, C-D66)
        let (forest, holes) = first_forest(&self.view(), tbox, buffer, threads, faces, absorbing, matched)?;
        // ==================== light grid: end
        // ==================== wall band: begin (amr_pool.md 14.36, C-D46)
        self.holes = holes;
        Ok(forest)
        // ==================== wall band: end
    }

    // ==================== light grid: begin (amr_pool.md 14.41, C-D66)
    fn view(&self) -> RegionView<'_> {
        RegionView {
            level: self.level,
            region: &self.region,
            cells: self.cells,
            pad: self.pad,
            origin: self.origin,
            dx: self.dx,
            bounds: self.bounds,
            surface: &self.surface,
        }
    }
    // ==================== light grid: end
}

impl RegionView<'_> {
    // ==================== wall band: begin (amr_pool.md 14.36, C-D46)
    /// The leaves of `leaves` (per level, `leaves[ℓ_w]` the region and more) that lie inside the
    /// bodies away from the region, taken out of `leaves`: the positions the pool leaves absent,
    /// eight absent siblings joined into their absent parent. Sorted per level. A leaf outside the
    /// region lies on one side of the walls (the band holds every cell the surface meets); the
    /// sign at its centre decides, and a leaf the surface meets is refused.
    fn holes_of(&self, leaves: &mut [Vec<u64>]) -> Result<Vec<Vec<u64>>, SimError> {
        let lw = self.level;
        let region: HashSet<u64> = self.region.iter().map(|c| PatchKey::new(lw as u8, c[0], c[1], c[2]).morton()).collect();
        let mut holes: Vec<Vec<u64>> = vec![Vec::new(); leaves.len()];
        for (l, keys) in leaves.iter_mut().enumerate() {
            let shift = lw.checked_sub(l).ok_or_else(|| SimError::Invalid(format!("[[geometry]]: leaves of level {l} below the wall level {lw}")))?;
            let dxl = self.dx * (1u64 << shift) as f64;
            let cells = self.cells.map(|v| v >> shift);
            let pad = self.pad.map(|v| v >> shift);
            let w = PATCH_N as f64 * dxl;
            let mut keep = Vec::with_capacity(keys.len());
            for &k in keys.iter() {
                if l == lw && region.contains(&k) {
                    keep.push(k);
                    continue;
                }
                let t = PatchKey::from_morton(l as u8, k).coords;
                let x0 = [0, 1, 2].map(|a| i64::from(t[a]) * PATCH_N - pad[a]);
                let min = [0, 1, 2].map(|a| self.origin[a] + x0[a] as f64 * dxl);
                let candidate = (0..3).all(|a| x0[a] >= 0 && x0[a] + PATCH_N <= cells[a])
                    && (0..3).all(|a| min[a] < self.bounds.1[a] && min[a] + w > self.bounds.0[a]);
                if !candidate {
                    keep.push(k);
                    continue;
                }
                let h = 1e-9 * w;
                let bx = Aabb {
                    min: vec3(min[0] - h, min[1] - h, min[2] - h),
                    max: vec3(min[0] + w + h, min[1] + w + h, min[2] + w + h),
                };
                if self.surface.intersects_box(&bx) {
                    return Err(SimError::Invalid(format!(
                        "[[geometry]]: patch {t:?} of level {l} meets the bodies outside the band of level {lw}"
                    )));
                }
                if self.surface.distance(vec3(min[0] + 0.5 * w, min[1] + 0.5 * w, min[2] + 0.5 * w)) < 0.0 {
                    holes[l].push(k);
                } else {
                    keep.push(k);
                }
            }
            *keys = keep;
        }
        // eight absent siblings: their parent absent
        for l in (1..holes.len()).rev() {
            let parent = |k: u64| {
                let c = PatchKey::from_morton(l as u8, k).coords;
                PatchKey::new(l as u8 - 1, c[0] >> 1, c[1] >> 1, c[2] >> 1).morton()
            };
            let mut count: HashMap<u64, u32> = HashMap::new();
            for &k in &holes[l] {
                *count.entry(parent(k)).or_default() += 1;
            }
            let full: HashSet<u64> = count.into_iter().filter(|&(_, c)| c == 8).map(|(p, _)| p).collect();
            if !full.is_empty() {
                holes[l].retain(|&k| !full.contains(&parent(k)));
                holes[l - 1].extend(full);
            }
        }
        for h in &mut holes {
            h.sort_unstable();
        }
        Ok(holes)
    }
}

impl WallPlan {
    /// The positions inside the bodies the pool leaves without patches, per level (sorted
    /// Morton keys), from [`WallPlan::forest`]; empty before it. A tree rebuilt from its leaves
    /// (a restart) takes them again.
    pub fn holes(&self) -> &[Vec<u64>] {
        &self.holes
    }

    /// The cells inside the bodies beyond the band on the slots of the ℓ_w patches `ex` holds:
    /// the bits for the wall mask, one word per slot up to the slot capacity, and the cells
    /// (`slot * 64 + cell`) to make `FLAG_INACTIVE` (`CompStepExec::comp_mask_or`). Before
    /// `CompMultiStep::new`, because the real patches beside the holes must be all masked (C1,
    /// C-D28), and again after the walls are made ([`WallPlan::attach_device`]).
    pub fn interior_mask<E: TreeExec>(&self, ex: &mut E, d: &Derived) -> Result<(Vec<u64>, Vec<u64>), SimError> {
        let by_key = held_slots(ex, d, self.level)?;
        let cap = ex.capacity(PoolKind::Slots)? as usize;
        Ok(self.interior_bits(&by_key, cap))
    }

    fn interior_bits(&self, by_key: &HashMap<u64, u64>, cap: usize) -> (Vec<u64>, Vec<u64>) {
        let mut bits = vec![0u64; cap];
        let mut cells = Vec::new();
        for &(key, b, i) in &self.interior {
            if let Some(&s) = by_key.get(&key) {
                bits[s as usize] |= b;
                let mut m = i;
                while m != 0 {
                    cells.push(s * PATCH_CELLS as u64 + u64::from(m.trailing_zeros()));
                    m &= m - 1;
                }
            }
        }
        (bits, cells)
    }

    /// The marks of the cells without fluid on the slots of `by_key` (`cap` slots).
    fn solid_marks(&self, by_key: &HashMap<u64, u64>, cap: usize) -> Vec<u64> {
        let mut solid = vec![0u64; cap];
        for &(key, b) in &self.solid {
            if let Some(&s) = by_key.get(&key) {
                solid[s as usize] |= b;
            }
        }
        solid
    }
    // ==================== wall band: end

    /// The wall stages on level ℓ_w of `ms` (the pool `ex`, its fields `f`): the table of the
    /// box on the slots of the real ℓ_w patches, the mask and the flags in the fields, every
    /// table node at the free stream (no total energy yet, as the cells at the start). The run
    /// takes [`DeviceWalls`] on any number of devices (`amr_pool.md` 14.32, C-D37); this stays
    /// the one-device reference of the device tests.
    #[allow(dead_code)]
    pub fn attach<E: CompWallExec>(
        &self,
        ex: &mut E,
        f: &mut E::CompStepFields,
        ms: &CompMultiStep,
    ) -> Result<PoolWalls<E::CompWall>, SimError> {
        let lw = self.level;
        let d = ms.derived().clone();
        if lw >= d.n_levels() {
            return Err(SimError::Invalid(format!(
                "[[geometry]]: the pool has {} levels, the walls are on level {lw}",
                d.n_levels()
            )));
        }
        let s = tree::snapshot(ex, &d)?;
        let r = d.ranges[lw];
        let by_key: HashMap<u64, u64> = (r[0]..r[1])
            .map(|k| (s.nodes.key[s.patches[k as usize] as usize], s.patch_slots[k as usize]))
            .collect();
        drop(s);
        let cell = |c: [i64; 3]| -> Option<usize> {
            let mut t = [0u32; 3];
            let mut at = 0usize;
            for a in 0..3 {
                let mut x = self.lo[a] + c[a];
                if self.periodic[a] {
                    x = x.rem_euclid(self.cells[a]);
                } else if x < 0 || x >= self.cells[a] {
                    return None;
                }
                let xt = x + self.pad[a];
                t[a] = (xt / PATCH_N) as u32;
                at |= ((xt % PATCH_N) as usize) << (2 * a);
            }
            let slot = *by_key.get(&PatchKey::new(lw as u8, t[0], t[1], t[2]).morton())?;
            Some(slot as usize * PATCH_CELLS + at)
        };
        // one device owns every cell: its part is the whole table in its slots
        let part = self
            .whole
            .split(|c| cell(c).map(|x| x as i64), |_| true)
            .map_err(|e| SimError::Unsupported(format!("[[geometry]] (compressible, level {lw}): {e}")))?;
        let columns = self.column_part(&by_key, &part, |_| true)?;
        let (mut table, mut ct) = (part.table, part.comp);
        let cap = ex.capacity(PoolKind::Slots)? as usize;
        if ct.mask.len() > cap {
            return Err(SimError::Invalid(format!(
                "[[geometry]]: the wall mask has {} slots, the pool {cap}",
                ct.mask.len()
            )));
        }
        table.n_patches = cap;
        ct.mask.resize(cap, 0);
        let ffi = ffi_table(&table);
        let cffi = ffi_comp_table(&table, &ct);
        // SAFETY: both tables borrow the arrays of `table` and `ct`, alive during the call; the
        // wall level copies them.
        let mut walls = unsafe { CompWalls::new(ex, f, ms, lw, &ffi, &cffi, &ct.mask, table.law.kappa, table.law.b) }?;
        let mut hold = None;
        if let Some(c) = columns {
            walls.set_columns(ex, ms, &c.part)?;
            let all: Vec<u32> = (0..c.sites.len() as u32).collect();
            hold = Some(ColumnHold::new(&c, &all));
        }
        let nn = table.len();
        // the F buffer moves raw slots (wall_kernel.md 8.10): the free stream in the level's format
        let mut bits = [0u64; Q];
        cell::encode(self.slots, &self.df, &mut bits)?;
        let fv: Vec<f64> = (0..nn).flat_map(|_| bits.iter().map(|&b| f64::from_bits(b))).collect();
        walls.set(ex, f, ms, LBM_WALL_COMP_BUF_F, &fv)?;
        walls.set(ex, f, ms, LBM_WALL_COMP_BUF_A, &vec![self.a_inf; nn])?;
        walls.set_i64(ex, f, ms, LBM_WALL_COMP_BUF_E, &vec![ENERGY_NONE; nn])?;
        // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
        if ms.sa() {
            let (nt, omega) = model_stream(ms.params(lw));
            walls.set(ex, f, ms, LBM_WALL_COMP_BUF_NT, &vec![nt; nn])?;
            if let Some(omega) = omega {
                walls.set(ex, f, ms, LBM_WALL_COMP_BUF_OMEGA, &vec![omega; nn])?;
                walls.set(ex, f, ms, LBM_WALL_COMP_BUF_SF, &vec![0.0; nn])?;
            }
        }
        // ==================== turbulence: end
        // ==================== wall band: begin (amr_pool.md 14.36, C-D46)
        // the cells inside the bodies beyond the band: masked apart from the walls
        let (ibits, icells) = self.interior_bits(&by_key, cap);
        ex.comp_mask_or(f, &ibits, &icells)?;
        if let Some((key, _)) = self.solid.iter().find(|(key, _)| !by_key.contains_key(key)) {
            return Err(SimError::Invalid(format!("[[geometry]]: patch {key} of level {lw} with cells without fluid has no slot")));
        }
        let solid = self.solid_marks(&by_key, cap);
        // ==================== wall band: end
        let mut first = vec![0u64; cap];
        for &x in table.node_slot.iter().filter(|&&x| x >= 0) {
            let x = x as usize;
            first[x / PATCH_CELLS] |= 1 << (x % PATCH_CELLS);
        }
        Ok(PoolWalls {
            columns: hold,
            walls,
            level: lw,
            slots: self.slots,
            gamma: self.gamma,
            node_slot: table.node_slot.clone(),
            volume: table.volume.clone(),
            ring: ct.ring_slot.iter().map(|&x| x as usize).collect(),
            node_cell: table.node_cell.clone(),
            ring_cell: ct.ring_cell.clone(),
            marks: WallMarks { solid, first },
            n_secondary: table.n_secondary,
            solid_cells: self.solid_cells,
            band_cells: self.band_cells,
            box_cells: self.n,
            fresh: Vec::new(),
        })
    }

    // ==================== wall forces: begin (amr_pool.md 14.34)
    /// Where table node `i` of the whole table meets its wall, at a wall distance of `wall_y`
    /// cells of ℓ_w.
    fn node_wall(&self, i: usize, wall_y: f64) -> NodeWall {
        let (centroid, vector) = self.node_walls[i];
        let dx = self.dx;
        NodeWall {
            centroid: [0, 1, 2].map(|a| self.corner[a] + centroid[a] * dx),
            area_vector: vector.map(|v| v * dx * dx),
            wall_y: wall_y * dx,
        }
    }
    // ==================== wall forces: end
}

// ==================== wall band: begin (amr_pool.md 14.36, C-D46)
/// The slots of the ℓ_w patches the tree of `ex` holds, by Morton key (none while the tree has
/// no level `lw`).
fn held_slots<E: TreeExec>(ex: &mut E, d: &Derived, lw: usize) -> Result<HashMap<u64, u64>, SimError> {
    if lw >= d.n_levels() {
        return Ok(HashMap::new());
    }
    let r = d.ranges[lw];
    let slots = ex.get_list(List::PatchSlots, r[0], r[1] - r[0])?;
    let nodes = ex.get_list(List::Patches, r[0], r[1] - r[0])?;
    // the keys of the patches with a slot alone (C-D53: no host copy of the tree)
    let held: Vec<usize> = (0..slots.len()).filter(|&k| slots[k] != u64::MAX).collect();
    let keys = tree::keys_of(ex, &held.iter().map(|&k| nodes[k]).collect::<Vec<_>>())?;
    Ok(held.iter().zip(keys).map(|(&k, key)| (key, slots[k])).collect())
}
// ==================== wall band: end

/// Every level-0 patch of `tbox` a leaf.
fn level0_forest(tbox: &TreeBox) -> Result<Forest, KernelError> {
    let mut leaves = Vec::new();
    for z in 0..tbox.n0[2] {
        for y in 0..tbox.n0[1] {
            for x in 0..tbox.n0[0] {
                leaves.push(tree::morton_encode([x, y, z]));
            }
        }
    }
    leaves.sort_unstable();
    Forest::from_leaves(*tbox, &[leaves], &[])
}

/// Refuses refinement of a level-0 patch that the open boundaries keep (C-D29): the boundary
/// patches, the patches of their tables (edges, bands of the layers) and the 26 neighbours of
/// those. `leaves0` are the level-0 leaves.
fn check_open(
    tbox: &TreeBox,
    leaves0: &[u64],
    faces: &[Face; FACES],
    absorbing: &[Layer],
    matched: &[Layer],
    lw: usize,
    buffer: u8,
) -> Result<(), SimError> {
    let periodic = tbox.periodic;
    if periodic.iter().all(|&p| p) {
        return Ok(());
    }
    let n = [0, 1, 2].map(|a| (tbox.n0[a] - if periodic[a] { 0 } else { 2 }) as usize * PATCH_N as usize);
    let bx = PaddedBox::new(n, periodic, false)?;
    let tables = OpenTables::build(&bx, faces, absorbing, matched)?;
    let t = PoolOpenTables::new(&tables, |p| Some(p as u64), bx.n_patches() as u64)?;
    let mut seeds: Vec<usize> = t.slots().iter().map(|&p| p as usize).collect();
    seeds.extend((0..bx.n_patches()).filter(|&p| !bx.in_box(p)));
    let leaves: HashSet<u64> = leaves0.iter().copied().collect();
    for p in seeds {
        let x = bx.position(p, 0);
        let c = [0, 1, 2].map(|a| (x[a] + if periodic[a] { 0 } else { PATCH_N }) / PATCH_N);
        for o in 0..27 {
            let mut q = [c[0] + o % 3 - 1, c[1] + (o / 3) % 3 - 1, c[2] + o / 9 - 1];
            let mut inside = true;
            for a in 0..3 {
                let e = i64::from(tbox.n0[a]);
                if periodic[a] {
                    q[a] = q[a].rem_euclid(e);
                } else if q[a] < 0 || q[a] >= e {
                    inside = false;
                }
            }
            if inside && !leaves.contains(&tree::morton_encode(q.map(|v| v as u32))) {
                let cells = [0, 1, 2].map(|a| (q[a] - if periodic[a] { 0 } else { 1 }) * PATCH_N);
                return Err(SimError::Unsupported(format!(
                    "[[geometry]] with refinement: the patches around the bodies down to level {lw} (amr.buffer_width = {buffer} on every level) take level-0 cells from {cells:?}, which the open faces and their layers keep at level 0 (amr_pool.md 14.23, C-D29); move the bodies away from the open faces or enlarge the domain"
                )));
            }
        }
    }
    Ok(())
}

/// Which masked cells hold what, one word per slot (bit `c` for cell `c`).
#[derive(Clone, Debug, Default)]
pub struct WallMarks {
    /// Cells without fluid.
    solid: Vec<u64>,
    /// Cells of first table nodes (cut cells and the fluid cells next to the walls).
    first: Vec<u64>,
}

/// What a cell of the pool is to the bodies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WallCell {
    /// A cell without fluid.
    Solid,
    /// The cell of a first table node: its fluid is the node's.
    First,
    /// Any other cell.
    None,
}

impl WallMarks {
    pub fn kind(&self, slot: usize, c: usize) -> WallCell {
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

/// The wall stages on the pool with the values the run reads around them: one device, the
/// reference of the device tests ([`WallPlan::attach`]).
#[allow(dead_code)]
pub struct PoolWalls<W> {
    walls: CompWalls<W>,
    level: usize,
    /// The format of the F slots of ℓ_w.
    slots: Storage,
    gamma: f64,
    /// `slot * 64 + cell` of every table node (`-1 - k` for node `k` of the secondary buffer).
    node_slot: Vec<i64>,
    volume: Vec<f64>,
    ring: Vec<usize>,
    /// `[n * 3]`, `[ring * 3]`: the cells of the table nodes and ring cells in the frame of the
    /// patch origins (the positions of the body force, force.md 2.4).
    node_cell: Vec<i32>,
    ring_cell: Vec<i32>,
    marks: WallMarks,
    n_secondary: usize,
    solid_cells: usize,
    band_cells: usize,
    box_cells: [usize; 3],
    /// The table nodes at the last [`PoolWalls::refresh_forced`].
    fresh: Vec<NodeValues>,
    /// The wall columns (`docs/spec/wall_column.md`).
    columns: Option<ColumnHold>,
}

#[allow(dead_code)]
impl<W> PoolWalls<W> {
    /// The hook of the pool's step.
    pub fn hook(&mut self) -> &mut CompWalls<W> {
        &mut self.walls
    }

    /// ℓ_w.
    pub fn level(&self) -> usize {
        self.level
    }

    /// `(table nodes, secondary nodes)`.
    pub fn nodes(&self) -> (usize, usize) {
        (self.node_slot.len(), self.n_secondary)
    }

    /// Lengths of the sections of a [`WallState`]: populations, A, E.
    pub fn state_lens(&self) -> [usize; 3] {
        let n = self.node_slot.len();
        [n * Q, n, n]
    }

    /// One line on the bodies for the log.
    pub fn describe(&self) -> String {
        format!(
            "{} compressible wall nodes ({} secondary) on level {}, {} ring cells, {} cells without fluid around the bodies (a band of {} cells in a box of {} x {} x {} cells of the level)",
            self.node_slot.len(),
            self.n_secondary,
            self.level,
            self.ring.len(),
            self.solid_cells,
            self.band_cells,
            self.box_cells[0],
            self.box_cells[1],
            self.box_cells[2]
        )
    }

    /// The start of a regrid, before `CompMultiStep::regrid_begin`.
    pub fn regrid_begin(&mut self, ms: &CompMultiStep) -> Result<(), KernelError> {
        self.walls.regrid_begin(ms)
    }

    /// Locks the wall patches and their neighbours, after the requests and before the decision.
    pub fn lock_band<E: TreeExec>(&self, ex: &mut E) -> Result<(), KernelError> {
        self.walls.lock_band(ex)
    }

    /// The end of a regrid, after `CompMultiStep::regrid_end`: the walls check that their
    /// patches stayed; the marks grow with the slots.
    pub fn regrid_end<E: CompWallExec<CompWall = W>>(
        &mut self,
        ex: &mut E,
        f: &mut E::CompStepFields,
        ms: &CompMultiStep,
    ) -> Result<(), KernelError> {
        self.walls.regrid_end(ex, f, ms)?;
        let cap = ex.capacity(PoolKind::Slots)? as usize;
        for v in [&mut self.marks.solid, &mut self.marks.first] {
            if v.len() < cap {
                v.resize(cap, 0);
            }
        }
        Ok(())
    }

    /// The populations (raw F slots, the bits of the level's format), A and E of the table
    /// nodes, in table order.
    pub fn state<E: CompWallExec<CompWall = W>>(
        &mut self,
        ex: &mut E,
        f: &mut E::CompStepFields,
        ms: &CompMultiStep,
    ) -> Result<WallState, KernelError> {
        Ok(WallState {
            f: self.walls.get(ex, f, ms, LBM_WALL_COMP_BUF_F)?,
            a: self.walls.get(ex, f, ms, LBM_WALL_COMP_BUF_A)?,
            e: self.walls.get_i64(ex, f, ms, LBM_WALL_COMP_BUF_E)?,
            nt: if ms.sa() { self.walls.get(ex, f, ms, LBM_WALL_COMP_BUF_NT)? } else { Vec::new() },
            sst: if ms.sst() {
                [self.walls.get(ex, f, ms, LBM_WALL_COMP_BUF_OMEGA)?, self.walls.get(ex, f, ms, LBM_WALL_COMP_BUF_SF)?]
            } else {
                Default::default()
            },
            columns: match &self.columns {
                Some(c) => {
                    let part = c.get(&mut self.walls, ex, f)?;
                    join_columns(c.len, &[part]).map_err(|e| KernelError::invalid(e.to_string()))?
                }
                None => ColumnState::default(),
            },
        })
    }

    /// Replaces the populations, A and E of the table nodes (lengths of
    /// [`PoolWalls::state_lens`]).
    pub fn set_state<E: CompWallExec<CompWall = W>>(
        &mut self,
        ex: &mut E,
        f: &mut E::CompStepFields,
        ms: &CompMultiStep,
        state: &WallState,
    ) -> Result<(), KernelError> {
        let want = self.state_lens();
        let have = [state.f.len(), state.a.len(), state.e.len()];
        if have != want {
            return Err(KernelError::invalid(format!(
                "PoolWalls::set_state: {have:?} values for the table nodes, {want:?} wanted"
            )));
        }
        self.walls.set(ex, f, ms, LBM_WALL_COMP_BUF_F, &state.f)?;
        self.walls.set(ex, f, ms, LBM_WALL_COMP_BUF_A, &state.a)?;
        self.walls.set_i64(ex, f, ms, LBM_WALL_COMP_BUF_E, &state.e)?;
        // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
        // nu~ of a state that holds it, in a run with the model (a state without it leaves the
        // nodes theirs)
        if ms.sa() && !state.nt.is_empty() {
            if state.nt.len() != want[1] {
                return Err(KernelError::invalid(format!(
                    "PoolWalls::set_state: {} values of nu~ for {} table nodes",
                    state.nt.len(),
                    want[1]
                )));
            }
            self.walls.set(ex, f, ms, LBM_WALL_COMP_BUF_NT, &state.nt)?;
        }
        // omega and S F2 of the k-omega SST model, as nu~ (turbulence.md 14.8)
        if ms.sst() && !state.sst[0].is_empty() {
            if state.sst.iter().any(|v| v.len() != want[1]) {
                return Err(KernelError::invalid(format!(
                    "PoolWalls::set_state: {} and {} values of omega and S F2 for {} table nodes",
                    state.sst[0].len(),
                    state.sst[1].len(),
                    want[1]
                )));
            }
            self.walls.set(ex, f, ms, LBM_WALL_COMP_BUF_OMEGA, &state.sst[0])?;
            self.walls.set(ex, f, ms, LBM_WALL_COMP_BUF_SF, &state.sst[1])?;
        }
        // ==================== turbulence: end
        self.columns.as_ref().map_or(Ok(()), |c| c.set(&mut self.walls, ex, f, &state.columns))
    }

    /// The stored values of the masked cells from the present state, as the macroscopic pass
    /// between steps gives those of the other cells (it skips the masked cells): the ring cells
    /// and the cells of first nodes into the M of `host` (the fields of the pool on the CPU, a
    /// copy of a GPU's), every table node into [`PoolWalls::fresh`]. `nodes` is
    /// [`PoolWalls::state`] of the same state, `force` the force step of that macroscopic pass
    /// of ℓ_w: `M` holds `u = kick(w)` at the cell centres, the energy pairs with `w`
    /// (`docs/spec/force.md` 2.3). The next step rewrites the M of the masked cells before it
    /// reads them (the MACRO stage after the macroscopic pass of ℓ_w).
    pub fn refresh_forced(&mut self, host: &mut CompStepFields, nodes: &WallState, force: &ForceStep) {
        let (gamma, slots) = (self.gamma, self.slots);
        let mut fresh = Vec::with_capacity(self.node_slot.len());
        for (i, &x) in self.node_slot.iter().enumerate() {
            let f: [f64; Q] = std::array::from_fn(|q| slot_value(slots, nodes.f[i * Q + q].to_bits()));
            let v = self.volume[i];
            let at = CellFrame::centre(&self.node_cell[3 * i..3 * i + 3], force.cell);
            let m = node_macros_at(&f, nodes.e[i], nodes.a[i], v, gamma, force, at);
            if x >= 0 {
                write_m(host, x as usize, &m);
            }
            let velocity = TimeVelocity::new(force).at(at, [m[1], m[2], m[3]]);
            fresh.push(NodeValues { volume: v, m, e: nodes.e[i], velocity });
        }
        for (r, &x) in self.ring.iter().enumerate() {
            let (s, c) = (x / PATCH_CELLS, x % PATCH_CELLS);
            // ℓ_w at parity 0 between level-0 steps
            let f: [f64; Q] = std::array::from_fn(|q| slot_value(slots, host.f[0][(s * Q + q) * PATCH_CELLS + c]));
            let at = CellFrame::centre(&self.ring_cell[3 * r..3 * r + 3], force.cell);
            let m = node_macros_at(&f, host.comp.e[x], host.comp.a[x], 1.0, gamma, force, at);
            write_m(host, x, &m);
        }
        self.fresh = fresh;
    }

    /// The table nodes at the last [`PoolWalls::refresh_forced`].
    pub fn fresh(&self) -> &[NodeValues] {
        &self.fresh
    }

    /// Which cells are solid and which hold first nodes.
    pub fn marks(&self) -> WallMarks {
        self.marks.clone()
    }

    /// `sum V E N_ℓw` of the table nodes at the last [`PoolWalls::refresh_forced`] (`amr_pool.md`
    /// 14.21 "합계"), `finest` the finest level of the run; `None` while a node has none.
    pub fn energy_units(&self, finest: usize) -> Option<i128> {
        let n_l = 1i128 << (3 * (finest - self.level));
        let mut sum = 0i128;
        for node in &self.fresh {
            if node.e == ENERGY_NONE {
                return None;
            }
            sum += i128::from(node.e) * n_l;
        }
        Some(sum)
    }
}

/// The value of an F slot of format `slots` (`cell::decode` of one slot).
fn slot_value(slots: Storage, bits: u64) -> f64 {
    match slots {
        Storage::Fp64 => f64::from_bits(bits),
        Storage::Fx64 { frac } => cell::to_f64(bits as i64, frac),
    }
}

fn write_m(host: &mut CompStepFields, x: usize, m: &[f64; COMP_M]) {
    let (s, c) = (x / PATCH_CELLS, x % PATCH_CELLS);
    for (k, v) in m.iter().enumerate() {
        host.comp.m[(s * M_ROWS + k) * PATCH_CELLS + c] = *v;
    }
}

/// The table nodes' share of a sample (`CompPoolRun::sample`): the mass and momentum terms of
/// every node (level-0 cell volumes, the node's fluid volume), the sum of their stored
/// energies (`V E` times `N_ℓw`), and the extremes.
pub struct NodeSums {
    /// Each node's mass and momentum terms in table order, for the run's compensated sums.
    pub terms: Vec<(f64, [f64; 3])>,
    pub energy: i128,
    pub theta_min: f64,
    pub theta_max: f64,
    pub mach_max: f64,
    pub without_energy: u64,
    pub finite: bool,
}

/// The sums of [`NodeSums`] over `nodes`.
pub fn node_sums(nodes: &[NodeValues], level: usize, finest: usize, gamma: f64) -> NodeSums {
    let vol = (-3.0 * level as f64).exp2();
    let n_l = 1i128 << (3 * (finest - level));
    let mut s = NodeSums {
        terms: Vec::with_capacity(nodes.len()),
        energy: 0,
        theta_min: f64::INFINITY,
        theta_max: f64::NEG_INFINITY,
        mach_max: 0.0,
        without_energy: 0,
        finite: true,
    };
    for node in nodes {
        let (m, v) = (&node.m, node.volume);
        // the velocity at the time of the step (docs/spec/force.md 3.1)
        let (drho, u, theta) = (m[0], node.velocity, m[comp::COMP_M_THETA]);
        let rho = 1.0 + drho;
        if !(rho > 0.0 && theta > 0.0 && rho.is_finite() && theta.is_finite()) || u.iter().any(|x| !x.is_finite()) {
            s.finite = false;
            continue;
        }
        let w = vol * v;
        s.terms.push((w * drho, [0, 1, 2].map(|a| w * rho * u[a])));
        s.theta_min = s.theta_min.min(theta);
        s.theta_max = s.theta_max.max(theta);
        let speed = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        s.mach_max = s.mach_max.max(speed / (gamma * theta / 3.0).sqrt());
        if node.e == ENERGY_NONE {
            s.without_energy += 1;
        } else {
            s.energy += i128::from(node.e) * n_l;
        }
    }
    s
}

// ==================== compressible walls on devices: begin (wall_kernel.md 8.11, amr_pool.md 14.29)
//
// The bodies of a run on several devices. Every device steps its part of the wall table
// (`CompWallSim::kernel_table_split`: the table nodes and ring cells of the patches it owns,
// and again those of other devices that its own read within a step) with `CompWallDevice`;
// after every step of ℓ_w the owners send F, A and E of what the others hold again. The parts
// follow the placement, so the walls are made anew after every regrid or recut:
//
// 1. every device: `DeviceWalls::state_own`, joined in table order by `join_state`;
// 2. the walls dropped; every device `WallPlan::lock_region` (the same nodes everywhere, so
//    every device decides alike), the regrid and the recut;
// 3. the wall masks cleared and the masks of the open boundaries laid again (the pool);
// 4. every device `WallPlan::piece`, then `wall_parts` over all pieces, then every device
//    `WallPlan::attach_device` and `DeviceWalls::set_state` with the joined state.
//
// The table order is the one of one device (`WallPlan::attach`), so checkpoints, samples and
// the sums of the table nodes do not depend on the devices.

use lbm_pool::comp_devices::{CompDeviceHook, HookExchange, HookPoint};
use lbm_pool::comp_wall::{CompWallDevice, CompWallPartExec, WallPart, WallRows, WallTiers};
use lbm_pool::tree::Derived;
use lbm_wall::sim::comp::{TablePart, wall_exchange};

/// A device's part of the wall table, cut from its tree before the walls are made
/// ([`WallPlan::piece`]).
pub struct WallPiece {
    device: u32,
    n_devices: u32,
    /// The level structure the part was cut from.
    derived: Derived,
    /// The slots of the ℓ_w patches the device holds, by Morton key.
    by_key: HashMap<u64, u64>,
    part: TablePart,
    /// Table nodes of the whole table.
    nodes: usize,
    /// The wall columns of the device.
    columns: Option<ColumnPiece>,
    /// The wall-clock seconds the columns took of the cutting of the piece.
    columns_seconds: f64,
}

impl WallPiece {
    /// The wall-clock seconds the wall columns took of the cutting of the piece (for the log).
    pub fn columns_seconds(&self) -> f64 {
        self.columns_seconds
    }

    /// The columns the device solves, those it holds rows of, those of the whole walls, its cells
    /// that get populations from them and its copies that get only what the columns give (`None`
    /// without wall columns; for the log).
    pub fn column_counts(&self) -> Option<[usize; 5]> {
        self.columns.as_ref().map(|c| {
            // (a column of ring 3 is only read: `ColumnSplit::sites_away`)
            let solved = c.part.table.ring.iter().filter(|&&r| r <= 2).count();
            [solved, c.sites.len(), c.whole[1], c.part.with_f, c.part.copies]
        })
    }

    /// The tiers of the part (own, to C3, to C1).
    pub fn tiers(&self) -> WallTiers {
        let p = &self.part;
        WallTiers { n_own: p.n_own, n_col: p.n_col, ring_own: p.ring_own, ring_col: p.ring_col }
    }
}

impl WallPlan {
    // ==================== own set of a level: begin (amr_pool.md 14.64, C-D96)
    /// ℓ_w and the Morton keys of the region's patches on it, increasing: the patches that are
    /// computed where their wall nodes are (the own set of the placement, C-D96).
    pub fn region_keys(&self) -> (usize, Vec<u64>) {
        let lw = self.level;
        let mut keys: Vec<u64> = self.region.iter().map(|c| PatchKey::new(lw as u8, c[0], c[1], c[2]).morton()).collect();
        keys.sort_unstable();
        keys.dedup();
        (lw, keys)
    }
    // ==================== own set of a level: end

    /// The ℓ_w patch (Morton key) and the cell in it of box cell `c`, `None` outside the domain
    /// (the cells of [`WallPlan::attach`]).
    fn box_cell(&self, c: [i64; 3]) -> Option<(u64, usize)> {
        let mut t = [0u32; 3];
        let mut at = 0usize;
        for a in 0..3 {
            let mut x = self.lo[a] + c[a];
            if self.periodic[a] {
                x = x.rem_euclid(self.cells[a]);
            } else if x < 0 || x >= self.cells[a] {
                return None;
            }
            let xt = x + self.pad[a];
            t[a] = (xt / PATCH_N) as u32;
            at |= ((xt % PATCH_N) as usize) << (2 * a);
        }
        Some((PatchKey::new(self.level as u8, t[0], t[1], t[2]).morton(), at))
    }

    /// The part of the wall table that the device of `ex` steps (`wall_kernel.md` 8.11): its
    /// own table nodes and ring cells (the cells of ℓ_w patches it owns) and those of other
    /// devices its own read within a step, on the slots of the ℓ_w patches it holds. Refuses a
    /// part that reads a cell the device does not hold, and an open recut.
    pub fn piece<E: TreeExec>(&self, ex: &mut E, ms: &CompMultiStep) -> Result<WallPiece, SimError> {
        let lw = self.level;
        let d = ms.derived().clone();
        if lw >= d.n_levels() {
            return Err(SimError::Invalid(format!(
                "[[geometry]]: the pool has {} levels, the walls are on level {lw}",
                d.n_levels()
            )));
        }
        let pl = ex.placement().clone();
        if pl.old.is_some() {
            return Err(SimError::Invalid("[[geometry]]: the walls of a device are cut while a recut is open".into()));
        }
        let me = pl.device;
        let by_key = held_slots(ex, &d, lw)?;
        let slot = |c: [i64; 3]| {
            let (key, at) = self.box_cell(c)?;
            by_key.get(&key).map(|&s| (s as usize * PATCH_CELLS + at) as i64)
        };
        let own = |c: [i64; 3]| self.box_cell(c).is_some_and(|(key, _)| pl.cuts.owner(lw, key) == me);
        let mut part = self
            .whole
            .split(slot, own)
            .map_err(|e| SimError::Unsupported(format!("[[geometry]] (compressible, level {lw}, device {me}): {e}")))?;
        let cap = ex.capacity(PoolKind::Slots)? as usize;
        if part.comp.mask.len() > cap {
            return Err(SimError::Invalid(format!(
                "[[geometry]]: the wall mask of device {me} has {} slots, the pool {cap}",
                part.comp.mask.len()
            )));
        }
        part.table.n_patches = cap;
        part.comp.mask.resize(cap, 0);
        let clock = Instant::now();
        let columns = self.column_part(&by_key, &part, |key| pl.cuts.owner(lw, key) == me)?;
        Ok(WallPiece {
            columns_seconds: clock.elapsed().as_secs_f64(),
            columns,
            device: me,
            n_devices: pl.cuts.n_devices().max(1),
            derived: d,
            by_key,
            part,
            nodes: self.whole.len(),
        })
    }

    /// Sets [`tree::LOCK_BAND`] on the ℓ_w patches of the region (every device's wall patches
    /// and their neighbours), found by key: the same nodes on every device, so every device
    /// makes the same decision (several devices; one device locks with
    /// [`PoolWalls::lock_band`] or this). After the requests, before the decision; `d` is the
    /// last derive of the tree. Refuses a region patch that is no real patch of ℓ_w.
    pub fn lock_region<E: TreeExec>(&self, ex: &mut E, d: &Derived) -> Result<(), KernelError> {
        let lw = self.level;
        let keys: HashSet<u64> = self.region.iter().map(|c| PatchKey::new(lw as u8, c[0], c[1], c[2]).morton()).collect();
        // the real patches of ℓ_w by key (C-D53: no host copy of the tree)
        let mut found: Vec<u64> = Vec::with_capacity(keys.len());
        if let Some(r) = d.ranges.get(lw) {
            let real = ex.get_list(List::Patches, r[0], r[1] - r[0])?;
            let real_keys = tree::keys_of(ex, &real)?;
            found.extend(real.iter().zip(&real_keys).filter(|&(_, key)| keys.contains(key)).map(|(&node, _)| node));
        }
        if found.len() != keys.len() {
            return Err(KernelError::invalid(format!(
                "WallPlan::lock_region: {} of the {} patches around the bodies are real patches of level {lw} (C-D24)",
                found.len(),
                keys.len()
            )));
        }
        tree::lock_nodes(ex, &found, tree::LOCK_BAND)
    }

    // ==================== kept walls: begin (amr_pool.md 14.44, C-D72)
    /// What the part of the device of `ex` is split from ([`WallPlan::piece`]): for every patch
    /// of the region, in its order, the slot the device holds it in (`u64::MAX` if none) and
    /// its owner by the device's placement. Every cell a part touches lies in a patch of the
    /// region, so two trees with the same values on a device give it the same part. `d` is
    /// the last derive of the tree.
    pub fn split_inputs<E: TreeExec>(&self, ex: &mut E, d: &Derived) -> Result<Vec<(u64, u32)>, SimError> {
        let lw = self.level;
        let pl = ex.placement().clone();
        let by_key = held_slots(ex, d, lw)?;
        Ok(self
            .region
            .iter()
            .map(|c| {
                let key = PatchKey::new(lw as u8, c[0], c[1], c[2]).morton();
                (by_key.get(&key).copied().unwrap_or(u64::MAX), pl.cuts.owner(lw, key))
            })
            .collect())
    }
    // ==================== kept walls: end

    /// The wall stages of the device of `ex` on level ℓ_w of `ms` (its fields `f`): `piece`
    /// from [`WallPlan::piece`] on the same tree, `part` its entry of [`wall_parts`]. Every table
    /// node of the part starts at the free stream, as in [`WallPlan::attach`];
    /// [`DeviceWalls::set_state`] gives them a state.
    pub fn attach_device<E: CompWallPartExec>(
        &self,
        ex: &mut E,
        f: &mut E::CompStepFields,
        ms: &CompMultiStep,
        piece: &WallPiece,
        part: WallPart,
    ) -> Result<DeviceWalls<E::CompWall>, SimError> {
        let lw = self.level;
        if ms.derived() != &piece.derived {
            return Err(SimError::Invalid("[[geometry]]: the pool changed after WallPlan::piece".into()));
        }
        if ex.placement().device != piece.device {
            return Err(SimError::Invalid(format!(
                "[[geometry]]: the piece of device {} on device {}",
                piece.device,
                ex.placement().device
            )));
        }
        if part.tiers != piece.tiers() {
            return Err(SimError::Invalid(format!(
                "[[geometry]]: the wall exchange of another part on device {}",
                piece.device
            )));
        }
        let p = &piece.part;
        let ffi = ffi_table(&p.table);
        let cffi = ffi_comp_table(&p.table, &p.comp);
        // SAFETY: both tables borrow the arrays of `p`, alive during the call; the wall level
        // copies them.
        let hold = piece.columns.as_ref().map(|c| ColumnHold::new(c, &part.columns_own));
        let mut walls = unsafe { CompWallDevice::new(ex, f, ms, lw, &ffi, &cffi, &p.comp.mask, p.table.law.kappa, p.table.law.b, part) }?;
        let nn = p.table.len();
        let mut bits = [0u64; Q];
        cell::encode(self.slots, &self.df, &mut bits)?;
        let fv: Vec<f64> = (0..nn).flat_map(|_| bits.iter().map(|&b| f64::from_bits(b))).collect();
        let w = walls.walls();
        if let Some(c) = &piece.columns {
            w.set_columns(ex, ms, &c.part)?;
        }
        w.set(ex, f, ms, LBM_WALL_COMP_BUF_F, &fv)?;
        w.set(ex, f, ms, LBM_WALL_COMP_BUF_A, &vec![self.a_inf; nn])?;
        w.set_i64(ex, f, ms, LBM_WALL_COMP_BUF_E, &vec![ENERGY_NONE; nn])?;
        // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
        // nu~ of every table node at the free stream of the model (the secondary nodes hold
        // none yet; the first nodes' cells hold it already at a start)
        if ms.sa() {
            let (nt, omega) = model_stream(ms.params(lw));
            w.set(ex, f, ms, LBM_WALL_COMP_BUF_NT, &vec![nt; nn])?;
            if let Some(omega) = omega {
                w.set(ex, f, ms, LBM_WALL_COMP_BUF_OMEGA, &vec![omega; nn])?;
                w.set(ex, f, ms, LBM_WALL_COMP_BUF_SF, &vec![0.0; nn])?;
            }
        }
        // ==================== turbulence: end
        // the marks of the cells the device holds
        let cap = ex.capacity(PoolKind::Slots)? as usize;
        // ==================== wall band: begin (amr_pool.md 14.36, C-D46)
        // the cells inside the bodies beyond the band: masked apart from the walls (again after
        // a regrid cleared the masks)
        let (ibits, icells) = self.interior_bits(&piece.by_key, cap);
        ex.comp_mask_or(f, &ibits, &icells)?;
        let solid = self.solid_marks(&piece.by_key, cap);
        // ==================== wall band: end
        let mut first = vec![0u64; cap];
        for &x in p.table.node_slot.iter().filter(|&&x| x >= 0) {
            let x = x as usize;
            first[x / PATCH_CELLS] |= 1 << (x % PATCH_CELLS);
        }
        // ==================== pieces of the patch list: begin (amr_pool.md 14.39, C-D53)
        let n_own = piece.tiers().n_own;
        let mut masked: HashMap<usize, (Vec<u32>, Vec<u32>)> = HashMap::new();
        for (i, &x) in p.table.node_slot[..n_own].iter().enumerate() {
            if x >= 0 {
                masked.entry(x as usize / PATCH_CELLS).or_default().0.push(i as u32);
            }
        }
        for (r, &x) in p.comp.ring_slot[..p.ring_own].iter().enumerate() {
            masked.entry(x as usize / PATCH_CELLS).or_default().1.push(r as u32);
        }
        // ==================== pieces of the patch list: end
        Ok(DeviceWalls {
            walls,
            columns: hold,
            column_counts: piece.column_counts(),
            masked,
            level: lw,
            device: piece.device,
            slots: self.slots,
            gamma: self.gamma,
            node_global: p.node_global.clone(),
            node_slot: p.table.node_slot.clone(),
            volume: p.table.volume.clone(),
            tiers: piece.tiers(),
            ring_own: p.comp.ring_slot[..p.ring_own].iter().map(|&x| x as usize).collect(),
            node_cell: p.table.node_cell.clone(),
            ring_cell: p.comp.ring_cell[..3 * p.ring_own].to_vec(),
            n_ring: p.ring_global.len(),
            marks: WallMarks { solid, first },
            nodes: piece.nodes,
            solid_cells: self.solid_cells,
            band_cells: self.band_cells,
            box_cells: self.n,
            fresh: Vec::new(),
            // ==================== wall forces: begin (amr_pool.md 14.34)
            node_walls: (0..piece.tiers().n_own)
                .map(|i| self.node_wall(p.node_global[i] as usize, p.table.wall_y[i]))
                .collect(),
            // ==================== wall forces: end
        })
    }
}

/// The wall exchange of the pieces of all devices (`pieces[d]` of device `d`): each device's
/// [`WallPart`]. Refuses pieces of other placements or level structures, a table node or ring
/// cell owned by several devices or none.
pub fn wall_parts(pieces: &[&WallPiece]) -> Result<Vec<WallPart>, SimError> {
    let n = pieces.len();
    let Some(p0) = pieces.first() else {
        return Err(SimError::Invalid("[[geometry]]: no devices for the walls".into()));
    };
    for (d, p) in pieces.iter().enumerate() {
        if p.device as usize != d || p.n_devices as usize != n {
            return Err(SimError::Invalid(format!(
                "[[geometry]]: piece {d} of {n} is device {} of {}",
                p.device, p.n_devices
            )));
        }
        if p.derived != p0.derived || p.nodes != p0.nodes {
            return Err(SimError::Invalid(format!("[[geometry]]: the piece of device {d} is of another pool")));
        }
    }
    // the exchange reads the numbering and the tiers only
    let light: Vec<TablePart> = pieces
        .iter()
        .map(|p| TablePart {
            node_global: p.part.node_global.clone(),
            ring_global: p.part.ring_global.clone(),
            n_own: p.part.n_own,
            n_col: p.part.n_col,
            ring_own: p.part.ring_own,
            ring_col: p.part.ring_col,
            ..TablePart::default()
        })
        .collect();
    let links = wall_exchange(&light).map_err(|e| SimError::Invalid(format!("[[geometry]] on {n} devices: {e}")))?;
    let owned: usize = pieces.iter().map(|p| p.part.n_own).sum();
    if owned != p0.nodes {
        return Err(SimError::Invalid(format!(
            "[[geometry]] on {n} devices: the devices own {owned} of the {} table nodes",
            p0.nodes
        )));
    }
    let mut parts: Vec<WallPart> = pieces
        .iter()
        .map(|p| {
            let me = p.device;
            WallPart {
                tiers: p.tiers(),
                send: links
                    .iter()
                    .filter(|l| l.from == me)
                    .map(|l| WallRows { peer: l.to, nodes: l.nodes, rows: l.send.clone() })
                    .collect(),
                recv: links
                    .iter()
                    .filter(|l| l.to == me)
                    .map(|l| WallRows { peer: l.from, nodes: l.nodes, rows: l.recv.clone() })
                    .collect(),
                ..WallPart::default()
            }
        })
        .collect();
    // ==================== wall columns: begin (docs/spec/wall_column.md)
    let columns: Vec<&ColumnPiece> = pieces.iter().filter_map(|p| p.columns.as_ref()).collect();
    if columns.len() == n {
        column_exchange(&columns, &mut parts)?;
    }
    // ==================== wall columns: end
    Ok(parts)
}

/// The state of the whole table in table order from the table nodes of every device
/// ([`DeviceWalls::state_own`]): each node from its owner. `nodes` is
/// [`DeviceWalls::nodes`]. Refuses a node given twice or not at all.
pub fn join_state(nodes: usize, parts: &[(Vec<u32>, WallState)]) -> Result<WallState, SimError> {
    // nu~ of the Spalart-Allmaras model when the parts hold it (turbulence.md 9.8)
    let sa = parts.iter().any(|(_, s)| !s.nt.is_empty());
    // and omega and S F2 of the k-omega SST model (turbulence.md 14.8)
    let sst = parts.iter().any(|(_, s)| !s.sst[0].is_empty());
    let mut out = WallState {
        f: vec![0.0; nodes * Q],
        a: vec![0.0; nodes],
        e: vec![0; nodes],
        nt: vec![0.0; if sa { nodes } else { 0 }],
        sst: std::array::from_fn(|_| vec![0.0; if sst { nodes } else { 0 }]),
        columns: ColumnState::default(),
    };
    let mut seen = vec![false; nodes];
    for (ids, s) in parts {
        let model = (sa && s.nt.len() != ids.len()) || (sst && s.sst.iter().any(|v| v.len() != ids.len()));
        if s.f.len() != ids.len() * Q || s.a.len() != ids.len() || s.e.len() != ids.len() || model {
            return Err(SimError::Invalid(format!(
                "join_state: {} table nodes with {} populations, {} A and {} E",
                ids.len(),
                s.f.len(),
                s.a.len(),
                s.e.len()
            )));
        }
        for (k, &g) in ids.iter().enumerate() {
            let g = g as usize;
            if g >= nodes || std::mem::replace(&mut seen[g], true) {
                return Err(SimError::Invalid(format!("join_state: table node {g} twice or past the {nodes} nodes")));
            }
            out.f[g * Q..(g + 1) * Q].copy_from_slice(&s.f[k * Q..(k + 1) * Q]);
            out.a[g] = s.a[k];
            out.e[g] = s.e[k];
            if sa {
                out.nt[g] = s.nt[k];
            }
            if sst {
                out.sst[0][g] = s.sst[0][k];
                out.sst[1][g] = s.sst[1][k];
            }
        }
    }
    if let Some(g) = seen.iter().position(|&s| !s) {
        return Err(SimError::Invalid(format!("join_state: no device gave table node {g}")));
    }
    Ok(out)
}

/// The table nodes at the last [`DeviceWalls::refresh_forced`] of every device, in table order
/// (as [`PoolWalls::fresh`] of one device).
pub(crate) fn join_fresh(nodes: usize, parts: &[&[(u32, NodeValues)]]) -> Result<Vec<NodeValues>, SimError> {
    let mut out: Vec<Option<NodeValues>> = vec![None; nodes];
    for part in parts {
        for &(g, v) in part.iter() {
            let g = g as usize;
            if g >= nodes || out[g].replace(v).is_some() {
                return Err(SimError::Invalid(format!("join_fresh: table node {g} twice or past the {nodes} nodes")));
            }
        }
    }
    out.into_iter()
        .enumerate()
        .map(|(g, v)| v.ok_or_else(|| SimError::Invalid(format!("join_fresh: no device gave table node {g}"))))
        .collect()
}

/// The wall stages of one device of several with the values the run reads around them (the
/// table nodes and ring cells the device owns); [`PoolWalls`] of one device.
pub struct DeviceWalls<W> {
    walls: CompWallDevice<W>,
    /// The wall columns (`docs/spec/wall_column.md`).
    columns: Option<ColumnHold>,
    /// [`WallPiece::column_counts`] of the piece the walls were made from.
    column_counts: Option<[usize; 5]>,
    level: usize,
    device: u32,
    /// The format of the F slots of ℓ_w.
    slots: Storage,
    gamma: f64,
    /// Table node of the whole table of each table node of the part (the own ones first).
    node_global: Vec<u32>,
    /// `slot * 64 + cell` of every table node of the part (`-1 - k` for node `k` of the
    /// secondary buffer).
    node_slot: Vec<i64>,
    volume: Vec<f64>,
    tiers: WallTiers,
    /// `slot * 64 + cell` of the ring cells the device owns.
    ring_own: Vec<usize>,
    /// `[n * 3]` for the table nodes of the part, `[ring_own * 3]`: the cells in the frame of
    /// the patch origins (the positions of the body force, force.md 2.4).
    node_cell: Vec<i32>,
    ring_cell: Vec<i32>,
    /// Ring cells of the part.
    n_ring: usize,
    marks: WallMarks,
    /// Table nodes of the whole table.
    nodes: usize,
    solid_cells: usize,
    band_cells: usize,
    box_cells: [usize; 3],
    /// The own table nodes at the last [`DeviceWalls::refresh_nodes`], with their numbers.
    fresh: Vec<(u32, NodeValues)>,
    // ==================== pieces of the patch list: begin (amr_pool.md 14.39, C-D53)
    /// The cells the macroscopic pass skips, by slot: the own table nodes whose cells are
    /// first nodes of the slot, and the own ring cells of the slot (indices into `ring_own`).
    masked: HashMap<usize, (Vec<u32>, Vec<u32>)>,
    // ==================== pieces of the patch list: end
    // ==================== wall forces: begin (amr_pool.md 14.34)
    /// Where each own table node meets its wall.
    node_walls: Vec<NodeWall>,
    // ==================== wall forces: end
}

impl<W> DeviceWalls<W> {
    /// ℓ_w.
    pub fn level(&self) -> usize {
        self.level
    }

    // ==================== kept walls: begin (amr_pool.md 14.44, C-D72)
    /// The start of a regrid that may keep the part (C-D72), before the pool's regrid begins.
    pub fn regrid_begin(&mut self, ms: &CompMultiStep) -> Result<(), KernelError> {
        self.walls.regrid_begin(ms)
    }

    /// The end of a regrid that kept the part (C-D72): the checks of
    /// [`CompWallDevice::regrid_end`]; the marks grow with the slots.
    pub fn regrid_end<E: CompWallPartExec<CompWall = W>>(
        &mut self,
        ex: &mut E,
        f: &mut E::CompStepFields,
        ms: &CompMultiStep,
    ) -> Result<(), KernelError> {
        self.walls.regrid_end(ex, f, ms)?;
        let cap = ex.capacity(PoolKind::Slots)? as usize;
        for v in [&mut self.marks.solid, &mut self.marks.first] {
            if v.len() < cap {
                v.resize(cap, 0);
            }
        }
        Ok(())
    }
    // ==================== kept walls: end

    /// Table nodes of the whole table.
    pub fn nodes(&self) -> usize {
        self.nodes
    }

    /// Lengths of the sections of the whole table's [`WallState`]: populations, A, E.
    pub fn state_lens(&self) -> [usize; 3] {
        [self.nodes * Q, self.nodes, self.nodes]
    }

    /// The seconds the wall stages of the device took since the last call: the kernels of the wall
    /// columns, the other stages ([`CompWalls::take_seconds`]).
    pub fn take_stage_seconds(&mut self) -> [f64; 2] {
        self.walls.walls().take_seconds()
    }

    /// One line on the device's part for the log.
    pub fn describe(&self) -> String {
        let t = &self.tiers;
        let n = self.node_global.len();
        let secondary = self.node_slot[..t.n_own].iter().filter(|&&x| x < 0).count();
        let line = format!(
            "device {}: {} of the {} compressible wall nodes on level {} ({} secondary) and {} ring cells, again for other devices {} nodes ({} to C3) and {} ring cells; {} cells without fluid around the bodies (a band of {} cells in a box of {} x {} x {} cells of the level)",
            self.device,
            t.n_own,
            self.nodes,
            self.level,
            secondary,
            t.ring_own,
            n - t.n_own,
            t.n_col - t.n_own,
            self.n_ring - t.ring_own,
            self.solid_cells,
            self.band_cells,
            self.box_cells[0],
            self.box_cells[1],
            self.box_cells[2]
        );
        match self.describe_columns() {
            Some(c) => format!("{line}; {c}"),
            None => line,
        }
    }

    /// What the device does of the wall columns, for the log (`None` without columns): a device
    /// solves every column that reaches one of its cells, copies too (`ColumnMesh::split`).
    pub fn describe_columns(&self) -> Option<String> {
        self.column_counts.map(|[solved, held, all, with_f, copies]| {
            format!(
                "it solves {solved} of the {all} wall columns and reads the rows of {} more, {with_f} of its cells get populations from \
                 them and {copies} copies what the columns give",
                held - solved
            )
        })
    }

    /// The populations (raw F slots), A and E of the table nodes the device owns, with their
    /// numbers in the whole table ([`join_state`] joins those of all devices).
    pub fn state_own<E: CompWallPartExec<CompWall = W>>(
        &mut self,
        ex: &mut E,
        f: &mut E::CompStepFields,
        ms: &CompMultiStep,
    ) -> Result<(Vec<u32>, WallState), KernelError> {
        let n = self.tiers.n_own;
        let w = self.walls.walls();
        let mut fv = w.get(ex, f, ms, LBM_WALL_COMP_BUF_F)?;
        let mut av = w.get(ex, f, ms, LBM_WALL_COMP_BUF_A)?;
        let mut ev = w.get_i64(ex, f, ms, LBM_WALL_COMP_BUF_E)?;
        fv.truncate(n * Q);
        av.truncate(n);
        ev.truncate(n);
        // nu~ of the Spalart-Allmaras model, in a run with it (turbulence.md 9.8)
        let mut nt = if ms.sa() { w.get(ex, f, ms, LBM_WALL_COMP_BUF_NT)? } else { Vec::new() };
        nt.truncate(n);
        // omega and S F2 of the k-omega SST model (turbulence.md 14.8)
        let mut sst: [Vec<f64>; 2] = if ms.sst() {
            [w.get(ex, f, ms, LBM_WALL_COMP_BUF_OMEGA)?, w.get(ex, f, ms, LBM_WALL_COMP_BUF_SF)?]
        } else {
            Default::default()
        };
        sst.iter_mut().for_each(|v| v.truncate(n));
        let state = WallState {
            f: fv,
            a: av,
            e: ev,
            nt,
            sst,
            columns: ColumnState::default(),
        };
        Ok((self.node_global[..n].to_vec(), state))
    }

    // ==================== wall columns: begin (docs/spec/wall_column.md)
    /// The rows of the wall columns whose state the device gives, with the columns of the whole
    /// walls, and the numbers of the whole state ([`join_columns`]); `None` without columns.
    #[allow(clippy::type_complexity)]
    pub fn columns_own<E: CompWallPartExec<CompWall = W>>(
        &mut self,
        ex: &mut E,
        f: &mut E::CompStepFields,
    ) -> Result<Option<(usize, (Vec<u32>, ColumnState))>, KernelError> {
        let Some(c) = &self.columns else {
            return Ok(None);
        };
        Ok(Some((c.len, c.get(self.walls.walls(), ex, f)?)))
    }
    // ==================== wall columns: end

    // ==================== wall forces: begin (amr_pool.md 14.34)
    /// The wall values of the table nodes the device owns after the last step of ℓ_w, with
    /// their numbers in the whole table and where they meet their walls.
    pub fn walls_own<E: CompWallPartExec<CompWall = W>>(
        &mut self,
        ex: &mut E,
        f: &mut E::CompStepFields,
        ms: &CompMultiStep,
    ) -> Result<Vec<(u32, NodeWall, NodeWallValues)>, KernelError> {
        let n = self.tiers.n_own;
        let w = self.walls.walls();
        let exchange = w.get(ex, f, ms, LBM_WALL_COMP_BUF_EXCHANGE)?;
        let tau_w = w.get(ex, f, ms, LBM_WALL_COMP_BUF_TAU_W)?;
        let t_dir = w.get(ex, f, ms, LBM_WALL_COMP_BUF_T_DIR)?;
        let u_tau = w.get(ex, f, ms, LBM_WALL_COMP_BUF_U_TAU)?;
        let nu_w = w.get(ex, f, ms, LBM_WALL_COMP_BUF_NU_W)?;
        let theta_w = w.get(ex, f, ms, LBM_WALL_COMP_BUF_THETA_W)?;
        let m = w.get(ex, f, ms, LBM_WALL_COMP_BUF_M)?;
        let want = |v: &[f64], k: usize, what: &str| -> Result<(), KernelError> {
            if v.len() < n * k {
                return Err(KernelError::invalid(format!("DeviceWalls::walls_own: {} values of {what} for {n} nodes", v.len())));
            }
            Ok(())
        };
        want(&exchange, 3, "the exchanged momentum")?;
        want(&tau_w, 1, "tau_w")?;
        want(&t_dir, 3, "the wall direction")?;
        want(&u_tau, 1, "u_tau")?;
        want(&nu_w, 1, "nu_w")?;
        want(&theta_w, 1, "theta_w")?;
        want(&m, COMP_M, "M")?;
        Ok((0..n)
            .map(|i| {
                let v = NodeWallValues {
                    exchange: [exchange[3 * i], exchange[3 * i + 1], exchange[3 * i + 2]],
                    tau_w: tau_w[i],
                    t_dir: [t_dir[3 * i], t_dir[3 * i + 1], t_dir[3 * i + 2]],
                    u_tau: u_tau[i],
                    nu_w: nu_w[i],
                    theta_w: theta_w[i],
                    rho: 1.0 + m[COMP_M * i],
                    theta: m[COMP_M * i + comp::COMP_M_THETA],
                };
                (self.node_global[i], self.node_walls[i], v)
            })
            .collect())
    }
    // ==================== wall forces: end

    /// Gives every table node of the part (its own and those it holds again) its values from
    /// `state`, the whole table's (lengths of [`DeviceWalls::state_lens`]).
    pub fn set_state<E: CompWallPartExec<CompWall = W>>(
        &mut self,
        ex: &mut E,
        f: &mut E::CompStepFields,
        ms: &CompMultiStep,
        state: &WallState,
    ) -> Result<(), KernelError> {
        let want = self.state_lens();
        let have = [state.f.len(), state.a.len(), state.e.len()];
        if have != want {
            return Err(KernelError::invalid(format!(
                "DeviceWalls::set_state: {have:?} values for the table nodes, {want:?} wanted"
            )));
        }
        let g = &self.node_global;
        let fv: Vec<f64> = g.iter().flat_map(|&i| state.f[i as usize * Q..(i as usize + 1) * Q].iter().copied()).collect();
        let av: Vec<f64> = g.iter().map(|&i| state.a[i as usize]).collect();
        let ev: Vec<i64> = g.iter().map(|&i| state.e[i as usize]).collect();
        // ==================== turbulence: begin (docs/spec/turbulence.md 9.8)
        // nu~ of a state that holds it, in a run with the model (a state without it leaves the
        // nodes theirs)
        let nt: Option<Vec<f64>> = if ms.sa() && !state.nt.is_empty() {
            if state.nt.len() != want[1] {
                return Err(KernelError::invalid(format!(
                    "DeviceWalls::set_state: {} values of nu~ for {} table nodes",
                    state.nt.len(),
                    want[1]
                )));
            }
            Some(g.iter().map(|&i| state.nt[i as usize]).collect())
        } else {
            None
        };
        // ==================== turbulence: end
        let w = self.walls.walls();
        w.set(ex, f, ms, LBM_WALL_COMP_BUF_F, &fv)?;
        w.set(ex, f, ms, LBM_WALL_COMP_BUF_A, &av)?;
        w.set_i64(ex, f, ms, LBM_WALL_COMP_BUF_E, &ev)?;
        if let Some(nt) = &nt {
            w.set(ex, f, ms, LBM_WALL_COMP_BUF_NT, nt)?;
        }
        // omega and S F2 of the k-omega SST model, as nu~ (turbulence.md 14.8)
        if ms.sst() && !state.sst[0].is_empty() {
            if state.sst.iter().any(|v| v.len() != want[1]) {
                return Err(KernelError::invalid(format!(
                    "DeviceWalls::set_state: {} and {} values of omega and S F2 for {} table nodes",
                    state.sst[0].len(),
                    state.sst[1].len(),
                    want[1]
                )));
            }
            for (buf, v) in [(LBM_WALL_COMP_BUF_OMEGA, &state.sst[0]), (LBM_WALL_COMP_BUF_SF, &state.sst[1])] {
                let own: Vec<f64> = g.iter().map(|&i| v[i as usize]).collect();
                w.set(ex, f, ms, buf, &own)?;
            }
        }
        if let Some(c) = &self.columns {
            c.set(self.walls.walls(), ex, f, &state.columns)?;
        }
        Ok(())
    }

    /// [`PoolWalls::refresh_forced`] of the masked cells the device owns: the own ring cells and
    /// the cells of own first nodes into the M of `host` (the device's fields on the CPU, a copy
    /// of a GPU's), every own table node into [`DeviceWalls::fresh`]. `own` is the state of
    /// [`DeviceWalls::state_own`] of the same state, `force` the force step of the macroscopic
    /// pass the other cells of ℓ_w take between the steps (`docs/spec/force.md` 2.3): `M` holds
    /// `u = kick(w)` at the cell centres, the energy pairs with `w`.
    pub fn refresh_forced(&mut self, host: &mut CompStepFields, own: &WallState, force: &ForceStep) {
        self.refresh_nodes(own, force);
        let mut slots: Vec<usize> = self.masked.keys().copied().collect();
        slots.sort_unstable();
        for s in slots {
            self.refresh_slot(s, host, s, force);
        }
    }

    // ==================== pieces of the patch list: begin (amr_pool.md 14.39, C-D53)
    /// The present values of every own table node into [`DeviceWalls::fresh`] (the first part
    /// of [`DeviceWalls::refresh_forced`]): `own` is the state of [`DeviceWalls::state_own`],
    /// `force` the force step of the macroscopic pass of ℓ_w.
    pub fn refresh_nodes(&mut self, own: &WallState, force: &ForceStep) {
        let (gamma, slots) = (self.gamma, self.slots);
        let n = self.tiers.n_own.min(own.a.len());
        let mut fresh = Vec::with_capacity(n);
        for i in 0..n {
            let f: [f64; Q] = std::array::from_fn(|q| slot_value(slots, own.f[i * Q + q].to_bits()));
            let v = self.volume[i];
            let at = CellFrame::centre(&self.node_cell[3 * i..3 * i + 3], force.cell);
            let m = node_macros_at(&f, own.e[i], own.a[i], v, gamma, force, at);
            let velocity = TimeVelocity::new(force).at(at, [m[1], m[2], m[3]]);
            fresh.push((self.node_global[i], NodeValues { volume: v, m, e: own.e[i], velocity }));
        }
        self.fresh = fresh;
    }

    /// Whether slot `slot` of the device holds cells the macroscopic pass skips: cells of own
    /// first nodes or own ring cells.
    pub fn masked(&self, slot: usize) -> bool {
        self.masked.contains_key(&slot)
    }

    /// M of the masked cells of the device's slot `slot` into slot `to` of `host`, which holds
    /// F (parity 0), E and A of the patch (a piece of the patch list in host memory): the cells
    /// of own first nodes from the last [`DeviceWalls::refresh_nodes`], the own ring cells from
    /// the state of their cells.
    pub fn refresh_slot(&self, slot: usize, host: &mut CompStepFields, to: usize, force: &ForceStep) {
        let Some((nodes, rings)) = self.masked.get(&slot) else {
            return;
        };
        for &i in nodes {
            let i = i as usize;
            if let Some((_, v)) = self.fresh.get(i) {
                let c = self.node_slot[i] as usize % PATCH_CELLS;
                write_m(host, to * PATCH_CELLS + c, &v.m);
            }
        }
        for &r in rings {
            let r = r as usize;
            let c = self.ring_own[r] % PATCH_CELLS;
            let x = to * PATCH_CELLS + c;
            // ℓ_w at parity 0 between level-0 steps
            let f: [f64; Q] = std::array::from_fn(|q| slot_value(self.slots, host.f[0][(to * Q + q) * PATCH_CELLS + c]));
            let at = CellFrame::centre(&self.ring_cell[3 * r..3 * r + 3], force.cell);
            let m = node_macros_at(&f, host.comp.e[x], host.comp.a[x], 1.0, self.gamma, force, at);
            write_m(host, x, &m);
        }
    }

    /// Which cells the device holds are solid and which hold first nodes.
    pub fn marks_ref(&self) -> &WallMarks {
        &self.marks
    }
    // ==================== pieces of the patch list: end

    /// The own table nodes at the last [`DeviceWalls::refresh_forced`], with their numbers in the
    /// whole table ([`join_fresh`]).
    pub fn fresh(&self) -> &[(u32, NodeValues)] {
        &self.fresh
    }

    /// Which cells the device holds are solid and which hold first nodes.
    pub fn marks(&self) -> WallMarks {
        self.marks.clone()
    }
}

/// The walls of a device are the hook of its step ([`CompWallDevice`]).
impl<E: CompWallPartExec> CompDeviceHook<E> for DeviceWalls<E::CompWall> {
    fn check_step(&self, ms: &CompMultiStep, who: &str) -> Result<(), KernelError> {
        <CompWallDevice<E::CompWall> as CompDeviceHook<E>>::check_step(&self.walls, ms, who)
    }

    fn rounds(&self, ms: &CompMultiStep, at: HookPoint) -> u32 {
        <CompWallDevice<E::CompWall> as CompDeviceHook<E>>::rounds(&self.walls, ms, at)
    }

    fn round(&mut self, ex: &mut E, f: &mut E::CompStepFields, ms: &CompMultiStep, at: HookPoint, round: u32) -> Result<Vec<HookExchange>, KernelError> {
        <CompWallDevice<E::CompWall> as CompDeviceHook<E>>::round(&mut self.walls, ex, f, ms, at, round)
    }

    fn send(&mut self, ex: &mut E, f: &mut E::CompStepFields, tag: u32, to: u32) -> Result<Vec<u8>, KernelError> {
        <CompWallDevice<E::CompWall> as CompDeviceHook<E>>::send(&mut self.walls, ex, f, tag, to)
    }

    fn receive(&mut self, ex: &mut E, f: &mut E::CompStepFields, tag: u32, from: u32, packed: &[u8]) -> Result<(), KernelError> {
        <CompWallDevice<E::CompWall> as CompDeviceHook<E>>::receive(&mut self.walls, ex, f, tag, from, packed)
    }

    fn sends_to(&self, to: u32) -> bool {
        <CompWallDevice<E::CompWall> as CompDeviceHook<E>>::sends_to(&self.walls, to)
    }

    fn touched(&self, l: usize) -> Vec<u64> {
        <CompWallDevice<E::CompWall> as CompDeviceHook<E>>::touched(&self.walls, l)
    }
}

/// The walls on several devices give the bits of one device (`docs/spec/amr_pool.md` 14.29):
/// a sphere on the finest level of a periodic box, cut across the sphere among CPUs and a GPU;
/// the state of the table nodes joined from their owners, the values of the masked cells and
/// the sums of the table nodes, the cells of every level and the range record are those of
/// [`PoolWalls`] on one device, and walls made anew from the joined state (as after a regrid)
/// go on with the same bits.
#[cfg(test)]
mod device_tests {
    use super::*;
    use lbm_geom::io::stl::write_stl_binary;
    use lbm_geom::shapes;
    use lbm_io::config::{CompArithmetic, CompUnits};
    use lbm_kernels::gpu_count;
    use lbm_pool::comp_devices::{self, CompDevice, CompLinks, CompStepDevice};
    use lbm_pool::comp_step::{CompStepExec, GpuCompStepFields, comp_level_params};
    use lbm_pool::multi::{Cuts, Placement};
    use lbm_pool::step::Reflux;
    use lbm_pool::{GpuTree, tree::Snapshot};

    use crate::comp::command::CompCommands;
    use crate::comp::{kernel_faces, kernel_layers, reference_params};

    const STEPS: usize = 2;

    fn gpu_ok() -> bool {
        if gpu_count().map(|n| n < 1).unwrap_or(true) {
            println!("  (no GPU: the GPU sets are skipped)");
            return false;
        }
        if lbm_kernels::gpu_fmad_enabled() {
            println!("  (GPU built with FMA contraction: the GPU sets are skipped)");
            return false;
        }
        true
    }

    /// A periodic box of 2 x 1 x 1 m, cells of 1/16 m at level 0 (8 x 4 x 4 level-0 patches),
    /// free stream 60 m/s along x; a sphere of radius 0.09375 m at the middle (across x = 1 m,
    /// the patch keys 64 and up) refined to `max_level`.
    fn case(dir: &Path, max_level: u8, surface: &str, int: bool) -> Config {
        let mesh = shapes::icosphere(vec3(0.0, 0.0, 0.0), 1.0, 4);
        write_stl_binary(&dir.join("sphere.stl"), &mesh).expect("sphere is written");
        let (format, arith) = if int { ("format = \"fx64\"\nfrac_bits = 60", "int64") } else { ("format = \"fp64\"", "fp64") };
        let text = format!(
            r#"
[case]
name = "wall_devices"
output_dir = "{out}"
[reference]
length = 0.2
velocity = 60.0
sound_speed = 340.0
[fluid]
viscosity = 0.02
[domain]
min = [0.0, 0.0, 0.0]
max = [2.0, 1.0, 1.0]
dx0 = 0.0625
periodic = [true, true, true]
[frame]
free_stream = [60.0, 0.0, 0.0]
[amr]
max_level = {max_level}
max_cells = 400000
regrid_interval = [4]
[storage]
{format}
[run]
max_steps = 1000
[compressible]
theta = 0.55
arithmetic = "{arith}"
[[geometry]]
file = "sphere.stl"
scale = 0.09375
rotate = [10.0, 20.0, 30.0]
translate = [1.0137, 0.4911, 0.5063]
surface = "{surface}"
"#,
            out = dir.join("out").display().to_string().replace('\\', "/"),
        );
        Config::from_toml_str(&text).expect("valid case")
    }

    /// What the pool of the case is built from.
    struct Plan {
        walls: WallPlan,
        forest: Forest,
        params: Vec<CompParams>,
        finest: u8,
        storage: Storage,
        df: [f64; Q],
        a_inf: f64,
    }

    fn plan(config: &Config, dir: &Path) -> Plan {
        let cc = config.compressible.as_ref().expect("[compressible]");
        let units = CompUnits::new(config, cc);
        let storage = crate::sim::storage_of(config).unwrap();
        let reference = reference_params(config, cc, &units);
        let p0 = kernel_params(&reference, storage).unwrap();
        let p0 = match cc.arithmetic {
            CompArithmetic::Fp64 => p0,
            CompArithmetic::Int64 => p0.with_int_arithmetic(),
        };
        let finest = config.max_level();
        let params: Vec<CompParams> = (0..=usize::from(finest)).map(|l| comp_level_params(&p0, l).unwrap()).collect();
        let free = CompCommands::new(config, &units).unwrap().initial_velocity();
        let df = lbm_comp::equilibrium(&lbm_ref::Lattice::<f64>::new(), 1.0, &free, units.theta);
        let a_inf = lbm_comp::thermo::entropy_of(1.0, units.theta, units.gamma);
        let n = config.level0_cells().map(|v| v as usize);
        let periodic = [true; 3];
        let mut walls = WallPlan::build(config, dir, &reference, &params[usize::from(finest)], storage, finest, n, periodic, &df, a_inf, 0.1)
            .unwrap()
            .expect("bodies");
        let tbox = TreeBox { n0: n.map(|v| (v / PATCH_N as usize) as u32), periodic };
        let faces = kernel_faces(config, &units).unwrap();
        let (absorbing, matched) = kernel_layers(config);
        let forest = walls.forest(&tbox, config.amr.buffer_width.min(254) as u8, 8, &faces, &absorbing, &matched).unwrap();
        Plan { walls, forest, params, finest, storage, df, a_inf }
    }

    /// A tree of the forest at `place`, its fields at the free stream in every slot.
    fn loaded<E: TreeExec>(p: &Plan, mut ex: E, place: Placement) -> (E, Derived, CompStepFields) {
        ex.set_placement(place).unwrap();
        tree::load(&mut ex, &p.forest).unwrap();
        let d = tree::derive(&mut ex, &p.forest.tbox).unwrap();
        let cap = ex.capacity(PoolKind::Slots).unwrap();
        let mut host = CompStepFields::new_aa(cap);
        let mut bits = [0u64; Q];
        cell::encode(p.storage, &p.df, &mut bits).unwrap();
        for s in 0..cap as usize {
            for c in 0..PATCH_CELLS {
                for (q, &b) in bits.iter().enumerate() {
                    host.f[0][(s * Q + q) * PATCH_CELLS + c] = b;
                }
                host.comp.a[s * PATCH_CELLS + c] = p.a_inf;
                host.comp.e[s * PATCH_CELLS + c] = ENERGY_NONE;
                host.comp.r[s * PATCH_CELLS + c] = 0;
            }
        }
        (ex, d, host)
    }

    /// The cells inside the bodies beyond the band masked, before the step checks its patches.
    fn interior_masked<E: CompStepExec>(p: &Plan, ex: &mut E, f: &mut E::CompStepFields, d: &Derived) {
        let (bits, cells) = p.walls.interior_mask(ex, d).unwrap();
        ex.comp_mask_or(f, &bits, &cells).unwrap();
    }

    struct Reference {
        ex: CpuTree,
        f: CompStepFields,
        ms: CompMultiStep,
        walls: PoolWalls<<CpuTree as CompWallExec>::CompWall>,
    }

    fn reference(p: &Plan) -> Reference {
        let (mut ex, d, mut f) = loaded(p, CpuTree::new(p.forest.nodes.groups(), 1, Split::new(8)).unwrap(), Placement::single());
        interior_masked(p, &mut ex, &mut f, &d);
        let mut ms = CompMultiStep::new(&mut ex, &mut f, &d, &p.params, p.finest).unwrap();
        ms.set_reflux(Reflux::MassMomentum);
        ms.restrict_all(&mut ex, &mut f).unwrap();
        let walls = p.walls.attach(&mut ex, &mut f, &ms).unwrap();
        Reference { ex, f, ms, walls }
    }

    type Hook<E> = Option<DeviceWalls<<E as CompWallExec>::CompWall>>;

    enum Dev {
        Cpu(CompDevice<CpuTree, Hook<CpuTree>>),
        Gpu(CompDevice<GpuTree, Hook<GpuTree>>),
    }

    macro_rules! on {
        ($dev:expr, |$d:ident| $body:expr) => {
            match $dev {
                Dev::Cpu($d) => $body,
                Dev::Gpu($d) => $body,
            }
        };
    }

    fn piece_of<E: CompWallPartExec>(p: &Plan, d: &mut CompDevice<E, Hook<E>>) -> WallPiece {
        let piece = p.walls.piece(&mut d.ex, &d.ms).unwrap();
        // 14.49, C-D79: the memory of a device is planned for the level of the whole table; the
        // level of a part takes no more
        let t = ffi_table(&piece.part.table);
        let ct = ffi_comp_table(&piece.part.table, &piece.part.comp);
        let part = lbm_kernels::wall_comp::comp_level_bytes(&t, &ct, true).unwrap();
        let whole = p.walls.level_bytes().unwrap();
        assert!(part <= whole, "the level of a part takes {part} bytes, that of the whole table {whole}");
        piece
    }

    fn attach_of<E: CompWallPartExec>(p: &Plan, d: &mut CompDevice<E, Hook<E>>, piece: &WallPiece, part: WallPart, state: Option<&WallState>) {
        let CompDevice { ex, f, ms, hook } = d;
        let mut w = p.walls.attach_device(ex, f, ms, piece, part).unwrap();
        if let Some(s) = state {
            w.set_state(ex, f, ms, s).unwrap();
        }
        *hook = Some(w);
    }

    fn own_of<E: CompWallPartExec>(d: &mut CompDevice<E, Hook<E>>) -> (Vec<u32>, WallState) {
        let CompDevice { ex, f, ms, hook } = d;
        hook.as_mut().expect("walls").state_own(ex, f, ms).unwrap()
    }

    impl Dev {
        fn as_dyn(&mut self) -> &mut dyn CompStepDevice {
            match self {
                Dev::Cpu(d) => d,
                Dev::Gpu(d) => d,
            }
        }

        fn host(&mut self) -> CompStepFields {
            match self {
                Dev::Cpu(d) => d.f.clone(),
                Dev::Gpu(d) => d.f.download().unwrap(),
            }
        }
    }

    fn dyns(devs: &mut [Dev]) -> Vec<&mut dyn CompStepDevice> {
        devs.iter_mut().map(|d| d.as_dyn()).collect()
    }

    #[derive(Clone, Copy, Debug)]
    enum Kind {
        Cpu,
        Gpu,
    }

    /// Walls made on every device from the joined state `state` (the free stream without).
    fn make_walls(p: &Plan, devs: &mut [Dev], state: Option<&WallState>) {
        for d in devs.iter_mut() {
            on!(d, |d| d.hook = None);
        }
        let pieces: Vec<WallPiece> = devs.iter_mut().map(|d| on!(d, |d| piece_of(p, d))).collect();
        let parts = wall_parts(&pieces.iter().collect::<Vec<_>>()).unwrap();
        for ((d, piece), part) in devs.iter_mut().zip(&pieces).zip(parts) {
            on!(d, |d| attach_of(p, d, piece, part, state));
        }
    }

    fn devices(p: &Plan, kinds: &[Kind], cuts: Option<&Cuts>) -> (Vec<Dev>, CompLinks) {
        let mut devs = Vec::new();
        for (dn, &k) in kinds.iter().enumerate() {
            let place = match cuts {
                Some(c) => Placement::new(dn as u32, c.clone()).unwrap(),
                None => Placement::single(),
            };
            let groups = p.forest.nodes.groups();
            devs.push(match k {
                Kind::Cpu => {
                    let (mut ex, d, mut f) = loaded(p, CpuTree::new(groups, 1, Split::new(4)).unwrap(), place);
                    interior_masked(p, &mut ex, &mut f, &d);
                    let mut ms = CompMultiStep::new(&mut ex, &mut f, &d, &p.params, p.finest).unwrap();
                    ms.set_reflux(Reflux::MassMomentum);
                    Dev::Cpu(CompDevice { ex, f, ms, hook: None })
                }
                Kind::Gpu => {
                    let (mut ex, d, host) = loaded(p, GpuTree::new(0, groups, 1).unwrap(), place);
                    let mut f = GpuCompStepFields::upload(0, &host).unwrap();
                    interior_masked(p, &mut ex, &mut f, &d);
                    let mut ms = CompMultiStep::new(&mut ex, &mut f, &d, &p.params, p.finest).unwrap();
                    ms.set_reflux(Reflux::MassMomentum);
                    Dev::Gpu(CompDevice { ex, f, ms, hook: None })
                }
            });
        }
        let links = comp_devices::links(&mut dyns(&mut devs)).unwrap();
        comp_devices::restrict_all(&mut dyns(&mut devs), &links).unwrap();
        make_walls(p, &mut devs, None);
        (devs, links)
    }

    fn same_bits(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// `(level, key) -> slot` of the real patches a tree holds.
    fn held(s: &Snapshot) -> HashMap<(usize, u64), usize> {
        let mut out = HashMap::new();
        for (l, r) in s.derived.ranges.iter().enumerate() {
            for k in r[0]..r[1] {
                let slot = s.patch_slots[k as usize];
                if slot != u64::MAX {
                    out.insert((l, s.nodes.key[s.patches[k as usize] as usize]), slot as usize);
                }
            }
        }
        out
    }

    /// The devices hold the bits of the reference in every cell and table node they own, and
    /// the joined values and sums of the table nodes are its. Returns the cells compared.
    fn check(p: &Plan, r: &mut Reference, devs: &mut [Dev], what: &str) -> usize {
        let finest = usize::from(p.finest);
        // the table nodes
        let rs = r.walls.state(&mut r.ex, &mut r.f, &r.ms).unwrap();
        let owns: Vec<(Vec<u32>, WallState)> = devs.iter_mut().map(|d| on!(d, |d| own_of(d))).collect();
        let nodes = on!(&devs[0], |d| d.hook.as_ref().expect("walls").nodes());
        assert_eq!(nodes, r.walls.nodes().0, "{what}: table nodes");
        let js = join_state(nodes, &owns).unwrap();
        assert!(same_bits(&js.f, &rs.f) && same_bits(&js.a, &rs.a) && js.e == rs.e, "{what}: the joined state of the table nodes");
        // the masked cells and the sums
        let mut rh = r.f.clone();
        r.walls.refresh_forced(&mut rh, &rs, &ForceStep::NONE);
        let mut hosts = Vec::new();
        for (d, own) in devs.iter_mut().zip(&owns) {
            let mut h = d.host();
            on!(d, |d| d.hook.as_mut().expect("walls").refresh_forced(&mut h, &own.1, &ForceStep::NONE));
            hosts.push(h);
        }
        let fresh: Vec<Vec<(u32, NodeValues)>> = devs.iter().map(|d| on!(d, |d| d.hook.as_ref().expect("walls").fresh().to_vec())).collect();
        let jf = join_fresh(nodes, &fresh.iter().map(|v| v.as_slice()).collect::<Vec<_>>()).unwrap();
        for (i, (a, b)) in jf.iter().zip(r.walls.fresh()).enumerate() {
            assert!(
                a.volume.to_bits() == b.volume.to_bits() && same_bits(&a.m, &b.m) && a.e == b.e,
                "{what}: table node {i} after refresh"
            );
        }
        let (rn, dn) = (
            node_sums(r.walls.fresh(), r.walls.level(), finest, r.walls.gamma),
            node_sums(&jf, r.walls.level(), finest, r.walls.gamma),
        );
        assert!(rn.terms.len() == dn.terms.len() && rn.terms.iter().zip(&dn.terms).all(|(a, b)| a.0.to_bits() == b.0.to_bits() && same_bits(&a.1, &b.1)), "{what}: node sums");
        assert!(
            (rn.energy, rn.without_energy) == (dn.energy, dn.without_energy) && r.walls.energy_units(finest).is_none_or(|u| u == dn.energy),
            "{what}: energy of the table nodes"
        );
        // the cells each device owns, every level
        let rsnap = tree::snapshot(&mut r.ex, &r.ms.derived().clone()).unwrap();
        let rmap = held(&rsnap);
        let mut cells = 0;
        let mut record = 0u32;
        for (dn, (d, h)) in devs.iter_mut().zip(&hosts).enumerate() {
            let (map, place, masked) = on!(d, |d| {
                let der = d.ms.derived().clone();
                let w = d.hook.as_ref().expect("walls");
                let mut masked: Vec<usize> = w.node_slot[..w.tiers.n_own].iter().filter(|&&x| x >= 0).map(|&x| x as usize).collect();
                masked.extend(&w.ring_own);
                (held(&tree::snapshot(&mut d.ex, &der).unwrap()), d.ex.placement().clone(), masked)
            });
            record |= d.as_dyn().range_record().unwrap();
            for (&(l, key), &s) in &map {
                if place.cuts.owner(l, key) != dn as u32 {
                    continue;
                }
                let rsl = rmap[&(l, key)];
                let rows = |n: usize, s: usize| s * n * PATCH_CELLS..(s + 1) * n * PATCH_CELLS;
                assert!(h.f[0][rows(Q, s)] == rh.f[0][rows(Q, rsl)], "{what}: F of patch {key} of level {l} on device {dn}");
                assert!(same_bits(&h.comp.a[rows(1, s)], &rh.comp.a[rows(1, rsl)]), "{what}: A of patch {key} of level {l} on device {dn}");
                assert!(h.comp.e[rows(1, s)] == rh.comp.e[rows(1, rsl)], "{what}: E of patch {key} of level {l} on device {dn}");
                assert!(h.comp.r[rows(1, s)] == rh.comp.r[rows(1, rsl)], "{what}: r of patch {key} of level {l} on device {dn}");
                assert!(h.comp.flags[rows(1, s)] == rh.comp.flags[rows(1, rsl)], "{what}: flags of patch {key} of level {l} on device {dn}");
                assert!(h.flux[rows(3, s)] == rh.flux[rows(3, rsl)], "{what}: face fluxes of patch {key} of level {l} on device {dn}");
                for c in 0..PATCH_CELLS {
                    if h.comp.flags[s * PATCH_CELLS + c] != 0 {
                        continue;
                    }
                    for k in 0..M_ROWS {
                        let (a, b) = (h.comp.m[(s * M_ROWS + k) * PATCH_CELLS + c], rh.comp.m[(rsl * M_ROWS + k) * PATCH_CELLS + c]);
                        assert!(a.to_bits() == b.to_bits(), "{what}: M row {k} of cell {c} of patch {key} of level {l} on device {dn}");
                    }
                }
                cells += PATCH_CELLS;
            }
            // the masked cells the device owns: their M from refresh
            let by_slot: HashMap<usize, (usize, u64)> = map.iter().map(|(&k, &s)| (s, k)).collect();
            for &x in &masked {
                let (s, c) = (x / PATCH_CELLS, x % PATCH_CELLS);
                let (l, key) = by_slot[&s];
                assert_eq!(place.cuts.owner(l, key), dn as u32, "{what}: own masked cell {x} in a patch of another device");
                let rsl = rmap[&(l, key)];
                for k in 0..M_ROWS {
                    let (a, b) = (h.comp.m[(s * M_ROWS + k) * PATCH_CELLS + c], rh.comp.m[(rsl * M_ROWS + k) * PATCH_CELLS + c]);
                    assert!(a.to_bits() == b.to_bits(), "{what}: refreshed M row {k} of masked cell {c} of patch {key} of level {l} on device {dn}");
                }
            }
        }
        assert_eq!(record, r.ms.range_record(&mut r.ex, &mut r.f).unwrap(), "{what}: range record");
        assert_eq!(cells, rmap.len() * PATCH_CELLS, "{what}: every patch has one owner");
        cells
    }

    fn step_all(r: &mut Reference, devs: &mut [Dev], links: &CompLinks, steps: usize) {
        for _ in 0..steps {
            r.ms.step_walls(&mut r.ex, &mut r.f, r.walls.hook()).unwrap();
            comp_devices::step(&mut dyns(devs), links).unwrap();
        }
    }

    #[test]
    fn walls_on_devices_give_the_bits_of_one_device() {
        let gpu = gpu_ok();
        let root = std::env::temp_dir().join(format!("lbm_wall_devices_{}", std::process::id()));
        // the level-0 patch keys run 0..128; 64 and up lie at x >= 1 m
        let two = Cuts::new(2, vec![vec![64]]).unwrap();
        let three = Cuts::new(3, vec![vec![43, 85]]).unwrap();
        let cases: [(bool, u8, &str); 3] = [(true, 1, "no_slip"), (true, 2, "wall_model"), (false, 1, "no_slip")];
        for (ci, &(int, max_level, surface)) in cases.iter().enumerate() {
            let dir = root.join(format!("case{ci}"));
            std::fs::create_dir_all(&dir).unwrap();
            let config = case(&dir, max_level, surface, int);
            let p = plan(&config, &dir);
            let arith = if int { "int64" } else { "fp64" };
            let mut sets: Vec<(&str, Vec<Kind>, Option<&Cuts>)> = vec![("two CPUs", vec![Kind::Cpu, Kind::Cpu], Some(&two))];
            if gpu {
                sets.push(("GPU + CPU", vec![Kind::Gpu, Kind::Cpu], Some(&two)));
            }
            if ci == 0 {
                sets.insert(0, ("one CPU through the driver", vec![Kind::Cpu], None));
                sets.push(("three CPUs", vec![Kind::Cpu, Kind::Cpu, Kind::Cpu], Some(&three)));
            }
            for (name, kinds, cuts) in sets {
                let what = format!("{arith}, max_level {max_level}, {surface}, {name}");
                let mut r = reference(&p);
                let (mut devs, links) = devices(&p, &kinds, cuts);
                for d in &devs {
                    println!("  {what}: {}", on!(d, |d| d.hook.as_ref().expect("walls").describe()));
                }
                step_all(&mut r, &mut devs, &links, STEPS);
                let cells = check(&p, &mut r, &mut devs, &format!("{what}, step {STEPS}"));
                // made anew from the joined state, as after a regrid
                let owns: Vec<(Vec<u32>, WallState)> = devs.iter_mut().map(|d| on!(d, |d| own_of(d))).collect();
                let nodes = on!(&devs[0], |d| d.hook.as_ref().expect("walls").nodes());
                let state = join_state(nodes, &owns).unwrap();
                make_walls(&p, &mut devs, Some(&state));
                step_all(&mut r, &mut devs, &links, STEPS);
                check(&p, &mut r, &mut devs, &format!("{what}, made anew, step {}", 2 * STEPS));
                println!("  {what}: {nodes} table nodes, {cells} cells, the bits of one device");
            }
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}

// ==================== compressible walls on devices: end

// ==================== light grid: begin (amr_pool.md 14.41, C-D66)
/// The first grid is the grid a regrid keeps when nothing asks for refinement (C-D66): every
/// real patch may merge and the region is locked, as in a run, and the decision changes
/// nothing. The grid of the earlier rule (the region's ancestors seeded with the decision's
/// own buffer) is no such grid: regrids that ask for nothing merge it down to the first grid.
#[cfg(test)]
mod light_grid_tests {
    use super::*;
    use lbm_geom::io::stl::write_stl_binary;
    use lbm_geom::shapes;
    use lbm_io::config::CompUnits;

    use crate::comp::{kernel_faces, kernel_layers};

    /// A periodic box of 2 x 1 x 1 m, cells of 1/16 m at level 0, a sphere of radius `radius`
    /// across x = 1 m refined to `max_level` with a buffer of `buffer` patches.
    fn case(dir: &Path, max_level: u8, buffer: u32, radius: f64) -> Config {
        std::fs::create_dir_all(dir).unwrap();
        let mesh = shapes::icosphere(vec3(0.0, 0.0, 0.0), 1.0, 4);
        write_stl_binary(&dir.join("sphere.stl"), &mesh).expect("sphere is written");
        let text = format!(
            r#"
[case]
name = "light_grid"
output_dir = "{out}"
[reference]
length = 0.2
velocity = 60.0
sound_speed = 340.0
[fluid]
viscosity = 0.02
[domain]
min = [0.0, 0.0, 0.0]
max = [2.0, 1.0, 1.0]
dx0 = 0.0625
periodic = [true, true, true]
[frame]
free_stream = [60.0, 0.0, 0.0]
[amr]
max_level = {max_level}
max_cells = 4000000
buffer_width = {buffer}
regrid_interval = [4]
[compressible]
theta = 0.55
[[geometry]]
file = "sphere.stl"
scale = {radius}
rotate = [10.0, 20.0, 30.0]
translate = [1.0137, 0.4911, 0.5063]
surface = "no_slip"
"#,
            out = dir.join("out").display().to_string().replace('\\', "/"),
        );
        Config::from_toml_str(&text).expect("valid case")
    }

    struct Case {
        region: WallRegion,
        tbox: TreeBox,
        faces: [Face; FACES],
        absorbing: Vec<Layer>,
        matched: Vec<Layer>,
        finest: u8,
    }

    fn setup(config: &Config, dir: &Path) -> Case {
        let cc = config.compressible.as_ref().expect("[compressible]");
        let units = CompUnits::new(config, cc);
        let finest = config.max_level();
        let n = config.level0_cells().map(|v| v as usize);
        let periodic = [true; 3];
        let region = WallRegion::build(config, dir, finest, n, periodic).unwrap().expect("bodies");
        let tbox = TreeBox { n0: n.map(|v| (v / PATCH_N as usize) as u32), periodic };
        let faces = kernel_faces(config, &units).unwrap();
        let (absorbing, matched) = kernel_layers(config);
        Case { region, tbox, faces, absorbing, matched, finest }
    }

    /// The leaves of every level of the tree of `ex`, sorted.
    fn leaves_of(ex: &mut CpuTree, d: &Derived) -> Vec<Vec<u64>> {
        let mut out = Vec::new();
        for r in &d.ranges {
            let real = ex.get_list(List::Patches, r[0], r[1] - r[0]).unwrap();
            let mut keys = tree::keys_of(ex, &real).unwrap();
            keys.sort_unstable();
            out.push(keys);
        }
        while out.last().is_some_and(|v| v.is_empty()) {
            out.pop();
        }
        out
    }

    /// One regrid that asks for nothing (every real patch may merge, the region of the walls
    /// locked, as `lock_region` does) on the tree of `ex`: what it decided, then made.
    fn rest(ex: &mut CpuTree, c: &Case, buffer: u8) -> (tree::Decided, Derived) {
        let d = tree::derive(ex, &c.tbox).unwrap();
        tree::for_nodes(ex, |_, nodes| {
            for i in 0..nodes.state.len() {
                nodes.lock[i] = 0;
                nodes.dec[i] = if nodes.state[i] == tree::REAL { tree::DEC_COK } else { 0 };
            }
            Ok(true)
        })
        .unwrap();
        let lw = c.region.level;
        let keys: HashSet<u64> = c.region.region.iter().map(|q| PatchKey::new(lw as u8, q[0], q[1], q[2]).morton()).collect();
        let r = d.ranges[lw];
        let real = ex.get_list(List::Patches, r[0], r[1] - r[0]).unwrap();
        let real_keys = tree::keys_of(ex, &real).unwrap();
        let found: Vec<u64> = real.iter().zip(&real_keys).filter(|&(_, k)| keys.contains(k)).map(|(&n, _)| n).collect();
        assert_eq!(found.len(), keys.len(), "the region is made of real patches of level {lw}");
        tree::lock_nodes(ex, &found, tree::LOCK_BAND).unwrap();
        let opts = DecideOptions {
            max_level: c.finest,
            min_level: 1,
            buffer,
            locked: true,
        };
        let decided = tree::decide(ex, &d, &opts).unwrap();
        tree::restructure(ex).unwrap();
        let d = tree::derive(ex, &c.tbox).unwrap();
        tree::finish(ex).unwrap();
        (decided, d)
    }

    /// The grid of the earlier rule (before C-D66): on every level the ancestors of the region
    /// are seeds of the decision with its own buffer.
    fn earlier(c: &Case, buffer: u8) -> Forest {
        let lw = c.region.level;
        let mut ex = CpuTree::new(1, 1, Split::new(4)).unwrap();
        tree::load(&mut ex, &level0_forest(&c.tbox).unwrap()).unwrap();
        let mut d = tree::derive(&mut ex, &c.tbox).unwrap();
        let opts = DecideOptions {
            max_level: lw as u8,
            min_level: 1,
            buffer,
            locked: false,
        };
        for l in 0..lw {
            let shift = lw - l;
            let seeds: HashSet<u64> = c.region.region.iter().map(|q| PatchKey::new(l as u8, q[0] >> shift, q[1] >> shift, q[2] >> shift).morton()).collect();
            tree::for_nodes(&mut ex, |_, nodes| {
                for i in 0..nodes.state.len() {
                    nodes.lock[i] = 0;
                    let seed = nodes.state[i] == tree::REAL && usize::from(nodes.level[i]) == l && seeds.contains(&nodes.key[i]);
                    nodes.dec[i] = if seed { tree::DEC_SEED } else { 0 };
                }
                Ok(true)
            })
            .unwrap();
            tree::decide(&mut ex, &d, &opts).unwrap();
            tree::restructure(&mut ex).unwrap();
            d = tree::derive(&mut ex, &c.tbox).unwrap();
            tree::finish(&mut ex).unwrap();
        }
        let leaves = leaves_of(&mut ex, &d);
        Forest::from_leaves(c.tbox, &leaves, &[]).unwrap()
    }

    #[test]
    fn the_first_grid_is_the_grid_a_regrid_keeps() {
        let root = std::env::temp_dir().join(format!("lbm_light_grid_{}", std::process::id()));
        // small spheres (no holes), and a large one with holes inside
        let cases: [(u8, u8, f64); 5] = [(2, 1, 0.09375), (3, 1, 0.09375), (3, 2, 0.09375), (2, 0, 0.09375), (2, 1, 0.375)];
        for (ci, &(max_level, buffer, radius)) in cases.iter().enumerate() {
            let dir = root.join(format!("case{ci}"));
            let config = case(&dir, max_level, u32::from(buffer), radius);
            let c = setup(&config, &dir);
            let (forest, holes) = c.region.forest(&c.tbox, buffer, 4, &c.faces, &c.absorbing, &c.matched).unwrap();
            let n_holes: usize = holes.iter().map(Vec::len).sum();
            let mut ex = CpuTree::new(forest.nodes.groups(), 1, Split::new(4)).unwrap();
            tree::load(&mut ex, &forest).unwrap();
            let d = tree::derive(&mut ex, &c.tbox).unwrap();
            let first = leaves_of(&mut ex, &d);
            let counts: Vec<usize> = first.iter().map(Vec::len).collect();
            println!("case {ci}: level {max_level}, buffer {buffer}, radius {radius}: leaves {counts:?}, {n_holes} holes, region {}", c.region.region_patches());
            let (decided, d) = rest(&mut ex, &c, buffer);
            assert_eq!((decided.refined, decided.merged), (0, 0), "case {ci}: a regrid that asks for nothing keeps the first grid");
            assert_eq!(leaves_of(&mut ex, &d), first, "case {ci}");
            if n_holes > 0 {
                continue;
            }
            // the earlier grid is heavier, and regrids that ask for nothing merge it to the first
            let old = earlier(&c, buffer);
            let mut ex = CpuTree::new(old.nodes.groups(), 1, Split::new(4)).unwrap();
            tree::load(&mut ex, &old).unwrap();
            let d = tree::derive(&mut ex, &c.tbox).unwrap();
            let before: usize = leaves_of(&mut ex, &d).iter().map(Vec::len).sum();
            let mut rounds = 0;
            loop {
                let (decided, _) = rest(&mut ex, &c, buffer);
                assert_eq!(decided.refined, 0);
                if decided.merged == 0 {
                    break;
                }
                rounds += 1;
                assert!(rounds < 20, "case {ci}: the regrids do not come to rest");
            }
            let d = tree::derive(&mut ex, &c.tbox).unwrap();
            let rested = leaves_of(&mut ex, &d);
            let rested_count: usize = rested.iter().map(Vec::len).sum();
            println!(
                "  earlier grid: {before} leaves {:?}, at rest after {rounds} regrids: {rested_count} leaves {:?}",
                leaves_of(&mut ex, &d).iter().map(Vec::len).collect::<Vec<_>>(),
                rested.iter().map(Vec::len).collect::<Vec<_>>()
            );
            // a regrid has more than one grid it keeps: the siblings of the locked patches never
            // merge and keep a buffer of their own level around them, which the first grid
            // never made. The first grid is the lightest of them.
            assert!(before >= rested_count && rested_count >= counts.iter().sum::<usize>(), "case {ci}: the first grid is the lightest");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    // ==================== solid ring: begin (amr_pool.md 14.43, C-D70, C-D71)
    /// A large sphere: the band patches whose box, two cells wider, lies inside the sphere and
    /// the patches around the band wholly inside it are left out of the region (they become
    /// holes); every patch of the region is outside those rules; the patches beside the holes
    /// are those with a left-out neighbour.
    #[test]
    fn the_deep_inside_of_a_body_is_left_to_holes() {
        let dir = std::env::temp_dir().join(format!("lbm_solid_band_{}", std::process::id()));
        let config = case(&dir, 2, 1, 0.375);
        let c = setup(&config, &dir);
        let r = &c.region;
        let ext = [0, 1, 2].map(|a| (r.cells[a] + 2 * r.pad[a]) / PATCH_N);
        let (blo, bhi) = WallGeometry::cell_range(r.n, r.axes);
        let e = [0, 1, 2].map(|a| (bhi[a] - blo[a]) as u64);
        let band: HashSet<[u32; 3]> = r
            .band
            .iter()
            .map(|&key| {
                let b = [key % e[0], (key / e[0]) % e[1], key / (e[0] * e[1])];
                [0, 1, 2].map(|a| ((r.lo[a] + blo[a] + b[a] as i64 + r.pad[a]).div_euclid(PATCH_N)).rem_euclid(ext[a]) as u32)
            })
            .collect();
        let w = PATCH_N as f64 * r.dx;
        let deep = |q: &[u32; 3], margin: f64| {
            let min = [0, 1, 2].map(|a| r.origin[a] + (i64::from(q[a]) * PATCH_N - r.pad[a]) as f64 * r.dx);
            let h = 1e-9 * w + margin * r.dx;
            let bx = Aabb { min: vec3(min[0] - h, min[1] - h, min[2] - h), max: vec3(min[0] + w + h, min[1] + w + h, min[2] + w + h) };
            !r.surface.intersects_box(&bx) && r.surface.distance(vec3(min[0] + 0.5 * w, min[1] + 0.5 * w, min[2] + 0.5 * w)) < 0.0
        };
        let region: HashSet<[u32; 3]> = r.region.iter().copied().collect();
        let around = |p: &[u32; 3]| {
            let p = *p;
            (0..27i64).map(move |o| {
                let d = [o % 3 - 1, (o / 3) % 3 - 1, o / 9 - 1];
                [0, 1, 2].map(|a| (i64::from(p[a]) + d[a]).rem_euclid(ext[a]) as u32)
            })
        };
        let mut candidates: HashSet<[u32; 3]> = HashSet::new();
        for p in &band {
            candidates.extend(around(p));
        }
        let (mut band_out, mut ring_out) = (0usize, 0usize);
        for q in &candidates {
            let out = if band.contains(q) { deep(q, SOLID_MARGIN) } else { deep(q, 0.0) };
            assert_eq!(region.contains(q), !out, "patch {q:?} (band {})", band.contains(q));
            if out {
                if band.contains(q) {
                    band_out += 1;
                } else {
                    ring_out += 1;
                }
            }
        }
        assert_eq!(region.len() + band_out + ring_out, candidates.len());
        let beside: Vec<[u32; 3]> = {
            let mut v: Vec<[u32; 3]> =
                r.region.iter().copied().filter(|p| around(p).any(|q| candidates.contains(&q) && !region.contains(&q))).collect();
            v.sort_unstable();
            v
        };
        assert_eq!(beside, r.beside);
        println!(
            "  {} band patches, {} candidates: {band_out} band patches and {ring_out} around them left to holes, {} in the region, {} beside the holes",
            band.len(),
            candidates.len(),
            region.len(),
            beside.len()
        );
        assert!(band_out > 0 && ring_out > 0, "the sphere has both kinds of holes");
        let _ = std::fs::remove_dir_all(&dir);
    }
    // ==================== solid ring: end
}
// ==================== light grid: end