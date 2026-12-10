//! Bodies inside the domain (`[[geometry]]`): cut-cell walls on a regular level
//! (`docs/spec/wall.md`, `docs/spec/wall_kernel.md` W2).
//!
//! The surfaces of all `[[geometry]]` entries are loaded, placed in the domain and cut by
//! the lattice of the level in a box around them: the box of the bodies' bounding box and
//! [`MARGIN`] cells of plain fluid on every side, or the whole axis where the domain is
//! periodic and the bodies span it. In that box `lbm_wall::WallSim` builds the nodes (cells
//! are cut into [`FINE_CELLS`]^3 sub-cells) and the table of wall nodes
//! ([`lbm_wall::WallSim::kernel_table_part`]); the cells of the box without fluid become
//! solid cells at rest, and the level's wall mask marks the first nodes of the table, which
//! phase (b) then leaves to the wall stages ([`lbm_kernels::CpuWall`],
//! [`lbm_kernels::GpuWall`]).
//!
//! The wall stages run at the points of a step ([`StepHooks`]): macro and wall function
//! after the macroscopic values of all cells are known, collision, reflection, mass
//! exchange and gather after phase (b), and the exchange of the secondary buffers with the
//! swap of the level's. The boundary passes of [`crate::open`] run first at each point; they
//! touch other cells (the bodies keep away from the faces of the domain).
//!
//! What W2 does not have yet, and refuses: a level shared by the two devices, refinement,
//! free-slip surfaces, surfaces of different models, moving bodies, and bodies near a face
//! of the domain (a non-periodic face, its boundary layer and its absorbing layer). Both
//! storage formats are taken: the wall stages keep the F slots of the level and of the
//! secondary nodes in fx64 ("store only") as they do in fp64 (W3a). A checkpoint holds the first node of every cell; the secondary
//! nodes (the second and later nodes of cells a thin body splits) restart from the first
//! node of their cell.

use std::path::Path;

use lbm_core::{FLAG_FLUID, PATCH_CELLS};
use lbm_geom::{GridFrame, LoadOptions, Surface, SurfaceOptions, TriMesh, load_mesh, vec3};
use lbm_io::Config;
use lbm_io::config::{Face as DomainFace, SurfaceModel};
use lbm_kernels::wall::{wall_mask, wall_params};
use lbm_kernels::wall_ffi::{
    LBM_WALL_BUF_F, LBM_WALL_STAGE_COLLIDE, LBM_WALL_STAGE_GATHER, LBM_WALL_STAGE_MACRO,
    LBM_WALL_STAGE_MASS, LBM_WALL_STAGE_REFLECT, LBM_WALL_STAGE_SWAP,
    LBM_WALL_STAGE_WALL_FUNCTION, LbmWallParams, LbmWallTable,
};
use lbm_kernels::{CpuStepper, CpuWall, GpuLevel, GpuWall, HostLevel, Params};
use lbm_wall::{AxisKind, CellFrame, Face as BoxFace, KernelTable, Spalding, WallGeometry, WallRule, WallSim};

use crate::boundary::{DomainBoundary, FaceCondition};
use crate::error::SimError;
use crate::grid::Grid;
use crate::open::Dd;
use crate::sim::Simulation;
use crate::split::{CpuPart, StepHooks};

const Q: usize = 27;

/// Sub-cells per cell edge of the cut (`docs/spec/wall.md` 1, `s`): curved surfaces need
/// `s > 1`; 4 is the value the measurements of `docs/reports/wall.md` and
/// `docs/reports/wall_curved.md` use.
pub const FINE_CELLS: u32 = 4;

/// Cells of plain fluid between the bodies' bounding box and the faces of the box of wall
/// nodes. Wall nodes lie within one cell of a cut cell, their sampling, gradient and
/// mass-exchange neighbours one more; the box keeps one cell beyond that, and its boundary
/// layer one more again.
pub const MARGIN: i64 = 3;

/// Smallest wall distance given to the wall law, in cells (`docs/spec/wall.md` 5.2).
pub const Y_MIN: f64 = 0.75;

const STAGES_BEFORE_COLLISION: [i32; 2] = [LBM_WALL_STAGE_MACRO, LBM_WALL_STAGE_WALL_FUNCTION];
const STAGES_AFTER_COLLISION: [i32; 4] = [
    LBM_WALL_STAGE_COLLIDE,
    LBM_WALL_STAGE_REFLECT,
    LBM_WALL_STAGE_MASS,
    LBM_WALL_STAGE_GATHER,
];

/// The bodies of a level before its buffers exist: the table of wall nodes and the cells
/// the bodies fill.
pub(crate) struct WallPlan {
    table: KernelTable,
    /// Level slots (`patch * 64 + cell`) of the cells of the box without fluid.
    solid: Vec<usize>,
    /// `(secondary node, first node of its cell)` in table order.
    seeds: Vec<(usize, usize)>,
    /// Fluid volume (in cells) of every table node.
    volumes: Vec<f64>,
    law: Spalding,
    /// Cells of the box, boundary layer excluded.
    box_cells: [usize; 3],
}

impl WallPlan {
    /// Builds the bodies of `config` on `level` of `grid`, whose cells have `flags` (the
    /// domain's). `None` without `[[geometry]]`. Relative surface files are found in
    /// `config_dir`. `shared`: the two devices share the level.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        config: &Config,
        config_dir: &Path,
        grid: &Grid,
        boundary: &DomainBoundary,
        level: usize,
        params: &Params,
        flags: &[u8],
        shared: bool,
    ) -> Result<Option<WallPlan>, SimError> {
        let Some(first) = config.geometry.first() else {
            return Ok(None);
        };
        if shared {
            return Err(SimError::Unsupported(
                "[[geometry]] on a level the GPU and the CPU share: run on one device (W2)".into(),
            ));
        }
        let rule = surface_rule(config, first.surface)?;
        let mesh = load_bodies(config, config_dir)?;

        // the box of wall nodes, in cells of the level from the lower corner of the domain
        let dx = grid.dx(level);
        let origin = grid.min();
        let cells = grid.cells(level).map(|n| n as i64);
        let bb = mesh.bounding_box();
        let (bmin, bmax) = ([bb.min.x, bb.min.y, bb.min.z], [bb.max.x, bb.max.y, bb.max.z]);
        let mut lo = [0i64; 3];
        let mut n = [0usize; 3];
        let mut axes = [AxisKind::Open; 3];
        let mut periodic = [false; 3];
        for a in 0..3 {
            periodic[a] = boundary.face(DomainFace::ALL[2 * a]) == FaceCondition::Periodic;
            let c0 = ((bmin[a] - origin[a]) / dx).floor() as i64 - MARGIN;
            let c1 = ((bmax[a] - origin[a]) / dx).ceil() as i64 + MARGIN;
            if periodic[a] && c1 - c0 + 2 >= cells[a] {
                // the bodies span the periodic axis: the box takes all of it
                lo[a] = 0;
                n[a] = cells[a] as usize;
                axes[a] = AxisKind::Periodic;
                continue;
            }
            if !periodic[a] {
                // the boundary layer of the box (c0 - 1 and c1) lies inside the domain and
                // outside the absorbing layers
                for side in 0..2 {
                    let face = DomainFace::ALL[2 * a + side];
                    let keep = boundary.layer(face).map_or(0, |layer| {
                        let t = layer.thickness.max(layer.viscosity_thickness.unwrap_or(0.0));
                        (t / dx).ceil() as i64
                    });
                    let clear = if side == 0 { c0 - 1 - keep } else { cells[a] - 1 - keep - c1 };
                    if clear < 0 {
                        return Err(SimError::Unsupported(format!(
                            "[[geometry]]: the bodies are too close to the {face:?} face: {} more cells are needed between them and the face{} (the box of wall nodes keeps {MARGIN} cells and a boundary layer around them)",
                            -clear,
                            if keep > 0 { " and its absorbing layer" } else { "" }
                        )));
                    }
                }
            }
            lo[a] = c0;
            n[a] = (c1 - c0) as usize;
        }

        // nodes and table of the box
        let surface = Surface::new(&mesh, SurfaceOptions::default());
        let corner = [0, 1, 2].map(|a| origin[a] + lo[a] as f64 * dx);
        let frame = GridFrame::new(vec3(corner[0], corner[1], corner[2]), dx);
        let geo = WallGeometry::from_surface(&surface, &frame, FINE_CELLS, n, axes, |_| [0.0; 3]);
        let faces = axes.map(|k| match k {
            AxisKind::Periodic => [BoxFace::Periodic; 2],
            // not looked at: the box is a part of the level
            AxisKind::Open => [BoxFace::Outflow; 2],
        });
        let mut ref_params = lbm_ref::Params::new(params.nu, params.r_zeta);
        ref_params.omega2 = params.omega2;
        ref_params.sigma = params.sigma;
        ref_params.c_wale = params.c_wale;
        let mut sim = WallSim::new(geo, ref_params, faces, rule);
        // the frame of the patch origins (docs/spec/force.md 2.4, 5.2): the level's patch
        // origins are in the domain frame (Grid::level_origins), as the box's cells
        sim.set_cell_frame(CellFrame {
            lo,
            cells,
            periodic,
            pad: [0; 3],
        });
        let level_cell = |c: [i64; 3]| -> [i64; 3] {
            std::array::from_fn(|a| {
                let v = lo[a] + c[a];
                if periodic[a] { v.rem_euclid(cells[a]) } else { v }
            })
        };
        let slot_of = |c: [i64; 3]| -> Option<usize> {
            grid.locate(level, level_cell(c))
                .map(|(p, cell)| p * PATCH_CELLS + cell)
        };
        let mut table = sim
            .kernel_table_part(|c| slot_of(c).map_or(-1, |s| s as i64))
            .map_err(|e| SimError::Unsupported(format!("[[geometry]]: {e}")))?;
        table.n_patches = grid.level_patches(level);

        // every cell of the box and its boundary layer is a fluid cell of the domain; those
        // without fluid become solid
        let geo = sim.geometry();
        let (blo, bhi) = WallGeometry::cell_range(n, axes);
        let mut solid = Vec::new();
        for z in blo[2]..bhi[2] {
            for y in blo[1]..bhi[1] {
                for x in blo[0]..bhi[0] {
                    let c = [x, y, z];
                    let slot = slot_of(c).ok_or_else(|| {
                        SimError::Invalid(format!(
                            "[[geometry]]: cell {:?} of the box is outside the level",
                            level_cell(c)
                        ))
                    })?;
                    if flags[slot] != FLAG_FLUID {
                        return Err(SimError::Unsupported(format!(
                            "[[geometry]]: the box of wall nodes reaches cell {:?}, which is not a fluid cell of the domain",
                            level_cell(c)
                        )));
                    }
                    let inside = (0..3).all(|a| c[a] >= 0 && c[a] < n[a] as i64);
                    if inside && geo.nodes_of(c).is_empty() {
                        solid.push(slot);
                    }
                }
            }
        }

        // the secondary nodes and the first node of their cell
        let mut seeds = Vec::new();
        for (i, &b) in table.node.iter().enumerate() {
            let b = b as usize;
            if table.storage[b] < 0 {
                let first = geo.nodes_of(geo.nodes[b].cell).start;
                let j = table.table_of[first];
                if j < 0 {
                    return Err(SimError::Invalid(format!(
                        "[[geometry]]: the first node of split cell {:?} is not a wall node",
                        geo.nodes[b].cell
                    )));
                }
                seeds.push((i, j as usize));
            }
        }
        let volumes = table.node.iter().map(|&b| geo.nodes[b as usize].volume).collect();
        let law = table.law;
        Ok(Some(WallPlan {
            table,
            solid,
            seeds,
            volumes,
            law,
            box_cells: n,
        }))
    }

    /// Makes the cells of the box without fluid solid cells at rest (`solid_flag`, row 0 of
    /// the wall-velocity table).
    pub(crate) fn mark_solid(&self, flags: &mut [u8], solid_flag: u8) {
        for &s in &self.solid {
            flags[s] = solid_flag;
        }
    }

    /// Sets the wall-node bits of `host` (before its buffers go to the GPU).
    pub(crate) fn set_mask(&self, host: &mut HostLevel) -> Result<(), SimError> {
        let mask = wall_mask(&self.table.node_slot, host.n_patches())?;
        host.set_wall_mask(Some(mask))?;
        Ok(())
    }

    /// The wall level on the CPU, or on the GPU `device`.
    pub(crate) fn into_walls(self, gpu_device: Option<i32>) -> Result<Walls, SimError> {
        let ffi = ffi_table(&self.table);
        // SAFETY: the arrays of `ffi` are those of `self.table`, alive for the call; the
        // create functions copy them.
        let handle = match gpu_device {
            Some(device) => Handle::Gpu(unsafe { GpuWall::new(device, &ffi) }?),
            None => Handle::Cpu(unsafe { CpuWall::new(&ffi) }?),
        };
        Ok(Walls {
            handle,
            seeds: self.seeds,
            node_slot: self.table.node_slot.clone(),
            volumes: self.volumes,
            law: self.law,
            n_nodes: self.table.len(),
            n_secondary: self.table.n_secondary,
            solid_cells: self.solid.len(),
            box_cells: self.box_cells,
        })
    }
}

/// The wall rule of the surface model `surface`, which every `[[geometry]]` entry of
/// `config` must have; free-slip surfaces are refused.
pub fn surface_rule(config: &Config, surface: SurfaceModel) -> Result<WallRule, SimError> {
    let rule = match surface {
        SurfaceModel::NoSlip => WallRule::BounceBack,
        SurfaceModel::WallModel => WallRule::WallModel {
            law: Spalding::default(),
            y_min: Y_MIN,
        },
        SurfaceModel::FreeSlip => {
            return Err(SimError::Unsupported(
                "[[geometry]] surface = \"free_slip\"".into(),
            ));
        }
    };
    if let Some(g) = config.geometry.iter().find(|g| g.surface != surface) {
        return Err(SimError::Unsupported(format!(
            "[[geometry]] `{}`: bodies of different surface models in one run",
            g.file
        )));
    }
    Ok(rule)
}

/// The surfaces of all `[[geometry]]` entries placed in the domain, in m (outward normals).
/// Relative files are found in `config_dir`.
pub fn load_bodies(config: &Config, config_dir: &Path) -> Result<TriMesh, SimError> {
    let mut mesh = TriMesh::new(Vec::new(), Vec::new());
    for g in &config.geometry {
        if !(g.scale > 0.0) {
            return Err(SimError::Invalid(format!(
                "[[geometry]] `{}`: scale {} must be positive",
                g.file, g.scale
            )));
        }
        let path = g.resolved_file(config_dir);
        let loaded = load_mesh(
            &path,
            &LoadOptions {
                orient_outward: true,
                ..LoadOptions::default()
            },
        )
        .map_err(|e| SimError::Invalid(format!("[[geometry]] `{}`: {e}", path.display())))?;
        let mut body = loaded.mesh;
        for v in &mut body.vertices {
            let p = g.apply([v.x, v.y, v.z]);
            *v = vec3(p[0], p[1], p[2]);
        }
        mesh.append(&body);
    }
    if mesh.triangles.is_empty() {
        return Err(SimError::Invalid("[[geometry]]: the surfaces have no triangles".into()));
    }
    Ok(mesh)
}

/// The table in the layout of the C ABI; borrows the arrays of `t`.
pub fn ffi_table(t: &KernelTable) -> LbmWallTable {
    LbmWallTable {
        n_nodes: t.len() as i64,
        n_patches: t.n_patches as i64,
        n_secondary: t.n_secondary as i64,
        n_links: t.in_node.len() as i64,
        n_collected: t.col_dir.len() as i64,
        n_edges: t.adj_node.len() as i64,
        n_rows: t.uw.len() as i64,
        node_slot: t.node_slot.as_ptr(),
        kind: t.kind.as_ptr(),
        in_case: t.in_case.as_ptr(),
        in_start: t.in_start.as_ptr(),
        in_node: t.in_node.as_ptr(),
        in_w: t.in_w.as_ptr(),
        refl_w: t.refl_w.as_ptr(),
        col_start: t.col_start.as_ptr(),
        col_dir: t.col_dir.as_ptr(),
        col_vol: t.col_vol.as_ptr(),
        col_uw: t.col_uw.as_ptr(),
        uw_node: t.uw_node.as_ptr(),
        uw: t.uw.as_ptr().cast(),
        geom: t.geom.as_ptr().cast(),
        frame: t.frame.as_ptr().cast(),
        cap_inv: t.cap_inv.as_ptr().cast(),
        wall_y: t.wall_y.as_ptr(),
        area: t.area.as_ptr(),
        sample_ref: t.sample_ref.as_ptr(),
        sample_y: t.sample_y.as_ptr(),
        grad_ref: t.grad_ref.as_ptr().cast(),
        grad_wall: t.grad_wall.as_ptr().cast(),
        mass_g: t.mass_g.as_ptr().cast(),
        mass_vbar: t.mass_vbar.as_ptr(),
        adj_start: t.adj_start.as_ptr(),
        adj_node: t.adj_node.as_ptr(),
        adj_h: t.adj_h.as_ptr().cast(),
        out_slot: t.out_slot.as_ptr(),
        n_surfels: t.sf_owner.len() as i64,
        n_surfel_entries: t.sf_node.len() as i64,
        n_node_entries: t.nd_surfel.len() as i64,
        sf_owner: t.sf_owner.as_ptr(),
        sf_normal: t.sf_normal.as_ptr().cast(),
        sf_area: t.sf_area.as_ptr(),
        sf_start: t.sf_start.as_ptr(),
        sf_node: t.sf_node.as_ptr(),
        sf_dir: t.sf_dir.as_ptr(),
        sf_vol: t.sf_vol.as_ptr(),
        nd_start: t.nd_start.as_ptr(),
        nd_surfel: t.nd_surfel.as_ptr(),
        nd_dir: t.nd_dir.as_ptr(),
        nd_vol: t.nd_vol.as_ptr(),
        node_surfel: t.node_surfel.as_ptr(),
        node_cell: t.node_cell.as_ptr(),
    }
}

enum Handle {
    Cpu(CpuWall),
    Gpu(GpuWall),
}

/// The wall nodes of a level, on the device that holds the level.
pub(crate) struct Walls {
    handle: Handle,
    seeds: Vec<(usize, usize)>,
    /// Patch slot of every table node, `-1 - k` for secondary node `k`.
    node_slot: Vec<i64>,
    /// Fluid volume of every table node, in cells.
    volumes: Vec<f64>,
    law: Spalding,
    n_nodes: usize,
    n_secondary: usize,
    solid_cells: usize,
    box_cells: [usize; 3],
}

fn wrong_device(what: &str) -> SimError {
    SimError::Invalid(format!("wall nodes: {what} on a device that does not hold them"))
}

impl Walls {
    /// Wall nodes, of which secondary.
    pub(crate) fn nodes(&self) -> (usize, usize) {
        (self.n_nodes, self.n_secondary)
    }

    /// One line for the log.
    pub(crate) fn describe(&self) -> String {
        let [x, y, z] = self.box_cells;
        format!(
            "bodies: {} wall nodes ({} in split cells), {} solid cells, in a box of {x} x {y} x {z} cells",
            self.n_nodes, self.n_secondary, self.solid_cells
        )
    }

    /// The passes of the wall nodes at the points of one step, after those of `inner`, with
    /// the level's parameters of this step.
    pub(crate) fn step_hooks<'a, 'h>(
        &'a mut self,
        inner: &'a mut (dyn StepHooks + 'h),
        params: &Params,
    ) -> WallStep<'a, 'h> {
        let prm = wall_params(params, self.law.kappa, self.law.b);
        WallStep {
            inner,
            walls: self,
            prm,
        }
    }

    /// Gives every secondary node the populations of the first node of its cell: the start
    /// of a run from populations of the level alone (an initial state or a checkpoint). The
    /// level's `F_src` must hold them on the device of the walls.
    pub(crate) fn seed_secondary(
        &mut self,
        host: &mut HostLevel,
        gpu: Option<&mut GpuLevel>,
    ) -> Result<(), SimError> {
        if self.seeds.is_empty() {
            return Ok(());
        }
        let seeds = &self.seeds;
        let fill = |f: &mut [f64]| {
            for &(i, j) in seeds {
                let src: [f64; Q] = std::array::from_fn(|q| f[j * Q + q]);
                f[i * Q..i * Q + Q].copy_from_slice(&src);
            }
        };
        match &mut self.handle {
            Handle::Cpu(w) => {
                let mut f = w.get(host, LBM_WALL_BUF_F)?;
                fill(&mut f);
                w.set(host, LBM_WALL_BUF_F, &f)?;
            }
            Handle::Gpu(w) => {
                let gpu = gpu.ok_or_else(|| wrong_device("seeding"))?;
                let mut f = w.get(gpu, LBM_WALL_BUF_F)?;
                fill(&mut f);
                w.set(gpu, LBM_WALL_BUF_F, &f)?;
            }
        }
        Ok(())
    }

    /// The populations at time t of every table node, in table order.
    fn populations(
        &mut self,
        host: &mut HostLevel,
        gpu: Option<&mut GpuLevel>,
    ) -> Result<Vec<f64>, SimError> {
        Ok(match &mut self.handle {
            Handle::Cpu(w) => w.get(host, LBM_WALL_BUF_F)?,
            Handle::Gpu(w) => {
                let gpu = gpu.ok_or_else(|| wrong_device("reading"))?;
                w.get(gpu, LBM_WALL_BUF_F)?
            }
        })
    }

    fn gpu_stages(
        &mut self,
        gpu: &mut GpuLevel,
        stages: &[i32],
        prm: &LbmWallParams,
    ) -> Result<(), SimError> {
        let Handle::Gpu(w) = &mut self.handle else {
            return Err(wrong_device("a GPU pass"));
        };
        for &s in stages {
            w.stage(gpu, s, prm)?;
        }
        Ok(())
    }

    fn cpu_stages(
        &mut self,
        host: &mut HostLevel,
        stages: &[i32],
        prm: &LbmWallParams,
    ) -> Result<(), SimError> {
        let Handle::Cpu(w) = &mut self.handle else {
            return Err(wrong_device("a CPU pass"));
        };
        for &s in stages {
            w.stage(host, s, prm)?;
        }
        Ok(())
    }
}

/// [`StepHooks`] of one step: those of `inner`, then the wall stages.
pub(crate) struct WallStep<'a, 'h> {
    inner: &'a mut (dyn StepHooks + 'h),
    walls: &'a mut Walls,
    prm: LbmWallParams,
}

impl StepHooks for WallStep<'_, '_> {
    fn gpu_after_macro(&mut self, gpu: &mut GpuLevel) -> Result<(), SimError> {
        self.inner.gpu_after_macro(gpu)
    }

    fn gpu_after_m_exchange(&mut self, gpu: &mut GpuLevel) -> Result<(), SimError> {
        self.inner.gpu_after_m_exchange(gpu)?;
        self.walls.gpu_stages(gpu, &STAGES_BEFORE_COLLISION, &self.prm)
    }

    fn gpu_after_border_push(&mut self, gpu: &mut GpuLevel) -> Result<(), SimError> {
        self.inner.gpu_after_border_push(gpu)
    }

    fn gpu_after_interior_push(&mut self, gpu: &mut GpuLevel) -> Result<(), SimError> {
        self.inner.gpu_after_interior_push(gpu)?;
        self.walls.gpu_stages(gpu, &STAGES_AFTER_COLLISION, &self.prm)
    }

    fn gpu_after_f_exchange(&mut self, gpu: &mut GpuLevel) -> Result<(), SimError> {
        self.inner.gpu_after_f_exchange(gpu)?;
        self.walls.gpu_stages(gpu, &[LBM_WALL_STAGE_SWAP], &self.prm)
    }

    fn cpu_after_m_exchange(
        &mut self,
        host: &mut HostLevel,
        stepper: &CpuStepper,
    ) -> Result<(), SimError> {
        self.inner.cpu_after_m_exchange(host, stepper)?;
        self.walls.cpu_stages(host, &STAGES_BEFORE_COLLISION, &self.prm)
    }

    fn cpu_after_push(
        &mut self,
        host: &mut HostLevel,
        stepper: &CpuStepper,
        part: CpuPart,
    ) -> Result<(), SimError> {
        self.inner.cpu_after_push(host, stepper, part)?;
        match part {
            CpuPart::All => self.walls.cpu_stages(host, &STAGES_AFTER_COLLISION, &self.prm),
            // a level shared by the two devices is refused when the walls are built
            CpuPart::Border | CpuPart::Interior => Err(wrong_device("a part of a shared level")),
        }
    }

    fn cpu_after_f_exchange(
        &mut self,
        host: &mut HostLevel,
        stepper: &CpuStepper,
    ) -> Result<(), SimError> {
        self.inner.cpu_after_f_exchange(host, stepper)?;
        self.walls.cpu_stages(host, &[LBM_WALL_STAGE_SWAP], &self.prm)
    }
}

impl Simulation {
    /// Wall nodes of `level`, and how many of them are second or later nodes of a cell a
    /// body splits; `None` without bodies.
    pub fn wall_nodes(&self, level: usize) -> Option<(usize, usize)> {
        self.levels[level].walls.as_ref().map(Walls::nodes)
    }

    /// One line on the bodies of `level` for the log; `None` without bodies.
    pub fn bodies_summary(&self, level: usize) -> Option<String> {
        self.levels[level].walls.as_ref().map(Walls::describe)
    }

    /// Mass above the rest state of the fluid of `level`: every fluid cell once, except
    /// that the cells of wall nodes count each of their nodes with its fluid volume
    /// (`docs/spec/wall.md` 2), the sum the wall stages keep. Without bodies, the mass of
    /// [`Simulation::mass_and_momentum`]. Waits for the devices.
    pub fn mass_with_bodies(&mut self, level: usize) -> Result<f64, SimError> {
        self.sync_distributions()?;
        if self.levels[level].walls.is_none() {
            return Ok(self.mass_and_momentum(level).0);
        }
        let lv = &mut self.levels[level];
        let Some(walls) = lv.walls.as_mut() else {
            return Err(wrong_device("reading"));
        };
        let f = walls.populations(&mut lv.host, lv.gpu.as_mut())?;
        let mut sum = Dd::default();
        let mut wall_cell = vec![false; lv.view_flags.len()];
        for (i, &s) in walls.node_slot.iter().enumerate() {
            if s >= 0 {
                wall_cell[s as usize] = true;
            }
            for x in &f[i * Q..i * Q + Q] {
                sum.add(walls.volumes[i] * x);
            }
        }
        for p in 0..lv.host.n_patches() {
            for c in 0..PATCH_CELLS {
                let slot = p * PATCH_CELLS + c;
                if lv.view_flags[slot] != FLAG_FLUID || wall_cell[slot] {
                    continue;
                }
                for x in lv.host.cell_df(p, c) {
                    sum.add(x);
                }
            }
        }
        Ok(sum.value())
    }
}
