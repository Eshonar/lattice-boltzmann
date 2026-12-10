//! Multi-level grids (milestone M5): the refinement levels of an `lbm-mesh` topology stepped
//! together, coupled as `docs/spec/coupling.md` prescribes, on the CPU or on a GPU with the
//! same results bit for bit.
//!
//! One step of level `l` (from time t to t + dt_l), the `sub`-th (0 or 1) of the step of
//! level `l - 1` that contains it:
//! 1. phase (a) of level `l`: M at time t on every patch of the level;
//! 2. the ghost patches of level `l + 1` are rebuilt from that M (coarse to fine);
//! 3. phase (b) of level `l` and the buffer swap: level `l` at t + dt_l;
//! 4. refluxing, fine pass `sub` of the interface with level `l - 1`;
//! 5. refluxing, coarse pass of the interface with level `l + 1`;
//! 6. two steps of level `l + 1`, recursively;
//! 7. the covered patches of level `l` are rebuilt from level `l + 1`, now also at
//!    t + dt_l (fine to coarse);
//! 8. refluxing: the interface cells of level `l` take the correction of the step.
//!
//! The ghost layer of the fine level is one patch (four cells): in two fine steps the cells
//! that the missing data beyond it spoils reach the layer's inner edge and no further. The
//! covered layer of the coarse level is also one patch and is spoilt two cells deep in a
//! coarse step. Both are rebuilt before they are read again; the refluxing passes read only
//! the slots that real cells wrote or that real cells read in the same step.
//!
//! Lattice units: every level has its own, with the same speed unit (dx / dt does not change
//! with the level). Going one level finer halves the cell and the time step, so the lattice
//! viscosity doubles and the body-force acceleration halves; density and velocity keep their
//! values. Positions handed to and from this crate are in level-0 cells.

use std::ops::Range;

use lbm_core::{C, PATCH_CELLS};
use lbm_kernels::coupling::{
    CoveredLinks, GhostLinks, GpuCoupling, REFLUX_K, RefluxLinks, prolong, rebuild_cell_about,
    reflux_apply, reflux_coarse, reflux_fine, restrict,
};
use lbm_kernels::force::{Force, ForceStep};
use lbm_kernels::{CpuStepper, GpuLevel, HostLevel, KernelError, NbrIx, Params, Storage};
use lbm_mesh::{NBR_OFFSETS, PatchKey, Topology};

pub mod reference;

#[derive(Debug, thiserror::Error)]
pub enum AmrError {
    #[error(transparent)]
    Kernel(#[from] KernelError),
    #[error("{0}")]
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, AmrError>;

/// Density deviation, velocity and their gradients at a point, the gradients per level-0
/// cell: what [`MultiLevel::init`] builds each cell from.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CellState {
    pub drho: f64,
    pub u: [f64; 3],
    /// `grad[a][b] = d u_b / d x_a`, per level-0 cell.
    pub grad: [[f64; 3]; 3],
    /// `d rho / d x_a`, per level-0 cell.
    pub grho: [f64; 3],
}

impl CellState {
    /// A state at rest with the density deviation `drho` and no gradients.
    pub fn uniform(drho: f64, u: [f64; 3]) -> Self {
        CellState {
            drho,
            u,
            ..CellState::default()
        }
    }
}

/// What the refluxing (`coupling.md` section 7) corrects at the end of each coarse step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reflux {
    /// No correction: the coupling is not conservative.
    Off,
    /// The mass of the real cells of all levels is conserved.
    Mass,
    /// Mass and momentum are conserved.
    #[default]
    MassMomentum,
}

/// Where the levels are computed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Device {
    /// On the CPU, in the host buffers.
    #[default]
    Cpu,
    /// On the CUDA device with this index; the host buffers are copies made by
    /// [`MultiLevel::download`].
    Gpu(i32),
}

/// One refinement level: its buffers, its lattice-unit parameters and its links to the
/// neighbouring levels. Patches are in the topology's order, `[real | ghost | covered]`.
pub struct Level {
    pub host: HostLevel,
    /// The device copy of the buffers when the levels run on a GPU.
    pub gpu: Option<GpuLevel>,
    pub params: Params,
    pub keys: Vec<PatchKey>,
    pub real: Range<usize>,
    pub ghost: Range<usize>,
    pub covered: Range<usize>,
    /// The ghost patches and where they lie in the level above (empty on level 0).
    pub ghost_links: GhostLinks,
    /// The covered patches and their children in the level below (empty on the finest).
    pub covered_links: CoveredLinks,
    /// The interface with the level below for the refluxing (empty on the finest).
    pub reflux_links: RefluxLinks,
    /// Reflux accumulators of the interface with the level below (CPU runs).
    reflux_acc: Vec<f64>,
    /// The device tables of the pair with the level below (GPU runs, not on the finest).
    coupling: Option<GpuCoupling>,
}

impl Level {
    /// Edge of a cell in level-0 cells.
    pub fn dx(&self) -> f64 {
        1.0 / (1u64 << self.keys.first().map_or(0, |k| k.level)) as f64
    }

    /// Centre of cell `c` of patch `p`, in level-0 cells.
    pub fn centre(&self, p: usize, c: usize) -> [f64; 3] {
        let k = self.keys[p];
        let dx = 1.0 / (1u64 << k.level) as f64;
        let cell = [c & 3, (c >> 2) & 3, c >> 4];
        [0, 1, 2].map(|a| (4.0 * k.coords[a] as f64 + cell[a] as f64 + 0.5) * dx)
    }

    /// Density deviation and velocity of a cell from its stored distribution in the host
    /// buffers: what phase (a) would compute now, u = kick(w) (`docs/spec/force.md` 2.1).
    pub fn macro_now(&self, p: usize, c: usize) -> [f64; 4] {
        let (drho, _, u) = self.state_now(p, c);
        [drho, u[0], u[1], u[2]]
    }

    /// Density deviation, stored velocity w = j / rho and collision velocity u = kick(w) at the
    /// cell's centre with the level's force (`docs/spec/force.md` 2.1, 2.4).
    pub fn state_now(&self, p: usize, c: usize) -> (f64, [f64; 3], [f64; 3]) {
        let df = self.host.cell_df(p, c);
        let mut drho = 0.0;
        let mut j = [0.0f64; 3];
        for (q, v) in df.iter().enumerate() {
            drho += v;
            for a in 0..3 {
                j[a] += C[q][a] as f64 * v;
            }
        }
        let rho = 1.0 + drho;
        let w = [j[0] / rho, j[1] / rho, j[2] / rho];
        let f = &self.params.force;
        let (cp, cn) = f.fields(self.centre(p, c));
        (drho, w, f.kick(cp, cn, w))
    }

    /// V = pend(w) of a cell: its velocity at the time of the stored distribution
    /// (`docs/spec/force.md` 2.1).
    pub fn velocity_now(&self, p: usize, c: usize) -> [f64; 3] {
        let (_, w, _) = self.state_now(p, c);
        let f = &self.params.force;
        let (cp, _) = f.fields(self.centre(p, c));
        f.pend(cp, w)
    }

    fn gpu_mut(&mut self) -> Result<&mut GpuLevel> {
        self.gpu
            .as_mut()
            .ok_or_else(|| AmrError::Invalid("the level has no GPU buffers".into()))
    }
}

/// True when `f` carries a body force (`docs/spec/force.md` 2.4): a position or velocity part,
/// or a uniform part of the step or of the previous one. Without one the coupling takes the
/// paths of a run without a force.
pub fn forced(f: &ForceStep) -> bool {
    f.kind != 0 || f.now.a0.iter().chain(&f.prev.a0).any(|&a| a != 0.0)
}

/// The parameters of level `level` for the level-0 parameters `p0`: viscosity times 2^level,
/// the force descriptor at the level (`force.md` 5.2), the rest as given.
pub fn level_params(p0: &Params, level: usize) -> Result<Params> {
    if p0.omega2.is_some() {
        return Err(AmrError::Invalid(
            "a bulk rate given directly (omega2) cannot be carried to other levels: give r_zeta"
                .into(),
        ));
    }
    let s = (1u64 << level) as f64;
    Ok(Params {
        nu: p0.nu * s,
        force: p0.force.at_level(level).map_err(|e| AmrError::Invalid(e.to_string()))?,
        ..*p0
    })
}

/// The levels of a topology, stepped together.
pub struct MultiLevel {
    pub levels: Vec<Level>,
    topology: Topology,
    stepper: CpuStepper,
    device: Device,
    steps: u64,
    fallback_cells: u64,
    poison: bool,
    restriction: Option<RestrictFn>,
    reflux: Reflux,
}

/// A fine-to-coarse operator in place of the kernel's: `(fine, coarse)`, both at the same
/// time, writes the covered patches of `coarse` (CPU runs only).
pub type RestrictFn = fn(&Level, &mut Level) -> Result<()>;

/// Sums over the interface cells of a level pair of the reflux accumulators of the last
/// coarse step: what the coarse real cells took from the covered cells (`coarse`: mass and
/// momentum) and what the fine real cells took from the ghost cells (`fine`, in coarse cell
/// volumes). The correction of the step is `-(coarse + fine)`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RefluxBalance {
    pub coarse: [f64; 4],
    pub fine: [f64; 4],
}

impl MultiLevel {
    /// Buffers for every level of `topo`, all cells at rest, computed on the CPU. `flag(key,
    /// cell)` gives the flag of a cell (`lbm_core::FLAG_FLUID` for fluid), `wall_u` the wall
    /// table of every level, `p0` the parameters of level 0. Computes on `threads` threads.
    /// The refluxing is [`Reflux::MassMomentum`].
    pub fn new(
        topo: &Topology,
        storage: Storage,
        p0: &Params,
        wall_u: Vec<[f64; 3]>,
        flag: impl Fn(PatchKey, usize) -> u8,
        threads: usize,
    ) -> Result<Self> {
        let n_levels = topo.num_levels();
        let mut levels = Vec::with_capacity(n_levels);
        for l in 0..n_levels {
            let range = topo.level_range(l);
            let base = range.start as usize;
            let n = (range.end - range.start) as usize;
            let local = |r: Range<u32>| r.start as usize - base..r.end as usize - base;
            let keys: Vec<PatchKey> = (range.start..range.end).map(|p| topo.key(p)).collect();
            let mut host = HostLevel::new(n, storage, wall_u.clone())?;
            host.nbr_mut().copy_from_slice(&topo.nbr_local(l));
            {
                let flags = host.flags_mut();
                for (p, &k) in keys.iter().enumerate() {
                    for c in 0..PATCH_CELLS {
                        flags[p * PATCH_CELLS + c] = flag(k, c);
                    }
                }
            }
            host.validate()?;
            // the patch origins of the body force (docs/spec/force.md 2.4)
            host.set_origin(Some(keys.iter().flat_map(|k| k.coords.map(|v| v as i32)).collect()))?;
            let ghost = local(topo.ghost_range(l));
            let covered = local(topo.covered_range(l));
            let ghost_links = if l == 0 {
                GhostLinks::default()
            } else {
                GhostLinks {
                    first: ghost.start as u64,
                    src: topo.ghost_src_local(l),
                    octant: keys[ghost.clone()]
                        .iter()
                        .map(|k| {
                            ((k.coords[0] & 1)
                                | ((k.coords[1] & 1) << 1)
                                | ((k.coords[2] & 1) << 2)) as u8
                        })
                        .collect(),
                }
            };
            let covered_links = if l + 1 == n_levels {
                CoveredLinks::default()
            } else {
                CoveredLinks {
                    first: covered.start as u64,
                    children: topo.covered_children_local(l),
                }
            };
            levels.push(Level {
                host,
                gpu: None,
                params: level_params(p0, l)?,
                keys,
                real: local(topo.real_range(l)),
                ghost,
                covered,
                ghost_links,
                covered_links,
                reflux_links: RefluxLinks::default(),
                reflux_acc: Vec::new(),
                coupling: None,
            });
        }
        // the interface of each level pair, from the coarse side
        for l in 0..n_levels.saturating_sub(1) {
            let (upper, lower) = levels.split_at_mut(l + 1);
            let (coarse, fine) = (&mut upper[l], &lower[0]);
            let to_u64 = |r: &Range<usize>| r.start as u64..r.end as u64;
            coarse.reflux_links = RefluxLinks::new(
                coarse.host.nbr(),
                to_u64(&coarse.real),
                to_u64(&coarse.covered),
                &fine.ghost_links,
                to_u64(&fine.real),
            );
            coarse.reflux_acc = vec![0.0; coarse.reflux_links.acc_len()];
        }
        let ml = MultiLevel {
            levels,
            topology: topo.clone(),
            stepper: CpuStepper::new(threads)?,
            device: Device::Cpu,
            steps: 0,
            fallback_cells: 0,
            poison: false,
            restriction: None,
            reflux: Reflux::default(),
        };
        ml.check_interfaces()?;
        Ok(ml)
    }

    /// Checks that the refluxing sees every crossing: each ghost patch with a real fine
    /// patch among its neighbours lies in an interface patch of the coarse level. The
    /// crossings it holds are charged to that patch.
    fn check_interfaces(&self) -> Result<()> {
        for l in 1..self.levels.len() {
            let (coarse, fine) = (&self.levels[l - 1], &self.levels[l]);
            let nbr = fine.host.nbr();
            let links = &coarse.reflux_links;
            for (i, (&src, &oct)) in fine
                .ghost_links
                .src
                .iter()
                .zip(&fine.ghost_links.octant)
                .enumerate()
            {
                let g = fine.ghost_links.first as usize + i;
                let near_real = nbr[g * 27..g * 27 + 27]
                    .iter()
                    .any(|&q| q >= 0 && fine.real.contains(&(q as usize)));
                if !near_real {
                    continue;
                }
                let listed = links
                    .patches
                    .iter()
                    .position(|&p| p == src)
                    .is_some_and(|j| links.children[j * 8 + oct as usize] == g as NbrIx);
                if !listed {
                    return Err(AmrError::Invalid(format!(
                        "level {l}: ghost patch {g} touches real patches, but its coarse \
                         patch {src} has no covered neighbour"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Moves the computation to CUDA device `device`: every level's buffers are uploaded,
    /// and the tables of each level pair. Steps then run on the device; the host buffers keep
    /// their state until [`MultiLevel::download`]. A replacement fine-to-coarse operator
    /// ([`MultiLevel::set_restriction`]) is not available there.
    pub fn to_gpu(&mut self, device: i32) -> Result<()> {
        if self.device != Device::Cpu {
            return Err(AmrError::Invalid("the levels are on a GPU already".into()));
        }
        for level in &mut self.levels {
            level.gpu = Some(GpuLevel::from_host(device, &mut level.host)?);
        }
        for l in 0..self.levels.len().saturating_sub(1) {
            let (upper, lower) = self.levels.split_at_mut(l + 1);
            let (coarse, fine) = (&mut upper[l], &mut lower[0]);
            let cg = coarse.gpu.as_mut().expect("uploaded above");
            let fg = fine.gpu.as_mut().expect("uploaded above");
            coarse.coupling = Some(GpuCoupling::new(
                cg,
                fg,
                &fine.ghost_links,
                &coarse.covered_links,
                &coarse.reflux_links,
            )?);
        }
        self.device = Device::Gpu(device);
        Ok(())
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Copies `F_src` of every level from the device into the host buffers (nothing on the
    /// CPU), so that [`MultiLevel::sample`], [`MultiLevel::mass`] and the host buffers show
    /// the current state.
    pub fn download(&mut self) -> Result<()> {
        for level in &mut self.levels {
            if let Some(g) = level.gpu.as_mut() {
                let n = level.host.n_patches();
                g.download_f(&mut level.host, 0..n)?;
            }
        }
        Ok(())
    }

    /// A check of the coupling: with `on`, every step fills the fluid cells of the ghost
    /// patches with NaN before they are rebuilt from the coarse level, and those of the
    /// covered patches after the coarse step that leaves them stale. Real cells must come
    /// out bit for bit as without it.
    pub fn set_poison(&mut self, on: bool) {
        self.poison = on;
    }

    /// Replaces the fine-to-coarse operator of the kernels by `f` (for experiments and
    /// reference checks, see [`reference`]); `None` goes back to the kernels. CPU runs only.
    pub fn set_restriction(&mut self, f: Option<RestrictFn>) {
        self.restriction = f;
    }

    /// What the refluxing corrects from the next step on.
    pub fn set_reflux(&mut self, reflux: Reflux) {
        self.reflux = reflux;
    }

    pub fn reflux(&self) -> Reflux {
        self.reflux
    }

    pub fn topology(&self) -> &Topology {
        &self.topology
    }

    /// Level-0 steps done.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Fine cells rebuilt so far whose coarse stencil was incomplete (`coupling.md`
    /// section 3); zero on a grid that satisfies [`MultiLevel::stencil_violations`]. On a
    /// GPU this waits for the device.
    pub fn fallback_cells(&mut self) -> Result<u64> {
        let mut n = self.fallback_cells;
        for l in 0..self.levels.len().saturating_sub(1) {
            let (upper, lower) = self.levels.split_at_mut(l + 1);
            if let (Some(cp), Some(fg)) = (upper[l].coupling.as_mut(), lower[0].gpu.as_mut()) {
                n += cp.fallback_cells(fg)?;
            }
        }
        Ok(n)
    }

    /// The reflux balance of each level pair `(l, l + 1)` over the last step of level `l`
    /// (see [`RefluxBalance`]), the fine part in coarse cell volumes. Zero entries while the
    /// refluxing is off.
    pub fn reflux_balance(&mut self) -> Result<Vec<RefluxBalance>> {
        let mut out = Vec::new();
        let pairs = self.levels.len().saturating_sub(1);
        for level in self.levels.iter_mut().take(pairs) {
            let acc = match (level.coupling.as_mut(), level.gpu.as_mut()) {
                (Some(cp), Some(g)) => cp.reflux_acc(g)?,
                _ => level.reflux_acc.clone(),
            };
            let mut b = RefluxBalance::default();
            for i in 0..level.reflux_links.len() {
                for k in 0..4 {
                    let base = (i * REFLUX_K + k) * PATCH_CELLS;
                    let fine = (i * REFLUX_K + 4 + k) * PATCH_CELLS;
                    for c in 0..PATCH_CELLS {
                        b.coarse[k] += acc[base + c];
                        b.fine[k] += 0.125 * acc[fine + c];
                    }
                }
            }
            out.push(b);
        }
        Ok(out)
    }

    /// The correction of the last step of level `l` for every interface cell of the pair
    /// `(l, l + 1)`: the cell's centre in level-0 cells and `[dm, dj_x, dj_y, dj_z]` in its
    /// own cell volume, `-(coarse + fine / 8)` (`coupling.md` 7.3). The momentum part is
    /// reported in [`Reflux::Mass`] too, where it is not applied; all zero while the
    /// refluxing is off. On a GPU this waits for the device.
    pub fn reflux_corrections(&mut self, l: usize) -> Result<Vec<([f64; 3], [f64; 4])>> {
        let pairs = self.levels.len().saturating_sub(1);
        let level = self
            .levels
            .get_mut(l)
            .filter(|_| l < pairs)
            .ok_or_else(|| AmrError::Invalid(format!("no level pair ({l}, {})", l + 1)))?;
        let acc = match (level.coupling.as_mut(), level.gpu.as_mut()) {
            (Some(cp), Some(g)) => cp.reflux_acc(g)?,
            _ => level.reflux_acc.clone(),
        };
        let mut out = Vec::new();
        for (i, &p) in level.reflux_links.patches.iter().enumerate() {
            for c in 0..PATCH_CELLS {
                let k = |k: usize| acc[(i * REFLUX_K + k) * PATCH_CELLS + c];
                let corr = [0, 1, 2, 3].map(|a| -(k(a) + 0.125 * k(4 + a)));
                out.push((level.centre(p as usize, c), corr));
            }
        }
        Ok(out)
    }

    /// Coarse patches that a ghost's interpolation stencil reaches and that are not real or
    /// covered (missing, or a ghost of the coarse level, which is not valid at every fine
    /// step): `(level of the ghost, ghost patch, coarse slot)`. The stencil of a ghost in
    /// octant `o` reaches two coarse patches per axis: the parent and its neighbour on the
    /// side of the octant.
    pub fn stencil_violations(&self) -> Vec<(usize, usize, usize)> {
        let mut bad = Vec::new();
        for l in 1..self.levels.len() {
            let (coarse, fine) = (&self.levels[l - 1], &self.levels[l]);
            let nbr = coarse.host.nbr();
            for (i, (&src, &oct)) in fine
                .ghost_links
                .src
                .iter()
                .zip(&fine.ghost_links.octant)
                .enumerate()
            {
                for (slot, off) in NBR_OFFSETS.iter().enumerate() {
                    let reached = (0..3).all(|a| {
                        let o = (oct >> a) & 1;
                        off[a] == 0 || off[a] == if o == 0 { -1 } else { 1 }
                    });
                    if !reached {
                        continue;
                    }
                    let q = nbr[src as usize * 27 + slot];
                    let ok = q >= 0
                        && (coarse.real.contains(&(q as usize))
                            || coarse.covered.contains(&(q as usize)));
                    if !ok {
                        bad.push((l, fine.ghost_links.first as usize + i, slot));
                    }
                }
            }
        }
        bad
    }

    /// Builds every fluid cell of every patch (real, ghost and covered) from the state
    /// `field` gives at its centre (`reconstruct.md`), in the lattice units of its level.
    /// On a GPU the result is uploaded.
    pub fn init(&mut self, field: impl Fn([f64; 3]) -> CellState) -> Result<()> {
        for level in &mut self.levels {
            let dx = level.dx();
            for p in 0..level.keys.len() {
                for c in 0..PATCH_CELLS {
                    if level.host.flags()[p * PATCH_CELLS + c] != lbm_core::FLAG_FLUID {
                        continue;
                    }
                    let x = level.centre(p, c);
                    let s = field(x);
                    let grad = s.grad.map(|row| row.map(|g| g * dx));
                    let grho = s.grho.map(|g| g * dx);
                    // the state holds V = s.u (docs/spec/force.md 3): w = unpend(V) at the
                    // cell's centre, u = kick(w)
                    let f = &level.params.force;
                    let (w, u) = if forced(f) {
                        let (cp, cn) = f.fields(x);
                        let w = f.unpend(cp, s.u);
                        (w, f.kick(cp, cn, w))
                    } else {
                        (s.u, s.u)
                    };
                    let df = rebuild_cell_about(&level.params, s.drho, u, w, &grad, grho)?;
                    level.host.set_cell_df(p, c, &df);
                }
            }
            if let Some(g) = level.gpu.as_mut() {
                let n = level.host.n_patches();
                g.upload_f(&level.host, 0..n)?;
            }
        }
        Ok(())
    }

    /// The body force of the coming level-0 steps (`docs/spec/force.md` 4): level `l` takes
    /// `now0` made at its level ([`Force::at_level`]) after the force its stored distributions
    /// carry, which each step of the level then moves on (`prev <- now`).
    pub fn set_force(&mut self, now0: &Force) -> Result<()> {
        for (l, level) in self.levels.iter_mut().enumerate() {
            level.params.force = ForceStep::new(&now0.at_level(l), &level.params.force.prev, l)
                .map_err(KernelError::from)?;
        }
        Ok(())
    }

    /// One step of level 0, with two steps of level 1 inside it, and so on.
    pub fn step(&mut self) -> Result<()> {
        if self.restriction.is_some() && self.device != Device::Cpu {
            return Err(AmrError::Invalid(
                "a replacement fine-to-coarse operator runs on the CPU only".into(),
            ));
        }
        self.step_level(0, 0)?;
        self.steps += 1;
        Ok(())
    }

    fn step_level(&mut self, l: usize, sub: u32) -> Result<()> {
        let gpu = self.device != Device::Cpu;
        let reflux = self.reflux != Reflux::Off;
        let has_finer = l + 1 < self.levels.len();
        // 1, 2: macro pass, then the ghosts of the level below
        {
            let (upper, lower) = self.levels.split_at_mut(l + 1);
            let level = &mut upper[l];
            if gpu {
                let params = level.params;
                level.gpu_mut()?.macro_pass(&params)?;
            } else {
                self.stepper.macro_pass(&mut level.host, &level.params)?;
            }
            if let Some(fine) = lower.first_mut() {
                if self.poison {
                    poison(fine, fine.ghost.clone())?;
                }
                if gpu {
                    let cp = level.coupling.as_mut().expect("made by to_gpu");
                    let cg = level.gpu.as_mut().expect("on the GPU");
                    let fg = fine.gpu.as_mut().expect("on the GPU");
                    cp.prolong(cg, fg, &fine.params, &level.params)?;
                } else {
                    self.fallback_cells += prolong(
                        &level.host,
                        &level.params,
                        &mut fine.host,
                        &fine.params,
                        &fine.ghost_links,
                    )?;
                }
            }
            // 3: phase (b) and swap
            if gpu {
                let params = level.params;
                let g = level.gpu_mut()?;
                g.collide_push(&params)?;
                g.swap()?;
            } else {
                self.stepper.collide_push(&mut level.host, &level.params)?;
                level.host.swap();
            }
            // the stored distributions now carry this step's force (force.md 4)
            let f = level.params.force;
            level.params.force = ForceStep::new(&f.now, &f.now, l).map_err(KernelError::from)?;
        }
        // 4: fine pass of the interface with the level above
        if reflux && l > 0 {
            let (upper, lower) = self.levels.split_at_mut(l);
            let (coarse, fine) = (&mut upper[l - 1], &mut lower[0]);
            if gpu {
                let cp = coarse.coupling.as_mut().expect("made by to_gpu");
                let cg = coarse.gpu.as_mut().expect("on the GPU");
                let fg = fine.gpu.as_mut().expect("on the GPU");
                cp.reflux_fine(cg, fg, &fine.params, sub)?;
            } else {
                reflux_fine(
                    &self.stepper,
                    &coarse.host,
                    &fine.host,
                    &fine.params,
                    &coarse.reflux_links,
                    sub,
                    &mut coarse.reflux_acc,
                )?;
            }
        }
        if has_finer {
            // 5: coarse pass of the interface with the level below
            if reflux {
                let (upper, lower) = self.levels.split_at_mut(l + 1);
                let (coarse, fine) = (&mut upper[l], &mut lower[0]);
                if gpu {
                    let cp = coarse.coupling.as_mut().expect("made by to_gpu");
                    let cg = coarse.gpu.as_mut().expect("on the GPU");
                    let fg = fine.gpu.as_mut().expect("on the GPU");
                    cp.reflux_coarse(cg, fg, &coarse.params)?;
                } else {
                    reflux_coarse(
                        &self.stepper,
                        &coarse.host,
                        &fine.host,
                        &coarse.params,
                        &coarse.reflux_links,
                        &mut coarse.reflux_acc,
                    )?;
                }
            }
            if self.poison {
                let level = &mut self.levels[l];
                let covered = level.covered.clone();
                poison(level, covered)?;
            }
            // 6: two steps of the level below
            self.step_level(l + 1, 0)?;
            self.step_level(l + 1, 1)?;
            // 7, 8: covered patches, then the correction
            let (upper, lower) = self.levels.split_at_mut(l + 1);
            let (coarse, fine) = (&mut upper[l], &mut lower[0]);
            if gpu {
                let cp = coarse.coupling.as_mut().expect("made by to_gpu");
                let cg = coarse.gpu.as_mut().expect("on the GPU");
                let fg = fine.gpu.as_mut().expect("on the GPU");
                cp.restrict(cg, fg, &fine.params, &coarse.params)?;
                if reflux {
                    let momentum = self.reflux == Reflux::MassMomentum;
                    cp.reflux_apply(cg, fg, &coarse.params, momentum)?;
                }
            } else {
                match self.restriction {
                    Some(f) => f(fine, coarse)?,
                    None => restrict(
                        &fine.host,
                        &fine.params,
                        &mut coarse.host,
                        &coarse.params,
                        &coarse.covered_links,
                    )?,
                }
                if reflux {
                    reflux_apply(
                        &self.stepper,
                        &mut coarse.host,
                        &fine.host,
                        &coarse.params,
                        &coarse.reflux_links,
                        self.reflux == Reflux::MassMomentum,
                        &mut coarse.reflux_acc,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// The real cell that holds a point given in level-0 cells: `(level, patch, cell)`.
    pub fn locate(&self, x: [f64; 3]) -> Option<(usize, usize, usize)> {
        let g = self.topology.locate(x.map(|v| v / 4.0))?;
        let l = self.topology.level_of(g);
        let p = (g - self.topology.level_range(l).start) as usize;
        let k = self.levels[l].keys[p];
        let s = (1u64 << l) as f64;
        let cell = [0, 1, 2].map(|a| {
            let i = (x[a] * s).floor() as i64 - 4 * k.coords[a] as i64;
            i.clamp(0, 3) as usize
        });
        Some((l, p, cell[0] + 4 * cell[1] + 16 * cell[2]))
    }

    /// The real cell that holds `x` (level-0 cells): its centre, and its density deviation
    /// and velocity, from the host buffers (on a GPU, call [`MultiLevel::download`] first).
    pub fn sample(&self, x: [f64; 3]) -> Option<([f64; 3], [f64; 4])> {
        let (l, p, c) = self.locate(x)?;
        let level = &self.levels[l];
        Some((level.centre(p, c), level.macro_now(p, c)))
    }

    /// Mass deviation of the real fluid cells, sum of `drho` times the cell volume in
    /// level-0 cells, from the host buffers.
    pub fn mass(&self) -> f64 {
        self.mass_momentum().0
    }

    /// Mass deviation and momentum (`sum c_q df_q` times the cell volume, level-0 cells) of
    /// the real fluid cells, from the host buffers. Every sum is compensated (Neumaier), so a
    /// momentum of many cells in a uniform flow is measured to the rounding of the total, not
    /// to that of every cell added to it.
    pub fn mass_momentum(&self) -> (f64, [f64; 3]) {
        let mut total = Sum::default();
        let mut mom = [Sum::default(); 3];
        for level in &self.levels {
            let vol = level.dx().powi(3);
            for p in level.real.clone() {
                for c in 0..PATCH_CELLS {
                    if level.host.flags()[p * PATCH_CELLS + c] == lbm_core::FLAG_FLUID {
                        let df = level.host.cell_df(p, c);
                        for (q, v) in df.iter().enumerate() {
                            total.add(v * vol);
                            for a in 0..3 {
                                if C[q][a] != 0 {
                                    mom[a].add(C[q][a] as f64 * v * vol);
                                }
                            }
                        }
                    }
                }
            }
        }
        (total.value(), mom.map(Sum::value))
    }
}

/// Compensated (Neumaier) summation.
#[derive(Clone, Copy, Default)]
struct Sum {
    sum: f64,
    err: f64,
}

impl Sum {
    fn add(&mut self, x: f64) {
        let t = self.sum + x;
        self.err += if self.sum.abs() >= x.abs() {
            (self.sum - t) + x
        } else {
            (x - t) + self.sum
        };
        self.sum = t;
    }

    fn value(self) -> f64 {
        self.sum + self.err
    }
}

/// Fills the fluid cells of the patches `range` in `F_src` with NaN (on the device too).
fn poison(level: &mut Level, range: Range<usize>) -> Result<()> {
    if let Some(g) = level.gpu.as_mut() {
        g.download_f(&mut level.host, range.clone())?;
    }
    let nan = [f64::NAN; 27];
    for p in range.clone() {
        for c in 0..PATCH_CELLS {
            if level.host.flags()[p * PATCH_CELLS + c] == lbm_core::FLAG_FLUID {
                level.host.set_cell_df(p, c, &nan);
            }
        }
    }
    if let Some(g) = level.gpu.as_mut() {
        g.upload_f(&level.host, range)?;
    }
    Ok(())
}
