//! Open faces, symmetry planes and the absorbing layer of the domain box on a single
//! level (`docs/spec/boundary.md`).
//!
//! # How the rule is carried out
//!
//! The boundary cells of an open face or a symmetry plane are fluid cells for the kernels
//! ([`crate::boundary`]). The kernels step them like any other cell. Three passes of
//! [`lbm_kernels::bc`], compiled for the CPU and the GPU from the same source, make them
//! carry the rule, each on the device that owns the cells it changes:
//!
//! * after phase (a): M of every boundary cell of a face takes its macroscopic values of
//!   section 5 of the spec, so the gradient stencil of the fluid cell next to the face
//!   reads them. A *face value* of the table enters as the cell value that gives the same
//!   derivative in the central difference, `v_b = (8/3) v_w - 2 v_c + (1/3) v_m`. The
//!   device of that fluid cell writes it, and the device of the boundary cell as well when
//!   that is the other one, so both hold what a single device would hold.
//! * after phase (b), before the values leave the device: the absorbing layer of section
//!   8 on the values each layer cell pushed, by the device of the layer cell.
//! * after the swap and the exchange: the link rules of sections 4.2 and 4.3 on the
//!   values that enter the domain, by the device of the cell they enter; the links into
//!   solids, counted; the boundary cells set to rest; per patch the counters of section 9.
//!
//! The values of the boundary cells' own collision and push are never read: whatever
//! they push into the domain is overwritten by the link rules, and their distribution is
//! set to rest at the end of every step.
//!
//! The tables are built once in the numbering of the level ([`OpenLevel::new`]) and cut
//! for each device whenever the owners of the patches change ([`OpenLevel::attach`]).
//! What an item reads on the other device crosses with the exchange of the step
//! ([`OpenLevel::cross_inputs`]). Every item writes only its own memory and the counters
//! are summed per patch on the device and added in patch order on the host, so the result
//! depends neither on which device owns a patch nor on the number of threads.
//!
//! # Differences from the spec at the level of rounding
//!
//! * `rho_j` and `u_j` of section 4.1 are computed from the macroscopic values of `j`
//!   and the change made by the absorbing layer, not by summing the 27 values `j` sent:
//!   the collision conserves mass and adds `rho a` to the momentum, so the two agree to
//!   rounding.
//! * A face value of section 5 enters the central difference through the cell value
//!   above.

use std::collections::{BTreeMap, HashMap};

use lbm_core::{
    C, FLAG_FLUID, NBR, OPP, PATCH_CELLS, PUSH, Q, W, dir_index, f_index, is_solid, macro_index,
    nbr_index, wall_index,
};
use lbm_io::config::{Face, LayerKind, Units};
use lbm_kernels::bc::{
    self, BcCell, BcFace, BcGroup, BcInflow, BcMacroItem, BcPmlCell, BcStep, BcTables, BcWall,
    CpuBc, GpuBc, PML_VALUES,
};
use lbm_kernels::{CellIx, CpuStepper, GpuLevel, HostLevel, NbrIx, PatchIx, Storage};

use crate::boundary::{DomainBoundary, FaceCondition};
use crate::error::SimError;
use crate::grid::Grid;
use crate::ramp::{FaceCommands, smooth_step};
use crate::split::{CpuPart, CrossInputs, StepHooks};

const Q_REST: usize = 13;

// ------------------------------------------------------------------------- sums

/// A double-length sum: `hi + lo` carries about twice the digits of an `f64`, so long
/// sums of terms of mixed sign keep the rounding error of one operation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dd {
    pub hi: f64,
    pub lo: f64,
}

impl Dd {
    /// Adds `x`.
    pub fn add(&mut self, x: f64) {
        let s = self.hi + x;
        let bb = s - self.hi;
        let err = (self.hi - (s - bb)) + (x - bb);
        let lo = self.lo + err;
        let hi = s + lo;
        self.lo = lo - (hi - s);
        self.hi = hi;
    }

    /// Adds another double-length value.
    pub fn add_dd(&mut self, other: Dd) {
        self.add(other.hi);
        self.add(other.lo);
    }

    /// The value rounded to an `f64`.
    pub fn value(&self) -> f64 {
        self.hi + self.lo
    }
}

/// Mass and momentum gained by the domain, as sums of distribution deviations in lattice
/// units (`docs/spec/boundary.md` section 9).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tally {
    pub mass: Dd,
    pub momentum: [Dd; 3],
}

impl Tally {
    /// The values of one cell changed: by `mass` in all and by `momentum` weighted with
    /// their directions. The caller sums the changes `new - old` of the cell in plain
    /// `f64`: they are small, so that sum is exact in fx64 storage and rounds at the
    /// level of 1e-16 of the change in fp64; only the sum over cells and steps needs the
    /// double length.
    fn cell_change(&mut self, mass: f64, momentum: [f64; 3]) {
        self.mass.add(mass);
        for (m, v) in self.momentum.iter_mut().zip(momentum) {
            m.add(v);
        }
    }

    fn add(&mut self, other: &Tally) {
        self.mass.add_dd(other.mass);
        for a in 0..3 {
            self.momentum[a].add_dd(other.momentum[a]);
        }
    }

    /// Mass in lattice units (density deviation times cells).
    pub fn mass(&self) -> f64 {
        self.mass.value()
    }

    /// Momentum in lattice units.
    pub fn momentum(&self) -> [f64; 3] {
        self.momentum.map(|m| m.value())
    }
}

/// What crossed the boundaries of the domain in one step or since the counters were
/// reset.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Flux {
    /// Through each face, in the order of [`Face::ALL`]. Links through edges and corners
    /// count on the face that owns them; walls of the box count on their face.
    pub faces: [Tally; 6],
    /// From solid cells inside the domain: minus the force on the bodies times the steps.
    pub solids: Tally,
    /// From the absorbing layer.
    pub sponge: Tally,
}

impl Flux {
    fn add(&mut self, other: &Flux) {
        for k in 0..6 {
            self.faces[k].add(&other.faces[k]);
        }
        self.solids.add(&other.solids);
        self.sponge.add(&other.sponge);
    }

    /// Sum over the faces, the solids and the layer.
    pub fn total(&self) -> Tally {
        let mut t = self.solids;
        t.add(&self.sponge);
        for face in &self.faces {
            t.add(face);
        }
        t
    }
}

/// The counters of section 9 of the spec.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BoundaryCounters {
    /// Since the counters were reset.
    pub total: Flux,
    /// In the last step.
    pub last: Flux,
    /// Momentum the body force put in since the reset: the sum over steps of the kick `k_n`
    /// (what the collision adds to the velocity, `(a_{n-1} + a_n) / 2` for a uniform force,
    /// `docs/spec/force.md` 2.2) times the mass of the domain at `t_n` (cells plus the counted
    /// mass).
    pub body_force: [Dd; 3],
    /// Mass deviation of the domain fluid now: its value at the reset plus the counted
    /// mass. [`BoundaryCounters::body_force`] is built from it.
    pub domain_mass: Dd,
    /// Steps counted since the reset.
    pub steps: u64,
}

impl BoundaryCounters {
    /// The counters as JSON for a checkpoint, as bit patterns.
    pub fn to_json(&self) -> serde_json::Value {
        let dd = |d: &Dd| [bits(d.hi), bits(d.lo)];
        let tally = |t: &Tally| serde_json::json!({ "mass": dd(&t.mass), "momentum": t.momentum.iter().map(dd).collect::<Vec<_>>() });
        let flux = |f: &Flux| {
            serde_json::json!({
                "faces": f.faces.iter().map(tally).collect::<Vec<_>>(),
                "solids": tally(&f.solids),
                "sponge": tally(&f.sponge),
            })
        };
        serde_json::json!({
            "total": flux(&self.total),
            "last": flux(&self.last),
            "body_force": self.body_force.iter().map(dd).collect::<Vec<_>>(),
            "domain_mass": dd(&self.domain_mass),
            "steps": self.steps,
        })
    }

    /// Reads what [`BoundaryCounters::to_json`] wrote.
    pub fn from_json(v: &serde_json::Value) -> Option<BoundaryCounters> {
        let dd = |v: &serde_json::Value| -> Option<Dd> {
            Some(Dd {
                hi: from_bits(&v[0])?,
                lo: from_bits(&v[1])?,
            })
        };
        let three = |v: &serde_json::Value| -> Option<[Dd; 3]> {
            Some([dd(&v[0])?, dd(&v[1])?, dd(&v[2])?])
        };
        let tally = |v: &serde_json::Value| -> Option<Tally> {
            Some(Tally {
                mass: dd(&v["mass"])?,
                momentum: three(&v["momentum"])?,
            })
        };
        let flux = |v: &serde_json::Value| -> Option<Flux> {
            let mut faces = [Tally::default(); 6];
            for (k, face) in faces.iter_mut().enumerate() {
                *face = tally(&v["faces"][k])?;
            }
            Some(Flux {
                faces,
                solids: tally(&v["solids"])?,
                sponge: tally(&v["sponge"])?,
            })
        };
        Some(BoundaryCounters {
            total: flux(&v["total"])?,
            last: flux(&v["last"])?,
            body_force: three(&v["body_force"])?,
            domain_mass: dd(&v["domain_mass"])?,
            steps: v["steps"].as_u64()?,
        })
    }
}

fn bits(value: f64) -> String {
    format!("{:016x}", value.to_bits())
}

fn from_bits(value: &serde_json::Value) -> Option<f64> {
    u64::from_str_radix(value.as_str()?, 16)
        .ok()
        .map(f64::from_bits)
}

// ---------------------------------------------------------------- prescribed values

/// The rule of a face with fluid boundary cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    VelocityInlet,
    PressureOutlet,
    Outflow,
    FarField,
    Symmetry,
}

impl Rule {
    fn of(face: &FaceCondition) -> Option<Rule> {
        match face {
            FaceCondition::VelocityInlet { .. } => Some(Rule::VelocityInlet),
            FaceCondition::PressureOutlet { .. } => Some(Rule::PressureOutlet),
            FaceCondition::Outflow { .. } => Some(Rule::Outflow),
            FaceCondition::FarField { .. } => Some(Rule::FarField),
            FaceCondition::Symmetry => Some(Rule::Symmetry),
            FaceCondition::Periodic | FaceCondition::Wall { .. } => None,
        }
    }
}

/// The prescribed values of one face for one step, in lattice units and in the frame of
/// the domain (`docs/spec/boundary.md` sections 2 and 7).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FaceValues {
    /// `u-bar`: velocity of an inlet or a far field.
    pub velocity: [f64; 3],
    /// `delta-rho-bar`: density deviation of a pressure outlet or a far field.
    pub drho: f64,
    /// `g_rho`: change of the density per cell along the outward normal.
    pub drho_step: f64,
    /// `g_u`: change of the velocity per cell along the outward normal.
    pub velocity_step: [f64; 3],
    /// Target of the absorbing layer: what the face prescribes, and for what it does not
    /// prescribe the undisturbed fluid (pressure 0, the free stream).
    pub target_drho: f64,
    pub target_velocity: [f64; 3],
}

/// The values of the six faces for the commanded values `cmd` of one step, on a level
/// with cells of `dx` metres. Velocities of open faces are inertial: the free stream is
/// added (`docs/DESIGN.md` section 4.6, the frame moves with `-free_stream`).
pub fn face_values(
    boundary: &DomainBoundary,
    units: &Units,
    dx: f64,
    cmd: &FaceCommands,
) -> [FaceValues; 6] {
    let lattice = |v: [f64; 3]| units.velocity_to_lattice(v);
    let free = lattice(cmd.frame);
    std::array::from_fn(|k| {
        let face = &boundary.faces()[k];
        let velocity = lattice(std::array::from_fn(|a| cmd.velocities[k][a] + cmd.frame[a]));
        let drho = units.pressure_to_delta_rho(cmd.pressures[k][0]);
        let drho_step = units.pressure_to_delta_rho(cmd.pressures[k][1] * dx);
        let velocity_step = lattice(cmd.gradients[k].map(|g| g * dx));
        let mut v = FaceValues::default();
        match face {
            FaceCondition::VelocityInlet { .. } => {
                v.velocity = velocity;
                v.drho_step = drho_step;
                v.target_velocity = velocity;
            }
            FaceCondition::PressureOutlet { .. } => {
                v.drho = drho;
                v.velocity_step = velocity_step;
                v.target_drho = drho;
                v.target_velocity = free;
            }
            FaceCondition::Outflow { .. } => {
                v.drho_step = drho_step;
                v.velocity_step = velocity_step;
                v.target_velocity = free;
            }
            FaceCondition::FarField { .. } => {
                v.velocity = velocity;
                v.drho = drho;
                v.target_drho = drho;
                v.target_velocity = velocity;
            }
            _ => {}
        }
        v
    })
}

// ------------------------------------------------------------- reference distribution

/// `phi(u)` of `docs/spec/boundary.md` section 3 for the velocities -1, 0, +1.
fn phi(u: f64) -> [f64; 3] {
    let third = 1.0 / 3.0;
    let two_thirds = 2.0 / 3.0;
    [
        (u * u - u + third) * 0.5,
        two_thirds - u * u,
        (u * u + u + third) * 0.5,
    ]
}

/// `g_q(u)`: the reference distribution per unit density (section 3 of the spec), the
/// equilibrium: with the half-step body force (`docs/spec/force.md` 2.2) the collision leaves no
/// first central moment, so the force term of the former `g_q(u, a)` is gone.
#[derive(Clone, Copy)]
struct RefDist {
    phi: [[f64; 3]; 3],
}

impl RefDist {
    fn new(u: &[f64; 3]) -> RefDist {
        RefDist { phi: u.map(phi) }
    }

    fn unit(&self, q: usize) -> f64 {
        let i = [
            (C[q][0] + 1) as usize,
            (C[q][1] + 1) as usize,
            (C[q][2] + 1) as usize,
        ];
        self.phi[0][i[0]] * self.phi[1][i[1]] * self.phi[2][i[2]]
    }
}

/// The equilibrium of the collision as deviations from the weights: `rho phi_x phi_y
/// phi_z - w_q` with `rho = 1 + drho`.
pub fn equilibrium(drho: f64, u: &[f64; 3]) -> [f64; Q] {
    let g = RefDist::new(u);
    let rho = 1.0 + drho;
    std::array::from_fn(|q| rho * g.unit(q) - W[q])
}

impl Rule {
    fn code(self) -> i32 {
        match self {
            Rule::VelocityInlet => bc::RULE_VELOCITY_INLET,
            Rule::PressureOutlet => bc::RULE_PRESSURE_OUTLET,
            Rule::Outflow => bc::RULE_OUTFLOW,
            Rule::FarField => bc::RULE_FAR_FIELD,
            Rule::Symmetry => bc::RULE_SYMMETRY,
        }
    }
}

// ------------------------------------------------------------------------ tables

/// The strengths of the absorbing layers, each value once: cells name them by a 16-bit
/// index, 0 meaning "not in this layer".
struct SigmaTable {
    values: Vec<f64>,
    index: HashMap<u64, u16>,
}

impl SigmaTable {
    fn new() -> SigmaTable {
        SigmaTable {
            values: vec![0.0],
            index: HashMap::new(),
        }
    }

    fn index(&mut self, sigma: f64) -> Result<u16, SimError> {
        if let Some(&i) = self.index.get(&sigma.to_bits()) {
            return Ok(i);
        }
        let i = u16::try_from(self.values.len()).map_err(|_| {
            SimError::Invalid("the absorbing layers have more than 65535 strengths".into())
        })?;
        self.values.push(sigma);
        self.index.insert(sigma.to_bits(), i);
        Ok(i)
    }
}

/// The device of a part of the level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dev {
    Gpu,
    Cpu,
}

/// Who owns each patch of a shared level and how the GPU numbers the patches it holds
/// ([`crate::split`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Placement<'a> {
    /// Patches `0..split` are the GPU's: all of them when it holds the level alone, none
    /// without a GPU.
    pub split: usize,
    /// The CPU patches the GPU holds copies of, increasing: copy `k` is GPU patch
    /// `split + k`.
    pub copies: &'a [u32],
    /// The owned patches of each device with a neighbour on the other one, increasing.
    pub gpu_border: &'a [u64],
    pub cpu_border: &'a [u64],
}

impl Placement<'_> {
    fn owns(&self, dev: Dev, patch: usize) -> bool {
        (patch < self.split) == (dev == Dev::Gpu)
    }

    /// The index of level patch `patch` on `dev`, if the device holds it. The CPU works in
    /// the host buffers of the level, whose numbering is that of the level.
    fn local(&self, dev: Dev, patch: usize) -> Option<usize> {
        match dev {
            Dev::Cpu => Some(patch),
            Dev::Gpu if patch < self.split => Some(patch),
            Dev::Gpu => self
                .copies
                .binary_search(&(patch as u32))
                .ok()
                .map(|k| self.split + k),
        }
    }

    fn border(&self, dev: Dev, patch: usize) -> bool {
        let set = match dev {
            Dev::Gpu => self.gpu_border,
            Dev::Cpu => self.cpu_border,
        };
        set.binary_search(&(patch as u64)).is_ok()
    }
}

fn patch_of(cell: CellIx) -> usize {
    (cell / PATCH_CELLS as CellIx) as usize
}

fn cell_in_patch(cell: CellIx) -> usize {
    (cell % PATCH_CELLS as CellIx) as usize
}

/// The tables of one device, with the boundaries of the parts a step runs at different
/// points.
struct Cut {
    tables: BcTables,
    /// Macro items `0..macro_early` read and write only patches the device owns; the rest
    /// wait for the M of the other device.
    macro_early: usize,
    /// Layer cells `0..layer_border` lie in patches with a neighbour on the other device.
    layer_border: usize,
    /// The patch of the level of each group.
    group_patches: Vec<PatchIx>,
    /// The row of the level's matched layers of each row of the device.
    pml_rows: Vec<usize>,
}

/// The passes of one device.
struct GpuPart {
    bc: GpuBc,
    macro_early: usize,
    n_macro: usize,
    layer_border: usize,
    n_layer: usize,
    group_patches: Vec<PatchIx>,
    pml_rows: Vec<usize>,
    pml_own: usize,
}

struct CpuPartState {
    bc: CpuBc,
    n_macro: usize,
    layer_border: usize,
    n_layer: usize,
    group_patches: Vec<PatchIx>,
    pml_rows: Vec<usize>,
    pml_own: usize,
    /// The integrals of the rows the GPU copies, packed after the CPU's update for the GPU
    /// to take at the end of the step.
    pml_pending: Vec<f64>,
}

/// Open faces, symmetry planes and absorbing layers of one level.
pub struct OpenLevel {
    storage: Storage,
    rules: [Option<Rule>; 6],
    /// The tables in the numbering of the level; their groups are empty. Its matched-layer
    /// rows are those of the level, all own.
    master: BcTables,
    /// The rows of `master.pml` in each patch that holds some, in the order of the patches.
    pml_patches: Vec<(usize, std::ops::Range<usize>)>,
    /// The time integrals of the matched layers, `[rows of master.pml][PML_VALUES]`: the
    /// state while no device holds the tables; while they do, only the devices' copies are
    /// current ([`OpenLevel::pml_state`]).
    pml_state: Vec<f64>,
    /// Fluid cells of the domain.
    domain_cells: u64,
    counters: BoundaryCounters,
    gpu: Option<GpuPart>,
    cpu: Option<CpuPartState>,
}

/// The patch and cell that `cell` of `patch` pushes into in direction `q`: the stored
/// neighbour table is read as [`NbrIx`] and widened to [`PatchIx`].
fn neighbour(nbr: &[NbrIx], patch: usize, cell: usize, q: usize) -> Option<(usize, usize)> {
    let t = PUSH[cell][q];
    let pn = PatchIx::from(nbr[patch * NBR + t.nbr as usize]);
    (pn >= 0).then_some((pn as usize, t.cell as usize))
}

impl OpenLevel {
    /// Builds the tables of level `level` from its kernel flags and neighbour table.
    pub fn new(
        grid: &Grid,
        level: usize,
        boundary: &DomainBoundary,
        host: &HostLevel,
    ) -> Result<OpenLevel, SimError> {
        let flags = host.flags();
        let nbr = host.nbr();
        let n = grid.cells(level);
        let dx = grid.dx(level);
        let rules = boundary.faces().map(|f| Rule::of(&f));
        let moving = boundary.moving_walls();
        let position = |p: usize, c: usize| grid.cell_position(level, p, c);
        let outside = |p: usize, c: usize| grid.outside(level, position(p, c));
        let face_index = |axis: usize, upper: bool| 2 * axis + usize::from(upper);
        let slot_of = |out: [i64; 3]| {
            nbr_index(
                out[0].signum() as i32,
                out[1].signum() as i32,
                out[2].signum() as i32,
            )
        };
        let owner_of = |out: [i64; 3]| -> Result<usize, SimError> {
            boundary
                .owner_of(slot_of(out), moving)
                .map(|face| face_index(face.axis(), face.is_max()))
                .ok_or_else(|| SimError::Invalid("a boundary cell without a face".into()))
        };
        let locate = |pos: [i64; 3]| -> Result<(usize, usize), SimError> {
            grid.locate(level, pos)
                .ok_or_else(|| SimError::Invalid(format!("no patch holds the cell at {pos:?}")))
        };
        let cell_id = |p: usize, c: usize| (p * PATCH_CELLS + c) as CellIx;
        let open_faces: Vec<usize> = (0..6).filter(|&k| rules[k].is_some()).collect();

        // Solids must keep two cells from open faces and symmetry planes, so that the
        // cells the link rules and the boundary values read are fluid.
        for p in 0..host.n_patches() {
            for c in 0..PATCH_CELLS {
                if !is_solid(flags[p * PATCH_CELLS + c]) || outside(p, c) != [0; 3] {
                    continue;
                }
                let x = position(p, c);
                for &k in &open_faces {
                    let a = k / 2;
                    let distance = if k % 2 == 1 {
                        n[a] as i64 - 1 - x[a]
                    } else {
                        x[a]
                    };
                    if distance < 2 {
                        return Err(SimError::Invalid(format!(
                            "the solid cell at {x:?} is {distance} cells from the {} face, which is open or a symmetry plane: solids must keep 2 cells away from such faces",
                            Face::ALL[k].key()
                        )));
                    }
                }
            }
        }

        // the absorbing layers: per face, sigma_max and the thickness in cells
        let layers: Vec<(usize, f64, f64, bool)> = (0..6)
            .filter_map(|k| {
                boundary.layer(Face::ALL[k]).map(|l| {
                    (k, l.sigma_max(dx), l.thickness / dx, l.kind == LayerKind::Pml)
                })
            })
            .collect();

        let mut sigma_table = SigmaTable::new();
        let mut fold_cells: Vec<CellIx> = Vec::new();
        let mut fold_of = HashMap::new();
        let mut inflows = Vec::new();
        let mut walls = Vec::new();
        let mut layer = Vec::new();
        let mut layer_of: HashMap<CellIx, [u16; 6]> = HashMap::new();
        let mut pml_cells: Vec<BcPmlCell> = Vec::new();
        let mut pml_row_of: HashMap<CellIx, usize> = HashMap::new();
        let mut domain_cells = 0u64;
        for p in 0..host.n_patches() {
            for c in 0..PATCH_CELLS {
                if flags[p * PATCH_CELLS + c] != FLAG_FLUID || outside(p, c) != [0; 3] {
                    continue;
                }
                domain_cells += 1;
                let x = position(p, c);
                // what enters each slot of the cell
                for q in (0..Q).filter(|&q| q != Q_REST) {
                    let Some((pb, cb)) = neighbour(nbr, p, c, OPP[q]) else {
                        walls.push(BcWall {
                            cell: cell_id(p, c),
                            row: bc::NO_ROW,
                            q: q as u8,
                            counter: bc::COUNTER_SOLIDS,
                            reserved: [0; 2],
                        });
                        continue;
                    };
                    let fb = flags[pb * PATCH_CELLS + cb];
                    let out = outside(pb, cb);
                    if is_solid(fb) {
                        let counter = if out == [0; 3] {
                            bc::COUNTER_SOLIDS
                        } else {
                            owner_of(out)? as u8
                        };
                        walls.push(BcWall {
                            cell: cell_id(p, c),
                            row: wall_index(fb) as u32,
                            q: q as u8,
                            counter,
                            reserved: [0; 2],
                        });
                        continue;
                    }
                    if fb != FLAG_FLUID || out == [0; 3] {
                        continue;
                    }
                    // a boundary cell of an open face or a symmetry plane
                    let face = owner_of(out)?;
                    let rule = rules[face].ok_or_else(|| {
                        SimError::Invalid(format!(
                            "a fluid boundary cell of the {} face, which is neither open nor a symmetry plane",
                            Face::ALL[face].key()
                        ))
                    })?;
                    let xb = position(pb, cb);
                    let mut xj = xb;
                    let mut mirror = 0u8;
                    let mut cq = C[q];
                    for a in 0..3 {
                        if out[a] != 0 {
                            xj[a] = if out[a] < 0 { 0 } else { n[a] as i64 - 1 };
                            if rules[face_index(a, out[a] > 0)] == Some(Rule::Symmetry) {
                                mirror |= 1 << a;
                                cq[a] = -cq[a];
                            }
                        }
                    }
                    let qs = dir_index(cq[0], cq[1], cq[2]);
                    let (pj, cj) = locate(xj)?;
                    if flags[pj * PATCH_CELLS + cj] != FLAG_FLUID {
                        return Err(SimError::Invalid(format!(
                            "the cell at {xj:?} next to the {} face is not fluid",
                            Face::ALL[face].key()
                        )));
                    }
                    // where the value j sent in direction qs is after the push
                    let bounced = |row: u32| (cell_id(pj, cj), OPP[qs] as u8, bc::SENT_BOUNCED, row);
                    let (sent, sent_q, kind, row) = match neighbour(nbr, pj, cj, qs) {
                        None => bounced(bc::NO_ROW),
                        Some((pt, ct)) => {
                            let ft = flags[pt * PATCH_CELLS + ct];
                            if ft == FLAG_FLUID {
                                (cell_id(pt, ct), qs as u8, bc::SENT_SLOT, bc::NO_ROW)
                            } else if is_solid(ft) {
                                bounced(wall_index(ft) as u32)
                            } else {
                                return Err(SimError::Invalid(format!(
                                    "the cell at {xj:?} sends into an inactive cell"
                                )));
                            }
                        }
                    };
                    let fold = *fold_of.entry(cell_id(pj, cj)).or_insert_with(|| {
                        fold_cells.push(cell_id(pj, cj));
                        (fold_cells.len() - 1) as u64
                    });
                    inflows.push(BcInflow {
                        dst: cell_id(p, c),
                        sent,
                        out: cell_id(pb, cb),
                        fold,
                        row,
                        q: q as u8,
                        sent_q,
                        sent_dir: qs as u8,
                        kind,
                        face: face as u8,
                        rule: rule.code() as u8,
                        mirror,
                        reserved: 0,
                        reserved2: 0,
                    });
                }
                // the absorbing layers, and those of them that are matched (spec 8.1)
                let mut sigma = [0u16; 6];
                let mut pml_sigma = [0u16; 3];
                let mut pml_face = [0u8; 3];
                let mut total = 0.0;
                for &(k, sigma_max, thickness, matched) in &layers {
                    let a = k / 2;
                    let d = if k % 2 == 1 {
                        n[a] as f64 - x[a] as f64 - 0.5
                    } else {
                        x[a] as f64 + 0.5
                    };
                    let s = sigma_max * smooth_step(1.0 - d / thickness);
                    if s > 0.0 {
                        sigma[k] = sigma_table.index(s)?;
                        total += s;
                        if matched {
                            // the layers of one axis do not meet where one is matched
                            pml_sigma[a] = sigma[k];
                            pml_face[a] = k as u8;
                        }
                    }
                }
                if sigma != [0; 6] {
                    if !(total <= 1.0) {
                        return Err(SimError::Invalid(format!(
                            "the absorbing layers add up to a damping rate of {total} per step at the cell {x:?}; it must not exceed 1"
                        )));
                    }
                    layer_of.insert(cell_id(p, c), sigma);
                    let pml = if pml_sigma != [0; 3] {
                        pml_row_of.insert(cell_id(p, c), pml_cells.len());
                        pml_cells.push(BcPmlCell {
                            cell: cell_id(p, c),
                            nbr: [bc::PML_NONE; 6],
                            sigma: pml_sigma,
                            face: pml_face,
                            reserved: [0; 7],
                        });
                        (pml_cells.len() - 1) as i64
                    } else {
                        bc::PML_NONE
                    };
                    layer.push(BcCell {
                        cell: cell_id(p, c),
                        pml,
                        sigma,
                        reserved: 0,
                    });
                }
            }
        }
        let folds: Vec<BcCell> = fold_cells
            .iter()
            .map(|&cell| BcCell {
                cell,
                pml: pml_row_of.get(&cell).map_or(bc::PML_NONE, |&r| r as i64),
                sigma: layer_of.get(&cell).copied().unwrap_or([0; 6]),
                reserved: 0,
            })
            .collect();

        // the neighbours of the rows of the matched layers along each axis (spec 8.1): a
        // row, the mirror image behind a symmetry plane, or nothing (a wall, an open face,
        // a solid, a missing patch, a fluid cell in no matched layer)
        for row in 0..pml_cells.len() {
            let cell = pml_cells[row].cell;
            let (p, c) = (patch_of(cell), cell_in_patch(cell));
            for s in 0..3 {
                for (side, sign) in [(0usize, -1i32), (1, 1)] {
                    let mut e = [0i32; 3];
                    e[s] = sign;
                    let code = match neighbour(nbr, p, c, dir_index(e[0], e[1], e[2])) {
                        Some((pn, cn)) if flags[pn * PATCH_CELLS + cn] == FLAG_FLUID => {
                            let out = outside(pn, cn);
                            if out == [0; 3] {
                                pml_row_of
                                    .get(&cell_id(pn, cn))
                                    .map_or(bc::PML_NONE, |&r| r as i64)
                            } else if out[s] != 0 {
                                match rules[face_index(s, out[s] > 0)] {
                                    Some(Rule::Symmetry) => bc::PML_MIRROR,
                                    Some(_) => bc::PML_OPEN,
                                    None => bc::PML_NONE,
                                }
                            } else {
                                bc::PML_NONE
                            }
                        }
                        _ => bc::PML_NONE,
                    };
                    pml_cells[row].nbr[2 * s + side] = code;
                }
            }
        }
        let mut pml_patches: Vec<(usize, std::ops::Range<usize>)> = Vec::new();
        for (row, cell) in pml_cells.iter().enumerate() {
            let p = patch_of(cell.cell);
            match pml_patches.last_mut() {
                Some((q, range)) if *q == p => range.end = row + 1,
                _ => pml_patches.push((p, row..row + 1)),
            }
        }
        let n_pml = pml_cells.len();

        // boundary cells that are fluid for the kernels
        let mut macro_items = Vec::new();
        let mut reset = Vec::new();
        for p in 0..host.n_patches() {
            for c in 0..PATCH_CELLS {
                let out = outside(p, c);
                if flags[p * PATCH_CELLS + c] != FLAG_FLUID || out == [0; 3] {
                    continue;
                }
                reset.push(cell_id(p, c));
                // cells of edges and corners are in no gradient stencil of the domain
                let axes: Vec<usize> = (0..3).filter(|&a| out[a] != 0).collect();
                let [a] = axes[..] else {
                    continue;
                };
                let s = out[a].signum();
                let k = face_index(a, s > 0);
                let mut xc = position(p, c);
                xc[a] -= s;
                let mut xm = xc;
                xm[a] -= s;
                let (cc, mm) = (locate(xc)?, locate(xm)?);
                for (pp, ccell) in [cc, mm] {
                    if flags[pp * PATCH_CELLS + ccell] != FLAG_FLUID {
                        return Err(SimError::Invalid(format!(
                            "a cell next to the {} face is not fluid",
                            Face::ALL[k].key()
                        )));
                    }
                }
                macro_items.push(BcMacroItem {
                    b: cell_id(p, c),
                    c: cell_id(cc.0, cc.1),
                    m: cell_id(mm.0, mm.1),
                    face: k as u32,
                    reserved: 0,
                });
            }
        }

        Ok(OpenLevel {
            storage: host.storage(),
            rules,
            master: BcTables {
                macro_items,
                layer,
                folds,
                inflows,
                walls,
                reset,
                sigma: sigma_table.values,
                groups: Vec::new(),
                pml_own: pml_cells.len(),
                pml: pml_cells,
                pml_send: Vec::new(),
                pml_recv: Vec::new(),
            },
            pml_state: vec![0.0; PML_VALUES * n_pml],
            pml_patches,
            domain_cells,
            counters: BoundaryCounters::default(),
            gpu: None,
            cpu: None,
        })
    }

    /// Fluid cells of the domain.
    pub fn domain_cells(&self) -> u64 {
        self.domain_cells
    }

    /// Fluid cells inside an absorbing layer.
    pub fn layer_cells(&self) -> usize {
        self.master.layer.len()
    }

    /// Fluid cells inside a matched layer (spec 8.1): the rows of its time integrals.
    pub fn matched_cells(&self) -> usize {
        self.master.pml.len()
    }

    /// The number of time integrals the matched layers hold (`PML_VALUES` a cell).
    pub(crate) fn pml_len(&self) -> usize {
        self.pml_state.len()
    }

    /// Values that enter the domain through open faces and symmetry planes per step.
    pub fn inflow_links(&self) -> usize {
        self.master.inflows.len()
    }

    pub fn counters(&self) -> &BoundaryCounters {
        &self.counters
    }

    /// Resets the counters; `domain_mass` is the mass deviation of the domain now.
    pub fn reset_counters(&mut self, domain_mass: f64) {
        self.counters = BoundaryCounters::default();
        self.counters.domain_mass.add(domain_mass);
    }

    pub fn set_counters(&mut self, counters: BoundaryCounters) {
        self.counters = counters;
    }

    // ------------------------------------------------------------ device tables

    /// The rows of the matched layers that `dev` holds when the GPU owns patches
    /// `0..split`, as rows of the level: its own, and the copies of rows of the other device
    /// that the passes of its own rows read. The update of an own row reads rows up to 3
    /// cells away along each axis (1 for the flow, 2 for the filter); the copies are all
    /// rows in patches of the other device next to an own patch with rows, which holds
    /// those. Each list is increasing.
    fn pml_rows(&self, nbr: &[NbrIx], split: usize, dev: Dev) -> (Vec<usize>, Vec<usize>) {
        let owns = |p: usize| (p < split) == (dev == Dev::Gpu);
        let mut own = Vec::new();
        let mut near: Vec<usize> = Vec::new();
        for (p, rows) in &self.pml_patches {
            if !owns(*p) {
                continue;
            }
            own.extend(rows.clone());
            for k in 0..NBR {
                let pn = PatchIx::from(nbr[p * NBR + k]);
                if pn >= 0 && !owns(pn as usize) {
                    near.push(pn as usize);
                }
            }
        }
        near.sort_unstable();
        near.dedup();
        let mut copies = Vec::new();
        for (p, rows) in &self.pml_patches {
            if near.binary_search(p).is_ok() {
                copies.extend(rows.clone());
            }
        }
        (own, copies)
    }

    /// The items of `dev` under `place`, in its patch numbering.
    fn cut(&self, place: &Placement, nbr: &[NbrIx], dev: Dev) -> Result<Cut, SimError> {
        let t = &self.master;
        let owns = |cell: CellIx| place.owns(dev, patch_of(cell));
        let map = |cell: CellIx| -> Result<CellIx, SimError> {
            let p = patch_of(cell);
            place
                .local(dev, p)
                .map(|l| (l * PATCH_CELLS + cell_in_patch(cell)) as CellIx)
                .ok_or_else(|| {
                    SimError::Invalid(format!(
                        "a boundary pass on the {dev:?} reads patch {p}, which the device does not hold"
                    ))
                })
        };

        // M of a boundary cell: on the device of the fluid cell next to the face, and on
        // that of the boundary cell
        let (mut early, mut late) = (Vec::new(), Vec::new());
        for it in &t.macro_items {
            if !owns(it.c) && !owns(it.b) {
                continue;
            }
            let item = BcMacroItem {
                b: map(it.b)?,
                c: map(it.c)?,
                m: map(it.m)?,
                ..*it
            };
            if owns(it.b) && owns(it.c) && owns(it.m) {
                early.push(item);
            } else {
                late.push(item);
            }
        }
        let macro_early = early.len();
        early.extend(late);

        // the rows of the matched layers: own rows, then copies of the other device's
        let other = match dev {
            Dev::Gpu => Dev::Cpu,
            Dev::Cpu => Dev::Gpu,
        };
        let (own_rows, copy_rows) = self.pml_rows(nbr, place.split, dev);
        let (_, sent_rows) = self.pml_rows(nbr, place.split, other);
        let mut dev_row = vec![bc::PML_NONE; t.pml.len()];
        let pml_rows: Vec<usize> = own_rows.iter().chain(&copy_rows).copied().collect();
        for (i, &r) in pml_rows.iter().enumerate() {
            dev_row[r] = i as i64;
        }
        let row_of = |master: i64| -> Result<i64, SimError> {
            if master < 0 {
                return Ok(bc::PML_NONE);
            }
            let r = dev_row[master as usize];
            if r < 0 {
                return Err(SimError::Invalid(format!(
                    "a boundary pass on the {dev:?} reads a cell of a matched layer that the device does not hold"
                )));
            }
            Ok(r)
        };
        let pml = pml_rows
            .iter()
            .map(|&r| {
                let row = t.pml[r];
                Ok(BcPmlCell {
                    cell: map(row.cell)?,
                    // a neighbour the device does not hold is read as nothing: only the
                    // copies at the rim have one, and their results are replaced
                    nbr: row.nbr.map(|code| {
                        if code >= 0 {
                            dev_row[code as usize]
                        } else {
                            code
                        }
                    }),
                    ..row
                })
            })
            .collect::<Result<Vec<BcPmlCell>, SimError>>()?;
        let pml_send = sent_rows.iter().map(|&r| dev_row[r] as u64).collect();
        let pml_recv = (own_rows.len()..pml_rows.len()).map(|i| i as u64).collect();

        // the layer: border patches first, so that their values are changed before they
        // are sent
        let (mut border, mut inner) = (Vec::new(), Vec::new());
        for cell in t.layer.iter().filter(|c| owns(c.cell)) {
            let p = patch_of(cell.cell);
            let mapped = BcCell {
                cell: map(cell.cell)?,
                pml: row_of(cell.pml)?,
                ..*cell
            };
            if place.border(dev, p) {
                border.push((p, mapped));
            } else {
                inner.push((p, mapped));
            }
        }
        let layer_border = border.len();
        border.extend(inner);
        let (layer_patches, layer): (Vec<usize>, Vec<BcCell>) = border.into_iter().unzip();

        // the links into the cells of the device, with the fold cells they read
        let mut folds = Vec::new();
        let mut fold_index: HashMap<u64, u64> = HashMap::new();
        let mut inflows = Vec::new();
        let mut inflow_patches = Vec::new();
        for it in t.inflows.iter().filter(|it| owns(it.dst)) {
            let fold = match fold_index.get(&it.fold) {
                Some(&i) => i,
                None => {
                    let j = &t.folds[it.fold as usize];
                    folds.push(BcCell {
                        cell: map(j.cell)?,
                        pml: row_of(j.pml)?,
                        ..*j
                    });
                    let i = (folds.len() - 1) as u64;
                    fold_index.insert(it.fold, i);
                    i
                }
            };
            inflow_patches.push(patch_of(it.dst));
            inflows.push(BcInflow {
                dst: map(it.dst)?,
                sent: map(it.sent)?,
                out: map(it.out)?,
                fold,
                ..*it
            });
        }
        let mut walls = Vec::new();
        let mut wall_patches = Vec::new();
        for w in t.walls.iter().filter(|w| owns(w.cell)) {
            wall_patches.push(patch_of(w.cell));
            walls.push(BcWall {
                cell: map(w.cell)?,
                ..*w
            });
        }
        let reset = t
            .reset
            .iter()
            .filter(|&&b| owns(b))
            .map(|&b| map(b))
            .collect::<Result<Vec<CellIx>, SimError>>()?;

        // one group per patch, in the order of the patches of the level
        let mut groups: BTreeMap<usize, BcGroup> = BTreeMap::new();
        let mut add_runs = |patches: &[usize],
                            range: fn(&mut BcGroup) -> (&mut u64, &mut u64)|
         -> Result<(), SimError> {
            let mut i = 0;
            while i < patches.len() {
                let p = patches[i];
                let mut j = i;
                while j < patches.len() && patches[j] == p {
                    j += 1;
                }
                let g = groups.entry(p).or_insert(BcGroup {
                    patch: p as PatchIx,
                    ..BcGroup::default()
                });
                let (begin, end) = range(g);
                if *end > *begin {
                    return Err(SimError::Invalid(format!(
                        "the boundary items of patch {p} are not contiguous"
                    )));
                }
                (*begin, *end) = (i as u64, j as u64);
                i = j;
            }
            Ok(())
        };
        add_runs(&inflow_patches, |g| (&mut g.inflow_begin, &mut g.inflow_end))?;
        add_runs(&wall_patches, |g| (&mut g.wall_begin, &mut g.wall_end))?;
        add_runs(&layer_patches, |g| (&mut g.layer_begin, &mut g.layer_end))?;
        let group_patches = groups.keys().map(|&p| p as PatchIx).collect();

        Ok(Cut {
            tables: BcTables {
                macro_items: early,
                layer,
                folds,
                inflows,
                walls,
                reset,
                sigma: t.sigma.clone(),
                groups: groups.into_values().collect(),
                pml,
                pml_own: own_rows.len(),
                pml_send,
                pml_recv,
            },
            macro_early,
            layer_border,
            group_patches,
            pml_rows,
        })
    }

    /// The integrals of the rows `rows` (of the level) from `pml_state`.
    fn pml_values(&self, rows: &[usize]) -> Vec<f64> {
        let mut values = Vec::with_capacity(rows.len() * PML_VALUES);
        for &r in rows {
            values.extend_from_slice(&self.pml_state[r * PML_VALUES..(r + 1) * PML_VALUES]);
        }
        values
    }

    /// Puts `pml_state` on the devices that hold the tables: own rows and copies.
    fn load_pml(&mut self, gpu: Option<&mut GpuLevel>) -> Result<(), SimError> {
        if self.master.pml.is_empty() {
            return Ok(());
        }
        if let Some(part) = &self.cpu {
            let values = self.pml_values(&part.pml_rows);
            let part = self.cpu.as_mut().expect("the CPU part");
            part.bc.pml_integrals_mut().copy_from_slice(&values);
            part.pml_pending.clear();
        }
        if let Some(part) = &self.gpu {
            let values = self.pml_values(&part.pml_rows);
            let gpu = gpu.ok_or_else(|| {
                SimError::Invalid("the open boundaries hold GPU tables but there is no GPU".into())
            })?;
            self.gpu.as_mut().expect("the GPU part").bc.pml_load(gpu, &values)?;
        }
        Ok(())
    }

    /// Brings the integrals of the own rows of the devices into `pml_state`.
    fn gather_pml(&mut self, gpu: Option<&mut GpuLevel>) -> Result<(), SimError> {
        if self.master.pml.is_empty() {
            return Ok(());
        }
        let OpenLevel {
            gpu: gpu_part,
            cpu: cpu_part,
            pml_state,
            ..
        } = self;
        let mut put = |rows: &[usize], values: &[f64]| {
            for (i, &r) in rows.iter().enumerate() {
                pml_state[r * PML_VALUES..(r + 1) * PML_VALUES]
                    .copy_from_slice(&values[i * PML_VALUES..(i + 1) * PML_VALUES]);
            }
        };
        if let Some(part) = cpu_part {
            put(&part.pml_rows[..part.pml_own], part.bc.pml_integrals());
        }
        if let Some(part) = gpu_part {
            let gpu = gpu.ok_or_else(|| {
                SimError::Invalid("the open boundaries hold GPU tables but there is no GPU".into())
            })?;
            let values = part.bc.pml_store(gpu, 0..part.pml_own)?;
            put(&part.pml_rows[..part.pml_own], &values);
        }
        Ok(())
    }

    /// The time integrals of the matched layers, `[rows][PML_VALUES]` in the order of the
    /// rows of the level, between two steps (checkpoints). Waits for the GPU.
    pub(crate) fn pml_state(&mut self, gpu: Option<&mut GpuLevel>) -> Result<Vec<f64>, SimError> {
        self.gather_pml(gpu)?;
        Ok(self.pml_state.clone())
    }

    /// Replaces the time integrals of the matched layers (from a checkpoint, or zeros for a
    /// new start).
    pub(crate) fn set_pml_state(
        &mut self,
        gpu: Option<&mut GpuLevel>,
        values: &[f64],
    ) -> Result<(), SimError> {
        if values.len() != self.pml_state.len() {
            return Err(SimError::Invalid(format!(
                "{} values for the {} integrals of the matched layers",
                values.len(),
                self.pml_state.len()
            )));
        }
        self.pml_state.copy_from_slice(values);
        self.load_pml(gpu)
    }

    /// Cuts the tables for the devices under `place` and puts the GPU's on `gpu`, which
    /// holds patches `0..place.split` of the level and the copies. Undo with
    /// [`OpenLevel::detach`].
    pub(crate) fn attach(
        &mut self,
        mut gpu: Option<&mut GpuLevel>,
        n_patches: usize,
        nbr: &[NbrIx],
        place: &Placement,
    ) -> Result<(), SimError> {
        if self.gpu.is_some() || self.cpu.is_some() {
            return Err(SimError::Invalid(
                "the open boundaries of a level are attached twice".into(),
            ));
        }
        if place.split > 0 {
            let gpu = gpu.as_deref_mut().ok_or_else(|| {
                SimError::Invalid("the GPU owns patches of a level, but there is no GPU part".into())
            })?;
            let cut = self.cut(place, nbr, Dev::Gpu)?;
            self.gpu = Some(GpuPart {
                bc: GpuBc::new(gpu, &cut.tables)?,
                macro_early: cut.macro_early,
                n_macro: cut.tables.macro_items.len(),
                layer_border: cut.layer_border,
                n_layer: cut.tables.layer.len(),
                group_patches: cut.group_patches,
                pml_own: cut.tables.pml_own,
                pml_rows: cut.pml_rows,
            });
        }
        if place.split < n_patches {
            let cut = self.cut(place, nbr, Dev::Cpu)?;
            self.cpu = Some(CpuPartState {
                n_macro: cut.tables.macro_items.len(),
                layer_border: cut.layer_border,
                n_layer: cut.tables.layer.len(),
                group_patches: cut.group_patches,
                pml_own: cut.tables.pml_own,
                pml_rows: cut.pml_rows,
                pml_pending: Vec::new(),
                bc: CpuBc::new(cut.tables)?,
            });
        }
        self.load_pml(gpu)
    }

    /// Frees the tables of the devices; those of the GPU on the level they were made for.
    /// The time integrals of the matched layers stay, in the numbering of the level.
    pub(crate) fn detach(&mut self, mut gpu: Option<&mut GpuLevel>) -> Result<(), SimError> {
        self.gather_pml(gpu.as_deref_mut())?;
        self.cpu = None;
        if let Some(part) = self.gpu.take() {
            let gpu = gpu.ok_or_else(|| {
                SimError::Invalid("the open boundaries hold GPU tables but there is no GPU".into())
            })?;
            part.bc.destroy(gpu)?;
        }
        Ok(())
    }

    /// What the passes read on the other device when the GPU owns patches `0..split`: the
    /// elements of the level, M and F, that the exchange of a step must carry besides its
    /// own lists. Each is written on its owner in the border set, before the exchange.
    pub(crate) fn cross_inputs(&self, nbr: &[NbrIx], split: usize) -> CrossInputs {
        let t = &self.master;
        let on_gpu = |cell: CellIx| patch_of(cell) < split;
        let mut out = CrossInputs::default();
        let m_of = |out: &mut CrossInputs, cell: CellIx, to_gpu: bool| {
            let (p, c) = (patch_of(cell), cell_in_patch(cell));
            let list = if to_gpu {
                &mut out.m_to_gpu
            } else {
                &mut out.m_to_cpu
            };
            list.extend((0..4).map(|k| macro_index(p, k, c) as u64));
        };
        for it in &t.macro_items {
            // the runners: the devices of the fluid cell and of the boundary cell
            for runner in [on_gpu(it.c), on_gpu(it.b)] {
                for cell in [it.c, it.m] {
                    if on_gpu(cell) != runner {
                        m_of(&mut out, cell, runner);
                    }
                }
            }
        }
        for it in &t.inflows {
            let runner = on_gpu(it.dst);
            let j = t.folds[it.fold as usize].cell;
            if on_gpu(j) == runner {
                continue;
            }
            m_of(&mut out, j, runner);
            // j pushed on the other device; a slot of a patch of that device stays there
            if on_gpu(it.sent) != runner {
                let element = f_index(
                    patch_of(it.sent),
                    it.sent_q as usize,
                    cell_in_patch(it.sent),
                ) as u64;
                if runner {
                    out.f_to_gpu.push(element);
                } else {
                    out.f_to_cpu.push(element);
                }
            }
        }
        // the copied rows of the matched layers: their M for the d pass and the update
        if split > 0 {
            for (dev, to_gpu) in [(Dev::Gpu, true), (Dev::Cpu, false)] {
                for r in self.pml_rows(nbr, split, dev).1 {
                    m_of(&mut out, t.pml[r].cell, to_gpu);
                }
            }
        }
        for list in [
            &mut out.m_to_gpu,
            &mut out.m_to_cpu,
            &mut out.f_to_gpu,
            &mut out.f_to_cpu,
        ] {
            list.sort_unstable();
            list.dedup();
        }
        out
    }

    // ------------------------------------------------------------------- steps

    /// The passes of a step with the prescribed values `values`, to run at the points of
    /// [`StepHooks`].
    pub(crate) fn begin_step(&mut self, values: &[FaceValues; 6]) -> OpenStep<'_> {
        let face = std::array::from_fn(|k| {
            let v = &values[k];
            BcFace {
                velocity: v.velocity,
                drho: v.drho,
                drho_step: v.drho_step,
                velocity_step: v.velocity_step,
                target_drho: v.target_drho,
                target_velocity: v.target_velocity,
                rule: self.rules[k].map_or(bc::RULE_NONE, Rule::code),
                reserved: 0,
            }
        });
        OpenStep {
            step: BcStep::new(self.storage, face),
            open: self,
        }
    }

    /// After the passes of a step: adds the counters of the step, patch by patch in the
    /// order of the level, to the counters of the level; `kick` is the step's kick
    /// ([`BoundaryCounters::body_force`]). Waits for the GPU's counters.
    pub(crate) fn end_step(
        &mut self,
        gpu: Option<&mut GpuLevel>,
        kick: [f64; 3],
    ) -> Result<(), SimError> {
        let OpenLevel {
            gpu: gpu_part,
            cpu: cpu_part,
            counters,
            domain_cells,
            ..
        } = self;
        let mut parts: Vec<(PatchIx, &[f64])> = Vec::new();
        if let Some(part) = gpu_part {
            let gpu = gpu.ok_or_else(|| {
                SimError::Invalid("the open boundaries hold GPU tables but there is no GPU".into())
            })?;
            // the integrals of the CPU's rows that the GPU copies, before its next d pass
            if let Some(cpu) = cpu_part.as_mut()
                && !cpu.pml_pending.is_empty()
            {
                part.bc.pml_receive(gpu, &cpu.pml_pending)?;
                cpu.pml_pending.clear();
            }
            let tally = part.bc.tally(gpu)?;
            parts.extend(
                part.group_patches
                    .iter()
                    .copied()
                    .zip(tally.chunks_exact(bc::TALLY)),
            );
        }
        if let Some(part) = cpu_part {
            parts.extend(
                part.group_patches
                    .iter()
                    .copied()
                    .zip(part.bc.tally().chunks_exact(bc::TALLY)),
            );
        }
        parts.sort_by_key(|(p, _)| *p);
        let mut step = Flux::default();
        let dd = |g: &[f64], at: usize| Dd {
            hi: g[at],
            lo: g[at + 1],
        };
        let add = |t: &mut Tally, g: &[f64], at: usize| {
            t.mass.add_dd(dd(g, at));
            for a in 0..3 {
                t.momentum[a].add_dd(dd(g, at + 2 + 2 * a));
            }
        };
        for (_, g) in parts {
            for k in 0..6 {
                add(&mut step.faces[k], g, 8 * k);
            }
            add(&mut step.solids, g, bc::TALLY_SOLIDS);
            let s = bc::TALLY_SPONGE;
            step.sponge.cell_change(g[s], [g[s + 1], g[s + 2], g[s + 3]]);
        }

        let mass_now = *domain_cells as f64 + counters.domain_mass.value();
        for a in 0..3 {
            counters.body_force[a].add(kick[a] * mass_now);
        }
        let gained = step.total().mass;
        counters.domain_mass.add_dd(gained);
        counters.total.add(&step);
        counters.last = step;
        counters.steps += 1;
        Ok(())
    }
}

/// The passes of one step of an [`OpenLevel`] ([`OpenLevel::begin_step`]).
pub(crate) struct OpenStep<'a> {
    open: &'a mut OpenLevel,
    step: BcStep,
}

impl StepHooks for OpenStep<'_> {
    fn gpu_after_macro(&mut self, gpu: &mut GpuLevel) -> Result<(), SimError> {
        if let Some(p) = &mut self.open.gpu
            && p.macro_early > 0
        {
            p.bc.macro_items(gpu, &self.step, 0..p.macro_early)?;
        }
        Ok(())
    }

    fn gpu_after_m_exchange(&mut self, gpu: &mut GpuLevel) -> Result<(), SimError> {
        if let Some(p) = &mut self.open.gpu {
            if p.n_macro > p.macro_early {
                p.bc.macro_items(gpu, &self.step, p.macro_early..p.n_macro)?;
            }
            if !p.pml_rows.is_empty() {
                p.bc.pml_d(gpu, &self.step)?;
            }
        }
        Ok(())
    }

    fn gpu_after_border_push(&mut self, gpu: &mut GpuLevel) -> Result<(), SimError> {
        if let Some(p) = &mut self.open.gpu {
            if p.layer_border > 0 {
                p.bc.sponge(gpu, &self.step, 0..p.layer_border)?;
            }
            // the integrals after every d is known; their copy to the host is queued
            // before the F of the border set, which the CPU waits for anyway
            if !p.pml_rows.is_empty() {
                p.bc.pml_update(gpu, &self.step)?;
            }
        }
        Ok(())
    }

    fn gpu_after_interior_push(&mut self, gpu: &mut GpuLevel) -> Result<(), SimError> {
        if let Some(p) = &mut self.open.gpu
            && p.n_layer > p.layer_border
        {
            p.bc.sponge(gpu, &self.step, p.layer_border..p.n_layer)?;
        }
        Ok(())
    }

    fn gpu_after_f_exchange(&mut self, gpu: &mut GpuLevel) -> Result<(), SimError> {
        if let Some(p) = &mut self.open.gpu {
            p.bc.finish(gpu, &self.step)?;
        }
        Ok(())
    }

    fn cpu_after_m_exchange(
        &mut self,
        host: &mut HostLevel,
        stepper: &CpuStepper,
    ) -> Result<(), SimError> {
        if let Some(p) = &mut self.open.cpu {
            if p.n_macro > 0 {
                p.bc.macro_items(stepper, host, &self.step, 0..p.n_macro)?;
            }
            if !p.pml_rows.is_empty() {
                p.bc.pml_d(stepper, host, &self.step)?;
            }
        }
        Ok(())
    }

    fn cpu_after_push(
        &mut self,
        host: &mut HostLevel,
        stepper: &CpuStepper,
        part: CpuPart,
    ) -> Result<(), SimError> {
        if let Some(p) = &mut self.open.cpu {
            let items = match part {
                CpuPart::Border => 0..p.layer_border,
                CpuPart::Interior => p.layer_border..p.n_layer,
                CpuPart::All => 0..p.n_layer,
            };
            if !items.is_empty() {
                p.bc.sponge(stepper, host, &self.step, items)?;
            }
            // after the last part: the integrals, and those the GPU copies packed for it
            if part != CpuPart::Border && !p.pml_rows.is_empty() {
                p.bc.pml_update(stepper, host, &self.step)?;
                let integrals = p.bc.pml_integrals();
                p.pml_pending.clear();
                for &r in &p.bc.tables().pml_send {
                    let r = r as usize;
                    p.pml_pending
                        .extend_from_slice(&integrals[r * PML_VALUES..(r + 1) * PML_VALUES]);
                }
            }
        }
        Ok(())
    }

    fn cpu_after_f_exchange(
        &mut self,
        host: &mut HostLevel,
        stepper: &CpuStepper,
    ) -> Result<(), SimError> {
        let OpenLevel { gpu, cpu, .. } = &mut *self.open;
        if let Some(p) = cpu {
            p.bc.finish(stepper, host, &self.step)?;
            // the integrals of the GPU's rows that the CPU copies, for its next d pass; the
            // copy came before the F the step has waited for
            if let Some(g) = gpu
                && !p.bc.tables().pml_recv.is_empty()
            {
                let sent = g.bc.pml_sent()?;
                let recv = p.bc.tables().pml_recv.clone();
                let integrals = p.bc.pml_integrals_mut();
                for (i, &r) in recv.iter().enumerate() {
                    let r = r as usize;
                    integrals[r * PML_VALUES..(r + 1) * PML_VALUES]
                        .copy_from_slice(&sent[i * PML_VALUES..(i + 1) * PML_VALUES]);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_distribution_carries_mass_and_momentum() {
        let u = [0.04, -0.03, 0.02];
        let g = RefDist::new(&u);
        let mut mass = 0.0;
        let mut mom = [0.0; 3];
        for q in 0..Q {
            mass += g.unit(q);
            for k in 0..3 {
                mom[k] += f64::from(C[q][k]) * g.unit(q);
            }
        }
        let tolerance = 1e-15;
        let err = (0..3)
            .map(|k| (mom[k] - u[k]).abs())
            .fold((mass - 1.0).abs(), f64::max);
        println!("sum g = {mass}, sum c g - u: max error {err:.2e} (tolerance {tolerance:e})");
        assert!(err < tolerance);
    }

    #[test]
    fn double_length_sum_keeps_small_terms() {
        let mut d = Dd::default();
        d.add(1.0);
        for _ in 0..1000 {
            d.add(1e-20);
        }
        d.add(-1.0);
        let got = d.value();
        println!("1 + 1000 * 1e-20 - 1 = {got:e} (expected 1e-17, tolerance 1e-30)");
        assert!((got - 1e-17).abs() < 1e-30);
    }
}
