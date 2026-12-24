//! Compressible walls: the reference of `docs/spec/wall_kernel.md` section 8 (step W4a).
//!
//! [`CompWallSim`] steps the nodes of a [`WallSim`] (its geometry, frames, sampling nodes and
//! wall-node graph) with the compressible model of `lbm-comp` (`docs/spec/compressible.md`):
//! the theta equilibrium and its collision, and the total energy `E` (6.4) as a 60-bit
//! fixed-point integer per node. The walls follow section 8 of the kernel spec:
//!
//! - **8.1**: the reflection uses the weights of the theta equilibrium,
//!   `w~_p(theta) = o_p(theta) / 3`, in `R_p`, `s~`, `M~`, the even equilibrium `E_p` and the
//!   tangential capacity `P~(n, theta)`; the wall-node graph of 5.2a is solved for the three
//!   temperature components `g^(k)` of `g~(T) = sum_k T^k g^(k)`, `T = theta / 3`.
//! - **8.2**: adiabatic walls exchange no energy. `E` changes only by integer fluxes that
//!   cancel exactly: the populations of 6.4 whose whole path lies in regular cells cross the
//!   faces of regular cells, and every population whose path box holds a wall node or a solid
//!   cell is counted on its link with its own pressure work `-3 w~_q (c . pu)` (theta
//!   weights: it cancels the momentum flux of the even part of the populations at any
//!   temperature) and its share of conduction and of the anti-diffusion of `A`. The mass the
//!   5.2a graph moves between wall nodes carries `m (a + c A)`, and the edges of that graph
//!   carry the pressure work `6 h~_e . (p U)_e` that closes the work on every wall node; the
//!   part of it that is not there in a uniform state, `D_b - 6 g~_b . (p U)_b`, is spread over
//!   the node and its graph neighbours by volume, as the 5.2a mass is (spec 8.7). Sources: the
//!   work of moving walls `-u_w . F_b` and of the body force.
//! - **8.3**: a node stores `V_b E_b`; its temperature comes from `E` and its entropy variable
//!   `A` is rewritten from it.
//! - **8.6**: the compressible wall law (van Driest with the adiabatic Crocco relation,
//!   recovery factor `Pr_t`), with [`crate::detmath::det_asin`].
//!
//! Every node has a valid `E` in the runs this reference is meant for; a node whose `E` is
//! missing or leaves no positive internal energy takes its temperature from `A`, as in
//! `lbm-comp`, and is counted ([`CompWallSim::energy_failures`]): the semi-Lagrangian step of
//! `A` is not done here, so such a node keeps the `A` of its last valid state.
//!
//! In a box without bodies every node is regular and a step gives the bits of
//! `lbm_comp::sim::CompSim` with the same parameters (checked in `tests/comp_walls.rs`).

use lbm_comp::collide::{CellExtras, collide_at, equilibrium};
use lbm_comp::force::{ForceStep, add_work, forced, kick_velocity};
use lbm_comp::params::{CompParams, DefectScheme, EnergyScheme};
use lbm_comp::sim::{conduction_difference, sensor_of};
use lbm_comp::thermo::{
    ENERGY_NONE, energy_to_f64, energy_to_fix_checked, entropy_of, internal_energy,
    kinematic_viscosity, kinetic_energy, rho_pow, sound_speed, theta_from_internal, theta_of,
};
use lbm_core::{C, OPP, Q};
use lbm_ref::{Gradients, mass_and_momentum, wale};
use rayon::prelude::*;

use super::kernel_table::KernelTable;
use super::{MassGraph, Nbr, PARALLEL_MIN_NODES, WallModelVariant, WallRule, WallSim, cq, dot};
use crate::column::WallColumns;
use crate::detmath::det_asin;

/// The parts of the table for several devices (`docs/spec/wall_kernel.md` 8.11).
mod split;
pub use split::{TablePart, WallLink, WholeTable, wall_exchange};

/// Share of the orders of its axes in which a population that changes `k + 1` coordinates
/// crosses one of them after `s` others (`compressible.md` 6.4), indexed `[k][s]`.
const PATH_WEIGHT: [[f64; 3]; 3] = [
    [1.0, 0.0, 0.0],
    [0.5, 0.5, 0.0],
    [1.0 / 3.0, 1.0 / 6.0, 1.0 / 3.0],
];

/// Index of the macroscopic values `[drho, u_x, u_y, u_z, theta, A]`.
const M_DRHO: usize = 0;
const M_THETA: usize = 4;
const M_A: usize = 5;

/// Number of nonzero components of `c_q`.
fn nonzero(q: usize) -> usize {
    C[q].iter().filter(|&&v| v != 0).count()
}

/// Weight of the theta equilibrium, `w~_p(T) = o_p / 3` with
/// `o_p = (T/2)^(n - 1) (1 - T)^(3 - n) / 2` and `T = theta / 3` (spec 8.1), for a moving
/// direction (`n >= 1`).
pub fn theta_weight(q: usize, t: f64) -> f64 {
    match nonzero(q) {
        1 => ((1.0 - t) * (1.0 - t)) / 6.0,
        2 => (t * (1.0 - t)) / 12.0,
        3 => (t * t) / 24.0,
        _ => 0.0,
    }
}

/// The coefficients of `w~_p(T) = W0 + T W1 + T^2 W2` (spec 8.1, the split of `s~` and `g`).
fn theta_weight_coefficients(q: usize) -> [f64; 3] {
    match nonzero(q) {
        1 => [1.0 / 6.0, -1.0 / 3.0, 1.0 / 6.0],
        2 => [0.0, 1.0 / 12.0, -1.0 / 12.0],
        3 => [0.0, 0.0, 1.0 / 24.0],
        _ => [0.0; 3],
    }
}

/// Wall-law state of a wall-model node (spec 8.6).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompNodeWall {
    /// Wall temperature, density and kinematic viscosity from the sample (8.6, 1).
    pub theta_w: f64,
    pub rho_w: f64,
    pub nu_w: f64,
    /// Transformed sample speed `U_s = asin(beta u_s) / beta` (8.6, 2).
    pub u_transformed: f64,
    /// Wall shear stress `tau_w = rho_w u_tau^2`.
    pub tau_w: f64,
}

/// One regular face of the energy pass: cells `l` and `l + e_axis`, both regular. `excluded[q]`
/// has bit `s` set when the population `(q, subset s)` of 6.4 has a wall node or a solid cell
/// in its path box and is counted by a link instead, with its pressure work; `keep` is the
/// share of conduction and anti-diffusion left to the face (1 when nothing is excluded).
#[derive(Clone, Debug)]
struct FaceRec {
    l: u32,
    r: u32,
    axis: u8,
    plain: bool,
    keep: f64,
    excluded: [u8; Q],
}

/// One link of the energy pass (spec 8.2, 4): from node `a` to node `b` along `q` (upper half
/// of the directions), open volume `o`, and the nodes behind `a` (`a - c_q`) and ahead of `b`
/// (`b + c_q`) with their volume shares (empty: a solid cell).
#[derive(Clone, Debug)]
struct LinkRec {
    a: u32,
    b: u32,
    q: u8,
    o: f64,
    behind: Vec<(u32, f64)>,
    ahead: Vec<(u32, f64)>,
}

/// What the 5.2a rule moved in one step, for the energy pass: pair masses `(into, from, mass)`,
/// the pressure work on the edges of the graph `(into, from, energy)` (`from = u32::MAX` for an
/// open boundary), and per node the part of its edge work that a uniform state does not give,
/// `D_b - 6 g~_b . (p U)_b` (spread by volume). The mass `a_b . X_b` a node gains from the
/// normal motion of its wall carries no energy here: that energy is the work `-u_w . F_b`
/// (spec 8.7).
#[derive(Clone, Debug, Default)]
struct MassMoves {
    pairs: Vec<(u32, u32, f64)>,
    work: Vec<(u32, u32, f64)>,
    work_dev: Vec<f64>,
    /// Wall elements: `(into, from, energy of the mass, pressure work)` of the mass a surfel
    /// moves between the nodes it gathers from (spec 8.8); `from` is the surfel's own node.
    surfel: Vec<(u32, u32, f64, f64)>,
}

/// Reflection of one surfel in the compressible model: reflected values, wall stress, the
/// moving wall's `p u_w` at the surfel state, and `T = theta / 3`.
#[derive(Clone, Copy, Debug)]
struct SurfelComp {
    r: [f64; Q],
    phi: [f64; 3],
    pu: [f64; 3],
    t: f64,
}

impl Default for SurfelComp {
    fn default() -> Self {
        SurfelComp {
            r: [0.0; Q],
            phi: [0.0; 3],
            pu: [0.0; 3],
            t: 0.0,
        }
    }
}

/// Kinds of the energy budget ([`CompWallSim::energy_budget_of_last_step`]).
pub const BUDGET_KINDS: usize = 9;

/// Reflected values, momentum given to the wall, applied stress and reflection velocity of
/// one node.
type Reflected = ([f64; Q], [f64; 3], [f64; 3], [f64; 3]);

/// `ring_face` of a face that is not regular (the other cell is a wall node or solid): no
/// face flux, the links carry the energy (`docs/spec/wall_kernel.md` 8.9).
pub const FACE_NONE: i64 = -1;
/// `ring_face` of a plain face (the face flux of `compressible.md` 6.4).
pub const FACE_PLAIN: i64 = -2;
/// Kinds of an item of the energy lists `eg_item = 4 k + kind`: link `k` into the cell (its
/// `b` end), out of it (its `a` end), mixing slot `k` into the cell (the slot's node), out of
/// it (the surfel's own node).
pub const EG_INTO: i64 = 0;
pub const EG_FROM: i64 = 1;
pub const EG_MIX_INTO: i64 = 2;
pub const EG_MIX_FROM: i64 = 3;

/// The compressible part of the kernel table (`docs/spec/wall_kernel.md` 8.9). A masked cell
/// `i` is table node `i` below `n` (the length of the [`KernelTable`]) or ring cell `i - n`.
#[derive(Clone, Debug, Default)]
pub struct CompKernelTable {
    /// Node of this stepper of each ring cell, and its patch slot.
    pub ring_node: Vec<u32>,
    pub ring_slot: Vec<i64>,
    /// `[n_ring * 3]`: the cell of each ring cell in the frame of the patch origins (as the
    /// table's `node_cell`, through the stepper's [`super::kernel_table::CellFrame`]; host side
    /// only, the kernels take a ring cell's position from the view's patch origins).
    pub ring_cell: Vec<i32>,
    /// Faces `+x, +y, +z` of each ring cell: [`FACE_NONE`], [`FACE_PLAIN`] or the index of a
    /// mixed face in `mf_keep` and `mf_excl`.
    pub ring_face: Vec<[i64; 3]>,
    /// Mixed faces: the share of conduction and anti-diffusion left to the face, and per
    /// direction the bit of every path subset counted by a link.
    pub mf_keep: Vec<f64>,
    pub mf_excl: Vec<[u8; Q]>,
    /// Links (8.2, 4): masked cells of both ends, direction (upper half), open volume.
    pub lk_a: Vec<i64>,
    pub lk_b: Vec<i64>,
    pub lk_q: Vec<u8>,
    pub lk_o: Vec<f64>,
    /// Nodes behind `a` and ahead of `b` (M references) with their shares (CSR).
    pub lk_bh_start: Vec<i64>,
    pub lk_bh_ref: Vec<i64>,
    pub lk_bh_w: Vec<f64>,
    pub lk_ah_start: Vec<i64>,
    pub lk_ah_ref: Vec<i64>,
    pub lk_ah_w: Vec<f64>,
    /// Mixing slots of the wall elements (8.8): `[n_surfels + 1]` offsets, the table node of
    /// each slot (ascending within a surfel), and the slot of every surfel overlap.
    pub mx_start: Vec<i64>,
    pub mx_node: Vec<i64>,
    pub sf_slot: Vec<i64>,
    /// Energy lists of the masked cells (CSR of `4 k + kind`, see [`EG_INTO`]).
    pub eg_start: Vec<i64>,
    pub eg_item: Vec<i64>,
    /// Wall mask of the level: the first nodes of the table, the ring cells and the solid
    /// cells.
    pub mask: Vec<u64>,
    /// The stepper has the Spalart-Allmaras model (`docs/spec/turbulence.md` 9.4): the four
    /// arrays below are filled.
    pub sa: bool,
    /// The arrays are those of the k-omega SST model (14.5), with `sa` set too: no node holds
    /// a wall curve, and every node that sees a wall holds given values.
    pub sst: bool,
    /// Class of every table node in the step of `nu~`: [`SA_K_GIVEN`], [`SA_K_CURVE`], or
    /// the class of [`WallSim::sa_node_classes`] of a node that solves the model (2 cubic,
    /// 3 quadratic, 4 upwind, 5 quadratic with the wall curve).
    pub sa_class: Vec<u8>,
    /// The same of every ring cell (2, 3 or 4).
    pub sa_ring: Vec<u8>,
    /// Wall distance of every table node, cells.
    pub sa_dist: Vec<f64>,
    /// Per table node, bit `(dx + 1) + 3 (dy + 1) + 9 (dz + 1)`: that cell of the `3^3` around
    /// is a full cell (read with class 5).
    pub sa_full: Vec<u32>,
}

/// [`CompKernelTable::sa_class`] of a node of the wall function that holds
/// `nu~ = kappa u_tau sqrt(rho_w / rho) d`.
pub const SA_K_GIVEN: u8 = 0;
/// [`CompKernelTable::sa_class`] of a cut cell that holds the wall curve of its sampling node.
pub const SA_K_CURVE: u8 = 1;

impl CompKernelTable {
    /// `lbm_wall_comp_table::sa` of the kernels: 0 without a turbulence model, 1 with the arrays
    /// of the Spalart-Allmaras model, 2 with those of the k-omega SST model.
    pub fn model_kind(&self) -> i64 {
        i64::from(self.sa) + i64::from(self.sa && self.sst)
    }

    /// Gives back the spare capacity of every array (a table kept for long).
    pub fn shrink_to_fit(&mut self) {
        self.ring_node.shrink_to_fit();
        self.ring_slot.shrink_to_fit();
        self.ring_cell.shrink_to_fit();
        self.ring_face.shrink_to_fit();
        self.mf_keep.shrink_to_fit();
        self.mf_excl.shrink_to_fit();
        self.lk_a.shrink_to_fit();
        self.lk_b.shrink_to_fit();
        self.lk_q.shrink_to_fit();
        self.lk_o.shrink_to_fit();
        self.lk_bh_start.shrink_to_fit();
        self.lk_bh_ref.shrink_to_fit();
        self.lk_bh_w.shrink_to_fit();
        self.lk_ah_start.shrink_to_fit();
        self.lk_ah_ref.shrink_to_fit();
        self.lk_ah_w.shrink_to_fit();
        self.mx_start.shrink_to_fit();
        self.mx_node.shrink_to_fit();
        self.sf_slot.shrink_to_fit();
        self.eg_start.shrink_to_fit();
        self.eg_item.shrink_to_fit();
        self.mask.shrink_to_fit();
        self.sa_class.shrink_to_fit();
        self.sa_ring.shrink_to_fit();
        self.sa_dist.shrink_to_fit();
        self.sa_full.shrink_to_fit();
    }
}

/// The compressible stepper on the nodes of a [`WallSim`].
pub struct CompWallSim {
    sim: WallSim,
    par: CompParams,
    /// `[drho, u_x, u_y, u_z, theta, A]` of every node after the last macroscopic pass.
    m: Vec<[f64; 6]>,
    /// Stored total energy `V_b E_b` of every node (fixed point, `ENERGY_NONE` when missing).
    e: Vec<i64>,
    /// Entropy variable of the last valid state.
    a: Vec<f64>,
    /// True for the nodes of the wall region (cut, collecting, or in a split cell).
    wall_node: Vec<bool>,
    faces: Vec<FaceRec>,
    links: Vec<LinkRec>,
    /// The wall-node graph for `g^(0)`, `g^(1)`, `g^(2)` (spec 8.1), wall model only.
    graph: Option<[MassGraph; 3]>,
    nu_t: Vec<f64>,
    node_wall: Vec<CompNodeWall>,
    energy_failures: usize,
    /// Diagnostics: per node and step the energy gained by each kind of term (see
    /// [`CompWallSim::energy_budget_of_last_step`]).
    keep_budget: bool,
    budget: Vec<[f64; BUDGET_KINDS]>,
    /// The box is a part of a level (ghost nodes on its open faces): for the kernel table
    /// only, it does not step.
    part: bool,
}

impl CompWallSim {
    /// The compressible stepper on the nodes of `sim`, with the model `par`.
    ///
    /// # Panics
    ///
    /// The reference steps boxes without open or symmetry faces (decision D8), the total
    /// energy ([`EnergyScheme::Total`], `gamma != 1`), gradients on, and the wall rules of the
    /// spec: bounce-back, or the wall model with [`WallModelVariant::SURFEL`] (the default, 8.8)
    /// or [`WallModelVariant::SPEC`] (8.7) and no groups. A box with ghost nodes (open faces)
    /// is a part of a level whose cells outside the box are regular: it gives the kernel table
    /// ([`CompWallSim::kernel_table`]) but does not step.
    pub fn new(sim: WallSim, par: CompParams) -> Self {
        let part = sim.geo.nodes.iter().any(|n| n.ghost);
        assert!(
            par.energy == EnergyScheme::Total && par.gamma != 1.0,
            "compressible walls: total energy with gamma != 1 only"
        );
        assert!(sim.use_gradient, "compressible walls: gradients must be on");
        assert!(sim.blend.is_none() && sim.eddy.is_none(), "compressible walls: no experiment rules");
        assert!(
            sim.sa.is_none() || sim.params.c_wale == par.base.c_wale,
            "compressible walls: the Spalart-Allmaras model blends with the WALE of the stepper"
        );
        if matches!(sim.rule, WallRule::WallModel { .. }) {
            assert!(
                sim.variant == WallModelVariant::SPEC || sim.variant == WallModelVariant::SURFEL,
                "compressible walls: the spec reflection only"
            );
            assert!(
                (0..sim.geo.nodes.len()).all(|b| sim.members[b].len() <= 1),
                "compressible walls: no wall-model groups"
            );
        }
        let nn = sim.geo.nodes.len();
        let geo = &sim.geo;
        // (a ghost node of a part box is a regular cell of the level: it collects only
        // because the box has no node beyond it)
        let wall_node: Vec<bool> = (0..nn)
            .map(|b| {
                let node = &geo.nodes[b];
                !node.ghost && (node.cut || sim.collects[b] || geo.nodes_of(node.cell).len() > 1)
            })
            .collect();
        let mut out = CompWallSim {
            m: vec![[0.0; 6]; nn],
            e: vec![ENERGY_NONE; nn],
            a: vec![0.0; nn],
            wall_node,
            faces: Vec::new(),
            links: Vec::new(),
            graph: None,
            nu_t: vec![0.0; nn],
            node_wall: vec![CompNodeWall::default(); nn],
            energy_failures: 0,
            keep_budget: false,
            budget: Vec::new(),
            part,
            par,
            sim,
        };
        out.build_faces_and_links();
        if matches!(out.sim.rule, WallRule::WallModel { .. }) && !out.sim.variant.surfel {
            out.graph = Some(out.build_graphs());
        }
        out.set_state(|_| (1.0, [0.0; 3], 1.0));
        out
    }

    /// The node in `cell` when the cell holds exactly one node and it is not a wall node.
    fn regular_node(&self, cell: [i64; 3]) -> Option<usize> {
        let r = self.sim.geo.nodes_of(cell);
        (r.len() == 1 && !self.wall_node[r.start]).then_some(r.start)
    }

    /// A cell beyond the open faces of a part box (and its ghost layer), or beyond the ghost
    /// ring of a band: a regular cell of the level.
    fn outside(&self, cell: [i64; 3]) -> bool {
        let geo = &self.sim.geo;
        self.part
            && geo.nodes_of(cell).is_empty()
            && (geo.cell_slot(cell).is_none()
                || (0..3).any(|a| {
                    geo.axes[a] == crate::AxisKind::Open && (cell[a] < 0 || cell[a] >= geo.n[a] as i64)
                }))
    }

    /// True when every cell of the path box of a population leaving `cell` along `q` is a
    /// regular cell (spec 8.2, 4).
    fn box_regular(&self, cell: [i64; 3], q: usize) -> bool {
        let c = C[q];
        let axes: Vec<usize> = (0..3).filter(|&a| c[a] != 0).collect();
        (0..(1usize << axes.len())).all(|t| {
            let mut x = cell;
            for (k, &a) in axes.iter().enumerate() {
                if t & (1 << k) != 0 {
                    x[a] += i64::from(c[a]);
                }
            }
            self.regular_node(x).is_some() || self.outside(x)
        })
    }

    fn build_faces_and_links(&mut self) {
        let (faces, links) = self.faces_and_links(self.sim.geo.nodes.len() >= PARALLEL_MIN_NODES);
        self.faces = faces;
        self.links = links;
    }

    /// The faces and the links of the energy pass, node by node; with `threads` every node on
    /// the threads, the lists kept in the order of the nodes (those of one thread).
    fn faces_and_links(&self, threads: bool) -> (Vec<FaceRec>, Vec<LinkRec>) {
        let geo = &self.sim.geo;
        let nn = geo.nodes.len();
        let faces_of = |l: usize| -> Vec<FaceRec> {
            let mut faces = Vec::new();
            if self.wall_node[l] {
                return faces;
            }
            let cl = geo.nodes[l].cell;
            for axis in 0..3 {
                if geo.n[axis] == 1 {
                    continue;
                }
                let mut cr = cl;
                cr[axis] += 1;
                let Some(r) = self.regular_node(cr) else {
                    continue;
                };
                let mut excluded = [0u8; Q];
                let mut keep = 0.0;
                for q in 0..Q {
                    let c = C[q];
                    if c[axis] == 0 {
                        continue;
                    }
                    let base = if c[axis] > 0 { cl } else { cr };
                    let others: Vec<usize> = (0..3).filter(|&b| b != axis && c[b] != 0).collect();
                    for subset in 0..(1usize << others.len()) {
                        let mut x = base;
                        let mut before = 0;
                        for (k, &b) in others.iter().enumerate() {
                            if subset & (1 << k) != 0 {
                                x[b] -= i64::from(c[b]);
                                before += 1;
                            }
                        }
                        if self.box_regular(x, q) {
                            keep += 3.0 * self.sim.lat.w[q] * PATH_WEIGHT[others.len()][before];
                        } else {
                            excluded[q] |= 1 << subset;
                        }
                    }
                }
                let plain = excluded.iter().all(|&e| e == 0);
                faces.push(FaceRec {
                    l: l as u32,
                    r: r as u32,
                    axis: axis as u8,
                    plain,
                    keep: if plain { 1.0 } else { keep },
                    excluded,
                });
            }
            faces
        };
        let links_of = |a: usize| -> Vec<LinkRec> {
            let mut links = Vec::new();
            let ca = geo.nodes[a].cell;
            for q in (Q / 2 + 1)..Q {
                if self.box_regular(ca, q) {
                    continue;
                }
                for l in geo.out_links(a, q) {
                    let b = l.node as usize;
                    if b == a {
                        continue;
                    }
                    let share = |list: &[crate::geom::Link]| -> Vec<(u32, f64)> {
                        let total: f64 = list.iter().map(|k| k.volume).sum();
                        if total > 0.0 {
                            list.iter().map(|k| (k.node, k.volume / total)).collect()
                        } else {
                            Vec::new()
                        }
                    };
                    links.push(LinkRec {
                        a: a as u32,
                        b: l.node,
                        q: q as u8,
                        o: l.volume,
                        behind: share(geo.in_links(a, q)),
                        ahead: share(geo.out_links(b, q)),
                    });
                }
            }
            links
        };
        if threads {
            rayon::join(
                || (0..nn).into_par_iter().flat_map_iter(faces_of).collect(),
                || (0..nn).into_par_iter().flat_map_iter(links_of).collect(),
            )
        } else {
            ((0..nn).flat_map(faces_of).collect(), (0..nn).flat_map(links_of).collect())
        }
    }

    /// Whether the faces and the links the stepper holds are, bit for bit and in their order,
    /// those one thread makes and those the threads make (a check for the tests), with the
    /// numbers of faces and links.
    #[doc(hidden)]
    pub fn faces_and_links_in_order(&self) -> (bool, usize, usize) {
        let same = |x: &(Vec<FaceRec>, Vec<LinkRec>)| {
            let share = |a: &[(u32, f64)], b: &[(u32, f64)]| a.len() == b.len() && a.iter().zip(b).all(|(p, q)| p.0 == q.0 && p.1.to_bits() == q.1.to_bits());
            x.0.len() == self.faces.len()
                && x.1.len() == self.links.len()
                && x.0.iter().zip(&self.faces).all(|(a, b)| {
                    (a.l, a.r, a.axis, a.plain, a.keep.to_bits(), a.excluded) == (b.l, b.r, b.axis, b.plain, b.keep.to_bits(), b.excluded)
                })
                && x.1.iter().zip(&self.links).all(|(a, b)| {
                    (a.a, a.b, a.q, a.o.to_bits()) == (b.a, b.b, b.q, b.o.to_bits()) && share(&a.behind, &b.behind) && share(&a.ahead, &b.ahead)
                })
        };
        (same(&self.faces_and_links(false)) && same(&self.faces_and_links(true)), self.faces.len(), self.links.len())
    }

    /// The wall-node graph for the three temperature components of `g~` (spec 8.1):
    /// `g^(0) = S0 + a / 6`, `g^(1) = S1`, `g^(2) = S2`, `s~(T) = S0 + T S1 + T^2 S2`.
    fn build_graphs(&self) -> [MassGraph; 3] {
        let sim = &self.sim;
        let geo = &sim.geo;
        let nn = geo.nodes.len();
        let mut st = [vec![[0.0; 3]; nn], vec![[0.0; 3]; nn], vec![[0.0; 3]; nn]];
        for b in 0..nn {
            if geo.nodes[b].ghost || !sim.collects[b] {
                continue;
            }
            for p in 0..Q {
                let cp = geo.collected[b][p];
                if cp <= 0.0 {
                    continue;
                }
                let w = theta_weight_coefficients(p);
                for k in 0..3 {
                    for a in 0..3 {
                        st[k][b][a] += cp * w[k] * f64::from(C[p][a]);
                    }
                }
            }
            let av = geo.nodes[b].wall_vector;
            for a in 0..3 {
                st[0][b][a] += av[a] / 6.0;
            }
        }
        let [s0, s1, s2] = st;
        [
            sim.solve_mass_graph(s0, 0),
            sim.solve_mass_graph(s1, 0),
            sim.solve_mass_graph(s2, 0),
        ]
    }

    /// Sets every node to the theta equilibrium of `state(centroid) = (rho, u, theta)`, the
    /// entropy variable from it and no total energy (the first macroscopic pass writes it, as
    /// in `lbm_comp::sim::CompSim::set_state`).
    pub fn set_state(&mut self, state: impl Fn([f64; 3]) -> (f64, [f64; 3], f64)) {
        let gamma = self.par.gamma;
        for b in 0..self.sim.geo.nodes.len() {
            let (rho, u, theta) = state(self.sim.geo.nodes[b].centroid);
            self.sim.f[b] = equilibrium(&self.sim.lat, rho, &u, theta);
            self.a[b] = entropy_of(rho, theta, gamma);
            self.e[b] = ENERGY_NONE;
        }
    }

    /// The underlying stepper (geometry, frames, wall data of the last step).
    pub fn wall_sim(&self) -> &WallSim {
        &self.sim
    }

    /// See [`WallSim::set_force`].
    pub fn set_force(&mut self, now: lbm_core::force::Force) {
        self.sim.set_force(now);
    }

    /// See [`WallSim::set_force_prev`].
    pub fn set_force_prev(&mut self, prev: lbm_core::force::Force) {
        self.sim.set_force_prev(prev);
    }

    /// See [`WallSim::set_force_level`].
    pub fn set_force_level(&mut self, level: usize) {
        self.sim.set_force_level(level);
    }

    /// See [`WallSim::force_step`].
    pub fn force_step(&self) -> Result<lbm_core::force::ForceStep, lbm_core::force::ForceError> {
        self.sim.force_step()
    }

    /// See [`WallSim::set_cell_frame`].
    pub fn set_cell_frame(&mut self, frame: super::kernel_table::CellFrame) {
        self.sim.set_cell_frame(frame);
    }

    /// The model parameters.
    pub fn params(&self) -> &CompParams {
        &self.par
    }

    /// Populations (deviations from the lattice weights) of every node.
    pub fn populations(&self) -> &[[f64; Q]] {
        &self.sim.f
    }

    /// Mutable populations.
    pub fn populations_mut(&mut self) -> &mut [[f64; Q]] {
        &mut self.sim.f
    }

    /// Stored total energy `V_b E_b` of every node.
    pub fn stored_energy(&self) -> &[i64] {
        &self.e
    }

    /// Entropy variable of every node (of its last valid state).
    pub fn entropy_variable(&self) -> &[f64] {
        &self.a
    }

    /// Mutable stored energy and entropy variable.
    pub fn energy_state_mut(&mut self) -> (&mut [i64], &mut [f64]) {
        (&mut self.e, &mut self.a)
    }

    /// `[drho, u_x, u_y, u_z, theta, A]` of every node from the last macroscopic pass.
    pub fn macroscopic(&self) -> &[[f64; 6]] {
        &self.m
    }

    /// Post-collision values of every node and reflected values `R_p` of the collecting nodes
    /// (the directions with a collected volume) in the last step, as deviations from the
    /// lattice weights: the stages the range check R5 of the integer kernel looks at (spec 9.3).
    pub fn stage_values(&self) -> (&[[f64; Q]], &[[f64; Q]]) {
        (&self.sim.post, &self.sim.refl)
    }

    /// Wall-law state of every node in the last step.
    pub fn node_walls(&self) -> &[CompNodeWall] {
        &self.node_wall
    }

    /// Eddy viscosity of every node in the last step.
    pub fn eddy_viscosity(&self) -> &[f64] {
        &self.nu_t
    }

    /// True for the nodes of the wall region.
    pub fn wall_nodes(&self) -> &[bool] {
        &self.wall_node
    }

    /// Nodes of the last macroscopic pass without a valid total energy.
    pub fn energy_failures(&self) -> usize {
        self.energy_failures
    }

    /// Keeps the energy budget of every step (diagnostics).
    pub fn set_energy_budget(&mut self, on: bool) {
        self.keep_budget = on;
    }

    /// Energy each node gained in the last step (with [`CompWallSim::set_energy_budget`]), in
    /// floating point, by kind: regular faces, link populations, link pressure work, link
    /// anti-diffusion, link conduction, 5.2a pair masses, pressure work on the 5.2a edges, wall
    /// work, and the spreading of the edge work over the wall nodes.
    pub fn energy_budget_of_last_step(&self) -> &[[f64; BUDGET_KINDS]] {
        &self.budget
    }

    /// Regular faces, those of them with a part of their populations counted by links, and
    /// links.
    pub fn energy_paths(&self) -> (usize, usize, usize) {
        let mixed = self.faces.iter().filter(|f| !f.plain).count();
        (self.faces.len(), mixed, self.links.len())
    }

    /// Steps done.
    pub fn steps(&self) -> u64 {
        self.sim.steps
    }

    /// Total mass, momentum, and the exact sum of the stored energies (`None` when a node has
    /// none). The populations are summed node by node with their volumes.
    pub fn totals(&self) -> (f64, [f64; 3], Option<i128>) {
        let mut mass = 0.0;
        let mut mom = [0.0; 3];
        for (b, f) in self.sim.f.iter().enumerate() {
            let v = self.sim.geo.nodes[b].volume;
            let (d, j) = mass_and_momentum(f);
            mass += v * (1.0 + d);
            for a in 0..3 {
                mom[a] += v * j[a];
            }
        }
        let mut e = 0i128;
        for &x in &self.e {
            if x == ENERGY_NONE {
                return (mass, mom, None);
            }
            e += i128::from(x);
        }
        (mass, mom, Some(e))
    }

    /// Runs `steps` steps.
    pub fn run(&mut self, steps: usize) {
        for _ in 0..steps {
            self.step();
        }
    }

    // ------------------------------------------------------------------ kernel table

    /// The table of the compressible kernels (`docs/spec/wall_kernel.md` 8.9): the table of
    /// [`WallSim::kernel_table`] with the wall nodes of this stepper as its nodes, and the
    /// compressible part: the ring cells around them, the faces of the ring cells, the links
    /// and the mixing slots of the wall elements in the order this stepper sums them, the
    /// energy lists of every masked cell, and the wall mask. `slot` as in
    /// [`WallSim::kernel_table`]; the mask has one entry per patch up to the last slot of a
    /// node or a solid cell (extend it with zeros to the level's patches).
    pub fn kernel_table(
        &self,
        slot: impl Fn([i64; 3]) -> i64,
    ) -> Result<(KernelTable, CompKernelTable), String> {
        let sim = &self.sim;
        let geo = &sim.geo;
        let nn = geo.nodes.len();
        let t = sim.kernel_table_comp(&slot, self.part)?;
        if matches!(sim.rule, WallRule::WallModel { .. }) && sim.wall_eddy != super::WallNodeEddy::WallLaw {
            return Err("the compressible kernels take the wall-law eddy viscosity in wall-model nodes".into());
        }
        for b in 0..nn {
            if (t.table_of[b] >= 0) != self.wall_node[b] {
                return Err(format!("node {b}: table and wall nodes differ"));
            }
        }
        let n_tab = t.len();
        // masked cells: the table nodes, then the ring cells in node order
        let wall_cell = |cell: [i64; 3]| {
            let r = geo.nodes_of(cell);
            !self.outside(cell) && (r.is_empty() || r.into_iter().any(|b| self.wall_node[b]))
        };
        let mut mask_of: Vec<i64> = t.table_of.clone();
        let mut ct = CompKernelTable::default();
        for b in 0..nn {
            if self.wall_node[b] {
                continue;
            }
            let c = geo.nodes[b].cell;
            let mut near = false;
            for dz in -2..=2i64 {
                for dy in -2..=2i64 {
                    for dx in -2..=2i64 {
                        near |= wall_cell([c[0] + dx, c[1] + dy, c[2] + dz]);
                    }
                }
            }
            if near {
                let s = t.storage[b];
                if s < 0 {
                    return Err(format!("ring node {b}: not the first node of its cell"));
                }
                mask_of[b] = (n_tab + ct.ring_node.len()) as i64;
                ct.ring_node.push(b as u32);
                ct.ring_slot.push(s);
                for v in self.sim.cell_frame.cell(c) {
                    ct.ring_cell.push(i32::try_from(v).map_err(|_| format!("ring node {b}: cell {v} is out of the 32-bit frame"))?);
                }
            }
        }
        // in a part box the masked cells and their 26 neighbours lie inside the box, away from
        // its open faces (and inside a band, `WallGeometry::from_surface_band`)
        if self.part {
            let inside = |c: [i64; 3]| {
                geo.cell_slot(c).is_some()
                    && (0..3).all(|a| {
                        geo.axes[a] != crate::AxisKind::Open || (c[a] >= 0 && c[a] < geo.n[a] as i64)
                    })
            };
            let masked = t.node.iter().chain(ct.ring_node.iter()).map(|&b| geo.nodes[b as usize].cell);
            for c in masked {
                for d in 0..27i64 {
                    let x = [c[0] + d % 3 - 1, c[1] + (d / 3) % 3 - 1, c[2] + d / 9 - 1];
                    if !inside(x) {
                        return Err(format!(
                            "cell {c:?}: the wall region reaches an open face of the box (widen its margin)"
                        ));
                    }
                }
            }
        }
        // the faces of the ring cells; every other regular face must be plain
        let mut face_of: std::collections::HashMap<(u32, u8), usize> = std::collections::HashMap::new();
        for (k, f) in self.faces.iter().enumerate() {
            face_of.insert((f.l, f.axis), k);
            if mask_of[f.l as usize] < 0 && !f.plain {
                return Err(format!("face of node {} axis {}: not plain outside the mask", f.l, f.axis));
            }
        }
        for &b in &ct.ring_node {
            let mut codes = [FACE_NONE; 3];
            for (axis, code) in codes.iter_mut().enumerate() {
                if let Some(&k) = face_of.get(&(b, axis as u8)) {
                    let f = &self.faces[k];
                    if f.plain {
                        *code = FACE_PLAIN;
                    } else {
                        *code = ct.mf_keep.len() as i64;
                        ct.mf_keep.push(f.keep);
                        ct.mf_excl.push(f.excluded);
                    }
                }
            }
            ct.ring_face.push(codes);
        }
        // energy lists of the masked cells
        let n_mask = n_tab + ct.ring_node.len();
        let mut items: Vec<Vec<i64>> = vec![Vec::new(); n_mask];
        // links
        ct.lk_bh_start.push(0);
        ct.lk_ah_start.push(0);
        for (k, l) in self.links.iter().enumerate() {
            let (ma, mb) = (mask_of[l.a as usize], mask_of[l.b as usize]);
            if ma < 0 || mb < 0 {
                return Err(format!("link {} -> {}: an end outside the mask", l.a, l.b));
            }
            ct.lk_a.push(ma);
            ct.lk_b.push(mb);
            ct.lk_q.push(l.q);
            ct.lk_o.push(l.o);
            for &(n, w) in &l.behind {
                ct.lk_bh_ref.push(t.storage[n as usize]);
                ct.lk_bh_w.push(w);
            }
            ct.lk_bh_start.push(ct.lk_bh_ref.len() as i64);
            for &(n, w) in &l.ahead {
                ct.lk_ah_ref.push(t.storage[n as usize]);
                ct.lk_ah_w.push(w);
            }
            ct.lk_ah_start.push(ct.lk_ah_ref.len() as i64);
            items[mb as usize].push(4 * k as i64 + EG_INTO);
            items[ma as usize].push(4 * k as i64 + EG_FROM);
        }
        // mixing slots of the wall elements (8.8): the nodes of each surfel's overlaps,
        // ascending, as surfel_mixing sorts them
        ct.mx_start.push(0);
        if sim.variant.surfel && matches!(sim.rule, WallRule::WallModel { .. }) {
            for s in 0..geo.surfels.len() {
                let first = ct.mx_node.len();
                let mut nodes: Vec<u32> = geo.surfel_entries(s).iter().map(|e| e.node).collect();
                nodes.sort_unstable();
                nodes.dedup();
                for &b in &nodes {
                    ct.mx_node.push(t.table_of[b as usize]);
                }
                for e in geo.surfel_entries(s) {
                    let k = nodes.binary_search(&e.node).expect("node of the surfel");
                    ct.sf_slot.push((first + k) as i64);
                }
                let o = geo.surfels[s].node;
                for (k, &b) in nodes.iter().enumerate() {
                    if b != o {
                        let slot = (first + k) as i64;
                        items[t.table_of[b as usize] as usize].push(4 * slot + EG_MIX_INTO);
                        items[t.table_of[o as usize] as usize].push(4 * slot + EG_MIX_FROM);
                    }
                }
                ct.mx_start.push(ct.mx_node.len() as i64);
            }
        }
        ct.eg_start.push(0);
        for list in &items {
            ct.eg_item.extend_from_slice(list);
            ct.eg_start.push(ct.eg_item.len() as i64);
        }
        // the wall mask: the first nodes of the table, the ring cells, and the solid cells (the
        // compressible passes have no solid cells: they must skip them). One entry per patch up
        // to the last slot of a node or a solid cell.
        // (the cells of the geometry inside the box, in slot order: z, y, x; a band holds only
        // its own cells, the solid beyond it is the level's to mask)
        let n = geo.n.map(|v| v as i64);
        let mut solid = Vec::new();
        for k in 0..geo.n_slots() {
            let c = geo.slot_cell(k);
            if geo.cell_nodes[k].1 == 0 && (0..3).all(|a| (0..n[a]).contains(&c[a])) {
                let s = slot(c);
                if s < 0 {
                    return Err(format!("solid cell {c:?}: no slot"));
                }
                solid.push(s);
            }
        }
        let last = solid.iter().copied().max().unwrap_or(-1);
        ct.mask = vec![0u64; t.n_patches.max(((last + 64) / 64) as usize)];
        // (secondary nodes have no slot of their own: negative node_slot)
        for &s in t.node_slot.iter().chain(ct.ring_slot.iter()).chain(solid.iter()) {
            if s >= 0 {
                ct.mask[(s >> 6) as usize] |= 1u64 << (s & 63);
            }
        }
        self.kernel_table_sa(&t, &mut ct)?;
        Ok((t, ct))
    }

    /// The part of the table for the Spalart-Allmaras model (`docs/spec/turbulence.md` 9.4):
    /// the classes of the masked cells and what their step reads. The kernels take the
    /// unshielded model and the one with the aligned shielding (3.2), which read the same
    /// table, with the solved wall condition (4.1); every cell outside the mask must have the
    /// 125 full cells of the cubic stencil around it.
    ///
    /// A box that is a part of a level (the walls of the pool: a band around the bodies, a
    /// box with open faces) gets the classes of the whole level. The stepper's own classes
    /// count the cells outside the box as missing, but they are full cells of the level: a
    /// stencil leaves the box only on the fluid side (a cell without fluid within two cells of
    /// a node lies within two cells of a cell the surface meets, inside every band), and the
    /// ghost nodes of the box are regular cells of the level.
    fn kernel_table_sa(&self, t: &KernelTable, ct: &mut CompKernelTable) -> Result<(), String> {
        let sim = &self.sim;
        // the k-omega SST model (14.5) has the same arrays: its classes are the given node (every
        // node that sees a wall), cubic, quadratic and upwind
        let sst = sim.sst().is_some();
        let model = sim.spalart_allmaras();
        if model.is_none() && !sst {
            return Ok(());
        }
        if let Some(model) = model
            && (!matches!(model.outer, super::SaOuter::Rans | super::SaOuter::DdesAligned)
                || model.wall_nodes != (super::SaWallNodes::Solved { model_eddy: false }))
        {
            return Err("the compressible kernels take the Spalart-Allmaras model without shielding or with \
                        the aligned one, and with the solved wall condition (SaOuter::Rans or \
                        SaOuter::DdesAligned, SaWallNodes::Solved { model_eddy: false })"
                .into());
        }
        let geo = &sim.geo;
        let full_cell = |cell: [i64; 3]| {
            if self.outside(cell) {
                return true;
            }
            let r = geo.nodes_of(cell);
            r.len() == 1 && (geo.nodes[r.start].ghost || geo.nodes[r.start].volume == 1.0)
        };
        // the class of a node and the full cells of the 3 x 3 x 3 around it
        let class_of = |b: usize| -> (u8, u32) {
            if self.part {
                return sim.sa_class_with(b, full_cell);
            }
            let mut full = 0u32;
            for k in 0..27usize {
                let (dx, dy, dz) = (k % 3 + 1, (k / 3) % 3 + 1, k / 9 + 1);
                if sim.sa_stencil[b][dz * 25 + dy * 5 + dx] != u32::MAX {
                    full |= 1 << k;
                }
            }
            (sim.sa_class[b], full)
        };
        ct.sa = true;
        ct.sst = sst;
        for &node in &t.node {
            let b = node as usize;
            let w = &sim.wall[b];
            let sn = w.sample.0 as usize;
            let (own, full) = class_of(b);
            let class = match own {
                super::SA_WALL if sn != b && sim.sa_band[sn] => SA_K_CURVE,
                super::SA_WALL => SA_K_GIVEN,
                super::SA_GHOST => return Err(format!("table node {b}: a boundary node")),
                c => c,
            };
            let whole_cell = matches!(class, super::SA_CUBIC | super::SA_QUADRATIC | super::SA_NEAR);
            if whole_cell && t.storage[b] < 0 {
                return Err(format!("table node {b}: a full cell outside the patch slots"));
            }
            ct.sa_class.push(class);
            ct.sa_dist.push(sim.sa_dist[b]);
            ct.sa_full.push(full);
        }
        for &node in &ct.ring_node {
            let class = class_of(node as usize).0;
            if !matches!(class, super::SA_CUBIC | super::SA_QUADRATIC | super::SA_UPWIND) {
                return Err(format!("ring node {node}: class {class} of the Spalart-Allmaras step"));
            }
            ct.sa_ring.push(class);
        }
        let mut masked = vec![false; geo.nodes.len()];
        for &node in t.node.iter().chain(ct.ring_node.iter()) {
            masked[node as usize] = true;
        }
        let bad = (0..geo.nodes.len()).into_par_iter().find_map_first(|b| {
            if masked[b] || geo.nodes[b].ghost {
                return None;
            }
            let class = class_of(b).0;
            (class != super::SA_CUBIC).then_some((b, class))
        });
        if let Some((b, class)) = bad {
            return Err(format!("node {b}: class {class} of the Spalart-Allmaras step outside the mask"));
        }
        Ok(())
    }

    // ------------------------------------------------------------------ the step

    /// One time step: macroscopic values, wall law, collision, reflection and the 5.2a mass,
    /// energy, streaming.
    pub fn step(&mut self) {
        assert!(!self.part, "compressible walls: a part box gives the kernel table only (D8)");
        // the force step of this step (force.md 2.1, 4): the force set for it after the last one
        let fs = self.sim.force_step().expect("CompWallSim: the body force has no force step");
        self.macro_pass(&fs);
        self.step_columns();
        if matches!(self.sim.rule, WallRule::WallModel { .. }) {
            self.wall_functions();
        }
        // the Spalart-Allmaras model (`docs/spec/turbulence.md` 5.4, 8): the values of the
        // cut cells before the collision, the step of nu~ from the state of the collision
        let sa_local = self.sim.sa.is_some().then(|| self.sa_local());
        self.sim.sa_boundary_with(sa_local.as_deref());
        // the k-omega SST model (`docs/spec/turbulence.md` 14.4): the same places
        let sst_local = self.sim.sst.is_some().then(|| self.sst_local());
        self.sim.sst_boundary_with(sst_local.as_deref());
        self.collide_pass(&fs);
        self.sim.sa_step_with(sa_local.as_deref());
        self.sim.sst_step_with(sst_local.as_deref());
        let moves = if matches!(self.sim.rule, WallRule::WallModel { .. }) && self.sim.variant.surfel {
            self.reflect_surfel_pass()
        } else {
            self.reflect_pass()
        };
        if self.keep_budget {
            self.budget = self.energy_budget(&moves);
        }
        let e_new = self.energy_pass(&moves);
        self.sim.stream();
        if self.graph.is_some() {
            for b in 0..self.sim.geo.nodes.len() {
                let d = self.sim.mass_fix[b];
                if d != 0.0 {
                    for q in 0..Q {
                        self.sim.f[b][q] += d * self.sim.lat.w[q];
                    }
                }
            }
        }
        self.e = e_new;
    }

    /// The macroscopic pass (spec 8.3, `compressible.md` 6.4): the temperature from `E_b`
    /// where it leaves a positive internal energy, `A` rewritten from it; elsewhere from `A`
    /// and `E` rewritten from that.
    fn macro_pass(&mut self, fs: &ForceStep) {
        let gamma = self.par.gamma;
        let nn = self.sim.geo.nodes.len();
        let select = |b: usize| -> ([f64; 6], f64, i64, bool) {
            let (drho, j) = mass_and_momentum(&self.sim.f[b]);
            let rho = 1.0 + drho;
            // ==================== compressible: begin (kinetic energy of E, compressible.md 19.5)
            let vk = [0, 1, 2].map(|a| j[a] / rho);
            // ==================== compressible: end
            // M takes u = kick(w) at the centre of the node's cell, E pairs with w (force.md 2.3)
            let u = kick_velocity(fs, self.node_centre(b, fs), vk);
            let v = self.sim.geo.nodes[b].volume;
            if self.e[b] != ENERGY_NONE {
                let e = self.e[b];
                let rho_e = energy_to_f64(e) / v - kinetic_energy(rho, &vk); // compressible: V (19.5)
                if rho_e > 0.0 {
                    let theta = theta_from_internal(rho, rho_e, gamma);
                    let a = entropy_of(rho, theta, gamma);
                    return ([drho, u[0], u[1], u[2], theta, a], a, e, true);
                }
            }
            let a = self.a[b];
            let theta = theta_of(rho, a, gamma);
            let e = energy_to_fix_checked(
                (internal_energy(rho, theta, gamma) + kinetic_energy(rho, &vk)) * v, // compressible: V (19.5)
            )
            .unwrap_or(ENERGY_NONE);
            ([drho, u[0], u[1], u[2], theta, a], a, e, false)
        };
        let sel: Vec<([f64; 6], f64, i64, bool)> = if nn < PARALLEL_MIN_NODES {
            (0..nn).map(select).collect()
        } else {
            (0..nn).into_par_iter().map(select).collect()
        };
        let mut failures = 0;
        for (b, (m, a, e, ok)) in sel.into_iter().enumerate() {
            self.m[b] = m;
            self.a[b] = a;
            self.e[b] = e;
            self.sim.mac[b] = [m[0], m[1], m[2], m[3]];
            failures += usize::from(!ok);
        }
        // the first pass after `set_state` has no energy anywhere: not a failure
        self.energy_failures = if self.sim.steps == 0 { 0 } else { failures };
    }

    /// The wall columns of the next steps ([`WallSim::set_columns`]).
    pub fn set_columns(&mut self, columns: Option<WallColumns>) {
        self.sim.set_columns(columns);
    }

    /// The columns after the macroscopic pass: the nodes under them take their velocity at the
    /// same density and total energy, so the temperature takes up the change of the kinetic
    /// energy (`docs/spec/wall_column.md`).
    fn step_columns(&mut self) {
        let m = std::mem::take(&mut self.m);
        let du = self.sim.advance_columns(|b| [m[b][0], m[b][1], m[b][2], m[b][3], m[b][M_THETA]]);
        self.m = m;
        let gamma = self.par.gamma;
        for (b, d) in du {
            let b = b as usize;
            let m = self.m[b];
            let rho = 1.0 + m[M_DRHO];
            let (u0, t0) = ([m[1], m[2], m[3]], m[M_THETA]);
            let u1 = [0, 1, 2].map(|k| u0[k] + d[k]);
            let t1 = t0 - 1.5 * (gamma - 1.0) * (dot(&u1, &u1) - dot(&u0, &u0));
            let a = entropy_of(rho, t1, gamma);
            let (e0, e1) = (equilibrium(&self.sim.lat, rho, &u0, t0), equilibrium(&self.sim.lat, rho, &u1, t1));
            for q in 0..Q {
                self.sim.f[b][q] += e1[q] - e0[q];
            }
            self.m[b] = [m[0], u1[0], u1[1], u1[2], t1, a];
            self.a[b] = a;
            self.sim.mac[b] = [m[0], u1[0], u1[1], u1[2]];
        }
    }

    /// The compressible wall law of every wall-model node (spec 8.6).
    fn wall_functions(&mut self) {
        let WallRule::WallModel { law, .. } = self.sim.rule else {
            return;
        };
        let par = self.par;
        let gamma = par.gamma;
        let r = par.prandtl_t;
        let k = r * (3.0 * (gamma - 1.0) / gamma);
        let nn = self.sim.geo.nodes.len();
        let one = |b: usize| -> (f64, [f64; 3], CompNodeWall) {
            let w = &self.sim.wall[b];
            if w.area <= 0.0 {
                return (0.0, [0.0; 3], CompNodeWall::default());
            }
            let (sn, ys) = w.sample;
            let ms = &self.m[sn as usize];
            let uw = self.sim.geo.nodes[b].u_wall;
            let ur = [ms[1] - uw[0], ms[2] - uw[1], ms[3] - uw[2]];
            let un = dot(&ur, &w.normal);
            let ut = [0, 1, 2].map(|a| ur[a] - un * w.normal[a]);
            let speed = dot(&ut, &ut).sqrt();
            let dir = if speed > 0.0 {
                ut.map(|v| v / speed)
            } else {
                [0.0; 3]
            };
            let theta_s = ms[M_THETA];
            let rho_s = 1.0 + ms[M_DRHO];
            let theta_w = theta_s + k * (speed * speed) * 0.5;
            let rho_w = rho_s * theta_s / theta_w;
            let nu_w = kinematic_viscosity(&par, rho_w, theta_w);
            let beta = (k / (2.0 * theta_w)).sqrt();
            let bu = beta * speed;
            let u_transformed = if bu > 0.0 { det_asin(bu) / beta } else { speed };
            // the stress of the wall columns where they stand, else that of the law
            let (u_tau, dir) = match self.sim.column_stress.get(b) {
                Some(Some((tau, d))) => ((tau / rho_w).sqrt(), *d),
                _ => (law.u_tau(u_transformed, ys, nu_w), dir),
            };
            let tau_w = rho_w * (u_tau * u_tau);
            (
                u_tau,
                dir,
                CompNodeWall {
                    theta_w,
                    rho_w,
                    nu_w,
                    u_transformed,
                    tau_w,
                },
            )
        };
        let res: Vec<(f64, [f64; 3], CompNodeWall)> = if nn < PARALLEL_MIN_NODES {
            (0..nn).map(one).collect()
        } else {
            (0..nn).into_par_iter().map(one).collect()
        };
        for (b, (u_tau, dir, cw)) in res.into_iter().enumerate() {
            self.sim.wall[b].u_tau = u_tau;
            self.sim.wall[b].t_dir = dir;
            self.node_wall[b] = cw;
        }
    }

    /// `Gamma_a` of node `n` (`compressible.md` 4.2).
    fn defect_flux(&self, n: usize, axis: usize) -> f64 {
        let m = &self.m[n];
        let rho = 1.0 + m[M_DRHO];
        let u = m[1 + axis];
        let mut g = 1.0 - m[M_THETA];
        if self.par.cubic_fd {
            g -= u * u;
        }
        rho * u * g
    }

    /// Defect source `S_a` of node `b` (`compressible.md` 4.2): the neighbours of the gradient
    /// rule; an axis with a solid neighbour gets no source (the rule for a missing neighbour).
    fn defect_source(&self, b: usize) -> [f64; 3] {
        let par = &self.par;
        let thermal = par.cubic_fd || par.gamma != 1.0;
        if par.defect == DefectScheme::Off || !thermal {
            return [0.0; 3];
        }
        let m = &self.m[b];
        let speed = (m[1] * m[1] + m[2] * m[2] + m[3] * m[3]).sqrt();
        let beta = match par.defect {
            DefectScheme::Characteristic => {
                let mach = speed / sound_speed(m[M_THETA], par.gamma);
                let [lo, hi] = par.upwind_mach;
                if hi > lo {
                    ((mach - lo) / (hi - lo)).clamp(0.0, 1.0)
                } else if mach >= lo {
                    1.0
                } else {
                    0.0
                }
            }
            _ => 0.0,
        };
        let mut s = [0.0; 3];
        for (axis, sa) in s.iter_mut().enumerate() {
            if self.sim.geo.n[axis] == 1 {
                continue;
            }
            let (Nbr::Node(im), Nbr::Node(ip)) = (self.sim.nbr[b][axis][0], self.sim.nbr[b][axis][1])
            else {
                continue;
            };
            let (gm, g0, gp) = (
                self.defect_flux(im as usize, axis),
                self.defect_flux(b, axis),
                self.defect_flux(ip as usize, axis),
            );
            let central = (gp - gm) * 0.5;
            let u = m[1 + axis];
            *sa = match par.defect {
                DefectScheme::Central => central,
                DefectScheme::Upwind => {
                    if u >= 0.0 {
                        g0 - gm
                    } else {
                        gp - g0
                    }
                }
                DefectScheme::Characteristic => {
                    if beta > 0.0 && speed > 0.0 {
                        central - beta * (u / speed) * (gp - 2.0 * g0 + gm) * 0.5
                    } else {
                        central
                    }
                }
                DefectScheme::Off => 0.0,
            };
        }
        s
    }

    /// Collision of node `b` (`lbm_comp::sim::CompSim` cell update without the entropy step);
    /// a wall-model node takes the compressible wall-law eddy viscosity instead of WALE
    /// (spec 8.6, 3).
    /// Eddy viscosity of the compressible wall law at node `b` (spec 8.6), for the density
    /// `rho` and the molecular viscosity `nu` of the node:
    /// `mu + mu_t = mu_w sqrt(rho / rho_w) (1 + nu_t+(y+))`, not below 0.
    fn wall_law_eddy(&self, b: usize, rho: f64, nu: f64) -> f64 {
        let WallRule::WallModel { law, .. } = self.sim.rule else {
            return 0.0;
        };
        let w = &self.sim.wall[b];
        let cw = &self.node_wall[b];
        let yp = w.distance.max(0.0) * w.u_tau / cw.nu_w;
        let mu_w = cw.rho_w * cw.nu_w;
        let mu_t = mu_w * (rho / cw.rho_w).sqrt() * (1.0 + law.eddy_ratio(yp)) - rho * nu;
        mu_t.max(0.0) / rho
    }

    /// `[nu, slope, k]` of every node for the step of the Spalart-Allmaras model
    /// (`docs/spec/turbulence.md` 8): the molecular viscosity of the node and, where the node
    /// has a wall function, the velocity slope of the compressible wall law at the node,
    /// `tau_w / (mu + mu_t)`, and the slope of `nu~` at the wall,
    /// `kappa u_tau sqrt(rho_w / rho)`.
    fn sa_local(&self) -> Vec<[f64; 3]> {
        let par = &self.par;
        let one = |b: usize| {
            let m = &self.m[b];
            let rho = 1.0 + m[M_DRHO];
            let nu = kinematic_viscosity(par, rho, m[M_THETA]);
            let w = &self.sim.wall[b];
            if w.area <= 0.0 {
                return [nu, 0.0, 0.0];
            }
            let cw = &self.node_wall[b];
            let nu_t = self.wall_law_eddy(b, rho, nu);
            [
                nu,
                cw.tau_w / (rho * (nu + nu_t)),
                crate::sa::KAPPA * w.u_tau * (cw.rho_w / rho).sqrt(),
            ]
        };
        let nn = self.sim.geo.nodes.len();
        if nn < PARALLEL_MIN_NODES {
            (0..nn).map(one).collect()
        } else {
            (0..nn).into_par_iter().map(one).collect()
        }
    }

    /// `[nu, u_tau^2]` of every node for the k-omega SST model (`docs/spec/turbulence.md`
    /// 14.5): the molecular viscosity of the node and, where the node has a wall function, the
    /// wall stress over the node's density.
    fn sst_local(&self) -> Vec<[f64; 2]> {
        let par = &self.par;
        let one = |b: usize| {
            let m = &self.m[b];
            let rho = 1.0 + m[M_DRHO];
            let nu = kinematic_viscosity(par, rho, m[M_THETA]);
            if self.sim.wall[b].area <= 0.0 {
                return [nu, 0.0];
            }
            [nu, self.node_wall[b].tau_w / rho]
        };
        let nn = self.sim.geo.nodes.len();
        if nn < PARALLEL_MIN_NODES {
            (0..nn).map(one).collect()
        } else {
            (0..nn).into_par_iter().map(one).collect()
        }
    }

    fn collide_node(&self, b: usize, fs: &ForceStep) -> ([f64; Q], f64, f64) {
        let par = &self.par;
        let m = &self.m[b];
        let rho = 1.0 + m[M_DRHO];
        let theta = m[M_THETA];
        let grad: Gradients<f64> = self.sim.gradient(b);
        let (psi, zeta_a) = sensor_of(&grad.u, theta, par.gamma, &par.sensor);
        let mut sigma = par.base.sigma;
        if let Some(sch) = &par.sigma_schedule {
            let speed = (m[1] * m[1] + m[2] * m[2] + m[3] * m[3]).sqrt();
            sigma = sigma.min(sch.at(speed / sound_speed(theta, par.gamma)));
        }
        if psi > 0.0 {
            sigma -= (sigma - par.sensor.sigma_shock) * psi;
        }
        if self.sim.under_columns(b) {
            sigma = 0.0;
        }
        let nu = kinematic_viscosity(par, rho, theta);
        let mut ex = CellExtras {
            theta,
            nu,
            source: self.defect_source(b),
            zeta_a,
            sigma,
        };
        let x = self.node_centre(b, fs);
        let w = &self.sim.wall[b];
        let sa = self.sim.sa.as_ref();
        let sst = self.sim.sst.is_some();
        // with the Spalart-Allmaras model the nodes that see the wall keep the wall law's
        // eddy viscosity (`docs/spec/turbulence.md` 4.1), the others take the model's; the
        // same with the k-omega SST model (14.5)
        let wall_law = matches!(self.sim.rule, WallRule::WallModel { .. })
            && w.area > 0.0
            && match sa {
                Some(sa) => self.sim.sa_keeps_wall_law(b, sa),
                None if sst => self.sim.sst_keeps_wall_law(b),
                None => par.base.c_wale != 0.0 && self.sim.wall_eddy == super::WallNodeEddy::WallLaw,
            };
        if wall_law || sa.is_some() || sst {
            let nu_t = match sa {
                Some(sa) if !wall_law => self.sim.sa_model_eddy(b, &grad, sa, nu, par.base.c_wale).0,
                None if sst && !wall_law => self.sim.sst_model_eddy(b),
                _ => self.wall_law_eddy(b, rho, nu),
            };
            let mut pw = *par;
            pw.base.c_wale = 0.0;
            ex.nu = nu + nu_t;
            let col = collide_at(&self.sim.lat, &self.sim.f[b], &ex, Some(&grad), fs, x, &pw);
            return (col.f, nu_t, col.work);
        }
        let col = collide_at(&self.sim.lat, &self.sim.f[b], &ex, Some(&grad), fs, x, par);
        (col.f, col.nu_t, col.work)
    }

    fn node_centre(&self, b: usize, fs: &ForceStep) -> [f64; 3] {
        self.sim.node_centre(b, fs)
    }

    fn collide_pass(&mut self, fs: &ForceStep) {
        let nn = self.sim.geo.nodes.len();
        let res: Vec<([f64; Q], f64, f64)> = if nn < PARALLEL_MIN_NODES {
            (0..nn).map(|b| self.collide_node(b, fs)).collect()
        } else {
            (0..nn).into_par_iter().map(|b| self.collide_node(b, fs)).collect()
        };
        // the work of the body force joins E at the collision, where w and u are those of the
        // collision (force.md 2.3, F-D1): W V_b in the units of E (kc3_collide, kc3_ring)
        let forced = forced(fs);
        for (b, (p, nt, work)) in res.into_iter().enumerate() {
            self.sim.post[b] = p;
            self.nu_t[b] = nt;
            if forced {
                let v = self.sim.geo.nodes[b].volume;
                self.e[b] = add_work(self.e[b], energy_to_fix_checked(work * v).unwrap_or(ENERGY_NONE));
            }
        }
    }

    // ------------------------------------------------------------------ reflection, 5.2a

    /// Reflection velocity of a wall-model node (spec 8.1 with 5.2 / 5.2a of `wall.md` and
    /// the tangential capacity), the stress it applies, and the theta weights it used.
    fn wall_model_uref(&self, b: usize) -> ([f64; 3], [f64; 3], [f64; Q]) {
        let lat = &self.sim.lat;
        let cvol = &self.sim.geo.collected[b];
        let m = &self.m[b];
        let drho = m[M_DRHO];
        let rho = 1.0 + drho;
        let theta = m[M_THETA];
        let t = theta / 3.0;
        let post = &self.sim.post[b];
        let w = &self.sim.wall[b];
        let uw = self.sim.geo.nodes[b].u_wall;
        let mut wt = [0.0; Q];
        let mut mm = [[0.0; 3]; 3];
        let mut pt = [0.0; 3];
        let feq = equilibrium(lat, rho, &[m[1], m[2], m[3]], theta);
        for p in 0..Q {
            let cp = cvol[p];
            if cp <= 0.0 {
                continue;
            }
            wt[p] = theta_weight(p, t);
            let c = cq(p);
            let e = 0.5 * (feq[p] + feq[OPP[p]]);
            for i in 0..3 {
                pt[i] += cp * (post[p] - e) * c[i];
                for k in 0..3 {
                    mm[i][k] += cp * wt[p] * c[i] * c[k];
                }
            }
        }
        let (t1, t2) = self.sim.basis[b];
        let n = w.normal;
        let m6 = |x: &[f64; 3], y: &[f64; 3]| {
            let mut v = 0.0;
            for i in 0..3 {
                for k in 0..3 {
                    v += x[i] * (6.0 * rho * mm[i][k]) * y[k];
                }
            }
            v
        };
        let a = [m6(&t1, &t1), m6(&t1, &t2), m6(&t2, &t2)];
        // P~(n, theta) in the basis (t1, t2) and z = P~^-1 t^ (spec 8.1)
        let (mut p11, mut p12, mut p22) = (0.0, 0.0, 0.0);
        for p in 0..Q {
            let c = cq(p);
            let cn = dot(&c, &n);
            if cn < 0.0 {
                let k = theta_weight(p, t) * -cn;
                let (c1, c2) = (dot(&c, &t1), dot(&c, &t2));
                p11 += k * c1 * c1;
                p12 += k * c1 * c2;
                p22 += k * c2 * c2;
            }
        }
        let det_p = p11 * p22 - p12 * p12;
        let ci = if det_p > 0.0 {
            [p22 / det_p, -p12 / det_p, p11 / det_p]
        } else {
            [0.0; 3]
        };
        let tau_w = self.node_wall[b].tau_w;
        let (s1, s2) = (dot(&w.t_dir, &t1), dot(&w.t_dir, &t2));
        let z1 = ci[0] * s1 + ci[1] * s2;
        let z2 = ci[1] * s1 + ci[2] * s2;
        // stress part of U: 6 rho M~_tt U_phi = -tau_w M~_tt z
        let k = tau_w / (6.0 * rho);
        let up = [-(k * z1), -(k * z2)];
        let f1 = a[0] * z1 + a[1] * z2;
        let f2 = a[1] * z1 + a[2] * z2;
        let phi = [0, 1, 2].map(|i| k * (f1 * t1[i] + f2 * t2[i]));
        let p2 = [0, 1, 2]
            .map(|i| 2.0 * (pt[i] - 3.0 * rho * (0..3).map(|k| mm[i][k] * uw[k]).sum::<f64>()));
        let r = [dot(&p2, &t1), dot(&p2, &t2)];
        let tr = a[0].abs() + a[2].abs();
        let det = a[0] * a[2] - a[1] * a[1];
        let uref = if det > 1e-12 * tr * tr {
            let v = [(a[2] * r[0] - a[1] * r[1]) / det, (a[0] * r[1] - a[1] * r[0]) / det];
            [0, 1, 2].map(|i| uw[i] + (v[0] + up[0]) * t1[i] + (v[1] + up[1]) * t2[i])
        } else {
            [0, 1, 2].map(|i| uw[i] + up[0] * t1[i] + up[1] * t2[i])
        };
        (uref, phi, wt)
    }

    /// Reflected values of every collecting node, the momentum given to the wall, and for the
    /// wall model the 5.2a mass (into `sim.mass_fix`, a density increment per node) with the
    /// pair masses for the energy pass.
    fn reflect_pass(&mut self) -> MassMoves {
        let nn = self.sim.geo.nodes.len();
        let modelled = matches!(self.sim.rule, WallRule::WallModel { .. });
        let one = |b: usize| -> Reflected {
            let sim = &self.sim;
            if !sim.collects[b] {
                return ([0.0; Q], [0.0; 3], [0.0; 3], [0.0; 3]);
            }
            let lat = &sim.lat;
            let cvol = &sim.geo.collected[b];
            let post = &sim.post[b];
            let m = &self.m[b];
            let rho = 1.0 + m[M_DRHO];
            let t = m[M_THETA] / 3.0;
            let mut r = [0.0; Q];
            let mut friction = [0.0; 3];
            let mut uref = [0.0; 3];
            if modelled {
                let (u, phi, wt) = self.wall_model_uref(b);
                uref = u;
                friction = phi;
                for p in 0..Q {
                    if cvol[p] > 0.0 {
                        r[p] = post[p] - 6.0 * wt[p] * rho * dot(&cq(p), &uref);
                    }
                }
            } else if !sim.geo.nodes[b].cut {
                for p in 0..Q {
                    if cvol[p] > 0.0 {
                        let uw = &sim.refl_uw[b][p];
                        r[p] = post[p] - (theta_weight(p, t) * rho * dot(&cq(p), uw)) * 6.0;
                    }
                }
            } else {
                // mass-neutral moving-wall term with the theta weights (5.1, D3)
                let (mut num, mut den) = (0.0, 0.0);
                for p in 0..Q {
                    if cvol[p] > 0.0 {
                        let wp = theta_weight(p, t);
                        num += cvol[p] * wp * dot(&cq(p), &sim.refl_uw[b][p]);
                        den += cvol[p] * wp;
                    }
                }
                let lambda = if den > 0.0 { num / den } else { 0.0 };
                for p in 0..Q {
                    if cvol[p] > 0.0 {
                        let cu = dot(&cq(p), &sim.refl_uw[b][p]) - lambda;
                        r[p] = post[p] - 6.0 * theta_weight(p, t) * rho * cu;
                    }
                }
            }
            let mut ex = [0.0; 3];
            for p in 0..Q {
                let cp = cvol[p];
                if cp > 0.0 {
                    let v = cp * (2.0 * lat.w[p] + post[p] + r[p]);
                    for a in 0..3 {
                        ex[a] += v * f64::from(C[p][a]);
                    }
                }
            }
            (r, ex, friction, uref)
        };
        let res: Vec<Reflected> = if nn < PARALLEL_MIN_NODES {
            (0..nn).map(one).collect()
        } else {
            (0..nn).into_par_iter().map(one).collect()
        };
        let mut urefs = vec![[0.0; 3]; nn];
        for (b, (r, ex, fr, u)) in res.into_iter().enumerate() {
            self.sim.refl[b] = r;
            self.sim.wall[b].exchange = ex;
            self.sim.wall[b].friction = fr;
            urefs[b] = u;
        }
        let mut moves = MassMoves::default();
        let Some(graph) = &self.graph else {
            self.sim.mass_fix.iter_mut().for_each(|v| *v = 0.0);
            return moves;
        };
        // 5.2a with the three temperature components (spec 8.1)
        let geo = &self.sim.geo;
        let is_wall = |b: usize| !geo.nodes[b].ghost && self.sim.collects[b];
        let x: Vec<[f64; 3]> = (0..nn)
            .map(|b| {
                let rho = 1.0 + self.m[b][M_DRHO];
                urefs[b].map(|v| rho * v)
            })
            .collect();
        let tt: Vec<f64> = (0..nn).map(|b| self.m[b][M_THETA] / 3.0).collect();
        // p U for the pressure work on the edges (spec 8.7)
        let pu: Vec<[f64; 3]> = (0..nn)
            .map(|b| {
                let p = (1.0 + self.m[b][M_DRHO]) * self.m[b][M_THETA] * self.sim.lat.third;
                urefs[b].map(|v| p * v)
            })
            .collect();
        let mut dm = vec![0.0; nn];
        moves.work_dev = vec![0.0; nn];
        for i in 0..nn {
            if !is_wall(i) {
                continue;
            }
            let (xi, ti) = (x[i], tt[i]);
            // g~(T) . X
            let g = [0, 1, 2].map(|a| {
                graph[0].st[i][a] + ti * (graph[1].st[i][a] + ti * graph[2].st[i][a])
            });
            let mut ell = 0.0;
            let mut work_in = 0.0;
            for (e, &(j, h0)) in graph[0].adj[i].iter().enumerate() {
                let (h1, h2) = (graph[1].adj[i][e].1, graph[2].adj[i][e].1);
                let (xe, te, pe) = if j == u32::MAX {
                    (xi, ti, pu[i])
                } else {
                    let ju = j as usize;
                    (
                        [0, 1, 2].map(|a| 0.5 * (xi[a] + x[ju][a])),
                        0.5 * (ti + tt[ju]),
                        [0, 1, 2].map(|a| 0.5 * (pu[i][a] + pu[ju][a])),
                    )
                };
                let h = [0, 1, 2].map(|a| h0[a] + te * (h1[a] + te * h2[a]));
                let mass_in = -6.0 * dot(&h, &xe);
                ell += mass_in;
                let w_in = 6.0 * dot(&h, &pe);
                work_in += w_in;
                // each pair once, from the lower index (open edges always)
                if j == u32::MAX || (j as usize) > i {
                    moves.pairs.push((i as u32, j, mass_in));
                    moves.work.push((i as u32, j, w_in));
                }
            }
            dm[i] = ell + 6.0 * dot(&g, &xi);
            // the edge work beyond its uniform-state value 6 g~ . (p U)_i (spec 8.7)
            moves.work_dev[i] = work_in - 6.0 * dot(&g, &pu[i]);
        }
        // spread over the node and its neighbours by volume; the share one node hands
        // another is a pair mass of the energy pass
        let vbar = &graph[0].vbar;
        let mut dr = vec![0.0; nn];
        for k in 0..nn {
            if !is_wall(k) {
                continue;
            }
            let vk = geo.nodes[k].volume;
            let mut acc = dm[k] / vbar[k];
            for &(j, _) in &graph[0].adj[k] {
                if j != u32::MAX {
                    let ju = j as usize;
                    acc += dm[ju] / vbar[ju];
                    if ju > k {
                        let vj = geo.nodes[ju].volume;
                        // from j to k
                        let mu = dm[ju] * vk / vbar[ju] - dm[k] * vj / vbar[k];
                        moves.pairs.push((k as u32, j, mu));
                    }
                }
            }
            dr[k] = acc;
        }
        self.sim.mass_fix = dr;
        moves
    }

    /// Reflection of surfel `s` with the theta weights (spec 8.1, 8.8): the surfel's gathered
    /// state, the even equilibrium at the gathered velocity with its normal part relative to
    /// the wall taken out, one tangential system in a frame normal to `s~`, and the stress of
    /// the compressible wall law of its node.
    fn surfel_reflection(&self, s: usize) -> SurfelComp {
        let sim = &self.sim;
        let lat = &sim.lat;
        let geo = &sim.geo;
        let sf = &geo.surfels[s];
        let entries = geo.surfel_entries(s);
        let mut out = SurfelComp::default();
        if entries.is_empty() {
            return out;
        }
        let mut wv = [0.0; Q];
        let mut gv = [0.0; Q];
        let (mut kw, mut rho, mut theta) = (0.0, 0.0, 0.0);
        let mut u = [0.0; 3];
        for e in entries {
            let (p, b) = (e.p as usize, e.node as usize);
            wv[p] += e.volume;
            gv[p] += e.volume * sim.post[b][p];
            let k = e.volume * lat.w[p];
            let m = &self.m[b];
            kw += k;
            rho += k * (1.0 + m[M_DRHO]);
            theta += k * m[M_THETA];
            for a in 0..3 {
                u[a] += k * m[1 + a];
            }
        }
        rho /= kw;
        theta /= kw;
        u = u.map(|v| v / kw);
        let t = theta / 3.0;
        let owner = sf.node as usize;
        let uw = geo.nodes[owner].u_wall;
        let n = sf.normal;
        let un = dot(&[u[0] - uw[0], u[1] - uw[1], u[2] - uw[2]], &n);
        let ue = [0, 1, 2].map(|a| u[a] - un * n[a]);
        let feq = equilibrium(lat, rho, &ue, theta);
        let mut wt = [0.0; Q];
        let mut mm = [[0.0; 3]; 3];
        let mut st = [0.0; 3];
        let mut pt = [0.0; 3];
        for p in 0..Q {
            if wv[p] <= 0.0 {
                continue;
            }
            wt[p] = theta_weight(p, t);
            let c = cq(p);
            let e = 0.5 * (feq[p] + feq[OPP[p]]);
            for i in 0..3 {
                st[i] += wv[p] * wt[p] * c[i];
                pt[i] += (gv[p] - wv[p] * e) * c[i];
                for k in 0..3 {
                    mm[i][k] += wv[p] * wt[p] * c[i] * c[k];
                }
            }
        }
        let tdir = sim.wall[owner].t_dir;
        let phi = tdir.map(|v| self.node_wall[owner].tau_w * sf.area * v);
        let ls = dot(&st, &st).sqrt();
        let nf = if ls > 1e-14 { st.map(|v| -v / ls) } else { n };
        let mut t1 = [0, 1, 2].map(|a| tdir[a] - dot(&tdir, &nf) * nf[a]);
        if dot(&t1, &t1) < 1e-20 {
            let h = if nf[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            t1 = [0, 1, 2].map(|a| h[a] - dot(&h, &nf) * nf[a]);
        }
        let l1 = dot(&t1, &t1).sqrt();
        let t1 = t1.map(|v| v / l1);
        let t2 = [
            nf[1] * t1[2] - nf[2] * t1[1],
            nf[2] * t1[0] - nf[0] * t1[2],
            nf[0] * t1[1] - nf[1] * t1[0],
        ];
        let mv = |v: &[f64; 3]| [0, 1, 2].map(|i| (0..3).map(|k| mm[i][k] * v[k]).sum::<f64>());
        let muw = mv(&uw);
        let pr = [0, 1, 2].map(|i| pt[i] - 3.0 * rho * muw[i]);
        let tb = [t1, t2];
        let mut am = [[0.0; 2]; 2];
        let mut rhs = [0.0; 2];
        for k in 0..2 {
            let mk = mv(&tb[k]);
            for l in 0..2 {
                am[k][l] = 6.0 * rho * dot(&tb[l], &mk);
            }
            rhs[k] = dot(&tb[k], &pr) * 2.0 - dot(&tb[k], &phi);
        }
        let det = am[0][0] * am[1][1] - am[0][1] * am[1][0];
        let tr = am[0][0].abs() + am[1][1].abs();
        let (v1, v2) = if det > 1e-12 * tr * tr {
            (
                (am[1][1] * rhs[0] - am[0][1] * rhs[1]) / det,
                (am[0][0] * rhs[1] - am[1][0] * rhs[0]) / det,
            )
        } else {
            (0.0, 0.0)
        };
        let uref = [0, 1, 2].map(|a| uw[a] + v1 * t1[a] + v2 * t2[a]);
        for p in 0..Q {
            if wv[p] > 0.0 {
                out.r[p] = gv[p] / wv[p] - 6.0 * wt[p] * rho * dot(&cq(p), &uref);
            }
        }
        let pres = rho * theta * lat.third;
        out.phi = phi;
        out.pu = uw.map(|v| pres * v);
        out.t = t;
        out
    }

    /// Step 5 with the wall elements (spec 8.8): reflected values, the momentum each node's
    /// collected populations give to the wall, the stress of each wall-bearing node, and the
    /// energy pairs of [`Self::surfel_mixing`].
    fn reflect_surfel_pass(&mut self) -> MassMoves {
        let ns = self.sim.geo.surfels.len();
        let nn = self.sim.geo.nodes.len();
        let sr: Vec<SurfelComp> = if ns < PARALLEL_MIN_NODES {
            (0..ns).map(|s| self.surfel_reflection(s)).collect()
        } else {
            (0..ns).into_par_iter().map(|s| self.surfel_reflection(s)).collect()
        };
        let one = |b: usize| -> ([f64; Q], [f64; 3], [f64; 3]) {
            let sim = &self.sim;
            let geo = &sim.geo;
            let mut r = [0.0; Q];
            let mut ex = [0.0; 3];
            let mut fr = [0.0; 3];
            if geo.nodes[b].ghost || !sim.collects[b] {
                return (r, ex, fr);
            }
            let mut acc = [0.0; Q];
            let mut wsum = [0.0; Q];
            for e in geo.node_surfel_entries(b) {
                let p = e.p as usize;
                acc[p] += e.volume * sr[e.surfel as usize].r[p];
                wsum[p] += e.volume;
            }
            let rho = 1.0 + self.m[b][M_DRHO];
            let t = self.m[b][M_THETA] / 3.0;
            let post = &sim.post[b];
            for p in 0..Q {
                let cp = geo.collected[b][p];
                if cp <= 0.0 {
                    continue;
                }
                r[p] = if wsum[p] > 0.0 {
                    acc[p] / cp
                } else {
                    post[p] - (theta_weight(p, t) * rho * dot(&cq(p), &sim.refl_uw[b][p])) * 6.0
                };
                let v = cp * (2.0 * sim.lat.w[p] + post[p] + r[p]);
                for a in 0..3 {
                    ex[a] += v * f64::from(C[p][a]);
                }
            }
            let s = geo.surfel_of[b];
            if s != u32::MAX {
                fr = sr[s as usize].phi;
            }
            (r, ex, fr)
        };
        let res: Vec<([f64; Q], [f64; 3], [f64; 3])> = if nn < PARALLEL_MIN_NODES {
            (0..nn).map(one).collect()
        } else {
            (0..nn).into_par_iter().map(one).collect()
        };
        for (b, (r, ex, fr)) in res.into_iter().enumerate() {
            self.sim.refl[b] = r;
            self.sim.wall[b].exchange = ex;
            self.sim.wall[b].friction = fr;
        }
        self.sim.mass_fix.iter_mut().for_each(|v| *v = 0.0);
        self.surfel_mixing(&sr)
    }

    /// Energy of the wall elements as mixing chambers (spec 8.8): every node `b` of a surfel
    /// sends `m_out,b = sum C (w + f*)` toward the wall and takes back `m_in,b = sum C (w + R)`
    /// with the force `F_b = sum C (2w + f* + R) c` on the wall. The node keeps the reversible
    /// part at its own state, `a_b dm_b - u_b . F_b`, and its entropy relaxes to the mixed one,
    /// `c_b (m_in,b A_in - m_out,b A_b)`, where `A_in` closes the surfel's energy exactly: the
    /// outgoing entropy, the friction heat `sum u_b . F_b` and the `a dm` left over. The wall
    /// links' pressure work `6 (p u)_b . S~_b` (`S~_b = sum w~_p(T_s) C c_p` over the node's
    /// entries) stays on the node and its sum on the surfel is in the closure, as the node
    /// links' (8.2, 4). A moving wall's pressure work, which [`CompWallSim::energy_pass`] adds
    /// as `-u_w . F_b` on every node, goes to the surfel's own node: pairs `6 p_s u_w . S~_b`.
    /// Pairs with the surfel's own node.
    fn surfel_mixing(&self, sr: &[SurfelComp]) -> MassMoves {
        let sim = &self.sim;
        let geo = &sim.geo;
        let w = &sim.lat.w;
        let mut moves = MassMoves::default();
        // (node, m_in, m_out, F, S~ share)
        let mut acc: Vec<(u32, f64, f64, [f64; 3], [f64; 3])> = Vec::new();
        for (s, so) in sr.iter().enumerate() {
            let o = geo.surfels[s].node;
            acc.clear();
            for e in geo.surfel_entries(s) {
                let (p, b) = (e.p as usize, e.node);
                let post = sim.post[b as usize][p];
                let m_in = e.volume * (w[p] + so.r[p]);
                let m_out = e.volume * (w[p] + post);
                let c = cq(p);
                let f = c.map(|v| (m_in + m_out) * v);
                let k = theta_weight(p, so.t) * e.volume;
                let sk = c.map(|v| k * v);
                match acc.iter_mut().find(|x| x.0 == b) {
                    Some(x) => {
                        x.1 += m_in;
                        x.2 += m_out;
                        for a in 0..3 {
                            x.3[a] += f[a];
                            x.4[a] += sk[a];
                        }
                    }
                    None => acc.push((b, m_in, m_out, f, sk)),
                }
            }
            if acc.is_empty() {
                continue;
            }
            acc.sort_by_key(|x| x.0);
            let (mut num, mut den) = (0.0, 0.0);
            for &(b, m_in, m_out, f, sk) in &acc {
                let bu = b as usize;
                let (a, c, p) = self.gibbs(bu);
                let m = &self.m[bu];
                let u = [m[1], m[2], m[3]];
                // the wall links' pressure work 6 (p u)_b . S~_b, as on the node links (8.2, 4)
                let work = 6.0 * p * dot(&u, &sk);
                num += c * m_out * m[M_A] - (m_in - m_out) * a + dot(&u, &f) - work;
                den += c * m_in;
            }
            let a_in = if den > 0.0 { num / den } else { 0.0 };
            for &(b, m_in, m_out, f, sk) in &acc {
                if b != o {
                    let bu = b as usize;
                    let (a, c, p) = self.gibbs(bu);
                    let m = &self.m[bu];
                    let u = [m[1], m[2], m[3]];
                    let work = 6.0 * p * dot(&u, &sk);
                    let em = (m_in - m_out) * a - dot(&u, &f) + work + c * (m_in * a_in - m_out * m[M_A]);
                    moves.surfel.push((b, o, em, 6.0 * dot(&so.pu, &sk)));
                }
            }
        }
        moves
    }

    // ------------------------------------------------------------------ energy

    /// Gibbs coefficients `(a, c, p)` of node `j` (`compressible.md` 6.4).
    fn gibbs(&self, j: usize) -> (f64, f64, f64) {
        let m = &self.m[j];
        let rho = 1.0 + m[M_DRHO];
        let gamma = self.par.gamma;
        let p = rho * m[M_THETA] * self.sim.lat.third;
        let a = p / rho - (m[1] * m[1] + m[2] * m[2] + m[3] * m[3]) * 0.5;
        let c = rho_pow(rho, gamma) / (3.0 * (gamma - 1.0));
        (a, c, p)
    }

    fn vel(&self, n: Nbr) -> [f64; 3] {
        match n {
            Nbr::Node(j) => {
                let m = &self.m[j as usize];
                [m[1], m[2], m[3]]
            }
            Nbr::Wall(u) => u,
        }
    }

    /// Energy flux through a regular face (`compressible.md` 6.4, `CompSim::face_flux`), with
    /// the populations counted by links left out together with their pressure work
    /// `-3 w~_q(T_f) c_q,axis (c_q . pu_f)`, and conduction and anti-diffusion scaled to the
    /// share left to the face (spec 8.2, 4; 8.7). A plain face gives the bits of 6.4.
    fn face_flux(&self, f: &FaceRec, gb: &[(f64, f64, f64)]) -> Option<i64> {
        let par = &self.par;
        let gamma = par.gamma;
        let (l, r, axis) = (f.l as usize, f.r as usize, f.axis as usize);
        let geo = &self.sim.geo;
        let (ml, mr) = (&self.m[l], &self.m[r]);
        let ul = [ml[1], ml[2], ml[3]];
        let ur = [mr[1], mr[2], mr[3]];
        let rho_f = 1.0 + (ml[M_DRHO] + mr[M_DRHO]) * 0.5;
        let theta_f = (ml[M_THETA] + mr[M_THETA]) * 0.5;
        let u_f = [0, 1, 2].map(|k| (ul[k] + ur[k]) * 0.5);
        let mut g = [[0.0; 3]; 3];
        for (d, row) in g.iter_mut().enumerate() {
            if d == axis {
                *row = [0, 1, 2].map(|k| ur[k] - ul[k]);
            } else {
                let nb = &self.sim.nbr;
                let (lp, lm) = (self.vel(nb[l][d][1]), self.vel(nb[l][d][0]));
                let (rp, rm) = (self.vel(nb[r][d][1]), self.vel(nb[r][d][0]));
                *row = [0, 1, 2].map(|k| ((lp[k] - lm[k]) + (rp[k] - rm[k])) * 0.25);
            }
        }
        let nu = kinematic_viscosity(par, rho_f, theta_f);
        let nu_t = if self.sim.sa.is_some() || self.sim.sst.is_some() {
            // the eddy viscosity of the collision of the two nodes (`turbulence.md` 8)
            (self.nu_t[l] + self.nu_t[r]) * 0.5
        } else if par.base.c_wale != 0.0 {
            wale(&g, par.base.c_wale)
        } else {
            0.0
        };
        let (a_l, c_l, p_l) = gb[l];
        let (a_r, c_r, p_r) = gb[r];
        let a_f = (a_l + a_r) * 0.5;
        let c_f = (c_l + c_r) * 0.5;
        let pu_f = (p_l * ul[axis] + p_r * ur[axis]) * 0.5;
        let (cl, cr) = (geo.nodes[l].cell, geo.nodes[r].cell);
        let mut carried = 0.0;
        // pressure work of the excluded populations (counted on their links)
        let mut work_out = 0.0;
        let pu_vec = [0, 1, 2].map(|k| (p_l * ul[k] + p_r * ur[k]) * 0.5);
        let t_f = theta_f / 3.0;
        for q in 0..Q {
            let c = C[q];
            if c[axis] == 0 {
                continue;
            }
            let (base, sign) = if c[axis] > 0 { (cl, 1.0) } else { (cr, -1.0) };
            let mut others = [0usize; 2];
            let mut k = 0;
            for (b, &cb) in c.iter().enumerate() {
                if b != axis && cb != 0 {
                    others[k] = b;
                    k += 1;
                }
            }
            let others = &others[..k];
            let unit = a_f + (u_f[0] * f64::from(c[0]) + u_f[1] * f64::from(c[1]))
                + u_f[2] * f64::from(c[2]);
            for subset in 0..(1usize << others.len()) {
                let mut x = base;
                let mut before = 0;
                for (k, &b) in others.iter().enumerate() {
                    if subset & (1 << k) != 0 {
                        x[b] -= i64::from(c[b]);
                        before += 1;
                    }
                }
                let weight = PATH_WEIGHT[others.len()][before];
                if f.excluded[q] & (1 << subset) != 0 {
                    work_out -= weight
                        * (3.0 * theta_weight(q, t_f) * sign * dot(&cq(q), &pu_vec));
                    continue;
                }
                let xn = geo.nodes_of(x).start;
                let fx = self.sim.lat.w[q] + self.sim.post[xn][q];
                carried += weight * sign * fx * (unit + c_f * self.m[xn][M_A]);
            }
        }
        let a_of = |n: Nbr, own: usize| match n {
            Nbr::Node(j) => self.m[j as usize][M_A],
            Nbr::Wall(_) => self.m[own][M_A],
        };
        let t_of = |n: Nbr, own: usize| match n {
            Nbr::Node(j) => self.m[j as usize][M_THETA],
            Nbr::Wall(_) => self.m[own][M_THETA],
        };
        let all = a_of(self.sim.nbr[l][axis][0], l);
        let arr = a_of(self.sim.nbr[r][axis][1], r);
        let j_l = p_l * ((mr[M_A] - all) * 0.5) * 0.5;
        let j_r = p_r * ((arr - ml[M_A]) * 0.5) * 0.5;
        let anti = c_f * ((j_l + j_r) * 0.5);
        let kappa = rho_f * nu / par.prandtl + rho_f * nu_t / par.prandtl_t;
        let wide = ((mr[M_THETA] - t_of(self.sim.nbr[l][axis][0], l)) + (t_of(self.sim.nbr[r][axis][1], r) - ml[M_THETA])) * 0.25;
        let dtheta = conduction_difference(gamma * kappa / rho_f, mr[M_THETA] - ml[M_THETA], wide);
        let heat = -(gamma / (3.0 * (gamma - 1.0))) * kappa * dtheta;
        if f.plain {
            energy_to_fix_checked(carried + anti - pu_f + heat)
        } else {
            let k = f.keep;
            energy_to_fix_checked(carried + k * anti - (pu_f + work_out) + k * heat)
        }
    }

    /// The four terms of the energy flux of one link (spec 8.2, 4), from `a` to `b`, summed
    /// in this order: the populations along `q` and back, each with
    /// `a + u . c + c A` at the mean state of the link; their pressure work
    /// `-6 o w~_q(T) (c . pu)` (theta weights at the mean temperature of the link, spec 8.7); and
    /// the link's share `6 w_q o` of the anti-diffusion of `A` and of conduction (eddy
    /// viscosity: the mean of the two nodes').
    fn link_parts(&self, l: &LinkRec, gb: &[(f64, f64, f64)]) -> [f64; 4] {
        let par = &self.par;
        let gamma = par.gamma;
        let (a, b, q) = (l.a as usize, l.b as usize, l.q as usize);
        let (ma, mb) = (&self.m[a], &self.m[b]);
        let (a_a, c_a, p_a) = gb[a];
        let (a_b, c_b, p_b) = gb[b];
        let abar = (a_a + a_b) * 0.5;
        let cbar = (c_a + c_b) * 0.5;
        let c = cq(q);
        let ubar = [0, 1, 2].map(|k| (ma[1 + k] + mb[1 + k]) * 0.5);
        let uc = dot(&ubar, &c);
        let wq = self.sim.lat.w[q];
        let fa = wq + self.sim.post[a][q];
        let fb = wq + self.sim.post[b][OPP[q]];
        let carried = l.o * (fa * (abar + uc + cbar * ma[M_A]) - fb * (abar - uc + cbar * mb[M_A]));
        let theta_bar = (ma[M_THETA] + mb[M_THETA]) * 0.5;
        let pu = [0, 1, 2].map(|k| (p_a * ma[1 + k] + p_b * mb[1 + k]) * 0.5);
        let work = -(l.o * 6.0 * theta_weight(q, theta_bar / 3.0) * dot(&c, &pu));
        let six = l.o * 6.0 * wq;
        let mean_a = |list: &[(u32, f64)], own: usize| {
            if list.is_empty() {
                self.m[own][M_A]
            } else {
                list.iter().map(|&(n, s)| s * self.m[n as usize][M_A]).sum()
            }
        };
        let j_a = p_a * (mb[M_A] - mean_a(&l.behind, a)) * 0.25;
        let j_b = p_b * (mean_a(&l.ahead, b) - ma[M_A]) * 0.25;
        let anti = cbar * six * ((j_a + j_b) * 0.5);
        let rho_bar = 1.0 + (ma[M_DRHO] + mb[M_DRHO]) * 0.5;
        let nu = kinematic_viscosity(par, rho_bar, theta_bar);
        let nu_t = (self.nu_t[a] + self.nu_t[b]) * 0.5;
        let kappa = rho_bar * nu / par.prandtl + rho_bar * nu_t / par.prandtl_t;
        let heat = -(gamma / (3.0 * (gamma - 1.0))) * kappa * six * (mb[M_THETA] - ma[M_THETA]);
        [carried, work, anti, heat]
    }

    /// Energy `m (a + c A)` of a 5.2a pair mass at the mean state of the pair (spec 8.2, 3).
    fn pair_energy(&self, gb: &[(f64, f64, f64)], i: usize, j: usize, mass: f64) -> f64 {
        let (a_i, c_i, _) = gb[i];
        let (a_j, c_j, _) = gb[j];
        let abar = (a_i + a_j) * 0.5;
        let cbar = (c_i + c_j) * 0.5;
        mass * (abar + cbar * ((self.m[i][M_A] + self.m[j][M_A]) * 0.5))
    }

    fn energy_budget(&self, moves: &MassMoves) -> Vec<[f64; BUDGET_KINDS]> {
        let nn = self.sim.geo.nodes.len();
        let gb: Vec<(f64, f64, f64)> = (0..nn).map(|j| self.gibbs(j)).collect();
        let mut out = vec![[0.0; BUDGET_KINDS]; nn];
        for f in &self.faces {
            let v = self.face_flux(f, &gb).map_or(f64::NAN, energy_to_f64);
            out[f.r as usize][0] += v;
            out[f.l as usize][0] -= v;
        }
        let parts: Vec<[f64; 4]> = self.links.iter().map(|l| self.link_parts(l, &gb)).collect();
        for (l, p) in self.links.iter().zip(&parts) {
            for (k, v) in p.iter().enumerate() {
                out[l.b as usize][1 + k] += v;
                out[l.a as usize][1 + k] -= v;
            }
        }
        for (into, from, v) in self.work_spread(moves) {
            out[into as usize][8] += v;
            out[from as usize][8] -= v;
        }
        for &(into, from, mass) in &moves.pairs {
            let i = into as usize;
            if from == u32::MAX {
                out[i][5] += self.pair_energy(&gb, i, i, mass);
            } else {
                let v = self.pair_energy(&gb, i, from as usize, mass);
                out[i][5] += v;
                out[from as usize][5] -= v;
            }
        }
        for &(into, from, v) in &moves.work {
            out[into as usize][6] += v;
            if from != u32::MAX {
                out[from as usize][6] -= v;
            }
        }
        for &(into, from, em, ew) in &moves.surfel {
            out[into as usize][5] += em;
            out[from as usize][5] -= em;
            out[into as usize][6] += ew;
            out[from as usize][6] -= ew;
        }
        for b in 0..nn {
            let uw = self.sim.geo.nodes[b].u_wall;
            if self.sim.collects[b] && uw != [0.0; 3] {
                out[b][7] = -dot(&uw, &self.sim.wall[b].exchange);
            }
        }
        out
    }

    /// Pairs `(into, from, energy)` that spread the part of the edge work of every wall node
    /// that a uniform state does not give, `D'_b = D_b - 6 g~_b . (p U)_b` (a difference of
    /// `p U` along the edges, like the 5.2a `dm`), over the node and its graph neighbours by
    /// volume (spec 8.7): node `k` ends with `D_k - D'_k + sum_j D'_j V_k / Vbar_j` over itself
    /// and its neighbours `j`. Wall model only.
    fn work_spread(&self, moves: &MassMoves) -> Vec<(u32, u32, f64)> {
        let Some(graph) = &self.graph else {
            return Vec::new();
        };
        let geo = &self.sim.geo;
        let is_wall = |b: usize| !geo.nodes[b].ghost && self.sim.collects[b];
        let dw = &moves.work_dev;
        let vbar = &graph[0].vbar;
        let mut out = Vec::new();
        for k in 0..geo.nodes.len() {
            if !is_wall(k) {
                continue;
            }
            let vk = geo.nodes[k].volume;
            for &(j, _) in &graph[0].adj[k] {
                let ju = j as usize;
                if j != u32::MAX && ju > k {
                    let vj = geo.nodes[ju].volume;
                    // from j to k
                    out.push((k as u32, j, dw[ju] * vk / vbar[ju] - dw[k] * vj / vbar[k]));
                }
            }
        }
        out
    }

    /// The new stored energies (spec 8.2, 8.7): `E` minus the outflows through regular faces,
    /// links, 5.2a pair masses and the pressure work on the 5.2a edges and its spreading, plus
    /// the work of moving walls and of the body force.
    fn energy_pass(&self, moves: &MassMoves) -> Vec<i64> {
        let nn = self.sim.geo.nodes.len();
        let gb: Vec<(f64, f64, f64)> = (0..nn).map(|j| self.gibbs(j)).collect();
        let face_f: Vec<Option<i64>> = if self.faces.len() < PARALLEL_MIN_NODES {
            self.faces.iter().map(|f| self.face_flux(f, &gb)).collect()
        } else {
            self.faces.par_iter().map(|f| self.face_flux(f, &gb)).collect()
        };
        let parts: Vec<[f64; 4]> = if self.links.len() < PARALLEL_MIN_NODES {
            self.links.iter().map(|l| self.link_parts(l, &gb)).collect()
        } else {
            self.links.par_iter().map(|l| self.link_parts(l, &gb)).collect()
        };
        let mut delta = vec![0i64; nn];
        let mut bad = vec![false; nn];
        let mut add = |to: usize, from: usize, v: Option<i64>| match v {
            Some(v) => {
                delta[to] = delta[to].wrapping_add(v);
                if from != usize::MAX {
                    delta[from] = delta[from].wrapping_sub(v);
                }
            }
            None => {
                bad[to] = true;
                if from != usize::MAX {
                    bad[from] = true;
                }
            }
        };
        for (f, v) in self.faces.iter().zip(&face_f) {
            add(f.r as usize, f.l as usize, *v);
        }
        for (l, &[carried, work, anti, heat]) in self.links.iter().zip(&parts) {
            let total = carried + work + anti + heat;
            add(l.b as usize, l.a as usize, energy_to_fix_checked(total));
        }
        for &(into, from, mass) in &moves.pairs {
            let i = into as usize;
            let j = if from == u32::MAX { i } else { from as usize };
            let v = energy_to_fix_checked(self.pair_energy(&gb, i, j, mass));
            add(i, if from == u32::MAX { usize::MAX } else { j }, v);
        }
        for &(into, from, v) in &moves.work {
            let from = if from == u32::MAX { usize::MAX } else { from as usize };
            add(into as usize, from, energy_to_fix_checked(v));
        }
        for (into, from, v) in self.work_spread(moves) {
            add(into as usize, from as usize, energy_to_fix_checked(v));
        }
        for &(into, from, em, ew) in &moves.surfel {
            add(into as usize, from as usize, energy_to_fix_checked(em));
            add(into as usize, from as usize, energy_to_fix_checked(ew));
        }
        (0..nn)
            .map(|b| {
                if self.e[b] == ENERGY_NONE || bad[b] {
                    return ENERGY_NONE;
                }
                let mut e = Some(self.e[b].wrapping_add(delta[b]));
                let node = &self.sim.geo.nodes[b];
                let uw = node.u_wall;
                if self.sim.collects[b] && uw != [0.0; 3] {
                    // work of a moving wall: -u_w . F_b (spec 8.2, 5)
                    let fb = self.sim.wall[b].exchange;
                    e = e.and_then(|v| Some(v.wrapping_add(energy_to_fix_checked(-dot(&uw, &fb))?)));
                }
                e.unwrap_or(ENERGY_NONE)
            })
            .collect()
    }
}
