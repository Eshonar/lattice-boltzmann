//! Stepper of a box with bodies: the reference collision of `lbm-ref`, the volumetric wall
//! and the wall model.
//!
//! One step (pull form, every node reads what arrives at it):
//!
//! 1. macroscopic values of the fluid nodes, then of the boundary nodes;
//! 2. wall model: friction velocity of every node that collects particles;
//! 3. gradient, eddy viscosity and blend of each fluid node, collision;
//! 4. boundary nodes: post-collision values from their partner node;
//! 5. reflected values of the particles each node collects;
//! 6. streaming: `f_q(b) = sum_a (O_q(a,b) / V_b) f*_q(a) + (C_opp(q)(b) / V_b) R_opp(q)(b)`;
//! 7. wall model: the density of the mass exchange between wall-model nodes
//!    (`docs/spec/wall.md` 5.2a), `w_q drho_b` on every direction.

use crate::column::WallColumns;
use crate::geom::{AxisKind, WallGeometry};
use crate::wallmodel::Spalding;
use lbm_core::force::{Force, ForceError, ForceStep};
use lbm_core::{C, OPP, Q};
use lbm_ref::{
    CellForce, Dd, Gradients, Lattice, Neighbor, Params, collide, density_slope, equilibrium,
    gradient_row, macroscopic,
};
use lbm_stab::WallBlendRule;
use rayon::prelude::*;

/// The wall-node table of the C++ kernels (`docs/spec/wall_kernel.md` 3).
pub mod kernel_table;
/// Compressible walls (`docs/spec/wall_kernel.md` 8, W4a).
pub mod comp;
/// The k-omega SST model in the stepper (`docs/spec/turbulence.md` 14).
mod sst;
pub use sst::MenterSst;

/// Condition on one side of the box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Face {
    /// The axis wraps around (both sides).
    Periodic,
    /// Mirror image of the nearest fluid node.
    Symmetry,
    /// Given density deviation and velocity (non-equilibrium part copied).
    FarField {
        /// Density deviation.
        drho: f64,
        /// Velocity.
        u: [f64; 3],
    },
    /// Copy of the nearest fluid node.
    Outflow,
    /// Given density deviation, velocity of the nearest fluid node.
    Pressure {
        /// Density deviation.
        drho: f64,
    },
}

impl Face {
    fn rank(&self) -> u8 {
        match self {
            Face::FarField { .. } => 4,
            Face::Pressure { .. } => 3,
            Face::Outflow => 2,
            Face::Symmetry => 1,
            Face::Periodic => 0,
        }
    }
}

/// How the particles a node collects are returned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WallRule {
    /// Half-way bounce-back in the collected volume (no-slip wall).
    BounceBack,
    /// Specular reflection minus the wall shear stress of the wall function, returned in the
    /// collected volume. A node closer to the wall than `y_min` takes its velocity from the
    /// neighbour node farther out along the wall normal (the sampling node).
    WallModel {
        /// Law of the wall.
        law: Spalding,
        /// Smallest wall distance given to the law, in cells.
        y_min: f64,
    },
}

/// Mixing-length eddy viscosity `nu_t = l^2 |S|`, `l = min(kappa d, l_max)`, a RANS stand-in
/// for the turbulent flat plate. In nodes of the wall model `nu_t = kappa u_tau y`.
pub struct MixingLength {
    /// von Karman constant.
    pub kappa: f64,
    /// Wall distance at a position (lattice coordinates).
    pub distance: Box<dyn Fn([f64; 3]) -> f64 + Send + Sync>,
    /// Upper bound of the mixing length at a position.
    pub l_max: Box<dyn Fn([f64; 3]) -> f64 + Send + Sync>,
}

/// Blend factor of a node from its speed ([`WallSim::set_sigma_by_speed`]).
pub type SpeedBlend = Box<dyn Fn(f64) -> f64 + Send + Sync>;

/// What gives the eddy viscosity outside the attached layer with [`SpalartAllmaras`]
/// (`docs/spec/turbulence.md` 3.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaOuter {
    /// The model everywhere with the wall distance: no shielding, no LES.
    Rans,
    /// DDES as published: the model's length is `d~ = d - f_d max(0, d - C_DES psi)`, and
    /// outside the layer the model is its own subgrid model. `c_wale` is not used.
    Ddes,
    /// The model with the wall distance everywhere, blended with the subgrid model by the
    /// shielding function: `nu_t = (1 - f_d) nu~ f_v1 + f_d nu_t(WALE)`.
    BlendWale,
    /// DDES with the shielding of Wagner, Anderson, Wang and Vatsa (2026):
    /// `f_d = 1 - tanh((50 beta r_d)^3)`, `beta` from the angle between the velocity and the
    /// wall ([`crate::sa::flow_alignment`]; walls at rest). The nodes at the wall (cut cells
    /// and those that collect particles from it) keep the wall distance. This is the form of
    /// the kernels (spec 9.3).
    DdesAligned,
}

/// What the nodes that see the wall through a link (wall area > 0) do with
/// [`SpalartAllmaras`] (`docs/spec/turbulence.md` 4). On a wall inclined to the lattice they
/// reach 2 to 2.6 cells from it, and the velocity they hold does not have the slope of the
/// layer (the wall model takes the wall stress out of all of them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaWallNodes {
    /// They hold `nu~ = kappa u_tau y`: the value of a layer of constant stress, too large
    /// where the layer is only a few cells thick.
    Given,
    /// The full cells among them carry `nu~` like every other node, with the velocity slope
    /// of the wall law, `u_tau^2 / (nu + nu_t(y+))`, in place of the vorticity. A point of
    /// their stencil that is not a full cell has `kappa u_tau y + c y^2`, with `c` such that
    /// the curve meets the node's own value. Cut cells hold the same curve from the sampling
    /// node of their wall function. `model_eddy`: the collision of those full cells takes the
    /// model's eddy viscosity `nu~ f_v1`, not that of the wall law (`docs/spec/wall.md` 5.3);
    /// cut cells keep the wall law's.
    Solved { model_eddy: bool },
}

/// Spalart-Allmaras model of the boundary layer (`docs/spec/turbulence.md`), for walls with
/// the wall model: the nodes of the wall function hold `nu~ = kappa u_tau y` and keep the
/// eddy viscosity of the wall law, the others carry `nu~` with [`crate::sa::step`].
pub struct SpalartAllmaras {
    /// Wall distance at a position (lattice coordinates), for the nodes without a wall
    /// function.
    pub distance: Box<dyn Fn([f64; 3]) -> f64 + Send + Sync>,
    /// `nu~ / nu` of the start, of far-field faces and of boundary nodes without a rule (3).
    pub free_stream: f64,
    /// The eddy viscosity outside the layer.
    pub outer: SaOuter,
    /// The nodes of the wall function.
    pub wall_nodes: SaWallNodes,
}

/// Classes of the nodes for the step of `nu~` (`docs/spec/turbulence.md` 5.1).
const SA_GHOST: u8 = 0;
/// A node of the wall function: `nu~ = kappa u_tau y`.
const SA_WALL: u8 = 1;
/// Cubic interpolation at the departure point (the 5 x 5 x 5 cells around are full nodes).
const SA_CUBIC: u8 = 2;
/// Quadratic interpolation (the 3 x 3 x 3 cells around are full nodes).
const SA_QUADRATIC: u8 = 3;
/// First-order upwind over the six neighbours.
const SA_UPWIND: u8 = 4;
/// Quadratic interpolation of a node that sees the wall, where some of the 3 x 3 x 3 cells
/// are not full: they have the node's curve towards the wall ([`SaWallNodes::Solved`]).
const SA_NEAR: u8 = 5;

/// The class of a node that carries `nu~` (no boundary node, no node of the wall function
/// with a given value): by its volume, whether the 5 x 5 x 5 cells (`all`) and the 3 x 3 x 3
/// cells (`inner`) around it are full nodes, and whether it sees the wall.
fn sa_rule(volume: f64, all: bool, inner: bool, sees: bool) -> u8 {
    if volume != 1.0 {
        SA_UPWIND
    } else if all {
        SA_CUBIC
    } else if inner {
        SA_QUADRATIC
    } else if sees {
        SA_NEAR
    } else {
        SA_UPWIND
    }
}

/// Eddy viscosity of the nodes of the wall model when the subgrid model (WALE, `c_wale > 0`)
/// is on and no mixing-length model is set. `y` is the wall distance of the node, `u_tau` the
/// friction velocity of its wall function. [`WallNodeEddy::WallLaw`] is `docs/spec/wall.md`
/// 5.3 and the default of a wall-model [`WallSim`]; the others are kept for comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WallNodeEddy {
    /// WALE of the collision, from the node's gradient (one-sided at the wall); the
    /// spec before 2026-12-07.
    Subgrid,
    /// `kappa u_tau y D`, replacing WALE.
    LogLaw {
        /// van Driest constant `A+` of `D = (1 - exp(-y+ / A+))^2`; `None` means `D = 1`.
        damping: Option<f64>,
    },
    /// The larger of WALE and `kappa u_tau y D`.
    Larger {
        /// As in [`WallNodeEddy::LogLaw`].
        damping: Option<f64>,
    },
    /// The eddy viscosity the wall law itself implies at the node's `y+`,
    /// `nu (dy+/du+ - 1)` ([`Spalding::eddy_ratio`]), replacing WALE: no damping constant.
    WallLaw,
}

/// Variants of the wall-model reflection. [`WallModelVariant::SURFEL`] is the reflection of
/// `docs/spec/wall.md` 5.2 (wall elements) and the default of a wall-model [`WallSim`].
/// [`WallModelVariant::SPEC`] is the node reflection of its appendix A (formerly 5.2 and 5.2a).
/// The kernels have both ([`WallSim::kernel_table`]).
/// `WallModelVariant::default()` (all off) is the reflection of the spec before 2026-12-07
/// (a mass-neutral term per node, `M'`, the rest state in `P~`, groups at [`MIN_QUALITY`]),
/// kept for comparison; the other fields are experiments that are not in the spec.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WallModelVariant {
    /// The owner of a group also takes the tangential momentum that its members exchange
    /// beyond their wall stress, so that the group gives the wall exactly the stress of the
    /// wall function.
    pub group_exact: bool,
    /// The reflection velocity gets a component along the wall normal such that the normal
    /// momentum exchanged is that of bounce-back: `n . M' (U - u_w) = 0` (owners solve a
    /// 3 x 3 system, members correct their frame velocity).
    pub normal_fixed: bool,
    /// No mass-neutral term (`lambda = 0`): a node's reflection does not conserve its mass;
    /// only the sum along a plane wall does. For the diagnosis of the density field.
    pub no_lambda: bool,
    /// `normal_fixed` acts only where the normal eigen-part of `M'` is at least this fraction
    /// of its tangential trace (`a33 >= normal_min (a11 + a22)`; zero means `1e-9`).
    pub normal_min: f64,
    /// The tangential system uses the collected second moment `M` in place of
    /// `M' = M - s s^T / W`: the system that matches a reflection without the per-node
    /// mass-neutral term (`no_lambda` or `lambda_global`).
    pub full_m: bool,
    /// One mass-neutral term for all wall-model nodes, `lambda = sum rho s.U / sum rho W`, in
    /// place of one per node: the walls as a whole conserve mass, and flow along a plane wall
    /// moving with it stays a fixed point. Overrides `no_lambda`.
    pub lambda_global: bool,
    /// `P~` leaves out the even part of the equilibrium at the node's density and velocity,
    /// `(f_eq,p + f_eq,opp(p)) / 2`, in place of the rest state `drho w_p`: flow sliding along
    /// a cut wall solves to `U = u` (with the rest state the quadratic terms of the
    /// equilibrium read as momentum). The static part of the exchange becomes that of the
    /// sliding flow; along a plane wall its tangential sum is still zero.
    pub even_eq: bool,
    /// The mass that the reflection exchanges at a fixed wall, `-6 rho s . U = -6 g . (rho U)`
    /// with `g = s + a / 6` (`a` the node's own wall area vector, normal to `U - u_w`), is
    /// exchanged instead as antisymmetric fluxes between neighbouring wall-model nodes,
    /// `-6 sum_e h_e . (rho U)_e` with the pair mean `(rho U)_e` and `sum_e h_e = g` at every
    /// node (`h` from a weighted least-squares problem on the wall-node graph, solved once;
    /// `g` sums to zero over a closed wall). The walls of a closed domain then exchange no
    /// mass, and flow sliding along a plane wall stays a fixed point. The difference to the
    /// reflection's own exchange is spread over the node and its wall-model neighbours in
    /// proportion to volume, isotropically (no momentum). Meant with `no_lambda` and `full_m`.
    pub flux_mass: bool,
    /// With `flux_mass`: a node without a wall area of its own (its frame normal `n` is
    /// borrowed from a neighbour or taken from `-s`) uses the tangential part
    /// `g = s - (s . n) n`, the only part of `s` its reflection exchanges mass with, in place of
    /// `g = s`. Experiment (not in the spec): removes the residue of `g` that a wall which is
    /// not closed inside the box (a plate starting at a symmetry plane) carries to the outlet.
    pub g_tangent_wallless: bool,
    /// With `flux_mass`: like `g_tangent_wallless`, but only for a node that has no wall
    /// area of its own and no wall-bearing node in the cells it collects towards, so its
    /// frame normal is `-s / |s|` and the tangential part of `s` is zero: `g = 0`. Its
    /// reflection exchanges no mass at the slip fixed point (`s . U = 0`), and nothing in
    /// the wall needs its `s` to sum to zero (a nearby wall-bearing node would carry the
    /// normal part otherwise). Experiment (not in the spec): the leading-edge node of a
    /// plate that starts at a symmetry plane is such a node.
    pub g_zero_unanchored: bool,
    /// The wall stress of a node in proportion to the tangential capacity of its collected
    /// populations, `Phi = rho u_tau^2 M_tt P(n)^-1 t^` with `P(n) = sum_(c.n<0) w |c.n| c_t
    /// c_t^T` the capacity of a plane wall per unit area, in place of `rho u_tau^2 A t^`
    /// (spec 5.2). The same total on a plane wall (`sum_b M_b` is `P(n)` per unit area, as
    /// `sum_b A_b` is the area), and the reflection velocity's stress part is
    /// `-(u_tau^2 / 6) P(n)^-1 t^` whatever the node collects: a node that collects few
    /// directions no longer needs a large velocity to give its share.
    pub phi_capacity: bool,
    /// With `flux_mass`: the mass graph uses `X = rho (u~ + g (g . (U - u~)) / |g|^2)`,
    /// `u~` the node's velocity with its normal part relative to the wall taken out, in
    /// place of `rho U`: the same `g . X` (the node's reflection mass), but the components of
    /// `U` that the node's collected populations do not fix stay out. Experiment.
    pub x_seen: bool,
    /// The reflection of the wall elements (`crate::surfel`): every wall-bearing node's wall
    /// gathers the particles that reach it from the volumes its prisms overlap, reflects them
    /// as a whole plane wall (one tangential system per surfel, the even part of the
    /// equilibrium at the gathered velocity with its normal part relative to the wall taken
    /// out, a tangent frame normal to the collected first moment `s~`), and hands the reflected
    /// values back by the same overlaps. Overrides all other fields.
    pub surfel: bool,
}

impl WallModelVariant {
    /// The reflection of the wall elements ([`WallModelVariant::surfel`]).
    pub const SURFEL: Self = Self {
        group_exact: false,
        normal_fixed: false,
        no_lambda: true,
        normal_min: 0.0,
        full_m: true,
        lambda_global: false,
        even_eq: true,
        flux_mass: false,
        g_tangent_wallless: false,
        g_zero_unanchored: false,
        phi_capacity: false,
        x_seen: false,
        surfel: true,
    };

    /// The node reflection of `docs/spec/wall.md` appendix A (A.1, A.2): no mass-neutral term, the
    /// tangential system with `M`, the even part of the node's equilibrium in `P~`, and the
    /// reflection's mass exchange as pair fluxes between wall-model nodes. The spec has no
    /// groups: use it with the default threshold [`NO_GROUPS`].
    pub const SPEC: Self = Self {
        group_exact: false,
        normal_fixed: false,
        no_lambda: true,
        normal_min: 0.0,
        full_m: true,
        lambda_global: false,
        even_eq: true,
        flux_mass: true,
        g_tangent_wallless: false,
        g_zero_unanchored: false,
        phi_capacity: true,
        x_seen: false,
        surfel: false,
    };
}

/// Wall-node graph of [`WallModelVariant::flux_mass`].
#[derive(Clone, Debug, Default)]
struct MassGraph {
    /// The part of `s` the node's own wall does not account for, `g = s + a / 6`.
    st: Vec<[f64; 3]>,
    /// Edges of each node, in a fixed order: the other node (`u32::MAX` for an open
    /// boundary) and the flux vector `h` oriented into this node.
    adj: Vec<Vec<(u32, [f64; 3])>>,
    /// Volume of the node and its wall-model neighbours (the mass a node takes or gives
    /// beyond its reflection is spread over them in proportion to volume, so that a sliver
    /// node does not take it alone).
    vbar: Vec<f64>,
    stats: MassGraphStats,
}

/// Diagnostics of the wall-node graph of [`WallModelVariant::flux_mass`].
#[derive(Clone, Copy, Debug, Default)]
pub struct MassGraphStats {
    /// Wall-model nodes and edges between them.
    pub nodes: usize,
    pub edges: usize,
    /// Connected groups of wall-model nodes, and those that touch an open boundary.
    pub components: usize,
    pub open_components: usize,
    /// Largest `|sum s_t|` of a closed group (taken out before the solve; the rest of
    /// `s_t` reaches the pair fluxes).
    pub closed_imbalance: f64,
    /// Largest `|s_t|`, and largest `|sum_e h_e - s_t|` after the solve (closed groups
    /// without their mean).
    pub max_st: f64,
    pub max_residual: f64,
    /// Largest `|h_e|`.
    pub max_h: f64,
    /// Conjugate-gradient iterations (largest of the three components).
    pub iterations: usize,
    /// Wall-model nodes with no wall area of their own and none in the cells they collect
    /// towards (see [`WallModelVariant::g_zero_unanchored`]), counted with every variant.
    pub unanchored: usize,
}

/// Wall-model data of one node in the variant path.
#[derive(Clone, Copy, Debug, Default)]
struct Wm3 {
    /// `6 rho T^T M' T` in the node's basis `T = (t1, t2, n)`.
    a: [[f64; 3]; 3],
    /// `2 P~` (lattice axes).
    p2: [f64; 3],
    /// Wall-function stress `Phi` (lattice axes).
    phi: [f64; 3],
    /// Reflection velocity relative to the wall of a member (lattice axes).
    v: [f64; 3],
    /// Momentum a member exchanges beyond the static part, `2 P~ - 6 rho M' v`.
    x: [f64; 3],
    /// With `phi_capacity`: the stress part of the reflection velocity in the basis
    /// `(t1, t2)`, `-(u_tau^2 / 6) P(n)^-1 t^`.
    uphi: [f64; 2],
}

#[derive(Clone, Copy, Debug)]
enum Nbr {
    Node(u32),
    Wall([f64; 3]),
}

#[derive(Clone, Copy, Debug)]
struct GhostRule {
    face: Face,
    partner: u32,
    /// Axis of a symmetry face.
    axis: usize,
}

/// Per node quantities of the wall treatment of the last step.
#[derive(Clone, Copy, Debug, Default)]
pub struct NodeWall {
    /// Unit normal into the fluid (zero when the node collects nothing).
    pub normal: [f64; 3],
    /// Wall distance of the node centroid.
    pub distance: f64,
    /// Area seen by the collected volumes, `6 sum_q C_q w_q (c_q . n_s)`.
    pub area: f64,
    /// Friction velocity of the wall model.
    pub u_tau: f64,
    /// Direction of the wall shear stress on the wall (unit, tangential).
    pub t_dir: [f64; 3],
    /// Sampling node of the wall function and its wall distance.
    pub sample: (u32, f64),
    /// Momentum given to the wall in the last step.
    pub exchange: [f64; 3],
    /// Wall shear stress vector applied by the wall model (on the wall).
    pub friction: [f64; 3],
}

/// The stepper.
pub struct WallSim {
    /// The wall columns (`docs/spec/wall_column.md`) and the stress and direction they give the
    /// wall nodes in this step.
    columns: Option<WallColumns>,
    column_stress: Vec<Option<(f64, [f64; 3])>>,
    geo: WallGeometry,
    lat: Lattice<f64>,
    params: Params<f64>,
    /// The frame of the patch origins the cells of the box sit in (force.md 2.4, F-D2).
    cell_frame: kernel_table::CellFrame,
    /// The body force of the next step, that of the last step (the half step the populations
    /// still carry, force.md 2.1 and 4) and the level of the box (their units, cells of
    /// `2^-level` level-0 cells).
    force_now: Force,
    force_prev: Force,
    force_level: usize,
    /// The force step of the step in progress (set at its start).
    step_force: ForceStep,
    faces: [[Face; 2]; 3],
    rule: WallRule,
    blend: Option<WallBlendRule>,
    /// Experiment: the blend factor of a node from its speed (see
    /// [`WallSim::set_sigma_by_speed`]).
    sigma_by_speed: Option<SpeedBlend>,
    eddy: Option<MixingLength>,
    /// The Spalart-Allmaras model, its variable per node, the wall distance, the class and
    /// the nodes of the 5 x 5 x 5 cells around each node (`u32::MAX`: not one full node), and
    /// the shielding function of the last step.
    sa: Option<SpalartAllmaras>,
    nu_tilde: Vec<f64>,
    sa_dist: Vec<f64>,
    sa_class: Vec<u8>,
    sa_stencil: Vec<[u32; 125]>,
    sa_fd: Vec<f64>,
    /// Direction of the gradient of the wall distance ([`SaOuter::DdesAligned`] and the
    /// k-omega SST model with a shielding only), `None` in the nodes at the wall, which keep
    /// the wall distance.
    sa_normal: Vec<Option<[f64; 3]>>,
    sa_scratch: Vec<(f64, f64)>,
    /// True for the nodes that carry `nu~` with the velocity slope of the wall law.
    sa_band: Vec<bool>,
    // ==================== k-omega SST: begin (turbulence.md 14)
    /// The k-omega SST model (`sim/sst.rs`; it shares the wall distance, the class and the
    /// stencil of the nodes with the Spalart-Allmaras model): `k`, `omega`, `S F2` of the last
    /// step and the model's eddy viscosity per node, and the nodes whose values the wall
    /// columns gave in this step.
    sst: Option<MenterSst>,
    sst_k: Vec<f64>,
    sst_w: Vec<f64>,
    sst_sf: Vec<f64>,
    sst_nut: Vec<f64>,
    sst_kept: Vec<bool>,
    sst_scratch: Vec<(crate::sst::Stepped, f64)>,
    // ==================== k-omega SST: end
    wall_eddy: WallNodeEddy,
    variant: WallModelVariant,
    min_quality: f64,
    use_gradient: bool,
    f: Vec<[f64; Q]>,
    post: Vec<[f64; Q]>,
    refl: Vec<[f64; Q]>,
    mac: Vec<[f64; 4]>,
    nbr: Vec<[[Nbr; 2]; 3]>,
    ghost: Vec<Option<GhostRule>>,
    wall: Vec<NodeWall>,
    /// Wall velocity for each (node, direction) that collects.
    refl_uw: Vec<[[f64; 3]; Q]>,
    nu_t: Vec<f64>,
    sigma_used: Vec<f64>,
    scratch: Vec<([f64; Q], f64, f64)>,
    /// True for nodes that collect particles in some direction.
    collects: Vec<bool>,
    symmetry_drops: usize,
    /// Wall-node graph of the `flux_mass` variant (built when the variant is set).
    mass_graph: Option<MassGraph>,
    /// Density added to each node after streaming (`flux_mass`).
    mass_fix: Vec<f64>,
    /// Group of each collecting node for the wall model (the node whose tangent basis and
    /// system it shares), the members of each group, and the basis of each group owner.
    owner: Vec<u32>,
    members: Vec<Vec<u32>>,
    basis: Vec<([f64; 3], [f64; 3])>,
    /// Inverse of the tangential capacity of a plane wall with the node's normal,
    /// `P(n) = sum_(c.n<0) w |c.n| c_t c_t^T` in the basis `(t1, t2)`, as `(11, 12, 22)`
    /// (zero where `P` is singular). Used by [`WallModelVariant::phi_capacity`].
    cap_inv: Vec<[f64; 3]>,
    steps: u64,
}

/// Smallest eigenvalue of the mass-neutral matrix `M'` in the tangent plane, relative to
/// `sum C w`, below which a node cannot take the wall model on its own (a full node next to a
/// plane wall has 1/3): the group threshold of the reflection before 2026-12-07
/// (`WallModelVariant::default()`), which needs it. Not the default (see [`NO_GROUPS`]).
pub const MIN_QUALITY: f64 = 0.1;

/// Default of [`WallSim::set_min_quality`]: no node is grouped (`docs/spec/wall.md` 5.2 has no
/// groups; a node whose tangential system is singular to rounding reflects with `U = u_w`).
pub const NO_GROUPS: f64 = f64::NEG_INFINITY;

/// Boxes with fewer nodes are stepped on the calling thread.
const PARALLEL_MIN_NODES: usize = 2048;

/// Calls `f(i, &mut buf[i])` for every element, in parallel when the buffer is large.
fn for_each_node<T: Send>(buf: &mut [T], f: impl Fn(usize, &mut T) + Sync) {
    if buf.len() < PARALLEL_MIN_NODES {
        buf.iter_mut().enumerate().for_each(|(i, v)| f(i, v));
    } else {
        buf.par_iter_mut().enumerate().for_each(|(i, v)| f(i, v));
    }
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cq(q: usize) -> [f64; 3] {
    C[q].map(f64::from)
}

/// Half-way bounce-back value, the same arithmetic as `lbm_ref::Sim`.
fn bounce(lat: &Lattice<f64>, value: f64, q: usize, rho: f64, u_w: &[f64; 3]) -> f64 {
    let mut cu = 0.0;
    for a in 0..3 {
        match C[q][a] {
            1 => cu += u_w[a],
            -1 => cu -= u_w[a],
            _ => {}
        }
    }
    value - (lat.w[q] * rho * cu) * 6.0
}

impl WallSim {
    /// A box of fluid at rest. `faces[axis] = [low side, high side]`; an axis is periodic
    /// exactly when the geometry says so.
    pub fn new(
        geo: WallGeometry,
        params: Params<f64>,
        faces: [[Face; 2]; 3],
        rule: WallRule,
    ) -> Self {
        for a in 0..3 {
            let per = geo.axes[a] == AxisKind::Periodic;
            assert_eq!(
                per,
                faces[a][0] == Face::Periodic,
                "axis {a}: faces and geometry disagree"
            );
            assert_eq!(
                per,
                faces[a][1] == Face::Periodic,
                "axis {a}: faces and geometry disagree"
            );
        }
        let nn = geo.nodes.len();
        let lat = Lattice::<f64>::new();
        let mut sim = WallSim {
            lat,
            params,
            cell_frame: kernel_table::CellFrame::IDENTITY,
            force_now: Force::NONE,
            force_prev: Force::NONE,
            force_level: 0,
            step_force: ForceStep::NONE,
            faces,
            rule,
            blend: None,
            sigma_by_speed: None,
            eddy: None,
            sa: None,
            nu_tilde: Vec::new(),
            sa_dist: Vec::new(),
            sa_class: Vec::new(),
            sa_stencil: Vec::new(),
            sa_fd: Vec::new(),
            sa_normal: Vec::new(),
            sa_scratch: Vec::new(),
            sa_band: Vec::new(),
            sst: None,
            sst_k: Vec::new(),
            sst_w: Vec::new(),
            sst_sf: Vec::new(),
            sst_nut: Vec::new(),
            sst_kept: Vec::new(),
            sst_scratch: Vec::new(),
            wall_eddy: WallNodeEddy::Subgrid,
            variant: WallModelVariant::default(),
            min_quality: NO_GROUPS,
            use_gradient: true,
            f: vec![[0.0; Q]; nn],
            post: vec![[0.0; Q]; nn],
            refl: vec![[0.0; Q]; nn],
            mac: vec![[0.0; 4]; nn],
            nbr: vec![[[Nbr::Wall([0.0; 3]); 2]; 3]; nn],
            ghost: vec![None; nn],
            wall: vec![NodeWall::default(); nn],
            refl_uw: vec![[[0.0; 3]; Q]; nn],
            nu_t: vec![0.0; nn],
            sigma_used: vec![0.0; nn],
            scratch: vec![([0.0; Q], 0.0, 0.0); nn],
            collects: vec![false; nn],
            symmetry_drops: 0,
            mass_graph: None,
            mass_fix: vec![0.0; nn],
            owner: (0..nn as u32).collect(),
            members: vec![Vec::new(); nn],
            basis: vec![([0.0; 3], [0.0; 3]); nn],
            cap_inv: vec![[0.0; 3]; nn],
            steps: 0,
            columns: None,
            column_stress: Vec::new(),
            geo,
        };
        sim.prepare();
        sim.make_groups();
        if matches!(rule, WallRule::WallModel { .. }) {
            sim.set_wall_model_variant(WallModelVariant::SURFEL);
            sim.set_wall_node_eddy(WallNodeEddy::WallLaw);
        }
        sim
    }

    /// Where a symmetry plane meets a wall, a link into the boundary layer is kept only
    /// when its mirror image (from the boundary node back into the box) exists too.
    fn pair_symmetry_links(&mut self) {
        let geo = &self.geo;
        let mut drops = Vec::new();
        for (b, node) in geo.nodes.iter().enumerate() {
            if node.ghost {
                continue;
            }
            for q in 0..Q {
                for l in geo.out_links(b, q) {
                    let g = &geo.nodes[l.node as usize];
                    if !g.ghost {
                        continue;
                    }
                    let outside: Vec<usize> = (0..3)
                        .filter(|&a| g.cell[a] < 0 || g.cell[a] >= geo.n[a] as i64)
                        .collect();
                    if outside.len() != 1 {
                        continue;
                    }
                    let ax = outside[0];
                    let side = usize::from(g.cell[ax] >= 0);
                    if self.faces[ax][side] != Face::Symmetry {
                        continue;
                    }
                    let mirror = |c: [i64; 3]| {
                        let mut m = c;
                        m[ax] = if side == 0 {
                            -1 - c[ax]
                        } else {
                            2 * geo.n[ax] as i64 - 1 - c[ax]
                        };
                        m
                    };
                    let (mu, mv) = (mirror(node.cell), mirror(g.cell));
                    let mut c = C[q];
                    c[ax] = -c[ax];
                    let mq = lbm_core::dir_index(c[0], c[1], c[2]);
                    let target = geo.nodes_of(mv);
                    let exists = geo.nodes_of(mu).any(|gm| {
                        geo.out_links(gm, mq)
                            .iter()
                            .any(|x| target.contains(&(x.node as usize)))
                    });
                    if !exists {
                        drops.push((b, q, l.node as usize));
                    }
                }
            }
        }
        self.symmetry_drops = drops.len();
        if !drops.is_empty() {
            self.geo.drop_links(&drops);
        }
    }

    /// Number of links removed by the symmetry pairing.
    pub fn symmetry_drops(&self) -> usize {
        self.symmetry_drops
    }

    fn prepare(&mut self) {
        self.pair_symmetry_links();
        let geo = &self.geo;
        let nn = geo.nodes.len();
        for b in 0..nn {
            let node = geo.nodes[b];
            // gradient neighbours: the node with the largest open volume along each axis
            for a in 0..3 {
                for (side, dir) in [(0usize, -1i32), (1, 1)] {
                    let mut c = [0i32; 3];
                    c[a] = dir;
                    let q = lbm_core::dir_index(c[0], c[1], c[2]);
                    let best = geo
                        .out_links(b, q)
                        .iter()
                        .max_by(|x, y| x.volume.total_cmp(&y.volume))
                        .map(|l| l.node);
                    self.nbr[b][a][side] = match best {
                        Some(n) => Nbr::Node(n),
                        None => {
                            let mut cell = node.cell;
                            cell[a] += i64::from(dir);
                            let uw = match geo.cell_slot(cell) {
                                Some(s) if geo.cell_nodes[s].1 == 0 => geo.cell_u_wall[s],
                                _ => node.u_wall,
                            };
                            Nbr::Wall(uw)
                        }
                    };
                }
            }
            // wall velocity of each collecting direction
            self.collects[b] = geo.collected[b].iter().any(|&c| c > 0.0);
            for p in 0..Q {
                if geo.collected[b][p] <= 0.0 {
                    continue;
                }
                let cell = [0, 1, 2].map(|a| node.cell[a] + i64::from(C[p][a]));
                self.refl_uw[b][p] = match geo.cell_slot(cell) {
                    Some(s) if geo.cell_nodes[s].1 == 0 => geo.cell_u_wall[s],
                    _ => node.u_wall,
                };
            }
            // wall normal, distance and area of the collecting volumes
            let mut s = [0.0; 3];
            for p in 0..Q {
                let cp = geo.collected[b][p];
                for a in 0..3 {
                    s[a] += cp * self.lat.w[p] * f64::from(C[p][a]);
                }
            }
            // the wall this node sees: its own, or else that of the wall-bearing node it
            // collects towards (a node next to a cut cell may hold no wall itself)
            let mut wall_of = b;
            if node.wall_area <= 0.0 {
                let mut best = 0.0;
                for p in 0..Q {
                    if geo.collected[b][p] <= 0.0 {
                        continue;
                    }
                    let cell = [0, 1, 2].map(|a| node.cell[a] + i64::from(C[p][a]));
                    for o in geo.nodes_of(cell) {
                        if geo.nodes[o].wall_area > best {
                            best = geo.nodes[o].wall_area;
                            wall_of = o;
                        }
                    }
                }
            }
            let wnode = &geo.nodes[wall_of];
            let wv = wnode.wall_vector;
            let lw = dot(&wv, &wv).sqrt();
            let ls = dot(&s, &s).sqrt();
            let normal = if wnode.wall_area > 0.0 && lw > 1e-12 {
                wv.map(|v| v / lw)
            } else if ls > 1e-14 {
                s.map(|v| -v / ls)
            } else {
                [0.0; 3]
            };
            let area = -6.0 * dot(&s, &normal);
            let distance = if wnode.wall_area > 0.0 {
                let mut d = [0, 1, 2].map(|a| node.centroid[a] - wnode.wall_centroid[a]);
                for a in 0..3 {
                    if geo.axes[a] == AxisKind::Periodic {
                        let n = geo.n[a] as f64;
                        d[a] -= n * (d[a] / n).round();
                    }
                }
                dot(&d, &normal)
            } else {
                // a node that touches a face wall only along a diagonal link: half a cell
                0.5
            };
            // sampling node of the wall function
            // (no-slip walls use it only for the surface-force estimate)
            let y_min = match self.rule {
                WallRule::WallModel { y_min, .. } => y_min,
                WallRule::BounceBack => 0.75,
            };
            let mut sample = (b as u32, distance);
            if distance < y_min && dot(&normal, &normal) > 0.0 {
                let mut best: Option<(f64, f64, u32)> = None;
                for p in 0..Q {
                    let c = cq(p);
                    let cn = dot(&c, &normal) / dot(&c, &c).sqrt().max(1.0);
                    if cn <= 0.5 {
                        continue;
                    }
                    for l in geo.out_links(b, p) {
                        let key = (cn, l.volume, l.node);
                        if best.is_none_or(|x| (key.0, key.1) > (x.0, x.1)) {
                            best = Some(key);
                        }
                    }
                }
                if let Some((_, _, sn)) = best {
                    let s_node = &geo.nodes[sn as usize];
                    let mut d = [0, 1, 2].map(|a| s_node.centroid[a] - wnode.wall_centroid[a]);
                    // nearest periodic image
                    for a in 0..3 {
                        if geo.axes[a] == AxisKind::Periodic {
                            let n = geo.n[a] as f64;
                            d[a] -= n * (d[a] / n).round();
                        }
                    }
                    let ys = dot(&d, &normal);
                    if ys > distance {
                        sample = (sn, ys);
                    }
                }
            }
            self.wall[b] = NodeWall {
                normal,
                distance,
                area,
                sample,
                ..NodeWall::default()
            };
            // boundary nodes
            if node.ghost {
                let mut best: Option<(u8, usize, i64)> = None;
                for a in 0..3 {
                    let n = geo.n[a] as i64;
                    let side = if node.cell[a] < 0 {
                        Some(0usize)
                    } else if node.cell[a] >= n {
                        Some(1)
                    } else {
                        None
                    };
                    if let Some(side) = side {
                        let r = self.faces[a][side].rank();
                        let better = match best {
                            None => true,
                            Some((rb, ab, _)) => r > rb || (r == rb && a > ab),
                        };
                        if better {
                            best = Some((r, a, side as i64));
                        }
                    }
                }
                if let Some((_, axis, side)) = best {
                    let face = self.faces[axis][side as usize];
                    // partner: inward on every axis that is outside
                    let mut cell = node.cell;
                    for a in 0..3 {
                        if cell[a] < 0 {
                            cell[a] = 0;
                        } else if cell[a] >= geo.n[a] as i64 {
                            cell[a] = geo.n[a] as i64 - 1;
                        }
                    }
                    let r = geo.nodes_of(cell);
                    if !r.is_empty() {
                        self.ghost[b] = Some(GhostRule {
                            face,
                            partner: r.start as u32,
                            axis,
                        });
                    }
                }
            }
        }
    }

    /// Groups of the wall model. A node whose collected directions cannot carry a
    /// tangential momentum change on their own (the smallest eigenvalue of the mass-neutral
    /// matrix `M'` in the tangent plane is below `min_quality sum C w`, for example a node
    /// that collects along few directions near a convex corner) reflects in its own frame
    /// (bounce-back with the node's tangential velocity: no momentum change at equilibrium)
    /// and hands its wall shear stress to the neighbouring collecting node with the largest
    /// `sum C w`.
    fn make_groups(&mut self) {
        let geo = &self.geo;
        let nn = geo.nodes.len();
        let lat = &self.lat;
        for b in 0..nn {
            let n = self.wall[b].normal;
            let helper = if n[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let h = dot(&helper, &n);
            let v = [0, 1, 2].map(|a| helper[a] - h * n[a]);
            let l = dot(&v, &v).sqrt().max(1e-300);
            let t1 = v.map(|x| x / l);
            let t2 = [
                n[1] * t1[2] - n[2] * t1[1],
                n[2] * t1[0] - n[0] * t1[2],
                n[0] * t1[1] - n[1] * t1[0],
            ];
            self.basis[b] = (t1, t2);
            let (mut p11, mut p12, mut p22) = (0.0, 0.0, 0.0);
            for p in 0..Q {
                let c = cq(p);
                let cn = dot(&c, &n);
                if cn < 0.0 {
                    let k = lat.w[p] * -cn;
                    let (c1, c2) = (dot(&c, &t1), dot(&c, &t2));
                    p11 += k * c1 * c1;
                    p12 += k * c1 * c2;
                    p22 += k * c2 * c2;
                }
            }
            let det = p11 * p22 - p12 * p12;
            self.cap_inv[b] = if det > 0.0 {
                [p22 / det, -p12 / det, p11 / det]
            } else {
                [0.0; 3]
            };
        }
        let quality = |b: usize, basis: &([f64; 3], [f64; 3])| -> (f64, f64) {
            let cvol = &geo.collected[b];
            let mut wsum = 0.0;
            let mut s = [0.0; 3];
            let mut mm = [[0.0; 3]; 3];
            for p in 0..Q {
                if cvol[p] > 0.0 {
                    let c = cq(p);
                    wsum += cvol[p] * lat.w[p];
                    for i in 0..3 {
                        s[i] += cvol[p] * lat.w[p] * c[i];
                        for k in 0..3 {
                            mm[i][k] += cvol[p] * lat.w[p] * c[i] * c[k];
                        }
                    }
                }
            }
            if wsum <= 0.0 {
                return (0.0, 0.0);
            }
            let mp = |x: &[f64; 3], y: &[f64; 3]| {
                let mut v = 0.0;
                for i in 0..3 {
                    for k in 0..3 {
                        v += x[i] * (mm[i][k] - s[i] * s[k] / wsum) * y[k];
                    }
                }
                v
            };
            let (t1, t2) = basis;
            let (a11, a12, a22) = (mp(t1, t1), mp(t1, t2), mp(t2, t2));
            let lmin = 0.5 * (a11 + a22) - (0.25 * (a11 - a22) * (a11 - a22) + a12 * a12).sqrt();
            (lmin / wsum, wsum)
        };
        let mut owner: Vec<u32> = (0..nn as u32).collect();
        for b in 0..nn {
            if geo.nodes[b].ghost || !self.collects[b] {
                continue;
            }
            if quality(b, &self.basis[b]).0 >= self.min_quality {
                continue;
            }
            let mut best: Option<(f64, usize)> = None;
            let cell = geo.nodes[b].cell;
            for q in 0..Q {
                let c = [0, 1, 2].map(|a| cell[a] + i64::from(C[q][a]));
                for o in geo.nodes_of(c) {
                    if o == b || geo.nodes[o].ghost || !self.collects[o] {
                        continue;
                    }
                    let (qual, wsum) = quality(o, &self.basis[o]);
                    if qual >= self.min_quality && best.is_none_or(|x| wsum > x.0) {
                        best = Some((wsum, o));
                    }
                }
            }
            if let Some((_, o)) = best {
                owner[b] = o as u32;
            }
        }
        let mut members = vec![Vec::new(); nn];
        for b in 0..nn {
            if !geo.nodes[b].ghost && self.collects[b] {
                members[owner[b] as usize].push(b as u32);
            }
        }
        self.owner = owner;
        self.members = members;
    }

    /// Quality of every node (smallest eigenvalue of `M'` in the tangent plane over
    /// `sum C w`, see [`MIN_QUALITY`]); zero for nodes that collect nothing.
    pub fn node_quality(&self) -> Vec<f64> {
        let geo = &self.geo;
        (0..geo.nodes.len())
            .map(|b| {
                let cvol = &geo.collected[b];
                let (t1, t2) = self.basis[b];
                let mut wsum = 0.0;
                let mut s = [0.0; 3];
                let mut mm = [[0.0; 3]; 3];
                for p in 0..Q {
                    if cvol[p] > 0.0 {
                        let c = cq(p);
                        wsum += cvol[p] * self.lat.w[p];
                        for i in 0..3 {
                            s[i] += cvol[p] * self.lat.w[p] * c[i];
                            for k in 0..3 {
                                mm[i][k] += cvol[p] * self.lat.w[p] * c[i] * c[k];
                            }
                        }
                    }
                }
                if wsum <= 0.0 {
                    return 0.0;
                }
                let mp = |x: &[f64; 3], y: &[f64; 3]| {
                    let mut v = 0.0;
                    for i in 0..3 {
                        for k in 0..3 {
                            v += x[i] * (mm[i][k] - s[i] * s[k] / wsum) * y[k];
                        }
                    }
                    v
                };
                let (a11, a12, a22) = (mp(&t1, &t1), mp(&t1, &t2), mp(&t2, &t2));
                let lmin =
                    0.5 * (a11 + a22) - (0.25 * (a11 - a22) * (a11 - a22) + a12 * a12).sqrt();
                lmin / wsum
            })
            .collect()
    }

    /// Threshold of the wall-model groups (default [`NO_GROUPS`]; the reflection before
    /// 2026-12-07 used [`MIN_QUALITY`]); the groups are made again.
    pub fn set_min_quality(&mut self, q: f64) {
        self.min_quality = q;
        self.make_groups();
    }

    /// Eddy viscosity of the wall-model nodes when WALE is on (default of a wall-model
    /// sim: [`WallNodeEddy::WallLaw`], spec 5.3).
    pub fn set_wall_node_eddy(&mut self, policy: WallNodeEddy) {
        self.wall_eddy = policy;
    }

    /// Variant of the wall-model reflection (default for the wall model:
    /// [`WallModelVariant::SURFEL`]). Bounce-back cut nodes read only `no_lambda`.
    pub fn set_wall_model_variant(&mut self, v: WallModelVariant) {
        self.variant = v;
        self.mass_graph = if v.flux_mass {
            Some(self.build_mass_graph())
        } else {
            None
        };
    }

    /// Diagnostics of the wall-node graph of the `flux_mass` variant.
    pub fn mass_graph_stats(&self) -> Option<MassGraphStats> {
        self.mass_graph.as_ref().map(|g| g.stats)
    }

    /// Wall-node graph of the `flux_mass` variant: edge weights `w_q o` (streaming overlap
    /// `o` of the pair, summed over the directions that join it), an open boundary as a node
    /// with `phi = 0`, and `h_e = kappa_e (phi_i - phi_j)` with `L phi = s_t` (closed groups
    /// without their mean), solved by Jacobi-preconditioned conjugate gradients.
    fn build_mass_graph(&self) -> MassGraph {
        let geo = &self.geo;
        let nn = geo.nodes.len();
        let is_wall = |b: usize| !geo.nodes[b].ghost && self.collects[b];
        let mut st = vec![[0.0; 3]; nn];
        let mut n_unanchored = 0;
        for (b, out) in st.iter_mut().enumerate() {
            if !is_wall(b) {
                continue;
            }
            let mut s = [0.0; 3];
            for p in 0..Q {
                let cp = geo.collected[b][p];
                if cp > 0.0 {
                    for a in 0..3 {
                        s[a] += cp * self.lat.w[p] * f64::from(C[p][a]);
                    }
                }
            }
            // g = s + a / 6 with the node's own wall area vector a: the part of s that the
            // node's wall does not account for. U - u_w is normal to a, so g . U = s . U at
            // a fixed wall, and g sums to zero over a closed wall (as s and a do).
            let a = geo.nodes[b].wall_vector;
            // no wall area of its own and none in the cells it collects towards (the frame
            // normal of `prepare` is then -s / |s|)
            let unanchored = geo.nodes[b].wall_area <= 0.0
                && (0..Q).all(|p| {
                    geo.collected[b][p] <= 0.0 || {
                        let cell = [0, 1, 2].map(|k| geo.nodes[b].cell[k] + i64::from(C[p][k]));
                        geo.nodes_of(cell).all(|o| geo.nodes[o].wall_area <= 0.0)
                    }
                });
            n_unanchored += usize::from(unanchored);
            *out = if self.variant.g_zero_unanchored && unanchored {
                [0.0; 3]
            } else if self.variant.g_tangent_wallless && geo.nodes[b].wall_area <= 0.0 {
                let n = self.wall[b].normal;
                let sn = dot(&s, &n);
                [0, 1, 2].map(|k| s[k] - sn * n[k])
            } else {
                [0, 1, 2].map(|k| s[k] + a[k] / 6.0)
            };
        }
        self.solve_mass_graph(st, n_unanchored)
    }

    /// The pair fluxes `h_e` of the wall-node graph for the node vectors `st` (the `g` of spec
    /// 5.2a, or one of its three temperature components, `wall_kernel.md` 8.1): the edges and
    /// their weights depend only on the geometry, so every right side gives the same edges in
    /// the same order.
    fn solve_mass_graph(&self, st: Vec<[f64; 3]>, n_unanchored: usize) -> MassGraph {
        let geo = &self.geo;
        let nn = geo.nodes.len();
        let is_wall = |b: usize| !geo.nodes[b].ghost && self.collects[b];
        let mut kappa: std::collections::BTreeMap<(u32, u32), f64> =
            std::collections::BTreeMap::new();
        let mut sink = vec![0.0; nn];
        for i in 0..nn {
            if !is_wall(i) {
                continue;
            }
            for q in 1..Q {
                for l in geo.out_links(i, q) {
                    let j = l.node as usize;
                    if j == i {
                        continue;
                    }
                    if geo.nodes[j].ghost {
                        let open = matches!(
                            self.ghost[j],
                            Some(g) if g.face != Face::Symmetry && g.face != Face::Periodic
                        );
                        if open {
                            sink[i] += self.lat.w[q] * l.volume;
                        }
                    } else if is_wall(j) && j > i {
                        *kappa.entry((i as u32, j as u32)).or_insert(0.0) +=
                            self.lat.w[q] * l.volume;
                    }
                }
            }
        }
        // groups
        let mut parent: Vec<usize> = (0..nn).collect();
        fn find(p: &mut [usize], x: usize) -> usize {
            let mut r = x;
            while p[r] != r {
                r = p[r];
            }
            let mut y = x;
            while p[y] != r {
                let next = p[y];
                p[y] = r;
                y = next;
            }
            r
        }
        for &(i, j) in kappa.keys() {
            let (a, b) = (find(&mut parent, i as usize), find(&mut parent, j as usize));
            if a != b {
                parent[a.max(b)] = a.min(b);
            }
        }
        let mut open = vec![false; nn];
        let mut sum = vec![[0.0; 3]; nn];
        let mut count = vec![0usize; nn];
        let mut stats = MassGraphStats {
            edges: kappa.len(),
            unanchored: n_unanchored,
            ..MassGraphStats::default()
        };
        for i in 0..nn {
            if !is_wall(i) {
                continue;
            }
            stats.nodes += 1;
            let r = find(&mut parent, i);
            open[r] |= sink[i] > 0.0;
            count[r] += 1;
            for a in 0..3 {
                sum[r][a] += st[i][a];
            }
            stats.max_st = stats.max_st.max(dot(&st[i], &st[i]).sqrt());
        }
        let mut rhs = vec![[0.0; 3]; nn];
        for r in 0..nn {
            if count[r] > 0 && parent[r] == r {
                stats.components += 1;
                if open[r] {
                    stats.open_components += 1;
                } else {
                    stats.closed_imbalance = stats.closed_imbalance.max(dot(&sum[r], &sum[r]).sqrt());
                }
            }
        }
        for i in 0..nn {
            if !is_wall(i) {
                continue;
            }
            let r = find(&mut parent, i);
            rhs[i] = if open[r] {
                st[i]
            } else {
                [0, 1, 2].map(|a| st[i][a] - sum[r][a] / count[r] as f64)
            };
        }
        // Laplacian
        let mut nb: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nn];
        let mut diag = sink.clone();
        for (&(i, j), &k) in &kappa {
            nb[i as usize].push((j as usize, k));
            nb[j as usize].push((i as usize, k));
            diag[i as usize] += k;
            diag[j as usize] += k;
        }
        let apply = |x: &[f64], y: &mut [f64]| {
            for i in 0..nn {
                let mut v = diag[i] * x[i];
                for &(j, k) in &nb[i] {
                    v -= k * x[j];
                }
                y[i] = v;
            }
        };
        let nodes: Vec<usize> = (0..nn).filter(|&b| is_wall(b) && diag[b] > 0.0).collect();
        let mut phi = vec![[0.0; 3]; nn];
        let max_it = 20 * nodes.len() + 1000;
        for a in 0..3 {
            let b: Vec<f64> = (0..nn)
                .map(|i| if diag[i] > 0.0 { rhs[i][a] } else { 0.0 })
                .collect();
            let bmax = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            if bmax == 0.0 {
                continue;
            }
            let mut x = vec![0.0; nn];
            let mut r = b.clone();
            let mut z = vec![0.0; nn];
            for &i in &nodes {
                z[i] = r[i] / diag[i];
            }
            let mut p = z.clone();
            let mut rz: f64 = nodes.iter().map(|&i| r[i] * z[i]).sum();
            let mut ap = vec![0.0; nn];
            let mut it = 0;
            while it < max_it {
                it += 1;
                apply(&p, &mut ap);
                let pap: f64 = nodes.iter().map(|&i| p[i] * ap[i]).sum();
                if pap <= 0.0 {
                    break;
                }
                let alpha = rz / pap;
                for &i in &nodes {
                    x[i] += alpha * p[i];
                    r[i] -= alpha * ap[i];
                }
                let rmax = nodes.iter().fold(0.0f64, |m, &i| m.max(r[i].abs()));
                if rmax <= 1e-15 * bmax {
                    break;
                }
                for &i in &nodes {
                    z[i] = r[i] / diag[i];
                }
                let rz_new: f64 = nodes.iter().map(|&i| r[i] * z[i]).sum();
                let beta = rz_new / rz;
                rz = rz_new;
                for &i in &nodes {
                    p[i] = z[i] + beta * p[i];
                }
            }
            stats.iterations = stats.iterations.max(it);
            for i in 0..nn {
                phi[i][a] = x[i];
            }
        }
        let mut adj: Vec<Vec<(u32, [f64; 3])>> = vec![Vec::new(); nn];
        for (&(i, j), &k) in &kappa {
            let (i, j) = (i as usize, j as usize);
            let h = [0, 1, 2].map(|a| k * (phi[i][a] - phi[j][a]));
            stats.max_h = stats.max_h.max(dot(&h, &h).sqrt());
            adj[i].push((j as u32, h));
            adj[j].push((i as u32, h.map(|v| -v)));
        }
        for i in 0..nn {
            if sink[i] > 0.0 {
                adj[i].push((u32::MAX, phi[i].map(|v| sink[i] * v)));
            }
        }
        for i in 0..nn {
            if !is_wall(i) {
                continue;
            }
            let mut d = [0.0; 3];
            for (_, h) in &adj[i] {
                for a in 0..3 {
                    d[a] += h[a];
                }
            }
            let e = [0, 1, 2].map(|a| d[a] - rhs[i][a]);
            stats.max_residual = stats.max_residual.max(dot(&e, &e).sqrt());
        }
        let vbar = (0..nn)
            .map(|i| {
                let mut v = geo.nodes[i].volume;
                for &(j, _) in &adj[i] {
                    if j != u32::MAX {
                        v += geo.nodes[j as usize].volume;
                    }
                }
                v
            })
            .collect();
        MassGraph {
            st,
            adj,
            vbar,
            stats,
        }
    }

    /// Group owner of every node (the node itself when it is not a member of another group).
    pub fn group_owner(&self) -> &[u32] {
        &self.owner
    }

    /// Number of collecting nodes that share the wall-model system of a neighbour.
    pub fn grouped_nodes(&self) -> usize {
        self.owner
            .iter()
            .enumerate()
            .filter(|(b, o)| **o as usize != *b)
            .count()
    }

    /// The body force of the next steps (`docs/spec/force.md` 2.1), in the units of the box's
    /// level ([`Force::at_level`]). Each step makes its [`ForceStep`] from it and the force of
    /// the step before ([`Self::force_step`]).
    pub fn set_force(&mut self, now: Force) {
        self.force_now = now;
    }

    /// The force of the last step, which the populations still carry half of (zero at the
    /// start, force.md 2.1): to continue a run from its state.
    pub fn set_force_prev(&mut self, prev: Force) {
        self.force_prev = prev;
    }

    /// The level of the box: the cell width `2^-level` of [`ForceStep`] (default 0).
    pub fn set_force_level(&mut self, level: usize) {
        self.force_level = level;
    }

    /// The force step of the next step: [`Self::set_force`] after the force of the last step.
    pub fn force_step(&self) -> Result<ForceStep, ForceError> {
        ForceStep::new(&self.force_now, &self.force_prev, self.force_level)
    }

    /// The force of the last step ([`Self::set_force_prev`]).
    pub fn force_prev(&self) -> Force {
        self.force_prev
    }

    /// The force of the next steps ([`Self::set_force`]).
    pub fn force(&self) -> Force {
        self.force_now
    }

    /// The centre of node `b`'s cell in level-0 cells, in the frame of the patch origins
    /// (`docs/spec/force.md` 2.4, F-D2; the table's `node_cell`): the position of the body
    /// force, `(cell + 1/2) 2^-l` with the bits of `ForceStep::centre`.
    pub(crate) fn node_centre(&self, b: usize, fs: &ForceStep) -> [f64; 3] {
        let c = self.cell_frame.cell(self.geo.nodes[b].cell);
        [0, 1, 2].map(|a| (c[a] as f64 + 0.5) * fs.cell)
    }

    /// The force of node `b` in the step of `fs` (force.md 2.4).
    fn cell_force(&self, b: usize, fs: &ForceStep) -> CellForce<f64> {
        CellForce::of(fs, self.node_centre(b, fs))
    }

    /// The frame of the patch origins the cells of the box sit in (`docs/spec/force.md` 2.4,
    /// F-D2): the positions of the body force and the table's `node_cell`. The default is
    /// [`kernel_table::CellFrame::IDENTITY`].
    pub fn set_cell_frame(&mut self, frame: kernel_table::CellFrame) {
        self.cell_frame = frame;
    }

    /// See [`Self::set_cell_frame`].
    pub fn cell_frame(&self) -> kernel_table::CellFrame {
        self.cell_frame
    }

    /// Lowered blend in nodes that collect particles (`docs/reports/stability.md` 11, C).
    pub fn set_wall_blend(&mut self, rule: Option<WallBlendRule>) {
        self.blend = rule;
    }

    /// Experiment: every node collides with the smaller of the blend factor of the parameters
    /// and `rule(|u|)`. The compressible collision lowers the blend factor with the Mach
    /// number (`compressible.md` 5.2); with this the isothermal stepper carries the same
    /// finite-difference stress through a boundary layer (`docs/spec/turbulence.md` 8.3).
    pub fn set_sigma_by_speed(&mut self, rule: Option<SpeedBlend>) {
        self.sigma_by_speed = rule;
    }

    /// Mixing-length eddy viscosity (turbulent plate only).
    pub fn set_mixing_length(&mut self, eddy: Option<MixingLength>) {
        self.eddy = eddy;
    }

    /// Sets the Spalart-Allmaras model (`docs/spec/turbulence.md`) and starts `nu~` at its
    /// free-stream value. Needs the wall model and the velocity gradient; it replaces the
    /// mixing-length model, and the subgrid model except with [`SaOuter::BlendWale`].
    pub fn set_spalart_allmaras(&mut self, model: Option<SpalartAllmaras>) {
        let Some(model) = model else {
            self.sa = None;
            return;
        };
        assert!(
            matches!(self.rule, WallRule::WallModel { .. }),
            "the Spalart-Allmaras model needs the wall model"
        );
        assert!(self.use_gradient, "the Spalart-Allmaras model needs the gradient");
        assert!(
            model.outer != SaOuter::BlendWale || self.params.c_wale != 0.0,
            "SaOuter::BlendWale needs c_wale"
        );
        assert!(self.sst.is_none(), "one turbulence model at a time");
        let solved = matches!(model.wall_nodes, SaWallNodes::Solved { .. });
        self.set_model_tables(&model.distance, solved);
        let nn = self.geo.nodes.len();
        self.sa_normal = if model.outer == SaOuter::DdesAligned { self.wall_normals(&*model.distance) } else { Vec::new() };
        self.nu_tilde = vec![model.free_stream * self.params.nu; nn];
        self.sa_fd = vec![0.0; nn];
        self.sa_scratch = vec![(0.0, 0.0); nn];
        self.sa = Some(model);
    }

    /// Direction of the gradient of the wall distance per node for the aligned shielding (spec
    /// 3.2), from the differences the kernels take of the distances they store; `None` in the
    /// nodes at the wall (cut cells, those that collect particles from it and the nodes that
    /// share a cell), which keep the wall distance.
    fn wall_normals(&self, distance: &(dyn Fn([f64; 3]) -> f64 + Send + Sync)) -> Vec<Option<[f64; 3]>> {
        let geo = &self.geo;
        (0..geo.nodes.len())
            .map(|b| {
                let node = &geo.nodes[b];
                if node.cut || self.collects[b] || geo.nodes_of(node.cell).len() > 1 {
                    return None;
                }
                // the differences the kernels take from the distances they store
                let frame = self.cell_frame.cell(node.cell);
                let at = |a: usize, o: i64| {
                    let mut p = node.cell.map(|v| v as f64 + 0.5);
                    p[a] += o as f64;
                    f64::from(distance(p) as f32)
                };
                Some([0, 1, 2].map(|a| {
                    let (lo, hi, w) = crate::sa::patch_difference(frame[a].rem_euclid(4));
                    w * (at(a, hi) - at(a, lo))
                }))
            })
            .collect()
    }

    /// The tables of a transported turbulence model per node: the length of the model, the
    /// class of its step and the nodes of the 5 x 5 x 5 cells around. `solved`: the full cells
    /// that see the wall carry the model's value ([`SaWallNodes::Solved`]); without it every
    /// node that sees the wall holds a given value.
    fn set_model_tables(&mut self, distance: &(dyn Fn([f64; 3]) -> f64 + Send + Sync), solved: bool) {
        let geo = &self.geo;
        let nn = geo.nodes.len();
        // (on the threads: a band around a body has millions of nodes)
        let wall = &self.wall;
        self.sa_dist = (0..nn)
            .into_par_iter()
            .map(|b| {
                // a node of the wall function has the distance of its wall function: its
                // value is given on that function's curve. A node that carries `nu~` has the
                // distance to the nearest wall, the length of the model, also when it sees
                // the wall: the plane of the wall piece beside it lies much nearer than the
                // wall where the surface bends or ends (`docs/spec/turbulence.md` 4.1)
                if wall[b].area > 0.0 && !(solved && geo.nodes[b].volume == 1.0) {
                    wall[b].distance.max(0.0)
                } else {
                    // as the kernels store it (f32, spec 9.1)
                    f64::from(distance(geo.nodes[b].centroid) as f32)
                }
            })
            .collect();
        self.sa_normal = Vec::new();
        // the one full node of a cell
        let full = |cell: [i64; 3]| {
            let r = geo.nodes_of(cell);
            if r.len() == 1 && geo.nodes[r.start].volume == 1.0 {
                r.start as u32
            } else {
                u32::MAX
            }
        };
        self.sa_stencil = vec![[u32::MAX; 125]; nn];
        self.sa_class = vec![SA_GHOST; nn];
        self.sa_band = vec![false; nn];
        for (b, node) in geo.nodes.iter().enumerate() {
            if node.ghost {
                continue;
            }
            let sees = self.wall[b].area > 0.0;
            if sees && !(solved && node.volume == 1.0) {
                self.sa_class[b] = SA_WALL;
                continue;
            }
            self.sa_band[b] = sees;
            let (mut all, mut inner) = (true, true);
            for dz in -2i64..=2 {
                for dy in -2i64..=2 {
                    for dx in -2i64..=2 {
                        let n = full([node.cell[0] + dx, node.cell[1] + dy, node.cell[2] + dz]);
                        self.sa_stencil[b][((dz + 2) * 25 + (dy + 2) * 5 + (dx + 2)) as usize] = n;
                        if n == u32::MAX {
                            all = false;
                            if dx.abs() <= 1 && dy.abs() <= 1 && dz.abs() <= 1 {
                                inner = false;
                            }
                        }
                    }
                }
            }
            self.sa_class[b] = sa_rule(node.volume, all, inner, sees);
        }
    }

    /// The class of node `b` for the step of `nu~` ([`WallSim::set_spalart_allmaras`]) and the
    /// full cells of the 3 x 3 x 3 around it (bit `(dx + 1) + 3 (dy + 1) + 9 (dz + 1)`) when
    /// `full_cell` tells which cells hold one full node: for a box that is a part of a level,
    /// whose cells outside the box are full cells the box does not hold
    /// (`docs/spec/turbulence.md` 9.4). A boundary node and a node of the wall function that
    /// holds a given value have no bits, as the stepper's own stencil.
    pub(crate) fn sa_class_with(&self, b: usize, full_cell: impl Fn([i64; 3]) -> bool) -> (u8, u32) {
        assert!(self.sa.is_some() || self.sst.is_some(), "sa_class_with needs a turbulence model");
        let node = &self.geo.nodes[b];
        if node.ghost {
            return (SA_GHOST, 0);
        }
        // with the k-omega SST model every node that sees a wall holds given values
        let solved = self.sa.as_ref().is_some_and(|m| matches!(m.wall_nodes, SaWallNodes::Solved { .. }));
        let sees = self.wall[b].area > 0.0;
        if sees && !(solved && node.volume == 1.0) {
            return (SA_WALL, 0);
        }
        let (mut all, mut inner, mut bits) = (true, true, 0u32);
        for dz in -2i64..=2 {
            for dy in -2i64..=2 {
                for dx in -2i64..=2 {
                    let near = dx.abs() <= 1 && dy.abs() <= 1 && dz.abs() <= 1;
                    if full_cell([node.cell[0] + dx, node.cell[1] + dy, node.cell[2] + dz]) {
                        if near {
                            bits |= 1 << ((dx + 1) + 3 * (dy + 1) + 9 * (dz + 1));
                        }
                    } else {
                        all = false;
                        inner &= !near;
                    }
                }
            }
        }
        (sa_rule(node.volume, all, inner, sees), bits)
    }

    /// `nu~` of the Spalart-Allmaras model per node (empty without the model).
    pub fn nu_tilde(&self) -> &[f64] {
        &self.nu_tilde
    }

    /// The wall columns of the next steps ([`WallColumns::new`] on this geometry), which take
    /// the place of the wall function where they stand (`docs/spec/wall_column.md`). They need
    /// the Spalart-Allmaras model, or the k-omega SST model with columns that solve it
    /// ([`crate::ColumnOptions::sst`]).
    pub fn set_columns(&mut self, columns: Option<WallColumns>) {
        if let Some(c) = &columns {
            assert!(self.sa.is_some() || self.sst.is_some(), "the wall columns need a turbulence model");
            assert_eq!(c.sst().is_some(), self.sst.is_some(), "the wall columns solve the turbulence model of the cells");
        }
        self.column_stress = Vec::new();
        self.columns = columns;
    }

    pub fn columns(&self) -> Option<&WallColumns> {
        self.columns.as_ref()
    }

    /// Whether the stress of node `b` comes from the velocity gradient alone in the collision:
    /// the columns give it its velocity, and a stress left over from the velocity before would
    /// carry momentum out of the region under them.
    pub(crate) fn under_columns(&self, b: usize) -> bool {
        self.columns.as_ref().is_some_and(|c| self.sa_dist[b] < c.height())
    }

    /// The step of the columns from the values of the nodes (`value`: density, velocity,
    /// temperature); their wall stress is kept for the wall nodes, and the nodes under them get
    /// their `nu~` (or `k` and `omega`: such a node keeps them through the wall values of the
    /// step). The changes of the velocities, for the caller to put into the nodes.
    pub(crate) fn advance_columns(&mut self, value: impl Fn(usize) -> [f64; 5]) -> Vec<(u32, [f64; 3])> {
        let Some(mut c) = self.columns.take() else {
            return Vec::new();
        };
        let sst = self.sst.is_some();
        let v: Vec<[f64; crate::column::CELL_VALUES]> = c
            .cells()
            .iter()
            .map(|q| {
                let (m, b) = (value(q.node as usize), q.node as usize);
                let t = if sst { [self.sst_k[b], self.sst_w[b]] } else { [self.nu_tilde[b], 0.0] };
                [m[0], m[1], m[2], m[3], m[4], t[0], t[1]]
            })
            .collect();
        let mut du = Vec::new();
        self.sst_kept.fill(false);
        if c.step(&v) {
            for (q, d) in c.cells().iter().zip(c.back()) {
                let b = q.node as usize;
                if sst {
                    (self.sst_k[b], self.sst_w[b], self.sst_kept[b]) = (d[3], d[4], true);
                } else {
                    self.nu_tilde[b] = d[3];
                }
                du.push((q.node, [d[0], d[1], d[2]]));
            }
        }
        self.column_stress = vec![None; self.geo.nodes.len()];
        for (b, t, d) in c.stress() {
            self.column_stress[b as usize] = Some((t, d));
        }
        self.columns = Some(c);
        du
    }

    /// The columns of an incompressible step, after its macroscopic values.
    fn step_columns(&mut self) {
        let mac = std::mem::take(&mut self.mac);
        let du = self.advance_columns(|b| [mac[b][0], mac[b][1], mac[b][2], mac[b][3], 1.0]);
        self.mac = mac;
        for (b, d) in du {
            let b = b as usize;
            let m = self.mac[b];
            let (u0, rho) = ([m[1], m[2], m[3]], 1.0 + m[0]);
            let u1 = [0, 1, 2].map(|k| u0[k] + d[k]);
            let (e0, e1) = (equilibrium(&self.lat, rho, &u0), equilibrium(&self.lat, rho, &u1));
            for q in 0..Q {
                self.f[b][q] += e1[q] - e0[q];
            }
            self.mac[b] = [m[0], u1[0], u1[1], u1[2]];
        }
    }

    /// Sets `nu~` of every node from the position of its centroid (after
    /// [`WallSim::set_spalart_allmaras`]). The nodes of the wall function and the boundary
    /// nodes get their own values at the start of the next step.
    pub fn set_nu_tilde(&mut self, value: impl Fn([f64; 3]) -> f64) {
        assert!(self.sa.is_some(), "set_nu_tilde needs the Spalart-Allmaras model");
        for (b, node) in self.geo.nodes.iter().enumerate() {
            self.nu_tilde[b] = value(node.centroid).max(0.0);
        }
    }

    /// Class of every node in the Spalart-Allmaras step: 0 boundary node, 1 node of the wall
    /// function, 2 cubic, 3 quadratic, 4 upwind, 5 quadratic with the wall law of cut cells
    /// (`docs/spec/turbulence.md` 5.1). Empty without the model.
    pub fn sa_node_classes(&self) -> &[u8] {
        &self.sa_class
    }

    /// The length of the model per node: the wall distance of the node's wall function, or
    /// the model's distance at its centroid as the kernels store it (f32). Empty without the
    /// model.
    pub fn sa_distances(&self) -> &[f64] {
        &self.sa_dist
    }

    /// The wall distance at the centre of `cell` as the kernels store it for every cell of a
    /// patch, fluid or not. `None` without the model.
    pub fn sa_cell_distance(&self, cell: [i64; 3]) -> Option<f32> {
        let distance = match (&self.sa, &self.sst) {
            (Some(m), _) => &m.distance,
            (None, Some(m)) => &m.distance,
            (None, None) => return None,
        };
        Some(distance(cell.map(|v| v as f64 + 0.5)) as f32)
    }

    /// Shielding function `f_d` of the last step per node (0 in nodes of the wall function,
    /// and everywhere with the k-omega SST model without a shielding).
    pub fn shielding(&self) -> &[f64] {
        &self.sa_fd
    }

    /// Nodes of the Spalart-Allmaras step by class: wall function, cubic, quadratic, upwind,
    /// quadratic with the wall law of cut cells.
    pub fn sa_classes(&self) -> [usize; 5] {
        let mut n = [0; 5];
        for &c in &self.sa_class {
            if c != SA_GHOST {
                n[usize::from(c) - 1] += 1;
            }
        }
        n
    }

    /// Switches the finite-difference inputs of the collision.
    pub fn set_gradient_enabled(&mut self, on: bool) {
        self.use_gradient = on;
    }

    /// The geometry.
    pub fn geometry(&self) -> &WallGeometry {
        &self.geo
    }

    /// Collision parameters.
    pub fn params(&self) -> &Params<f64> {
        &self.params
    }

    /// Steps taken.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Pre-collision deviations of every node.
    pub fn populations(&self) -> &[[f64; Q]] {
        &self.f
    }

    /// Mutable pre-collision deviations.
    pub fn populations_mut(&mut self) -> &mut [[f64; Q]] {
        &mut self.f
    }

    /// Wall quantities of every node (last step).
    pub fn node_walls(&self) -> &[NodeWall] {
        &self.wall
    }

    /// Mass each node took from its wall in the last step: the reflection's
    /// `sum_p C_p (R_p - f*_p)` plus the mass exchange of `docs/spec/wall.md` 5.2a, `V drho`
    /// (diagnostic).
    pub fn wall_mass_source(&self) -> Vec<f64> {
        let geo = &self.geo;
        (0..geo.nodes.len())
            .map(|b| {
                if geo.nodes[b].ghost || !self.collects[b] {
                    return 0.0;
                }
                let mut m = 0.0;
                for p in 0..Q {
                    let c = geo.collected[b][p];
                    if c > 0.0 {
                        m += c * (self.refl[b][p] - self.post[b][p]);
                    }
                }
                if self.mass_graph.is_some() {
                    m += geo.nodes[b].volume * self.mass_fix[b];
                }
                m
            })
            .collect()
    }

    /// Eddy viscosity used in the last step.
    pub fn eddy_viscosity(&self) -> &[f64] {
        &self.nu_t
    }

    /// Blend used in the last step.
    pub fn sigma_used(&self) -> &[f64] {
        &self.sigma_used
    }

    /// Equilibrium with the given density deviation and velocity at the node centroids.
    pub fn set_equilibrium(&mut self, state: impl Fn([f64; 3]) -> (f64, [f64; 3])) {
        for (b, node) in self.geo.nodes.iter().enumerate() {
            let (drho, u) = state(node.centroid);
            self.f[b] = equilibrium(&self.lat, 1.0 + drho, &u);
        }
    }

    /// Density deviation and collision velocity `u = kick(w)` of every node (pre-collision:
    /// the M of the next step, force.md 2.3).
    pub fn macroscopic(&self) -> Vec<[f64; 4]> {
        // the velocity of the next step's collision, as M stores it (force.md 2.3)
        let fs = self.force_step().unwrap_or(ForceStep::NONE);
        self.f
            .iter()
            .enumerate()
            .map(|(b, f)| {
                let (d, u) = macroscopic(f, &self.cell_force(b, &fs));
                [d, u[0], u[1], u[2]]
            })
            .collect()
    }

    /// Mass deviation `sum V (sum_q f_q)` and momentum of the fluid nodes inside the box,
    /// summed in double-double.
    pub fn totals(&self) -> (Dd, [Dd; 3]) {
        let mut m = Dd::ZERO;
        let mut j = [Dd::ZERO; 3];
        for (b, node) in self.geo.nodes.iter().enumerate() {
            if node.ghost {
                continue;
            }
            for q in 0..Q {
                let v = Dd::from(node.volume) * Dd::from(self.f[b][q]);
                m = m + v;
                for a in 0..3 {
                    match C[q][a] {
                        1 => j[a] = j[a] + v,
                        -1 => j[a] = j[a] - v,
                        _ => {}
                    }
                }
            }
        }
        (m, j)
    }

    /// Sum of the momentum given to the walls in the last step.
    pub fn wall_exchange(&self) -> [f64; 3] {
        let mut t = [0.0; 3];
        for w in &self.wall {
            for a in 0..3 {
                t[a] += w.exchange[a];
            }
        }
        t
    }

    fn neighbor(&self, b: usize, a: usize, side: usize) -> Neighbor<f64> {
        match self.nbr[b][a][side] {
            Nbr::Node(n) => {
                let m = &self.mac[n as usize];
                Neighbor::Fluid {
                    drho: m[0],
                    u: [m[1], m[2], m[3]],
                }
            }
            Nbr::Wall(u) => Neighbor::Solid { u_wall: u },
        }
    }

    /// Velocity and density gradient of node `b` from the stored macroscopic values.
    pub fn gradient(&self, b: usize) -> Gradients<f64> {
        let m = &self.mac[b];
        let center = [m[1], m[2], m[3]];
        let modelled = matches!(self.rule, WallRule::WallModel { .. });
        let mut g = Gradients::zero();
        for a in 0..3 {
            let (minus, plus) = (self.neighbor(b, a, 0), self.neighbor(b, a, 1));
            g.u[a] = match (modelled, &minus, &plus) {
                // a wall-model wall is not a no-slip wall half a cell away: one-sided
                (true, Neighbor::Solid { .. }, Neighbor::Fluid { u: p, .. }) => {
                    [0, 1, 2].map(|k| p[k] - center[k])
                }
                (true, Neighbor::Fluid { u: mm, .. }, Neighbor::Solid { .. }) => {
                    [0, 1, 2].map(|k| center[k] - mm[k])
                }
                (true, Neighbor::Solid { .. }, Neighbor::Solid { .. }) => [0.0; 3],
                _ => gradient_row(&self.lat, &center, &minus, &plus),
            };
            g.rho[a] = density_slope(m[0], &minus, &plus);
        }
        g
    }

    fn ghost_macro(&self, b: usize) -> [f64; 4] {
        let Some(g) = self.ghost[b] else {
            return [0.0; 4];
        };
        let m = self.mac[g.partner as usize];
        match g.face {
            Face::FarField { drho, u } => [drho, u[0], u[1], u[2]],
            Face::Pressure { drho } => [drho, m[1], m[2], m[3]],
            Face::Outflow | Face::Periodic => m,
            Face::Symmetry => {
                let mut m = m;
                m[1 + g.axis] = -m[1 + g.axis];
                m
            }
        }
    }

    fn ghost_post(&self, b: usize) -> [f64; Q] {
        let Some(g) = self.ghost[b] else {
            return [0.0; Q];
        };
        let j = g.partner as usize;
        let pj = &self.post[j];
        let m = self.mac[j];
        let (rho_j, u_j) = (1.0 + m[0], [m[1], m[2], m[3]]);
        let shifted = |rho_b: f64, u_b: [f64; 3]| {
            let eb = equilibrium(&self.lat, rho_b, &u_b);
            let ej = equilibrium(&self.lat, rho_j, &u_j);
            let mut out = [0.0; Q];
            for q in 0..Q {
                out[q] = pj[q] + (eb[q] - ej[q]);
            }
            out
        };
        match g.face {
            Face::FarField { drho, u } => shifted(1.0 + drho, u),
            Face::Pressure { drho } => shifted(1.0 + drho, u_j),
            Face::Outflow | Face::Periodic => *pj,
            Face::Symmetry => {
                let mut out = [0.0; Q];
                for (q, o) in out.iter_mut().enumerate() {
                    let mut c = C[q];
                    c[g.axis] = -c[g.axis];
                    *o = pj[lbm_core::dir_index(c[0], c[1], c[2])];
                }
                out
            }
        }
    }

    /// Wall model of node `b`: friction velocity.
    fn wall_function(&self, b: usize) -> (f64, [f64; 3]) {
        let WallRule::WallModel { law, .. } = self.rule else {
            return (0.0, [0.0; 3]);
        };
        let w = &self.wall[b];
        if w.area <= 0.0 || self.geo.nodes[b].ghost {
            return (0.0, [0.0; 3]);
        }
        let (sn, ys) = w.sample;
        let m = &self.mac[sn as usize];
        let uw = self.geo.nodes[b].u_wall;
        let ur = [m[1] - uw[0], m[2] - uw[1], m[3] - uw[2]];
        let un = dot(&ur, &w.normal);
        let ut = [0, 1, 2].map(|a| ur[a] - un * w.normal[a]);
        let speed = dot(&ut, &ut).sqrt();
        let dir = if speed > 0.0 {
            ut.map(|v| v / speed)
        } else {
            [0.0; 3]
        };
        (law.u_tau(speed, ys, self.params.nu), dir)
    }

    fn collide_node(&self, b: usize) -> ([f64; Q], f64, f64) {
        let grad = self.gradient(b);
        let mut par = self.params;
        let mut nu_t = 0.0;
        if let Some(sa) = &self.sa {
            nu_t = self.sa_eddy(b, &grad, sa).0;
            par.c_wale = 0.0;
            par.nu += nu_t;
        } else if self.sst.is_some() {
            nu_t = self.sst_eddy(b);
            par.c_wale = 0.0;
            par.nu += nu_t;
        } else if let Some(e) = &self.eddy {
            let w = &self.wall[b];
            nu_t = if w.u_tau > 0.0 {
                e.kappa * w.u_tau * w.distance.max(0.0)
            } else {
                let pos = self.geo.nodes[b].centroid;
                let l = (e.kappa * (e.distance)(pos)).min((e.l_max)(pos)).max(0.0);
                let mut s2 = 0.0;
                for i in 0..3 {
                    for k in 0..3 {
                        let s = 0.5 * (grad.u[i][k] + grad.u[k][i]);
                        s2 += 2.0 * s * s;
                    }
                }
                l * l * s2.sqrt()
            };
            par.nu += nu_t;
        } else if par.c_wale != 0.0 && self.use_gradient {
            let wale = lbm_ref::wale(&grad.u, par.c_wale);
            nu_t = wale;
            let w = &self.wall[b];
            if let WallRule::WallModel { law, .. } = self.rule {
                if w.area > 0.0 {
                    let log = |damping: Option<f64>| {
                        let y = w.distance.max(0.0);
                        let d = damping.map_or(1.0, |a| {
                            let e = 1.0 - (-(y * w.u_tau / self.params.nu) / a).exp();
                            e * e
                        });
                        law.kappa * w.u_tau * y * d
                    };
                    let replaced = match self.wall_eddy {
                        WallNodeEddy::Subgrid => None,
                        WallNodeEddy::LogLaw { damping } => Some(log(damping)),
                        WallNodeEddy::Larger { damping } => Some(wale.max(log(damping))),
                        WallNodeEddy::WallLaw => {
                            let yp = w.distance.max(0.0) * w.u_tau / self.params.nu;
                            Some(self.params.nu * law.eddy_ratio(yp))
                        }
                    };
                    if let Some(v) = replaced {
                        nu_t = v;
                        par.c_wale = 0.0;
                        par.nu += v;
                    }
                }
            }
        }
        if let Some(rule) = &self.blend {
            let w = &self.wall[b];
            if w.area > 0.0 || self.geo.collected[b].iter().any(|&c| c > 0.0) {
                let m = &self.mac[b];
                let u = [m[1], m[2], m[3]];
                let un = dot(&u, &w.normal);
                let ut = [0, 1, 2].map(|a| u[a] - un * w.normal[a]);
                par.sigma = rule.sigma(par.sigma, dot(&ut, &ut).sqrt());
            }
        }
        if let Some(rule) = &self.sigma_by_speed {
            let m = &self.mac[b];
            let speed = (m[1] * m[1] + m[2] * m[2] + m[3] * m[3]).sqrt();
            par.sigma = par.sigma.min(rule(speed));
        }
        if self.under_columns(b) {
            par.sigma = 0.0;
        }
        let g = self.use_gradient.then_some(&grad);
        let out = collide(&self.lat, &self.f[b], g, &self.cell_force(b, &self.step_force), &par).f;
        (out, nu_t, par.sigma)
    }

    /// Eddy viscosity of node `b` with the Spalart-Allmaras model, and its shielding function
    /// (`docs/spec/turbulence.md` 3, 4): the wall law's own eddy viscosity in the nodes of the
    /// wall function, `nu~ f_v1` in the others, blended with WALE for [`SaOuter::BlendWale`].
    fn sa_eddy(&self, b: usize, grad: &Gradients<f64>, sa: &SpalartAllmaras) -> (f64, f64) {
        let nu = self.params.nu;
        if self.sa_keeps_wall_law(b, sa) {
            let WallRule::WallModel { law, .. } = self.rule else {
                return (0.0, 0.0);
            };
            let w = &self.wall[b];
            let yp = w.distance.max(0.0) * w.u_tau / nu;
            return (nu * law.eddy_ratio(yp), 0.0);
        }
        self.sa_model_eddy(b, grad, sa, nu, self.params.c_wale)
    }

    /// True for the nodes whose collision keeps the eddy viscosity of the wall law with the
    /// model: the nodes that see the wall (`wall.md` 5.3), but for the full cells with
    /// `model_eddy`.
    pub(crate) fn sa_keeps_wall_law(&self, b: usize, sa: &SpalartAllmaras) -> bool {
        let band_model = sa.wall_nodes == SaWallNodes::Solved { model_eddy: true };
        self.sa_class[b] == SA_WALL || (self.sa_band[b] && !band_model)
    }

    /// The model's eddy viscosity `nu~ f_v1` of node `b` (blended with WALE of `c_wale` for
    /// [`SaOuter::BlendWale`]) and its shielding function, with the molecular viscosity `nu`
    /// of the node.
    pub(crate) fn sa_model_eddy(
        &self,
        b: usize,
        grad: &Gradients<f64>,
        sa: &SpalartAllmaras,
        nu: f64,
        c_wale: f64,
    ) -> (f64, f64) {
        let nut = crate::sa::eddy_viscosity(self.nu_tilde[b], nu);
        if self.sa_band[b] {
            return (nut, 0.0);
        }
        let mut gg = 0.0;
        for a in 0..3 {
            for k in 0..3 {
                gg += grad.u[a][k] * grad.u[a][k];
            }
        }
        let fd = if sa.outer == SaOuter::DdesAligned {
            let Some(normal) = self.sa_normal[b] else {
                return (nut, 0.0);
            };
            let m = &self.mac[b];
            let beta = crate::sa::flow_alignment([m[1], m[2], m[3]], normal);
            let strength = crate::sa::C_SHIELD_ALIGNED * beta;
            crate::sa::shield(nut, nu, gg.sqrt(), self.sa_dist[b], strength)
        } else {
            crate::sa::f_d(nut, nu, gg.sqrt(), self.sa_dist[b])
        };
        match sa.outer {
            SaOuter::Rans | SaOuter::Ddes | SaOuter::DdesAligned => (nut, fd),
            SaOuter::BlendWale => (
                (1.0 - fd) * nut + fd * lbm_ref::wale(&grad.u, c_wale),
                fd,
            ),
        }
    }

    /// `nu~` of node `b` after the step and its shielding function
    /// (`docs/spec/turbulence.md` 5): the value at the departure point, the model's diffusion
    /// over the six neighbours, production and destruction. Nodes of the wall function and
    /// boundary nodes keep their value ([`WallSim::sa_boundary`] sets it).
    fn sa_node(&self, b: usize) -> (f64, f64) {
        if self.sa.is_none() {
            return (0.0, 0.0);
        }
        let nu = self.params.nu;
        let mut local = [nu, 0.0, 0.0];
        if self.sa_band[b] {
            // the velocity of a node that sees the wall does not have the slope of the layer:
            // the slope of the wall law at the node, u_tau^2 / (nu + nu_t(y+))
            let WallRule::WallModel { law, .. } = self.rule else {
                unreachable!("the Spalart-Allmaras model needs the wall model")
            };
            let (w, d) = (&self.wall[b], self.sa_dist[b]);
            local[1] = w.u_tau * w.u_tau / (nu * (1.0 + law.eddy_ratio(d * w.u_tau / nu)));
            local[2] = crate::sa::KAPPA * w.u_tau;
        }
        self.sa_node_with(b, local)
    }

    /// [`WallSim::sa_node`] with `local = [nu, slope, k]` of the node: its molecular
    /// viscosity and, for a node that sees the wall, the velocity slope of its wall law at
    /// the node and the slope `k` of `nu~` at the wall (spec 4.1; 8 for the compressible
    /// wall law).
    fn sa_node_with(&self, b: usize, local: [f64; 3]) -> (f64, f64) {
        let Some(sa) = &self.sa else {
            return (0.0, 0.0);
        };
        let x = self.nu_tilde[b];
        let class = self.sa_class[b];
        if class == SA_GHOST || class == SA_WALL {
            return (x, 0.0);
        }
        let [nu, slope, k] = local;
        let grad = self.gradient(b);
        let g = &grad.u;
        let fd = if self.sa_keeps_wall_law(b, sa) {
            0.0
        } else {
            self.sa_model_eddy(b, &grad, sa, nu, self.params.c_wale).1
        };
        let d = self.sa_dist[b];
        let length = match sa.outer {
            SaOuter::Ddes | SaOuter::DdesAligned => crate::sa::ddes_length(d, fd, x / nu, 1.0),
            SaOuter::Rans | SaOuter::BlendWale => d,
        };
        let w = &self.wall[b];
        let omega = if self.sa_band[b] {
            slope
        } else {
            // vorticity magnitude sqrt(2 W_ij W_ij)
            let (w01, w02, w12) = (g[0][1] - g[1][0], g[0][2] - g[2][0], g[1][2] - g[2][1]);
            (w01 * w01 + w02 * w02 + w12 * w12).sqrt()
        };
        // departure point (compressible.md 6.2)
        let m = &self.mac[b];
        let u = [m[1], m[2], m[3]];
        let dep = [0, 1, 2].map(|k| -u[k] + 0.5 * (u[0] * g[0][k] + u[1] * g[1][k] + u[2] * g[2][k]));
        let st = &self.sa_stencil[b];
        let at = |dx: i32, dy: i32, dz: i32| {
            let n = st[((dz + 2) * 25 + (dy + 2) * 5 + (dx + 2)) as usize];
            if n == u32::MAX {
                // not a full cell (class SA_NEAR only): the node's curve towards its wall,
                // kappa u_tau y + c y^2 through the node's own value
                let y = d + w.normal[0] * f64::from(dx)
                    + w.normal[1] * f64::from(dy)
                    + w.normal[2] * f64::from(dz);
                crate::sa::wall_curve(k, y, d, x)
            } else {
                self.nu_tilde[n as usize]
            }
        };
        // the 2 x 2 x 2 nodes around the departure point bound the interpolated value
        let bound = |v: f64, i0: [i32; 3]| {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for kz in 0..2 {
                for ky in 0..2 {
                    for kx in 0..2 {
                        let a = at(i0[0] + kx, i0[1] + ky, i0[2] + kz);
                        // comparisons, not min and max: the same zero on every machine
                        if a < lo {
                            lo = a;
                        }
                        if a > hi {
                            hi = a;
                        }
                    }
                }
            }
            let mut v = v;
            if lo <= hi {
                if v < lo {
                    v = lo;
                }
                if v > hi {
                    v = hi;
                }
            }
            v
        };
        let (advected, nb, far) = match class {
            SA_CUBIC => {
                let (fx, wx) = crate::sa::cubic_weights(dep[0]);
                let (fy, wy) = crate::sa::cubic_weights(dep[1]);
                let (fz, wz) = crate::sa::cubic_weights(dep[2]);
                let mut acc = 0.0;
                for kz in 0..4 {
                    for ky in 0..4 {
                        let wyz = wy[ky] * wz[kz];
                        for kx in 0..4 {
                            let v = at(fx + kx as i32, fy + ky as i32, fz + kz as i32);
                            acc += wx[kx] * wyz * (v - x);
                        }
                    }
                }
                (
                    bound(x + acc, [fx + 1, fy + 1, fz + 1]),
                    [at(-1, 0, 0), at(1, 0, 0), at(0, -1, 0), at(0, 1, 0), at(0, 0, -1), at(0, 0, 1)],
                    Some([at(-2, 0, 0), at(2, 0, 0), at(0, -2, 0), at(0, 2, 0), at(0, 0, -2), at(0, 0, 2)]),
                )
            }
            SA_QUADRATIC | SA_NEAR => {
                let w = dep.map(crate::sa::quadratic_weights);
                let mut acc = 0.0;
                for kz in 0..3 {
                    for ky in 0..3 {
                        let wyz = w[1][ky] * w[2][kz];
                        for kx in 0..3 {
                            let v = at(kx as i32 - 1, ky as i32 - 1, kz as i32 - 1);
                            acc += w[0][kx] * wyz * (v - x);
                        }
                    }
                }
                let i0 = dep.map(|v| (v.floor() as i32).clamp(-1, 0));
                (
                    bound(x + acc, i0),
                    [at(-1, 0, 0), at(1, 0, 0), at(0, -1, 0), at(0, 1, 0), at(0, 0, -1), at(0, 0, 1)],
                    None,
                )
            }
            _ => {
                // six neighbours of the node graph; a wall face passes nothing
                let val = |a: usize, side: usize| match self.nbr[b][a][side] {
                    Nbr::Node(n) => self.nu_tilde[n as usize],
                    Nbr::Wall(_) => x,
                };
                let mut v = x;
                for a in 0..3 {
                    let up = val(a, if u[a] > 0.0 { 0 } else { 1 });
                    v -= u[a].abs() * (x - up);
                }
                (
                    v,
                    [val(0, 0), val(0, 1), val(1, 0), val(1, 1), val(2, 0), val(2, 1)],
                    None,
                )
            }
        };
        (crate::sa::step(nu, x, advected, &nb, far.as_ref(), omega, length), fd)
    }

    /// Values of `nu~` that are given, before the step: `kappa u_tau y` in the nodes of the
    /// wall function (`docs/spec/turbulence.md` 4), the free-stream value in the boundary
    /// nodes of a far-field face, the inner node's value in the other boundary nodes.
    fn sa_boundary(&mut self) {
        self.sa_boundary_with(None);
    }

    /// The step of `nu~` in every node, from the values of the collision of this step.
    /// `local[b] = [nu, slope, k]` as in [`WallSim::sa_node_with`] (`None`: those of the
    /// isothermal model).
    pub(crate) fn sa_step_with(&mut self, local: Option<&[[f64; 3]]>) {
        if self.sa.is_none() {
            return;
        }
        let mut next = std::mem::take(&mut self.sa_scratch);
        for_each_node(&mut next, |b, o| {
            *o = match local {
                Some(l) => self.sa_node_with(b, l[b]),
                None => self.sa_node(b),
            }
        });
        for (b, (v, fd)) in next.iter().enumerate() {
            self.nu_tilde[b] = *v;
            self.sa_fd[b] = *fd;
        }
        self.sa_scratch = next;
    }

    /// The Spalart-Allmaras model, when it is on.
    pub fn spalart_allmaras(&self) -> Option<&SpalartAllmaras> {
        self.sa.as_ref()
    }

    /// True for the nodes that carry `nu~` with the velocity slope of their wall law
    /// (`docs/spec/turbulence.md` 4.1 (1)); empty without the model.
    pub fn sa_band(&self) -> &[bool] {
        &self.sa_band
    }

    /// [`WallSim::sa_boundary`]; `local[b] = [nu, slope, k]` as in [`WallSim::sa_node_with`]
    /// gives the slope `k` of `nu~` at the wall of every node with a wall function (`None`:
    /// `kappa u_tau`).
    pub(crate) fn sa_boundary_with(&mut self, local: Option<&[[f64; 3]]>) {
        let Some(sa) = &self.sa else {
            return;
        };
        let far = sa.free_stream * self.params.nu;
        let solved = matches!(sa.wall_nodes, SaWallNodes::Solved { .. });
        for b in 0..self.nu_tilde.len() {
            if self.sa_class[b] != SA_WALL {
                continue;
            }
            let w = &self.wall[b];
            let k = match local {
                Some(l) => l[b][2],
                None => crate::sa::KAPPA * w.u_tau,
            };
            let d = self.sa_dist[b];
            let (sn, ds) = (w.sample.0 as usize, w.sample.1);
            self.nu_tilde[b] = if solved && sn != b && self.sa_band[sn] {
                // a cut cell: the curve of the sampling node of its wall function
                crate::sa::floor0(crate::sa::wall_curve(k, d, ds, self.nu_tilde[sn]))
            } else {
                k * d
            };
        }
        for b in 0..self.nu_tilde.len() {
            if self.sa_class[b] == SA_GHOST
                && let Some(g) = self.ghost[b]
            {
                self.nu_tilde[b] = match g.face {
                    Face::FarField { .. } => far,
                    _ => self.nu_tilde[g.partner as usize],
                };
            }
        }
    }

    /// The wall-model equations of node `b` in the tangent basis of its group:
    /// `6 rho t_k . M' V = t_k . (2 Ptilde - Phi)`, returned as `(a11, a12, a22)`, the right
    /// side and `Phi`.
    fn wm_system(&self, b: usize) -> ([f64; 3], [f64; 2], [f64; 3]) {
        let lat = &self.lat;
        let cvol = &self.geo.collected[b];
        let post = &self.post[b];
        let drho = self.mac[b][0];
        let rho = 1.0 + drho;
        let w = &self.wall[b];
        let uw = self.geo.nodes[b].u_wall;
        let mut wsum = 0.0;
        let mut s = [0.0; 3];
        let mut mm = [[0.0; 3]; 3];
        let mut pt = [0.0; 3];
        for p in 0..Q {
            let cp = cvol[p];
            if cp <= 0.0 {
                continue;
            }
            let c = cq(p);
            let wp = lat.w[p];
            wsum += cp * wp;
            for i in 0..3 {
                s[i] += cp * wp * c[i];
                pt[i] += cp * (post[p] - drho * wp) * c[i];
                for k in 0..3 {
                    mm[i][k] += cp * wp * c[i] * c[k];
                }
            }
        }
        let tau = rho * w.u_tau * w.u_tau;
        let phi = w.t_dir.map(|v| tau * w.area.max(0.0) * v);
        if wsum <= 0.0 {
            return ([0.0; 3], [0.0; 2], phi);
        }
        let (t1, t2) = self.basis[b];
        let mp = |x: &[f64; 3], y: &[f64; 3]| {
            let mut v = 0.0;
            for i in 0..3 {
                for k in 0..3 {
                    v += x[i] * (mm[i][k] - s[i] * s[k] / wsum) * y[k];
                }
            }
            6.0 * rho * v
        };
        // collected momentum relative to the state moving with the wall (at that state the
        // bounce-back with u_w is a fixed point)
        let pr =
            [0, 1, 2].map(|i| pt[i] - 3.0 * rho * (0..3).map(|k| mm[i][k] * uw[k]).sum::<f64>());
        let rhs = [
            2.0 * dot(&pr, &t1) - dot(&phi, &t1),
            2.0 * dot(&pr, &t2) - dot(&phi, &t2),
        ];
        ([mp(&t1, &t1), mp(&t1, &t2), mp(&t2, &t2)], rhs, phi)
    }

    /// Wall-model data of node `b` for the variant path.
    fn wm3(&self, b: usize) -> Wm3 {
        let lat = &self.lat;
        let cvol = &self.geo.collected[b];
        let m = self.mac[b];
        let drho = m[0];
        let rho = 1.0 + drho;
        let post = &self.post[b];
        let w = &self.wall[b];
        let uw = self.geo.nodes[b].u_wall;
        let mut wsum = 0.0;
        let mut s = [0.0; 3];
        let mut mm = [[0.0; 3]; 3];
        let mut pt = [0.0; 3];
        for p in 0..Q {
            let cp = cvol[p];
            if cp <= 0.0 {
                continue;
            }
            let c = cq(p);
            let wp = lat.w[p];
            wsum += cp * wp;
            for i in 0..3 {
                s[i] += cp * wp * c[i];
                pt[i] += cp * (post[p] - drho * wp) * c[i];
                for k in 0..3 {
                    mm[i][k] += cp * wp * c[i] * c[k];
                }
            }
        }
        if self.variant.even_eq && wsum > 0.0 {
            let feq = equilibrium(lat, rho, &[m[1], m[2], m[3]]);
            for p in 0..Q {
                let cp = cvol[p];
                if cp <= 0.0 {
                    continue;
                }
                let e = 0.5 * (feq[p] + feq[OPP[p]]) - drho * lat.w[p];
                let c = cq(p);
                for i in 0..3 {
                    pt[i] -= cp * e * c[i];
                }
            }
        }
        let tau = rho * w.u_tau * w.u_tau;
        let phi = w.t_dir.map(|v| tau * w.area.max(0.0) * v);
        let mut out = Wm3 {
            phi,
            ..Wm3::default()
        };
        if wsum <= 0.0 {
            return out;
        }
        let mut m6 = [[0.0; 3]; 3];
        for i in 0..3 {
            for k in 0..3 {
                let ss = if self.variant.full_m {
                    0.0
                } else {
                    s[i] * s[k] / wsum
                };
                m6[i][k] = 6.0 * rho * (mm[i][k] - ss);
            }
        }
        let mv = |v: &[f64; 3]| [0, 1, 2].map(|i| (0..3).map(|k| m6[i][k] * v[k]).sum::<f64>());
        let (t1, t2) = self.basis[b];
        let n = w.normal;
        let tb = [t1, t2, n];
        for i in 0..3 {
            let mi = mv(&tb[i]);
            for j in 0..3 {
                out.a[i][j] = dot(&tb[j], &mi);
            }
        }
        if self.variant.phi_capacity {
            // z = P(n)^-1 t^; the stress part of U is -(u_tau^2 / 6) z, and the stress the
            // node gives, rho u_tau^2 M_tt z = (u_tau^2 / 6) a z
            let ci = self.cap_inv[b];
            let (s1, s2) = (dot(&w.t_dir, &t1), dot(&w.t_dir, &t2));
            let z1 = ci[0] * s1 + ci[1] * s2;
            let z2 = ci[1] * s1 + ci[2] * s2;
            let k = w.u_tau * w.u_tau / 6.0;
            out.uphi = [-(k * z1), -(k * z2)];
            let f1 = out.a[0][0] * z1 + out.a[0][1] * z2;
            let f2 = out.a[0][1] * z1 + out.a[1][1] * z2;
            out.phi = [0, 1, 2].map(|a| k * (f1 * t1[a] + f2 * t2[a]));
        }
        out.p2 = [0, 1, 2]
            .map(|i| 2.0 * (pt[i] - 3.0 * rho * (0..3).map(|k| mm[i][k] * uw[k]).sum::<f64>()));
        if self.owner[b] as usize != b {
            let ur = [m[1] - uw[0], m[2] - uw[1], m[3] - uw[2]];
            let (v1, v2) = (dot(&ur, &t1), dot(&ur, &t2));
            let mut v = [0, 1, 2].map(|a| v1 * t1[a] + v2 * t2[a]);
            if self.variant.normal_fixed
                && out.a[2][2] > self.variant.normal_min.max(1e-9) * (out.a[0][0] + out.a[1][1])
            {
                let beta = -dot(&n, &mv(&v)) / out.a[2][2];
                for a in 0..3 {
                    v[a] += beta * n[a];
                }
            }
            let mvv = mv(&v);
            out.v = v;
            out.x = [0, 1, 2].map(|a| out.p2[a] - mvv[a]);
        }
        out
    }

    /// Reflection of the wall model with reflection velocity `uref`, and the momentum given
    /// to the wall. `lambda_g`: the mass-neutral term shared by all nodes, if any.
    fn reflect_uref(
        &self,
        b: usize,
        uref: [f64; 3],
        lambda_g: Option<f64>,
    ) -> ([f64; Q], [f64; 3]) {
        let cvol = &self.geo.collected[b];
        let post = &self.post[b];
        let rho = 1.0 + self.mac[b][0];
        let lat = &self.lat;
        let mut r = [0.0; Q];
        let wsum: f64 = (0..Q).map(|p| cvol[p] * lat.w[p]).sum();
        let lambda = if let Some(l) = lambda_g {
            l
        } else if wsum > 0.0 && !self.variant.no_lambda {
            (0..Q)
                .filter(|&p| cvol[p] > 0.0)
                .map(|p| cvol[p] * lat.w[p] * dot(&cq(p), &uref))
                .sum::<f64>()
                / wsum
        } else {
            0.0
        };
        for p in 0..Q {
            if cvol[p] > 0.0 {
                r[p] = post[p] - 6.0 * lat.w[p] * rho * (dot(&cq(p), &uref) - lambda);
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
        (r, ex)
    }

    /// Step 5 of the variant path: groups, reflection and exchange of every node.
    fn reflect_variant(&self) -> (Vec<([f64; Q], [f64; 3], [f64; 3])>, Vec<f64>) {
        let nn = self.geo.nodes.len();
        let mut sys = vec![Wm3::default(); nn];
        for_each_node(&mut sys, |b, r| {
            if !self.geo.nodes[b].ghost && self.collects[b] {
                *r = self.wm3(b);
            }
        });
        let mut groups: Vec<Option<[f64; 3]>> = vec![None; nn];
        for_each_node(&mut groups, |o, g| {
            let members = &self.members[o];
            if members.is_empty() || self.owner[o] as usize != o {
                return;
            }
            let so = &sys[o];
            let (t1, t2) = self.basis[o];
            let mut extra = [0.0; 3];
            if !self.variant.phi_capacity {
                for a in 0..3 {
                    extra[a] = so.phi[a];
                }
            }
            for &m in members {
                if m as usize != o {
                    let sm = &sys[m as usize];
                    for a in 0..3 {
                        extra[a] += sm.phi[a];
                        if self.variant.group_exact {
                            extra[a] -= sm.x[a];
                        }
                    }
                }
            }
            let r = [
                dot(&so.p2, &t1) - dot(&extra, &t1),
                dot(&so.p2, &t2) - dot(&extra, &t2),
                0.0,
            ];
            let a = so.a;
            let tr = a[0][0].abs() + a[1][1].abs();
            if self.variant.normal_fixed && a[2][2] > self.variant.normal_min.max(1e-9) * tr {
                // 3 x 3 by Cramer's rule
                let det3 = |m: &[[f64; 3]; 3]| {
                    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
                };
                let d = det3(&a);
                if d.abs() > 1e-12 * tr * tr * tr {
                    let mut v = [0.0; 3];
                    for k in 0..3 {
                        let mut ak = a;
                        for i in 0..3 {
                            ak[i][k] = r[i];
                        }
                        v[k] = det3(&ak) / d;
                    }
                    *g = Some(v);
                    return;
                }
            }
            let det = a[0][0] * a[1][1] - a[0][1] * a[0][1];
            if det > 1e-12 * tr * tr {
                *g = Some([
                    (a[1][1] * r[0] - a[0][1] * r[1]) / det,
                    (a[0][0] * r[1] - a[0][1] * r[0]) / det,
                    0.0,
                ]);
            }
        });
        let mut urefs = vec![[0.0; 3]; nn];
        for_each_node(&mut urefs, |b, out| {
            if self.geo.nodes[b].ghost || !self.collects[b] {
                return;
            }
            let uw = self.geo.nodes[b].u_wall;
            let o = self.owner[b] as usize;
            let (t1, t2) = self.basis[b];
            if self.variant.phi_capacity {
                let up = sys[b].uphi;
                *out = match groups[o] {
                    Some(v) if o == b => {
                        let n = self.wall[b].normal;
                        [0, 1, 2].map(|a| {
                            uw[a] + (v[0] + up[0]) * t1[a] + (v[1] + up[1]) * t2[a] + v[2] * n[a]
                        })
                    }
                    Some(_) => [0, 1, 2].map(|a| uw[a] + sys[b].v[a]),
                    None => [0, 1, 2].map(|a| uw[a] + up[0] * t1[a] + up[1] * t2[a]),
                };
                return;
            }
            *out = match groups[o] {
                Some(v) if o == b => {
                    let n = self.wall[b].normal;
                    [0, 1, 2].map(|a| uw[a] + v[0] * t1[a] + v[1] * t2[a] + v[2] * n[a])
                }
                Some(_) => [0, 1, 2].map(|a| uw[a] + sys[b].v[a]),
                None => uw,
            };
        });
        // one mass-neutral term for all walls: summed in node order (independent of threads)
        let lambda_g = if self.variant.lambda_global {
            let (mut num, mut den) = (0.0, 0.0);
            for b in 0..nn {
                if self.geo.nodes[b].ghost || !self.collects[b] {
                    continue;
                }
                let rho = 1.0 + self.mac[b][0];
                let cvol = &self.geo.collected[b];
                for p in 0..Q {
                    if cvol[p] > 0.0 {
                        let cw = cvol[p] * self.lat.w[p];
                        num += rho * cw * dot(&cq(p), &urefs[b]);
                        den += rho * cw;
                    }
                }
            }
            Some(if den > 0.0 { num / den } else { 0.0 })
        } else {
            None
        };
        let mut res = vec![([0.0; Q], [0.0; 3], [0.0; 3]); nn];
        for_each_node(&mut res, |b, out| {
            if self.geo.nodes[b].ghost || !self.collects[b] {
                return;
            }
            let (r, ex) = self.reflect_uref(b, urefs[b], lambda_g);
            *out = (r, ex, sys[b].phi);
        });
        // flux_mass: the tangential-s exchange as pair fluxes; the node gets the difference
        let mut dm = vec![0.0; nn];
        if let Some(g) = &self.mass_graph {
            let x: Vec<[f64; 3]> = (0..nn)
                .map(|b| {
                    let rho = 1.0 + self.mac[b][0];
                    if self.variant.x_seen && !self.geo.nodes[b].ghost && self.collects[b] {
                        let uw = self.geo.nodes[b].u_wall;
                        let n = self.wall[b].normal;
                        let m = self.mac[b];
                        let ur = [m[1] - uw[0], m[2] - uw[1], m[3] - uw[2]];
                        let un = dot(&ur, &n);
                        let ut = [0, 1, 2].map(|a| uw[a] + ur[a] - un * n[a]);
                        let gs = g.st[b];
                        let gg = dot(&gs, &gs);
                        // the plane-wall prediction: sliding flow plus the stress part
                        let (t1, t2) = self.basis[b];
                        let up = sys[b].uphi;
                        let ut = [0, 1, 2].map(|a| ut[a] + up[0] * t1[a] + up[1] * t2[a]);
                        let d = [0, 1, 2].map(|a| urefs[b][a] - ut[a]);
                        let k = if gg > 0.0 { dot(&gs, &d) / gg } else { 0.0 };
                        [0, 1, 2].map(|a| rho * (ut[a] + k * gs[a]))
                    } else {
                        urefs[b].map(|v| rho * v)
                    }
                })
                .collect();
            for_each_node(&mut dm, |i, out| {
                if self.geo.nodes[i].ghost || !self.collects[i] {
                    return;
                }
                let xi = x[i];
                let mut acc = dot(&g.st[i], &xi);
                for &(j, h) in &g.adj[i] {
                    let xe = if j == u32::MAX {
                        xi
                    } else {
                        let xj = x[j as usize];
                        [0, 1, 2].map(|a| 0.5 * (xi[a] + xj[a]))
                    };
                    acc -= dot(&h, &xe);
                }
                *out = 6.0 * acc;
            });
            // spread over the node and its neighbours by volume: density increment
            let mut dr = vec![0.0; nn];
            for_each_node(&mut dr, |k, out| {
                if self.geo.nodes[k].ghost || !self.collects[k] {
                    return;
                }
                let mut acc = dm[k] / g.vbar[k];
                for &(j, _) in &g.adj[k] {
                    if j != u32::MAX {
                        acc += dm[j as usize] / g.vbar[j as usize];
                    }
                }
                *out = acc;
            });
            dm = dr;
        }
        (res, dm)
    }

    /// Reflection of surfel `s`: the reflected value of every direction it gathers, the
    /// momentum it gives to the wall and the wall-model stress `Phi`.
    fn surfel_reflection(&self, s: usize) -> ([f64; Q], [f64; 3], [f64; 3]) {
        let lat = &self.lat;
        let geo = &self.geo;
        let sf = &geo.surfels[s];
        let entries = geo.surfel_entries(s);
        let mut r = [0.0; Q];
        if entries.is_empty() {
            return (r, [0.0; 3], [0.0; 3]);
        }
        // gathered volumes and values, and the gathered density and velocity
        let mut wv = [0.0; Q];
        let mut gv = [0.0; Q];
        let (mut kw, mut rho, mut u) = (0.0, 0.0, [0.0; 3]);
        for e in entries {
            let (p, b) = (e.p as usize, e.node as usize);
            wv[p] += e.volume;
            gv[p] += e.volume * self.post[b][p];
            let k = e.volume * lat.w[p];
            let m = &self.mac[b];
            kw += k;
            rho += k * (1.0 + m[0]);
            for a in 0..3 {
                u[a] += k * m[a + 1];
            }
        }
        rho /= kw;
        u = u.map(|v| v / kw);
        let owner = sf.node as usize;
        let uw = geo.nodes[owner].u_wall;
        let n = sf.normal;
        // even part of the equilibrium at the gathered velocity, normal part relative to the
        // wall taken out
        let un = dot(&[u[0] - uw[0], u[1] - uw[1], u[2] - uw[2]], &n);
        let ue = [0, 1, 2].map(|a| u[a] - un * n[a]);
        let feq = equilibrium(lat, rho, &ue);
        let mut mm = [[0.0; 3]; 3];
        let mut st = [0.0; 3];
        let mut pt = [0.0; 3];
        for p in 0..Q {
            if wv[p] <= 0.0 {
                continue;
            }
            let c = cq(p);
            let e = 0.5 * (feq[p] + feq[OPP[p]]);
            for i in 0..3 {
                st[i] += wv[p] * lat.w[p] * c[i];
                pt[i] += (gv[p] - wv[p] * e) * c[i];
                for k in 0..3 {
                    mm[i][k] += wv[p] * lat.w[p] * c[i] * c[k];
                }
            }
        }
        let w = &self.wall[owner];
        let phi = w.t_dir.map(|v| rho * w.u_tau * w.u_tau * sf.area * v);
        // frame normal to s~ (no mass exchange at a wall at rest)
        let ls = dot(&st, &st).sqrt();
        let nf = if ls > 1e-14 { st.map(|v| -v / ls) } else { n };
        let mut t1 = [0, 1, 2].map(|a| w.t_dir[a] - dot(&w.t_dir, &nf) * nf[a]);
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
        let mut ex = [0.0; 3];
        for p in 0..Q {
            if wv[p] <= 0.0 {
                continue;
            }
            let c = cq(p);
            let g = gv[p] / wv[p];
            r[p] = g - 6.0 * lat.w[p] * rho * dot(&c, &uref);
            let v = wv[p] * (2.0 * lat.w[p] + g + r[p]);
            for a in 0..3 {
                ex[a] += v * c[a];
            }
        }
        (r, ex, phi)
    }

    /// Step 5 with the wall elements: the reflected values of every node, the momentum its
    /// collected populations give to the wall, and the stress of each wall-bearing node (that
    /// of its surfel).
    fn reflect_surfel(&self) -> Vec<([f64; Q], [f64; 3], [f64; 3])> {
        let geo = &self.geo;
        let nn = geo.nodes.len();
        let ns = geo.surfels.len();
        let mut sr = vec![([0.0; Q], [0.0; 3], [0.0; 3]); ns];
        for_each_node(&mut sr, |s, out| *out = self.surfel_reflection(s));
        let mut res = vec![([0.0; Q], [0.0; 3], [0.0; 3]); nn];
        for_each_node(&mut res, |b, out| {
            let node = &geo.nodes[b];
            if node.ghost || !self.collects[b] {
                return;
            }
            let mut acc = [0.0; Q];
            let mut wsum = [0.0; Q];
            for e in geo.node_surfel_entries(b) {
                let p = e.p as usize;
                acc[p] += e.volume * sr[e.surfel as usize].0[p];
                wsum[p] += e.volume;
            }
            let rho = 1.0 + self.mac[b][0];
            for p in 0..Q {
                let cp = geo.collected[b][p];
                if cp <= 0.0 {
                    continue;
                }
                out.0[p] = if wsum[p] > 0.0 {
                    acc[p] / cp
                } else {
                    // no surfel in the box: bounce-back with the wall velocity
                    bounce(&self.lat, self.post[b][p], p, rho, &self.refl_uw[b][p])
                };
            }
            // momentum the node's own collected populations give to the wall
            let post = &self.post[b];
            for p in 0..Q {
                let cp = geo.collected[b][p];
                if cp > 0.0 {
                    let v = cp * (2.0 * self.lat.w[p] + post[p] + out.0[p]);
                    for a in 0..3 {
                        out.1[a] += v * f64::from(C[p][a]);
                    }
                }
            }
            let s = geo.surfel_of[b];
            if s != u32::MAX {
                out.2 = sr[s as usize].2;
            }
        });
        res
    }

    /// Reflected values of node `b` for every direction it collects, and the momentum given
    /// to the wall.
    fn reflect(&self, b: usize, group: Option<[f64; 2]>) -> ([f64; Q], [f64; 3], [f64; 3]) {
        let geo = &self.geo;
        let cvol = &geo.collected[b];
        let post = &self.post[b];
        let rho = 1.0 + self.mac[b][0];
        let node = &geo.nodes[b];
        let mut r = [0.0; Q];
        let lat = &self.lat;
        let mut friction = [0.0; 3];
        match self.rule {
            WallRule::BounceBack => {
                if !node.cut {
                    for p in 0..Q {
                        if cvol[p] > 0.0 {
                            r[p] = bounce(lat, post[p], p, rho, &self.refl_uw[b][p]);
                        }
                    }
                } else {
                    // mass-neutral moving-wall term
                    let (mut num, mut den) = (0.0, 0.0);
                    for p in 0..Q {
                        if cvol[p] > 0.0 {
                            num += cvol[p] * lat.w[p] * dot(&cq(p), &self.refl_uw[b][p]);
                            den += cvol[p] * lat.w[p];
                        }
                    }
                    let lambda = if den > 0.0 && !self.variant.no_lambda {
                        num / den
                    } else {
                        0.0
                    };
                    for p in 0..Q {
                        if cvol[p] > 0.0 {
                            let cu = dot(&cq(p), &self.refl_uw[b][p]) - lambda;
                            r[p] = post[p] - 6.0 * lat.w[p] * rho * cu;
                        }
                    }
                }
            }
            WallRule::WallModel { .. } => {
                let uw = node.u_wall;
                let (t1, t2) = self.basis[b];
                let own = self.owner[b] as usize == b;
                let uref = match group {
                    Some([v1, v2]) if own => {
                        friction = self.wm_system(b).2;
                        [0, 1, 2].map(|a| uw[a] + v1 * t1[a] + v2 * t2[a])
                    }
                    Some(_) => {
                        // the owner applies this node's stress; here the frame reflection
                        friction = self.wm_system(b).2;
                        let m = &self.mac[b];
                        let ur = [m[1] - uw[0], m[2] - uw[1], m[3] - uw[2]];
                        let (v1, v2) = (dot(&ur, &t1), dot(&ur, &t2));
                        [0, 1, 2].map(|a| uw[a] + v1 * t1[a] + v2 * t2[a])
                    }
                    None => uw,
                };
                let wsum: f64 = (0..Q).map(|p| cvol[p] * lat.w[p]).sum();
                let lambda = if wsum > 0.0 {
                    (0..Q)
                        .filter(|&p| cvol[p] > 0.0)
                        .map(|p| cvol[p] * lat.w[p] * dot(&cq(p), &uref))
                        .sum::<f64>()
                        / wsum
                } else {
                    0.0
                };
                for p in 0..Q {
                    if cvol[p] > 0.0 {
                        r[p] = post[p] - 6.0 * lat.w[p] * rho * (dot(&cq(p), &uref) - lambda);
                    }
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
        (r, ex, friction)
    }

    /// One time step. Nodes are processed in parallel when there are many; the result does
    /// not depend on the number of threads.
    pub fn step(&mut self) {
        let nn = self.geo.nodes.len();
        // the force step of this step (force.md 2.1, 4): the force set for it after the last one
        let fs = self.force_step().expect("WallSim: the body force has no force step");
        self.step_force = fs;
        // 1. macroscopic values
        let mut mac = std::mem::take(&mut self.mac);
        for_each_node(&mut mac, |b, m| {
            if !self.geo.nodes[b].ghost {
                let (d, u) = macroscopic(&self.f[b], &self.cell_force(b, &fs));
                *m = [d, u[0], u[1], u[2]];
            }
        });
        self.mac = mac;
        for b in 0..nn {
            if self.geo.nodes[b].ghost {
                self.mac[b] = self.ghost_macro(b);
            }
        }
        self.step_columns();
        // 2. wall model
        if matches!(self.rule, WallRule::WallModel { .. }) {
            let mut ut = vec![(0.0, [0.0; 3]); nn];
            for_each_node(&mut ut, |b, u| *u = self.wall_function(b));
            for (b, (w, (u, d))) in self.wall.iter_mut().zip(ut).enumerate() {
                (w.u_tau, w.t_dir) = match self.column_stress.get(b) {
                    Some(Some((tau, dir))) => (tau.sqrt(), *dir),
                    _ => (u, d),
                };
            }
        }
        if self.sa.is_some() {
            self.sa_boundary();
        }
        self.sst_boundary_with(None);
        // 3. collision
        let mut out = std::mem::take(&mut self.scratch);
        for_each_node(&mut out, |b, o| {
            if !self.geo.nodes[b].ghost {
                *o = self.collide_node(b);
            }
        });
        for (b, (p, n, s)) in out.iter().enumerate() {
            self.post[b] = *p;
            self.nu_t[b] = *n;
            self.sigma_used[b] = *s;
        }
        self.scratch = out;
        // 3a. the step of nu~ (or of k and omega), from the values the collision used
        self.sa_step_with(None);
        self.sst_step_with(None);
        // 4. boundary nodes
        for b in 0..nn {
            if self.geo.nodes[b].ghost {
                self.post[b] = self.ghost_post(b);
            }
        }
        // 5. reflection; the wall model solves one tangential system per group of nodes
        if matches!(self.rule, WallRule::WallModel { .. })
            && self.variant != WallModelVariant::default()
        {
            if self.variant.surfel {
                let res = self.reflect_surfel();
                for (b, (r, ex, fr)) in res.into_iter().enumerate() {
                    self.refl[b] = r;
                    self.wall[b].exchange = ex;
                    self.wall[b].friction = fr;
                }
                self.stream();
                return;
            }
            let (res, dm) = self.reflect_variant();
            for (b, (r, ex, fr)) in res.into_iter().enumerate() {
                self.refl[b] = r;
                self.wall[b].exchange = ex;
                self.wall[b].friction = fr;
            }
            self.mass_fix = dm;
            self.stream();
            if self.mass_graph.is_some() {
                for b in 0..nn {
                    let d = self.mass_fix[b];
                    if d != 0.0 {
                        for q in 0..Q {
                            self.f[b][q] += d * self.lat.w[q];
                        }
                    }
                }
            }
            return;
        }
        let mut groups: Vec<Option<[f64; 2]>> = vec![None; nn];
        if matches!(self.rule, WallRule::WallModel { .. }) {
            let mut sys = vec![([0.0; 3], [0.0; 2], [0.0; 3]); nn];
            for_each_node(&mut sys, |b, r| {
                if !self.geo.nodes[b].ghost && self.collects[b] {
                    *r = self.wm_system(b);
                }
            });
            for_each_node(&mut groups, |o, g| {
                let members = &self.members[o];
                if members.is_empty() || self.owner[o] as usize != o {
                    return;
                }
                let (a, mut r, _) = sys[o];
                let (t1, t2) = self.basis[o];
                for &m in members {
                    if m as usize != o {
                        let phi = sys[m as usize].2;
                        r[0] -= dot(&phi, &t1);
                        r[1] -= dot(&phi, &t2);
                    }
                }
                let det = a[0] * a[2] - a[1] * a[1];
                let scale = a[0].abs() + a[2].abs();
                if det > 1e-12 * scale * scale {
                    *g = Some([
                        (a[2] * r[0] - a[1] * r[1]) / det,
                        (a[0] * r[1] - a[1] * r[0]) / det,
                    ]);
                }
            });
        }
        let mut res = vec![([0.0; Q], [0.0; 3], [0.0; 3]); nn];
        for_each_node(&mut res, |b, r| {
            if !self.geo.nodes[b].ghost && self.collects[b] {
                *r = self.reflect(b, groups[self.owner[b] as usize]);
            }
        });
        for (b, (r, ex, fr)) in res.into_iter().enumerate() {
            self.refl[b] = r;
            self.wall[b].exchange = ex;
            self.wall[b].friction = fr;
        }
        self.stream();
    }

    /// Step 6: streaming.
    fn stream(&mut self) {
        let mut f = std::mem::take(&mut self.f);
        for_each_node(&mut f, |b, dst| {
            let node = &self.geo.nodes[b];
            if node.ghost {
                return;
            }
            let v = node.volume;
            for q in 0..Q {
                let links = self.geo.in_links(b, q);
                let p = OPP[q];
                let cp = self.geo.collected[b][p];
                dst[q] = if cp == 0.0 && links.len() == 1 && links[0].volume == v {
                    self.post[links[0].node as usize][q]
                } else if links.is_empty() && cp == v {
                    self.refl[b][p]
                } else {
                    let mut acc = 0.0;
                    for l in links {
                        acc += l.volume / v * self.post[l.node as usize][q];
                    }
                    if cp > 0.0 {
                        acc += cp / v * self.refl[b][p];
                    }
                    acc
                };
            }
        });
        self.f = f;
        self.steps += 1;
        // the step's force is the half step the streamed populations carry (force.md 4)
        self.force_prev = self.force_now;
    }

    /// Runs `steps` time steps.
    pub fn run(&mut self, steps: usize) {
        for _ in 0..steps {
            self.step();
        }
    }

    /// Surface force on the walls from the node values, per node: pressure `rho / 3` on the
    /// node's wall area vector, plus the wall shear stress on the area its collected volumes
    /// see. The stress is the one the wall model applied, or for no-slip walls
    /// `rho nu u_t / y` from the sampling node (an estimate of first order).
    pub fn surface_force(&self) -> Vec<[f64; 3]> {
        let mac = self.macroscopic();
        (0..self.geo.nodes.len())
            .map(|b| {
                let node = &self.geo.nodes[b];
                let w = &self.wall[b];
                if node.ghost {
                    return [0.0; 3];
                }
                let rho = 1.0 + mac[b][0];
                let mut f = node.wall_vector.map(|v| -rho / 3.0 * v);
                if !self.collects[b] {
                    return f;
                }
                match self.rule {
                    WallRule::WallModel { .. } => {
                        for a in 0..3 {
                            f[a] += w.friction[a];
                        }
                    }
                    WallRule::BounceBack => {
                        let (sn, ys) = w.sample;
                        let m = mac[sn as usize];
                        let uw = node.u_wall;
                        let ur = [m[1] - uw[0], m[2] - uw[1], m[3] - uw[2]];
                        let un = dot(&ur, &w.normal);
                        let y = ys.max(1e-3);
                        for a in 0..3 {
                            f[a] += rho * self.params.nu * (ur[a] - un * w.normal[a]) / y * w.area;
                        }
                    }
                }
                f
            })
            .collect()
    }

    /// Velocity of node `b` stored by the last macroscopic pass.
    pub fn stored_macro(&self, b: usize) -> [f64; 4] {
        self.mac[b]
    }
}
