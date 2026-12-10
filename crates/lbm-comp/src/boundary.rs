//! Open boundaries of the compressible model (`docs/spec/compressible.md` section 14).
//!
//! The box has six faces, each with one condition. Outside every face that is not periodic
//! lie two layers of boundary cells ("ghosts"). A boundary cell stores nothing; its state
//! `(rho, u, theta, A)` is set every step from its mirror image inside the box and the face's
//! given values, and serves every stencil of the model alike: velocity and density gradients,
//! the defect source, the semi-Lagrangian step of `A` (two cells), heat conduction and the
//! energy face flux. The populations a boundary cell of the first layer sends are those of
//! its mirror image with the equilibrium part exchanged for the boundary cell's
//! (`docs/spec/boundary.md` 4.2, with the theta equilibrium).
//!
//! | kind | density | velocity | thermal |
//! | --- | --- | --- | --- |
//! | symmetry | mirror | mirror (normal component reversed) | mirror |
//! | velocity | Neumann `g_rho` | Dirichlet `u` | Dirichlet entropy variable `A` |
//! | pressure | pressure `p` Dirichlet, isentropic | Neumann `g_u` | isentropic (`A` Neumann 0) |
//! | outflow | Neumann `g_rho` | Neumann `g_u` | isentropic (`A` Neumann 0) |
//! | farfield | given `rho` | given `u` | given `theta` |
//!
//! Dirichlet values are values on the face (the mean of the cell and its image), except at a
//! farfield face, whose state is that of the boundary cells. A Neumann gradient is per cell
//! along the outward normal.

use lbm_core::{C, Q};

use crate::thermo::{entropy_of, isentropic_ratios, rho_pow};

/// The six faces in the order `x-, x+, y-, y+, z-, z+`: face `2 axis + side`.
pub const FACES: usize = 6;

/// Condition of one face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FaceKind {
    /// The opposite face's cells are the neighbours. Both faces of an axis must be periodic.
    Periodic,
    /// Mirror plane: the boundary cells are the mirror images, the normal velocity reversed.
    Symmetry,
    /// Velocity `u` and entropy variable `a` given on the face; the density has the normal
    /// gradient `g_rho` (per cell, outward).
    Velocity {
        /// Velocity on the face.
        u: [f64; 3],
        /// Entropy variable `theta / rho^(gamma - 1)` on the face (of the inflow).
        a: f64,
        /// Outward normal gradient of the density.
        g_rho: f64,
    },
    /// Pressure `p = rho theta / 3` given on the face; the boundary cell is the isentropic
    /// image of the inner cell at the mirrored pressure; the velocity has the normal gradient
    /// `g_u`.
    Pressure {
        /// Pressure on the face.
        p: f64,
        /// Outward normal gradient of each velocity component.
        g_u: [f64; 3],
    },
    /// Free outflow: density and velocity with normal gradients, entropy variable unchanged.
    Outflow {
        /// Outward normal gradient of the density.
        g_rho: f64,
        /// Outward normal gradient of each velocity component.
        g_u: [f64; 3],
    },
    /// The boundary cells hold the given state.
    Farfield {
        /// Density of the boundary cells.
        rho: f64,
        /// Velocity of the boundary cells.
        u: [f64; 3],
        /// Temperature ratio of the boundary cells.
        theta: f64,
    },
}

impl FaceKind {
    /// A velocity face whose inflow has density `rho` and temperature ratio `theta`.
    pub fn velocity(u: [f64; 3], rho: f64, theta: f64, gamma: f64) -> Self {
        FaceKind::Velocity {
            u,
            a: entropy_of(rho, theta, gamma),
            g_rho: 0.0,
        }
    }

    /// A pressure face at the pressure of density `rho` and temperature ratio `theta`.
    pub fn pressure(rho: f64, theta: f64) -> Self {
        FaceKind::Pressure {
            p: rho * theta * (1.0 / 3.0),
            g_u: [0.0; 3],
        }
    }

    /// Free outflow without gradients.
    pub fn outflow() -> Self {
        FaceKind::Outflow {
            g_rho: 0.0,
            g_u: [0.0; 3],
        }
    }

    /// Rank in the ownership of edges and corners (`docs/spec/boundary.md` 6, without walls):
    /// velocity > farfield > pressure > outflow > symmetry.
    pub fn rank(&self) -> u8 {
        match self {
            FaceKind::Velocity { .. } => 4,
            FaceKind::Farfield { .. } => 3,
            FaceKind::Pressure { .. } => 2,
            FaceKind::Outflow { .. } => 1,
            FaceKind::Symmetry | FaceKind::Periodic => 0,
        }
    }

    /// True for the faces that let fluid in or out (all but periodic and symmetry).
    pub fn is_open(&self) -> bool {
        !matches!(self, FaceKind::Periodic | FaceKind::Symmetry)
    }
}

/// State of a boundary cell: `[drho, u_x, u_y, u_z, theta, A]`, the layout of the stored
/// macroscopic values.
pub type GhostState = [f64; 6];

/// State of a boundary cell from the face `kind`, the layer `layer` (1 next to the face, 2
/// beyond) along the face's normal, and the state `m` of its mirror image (velocity
/// components already reversed on the symmetry axes it was mirrored across). Spec 14.2.
pub fn ghost_state(kind: &FaceKind, layer: usize, m: &GhostState, gamma: f64) -> GhostState {
    // distance from the image to the boundary cell, in cells: 1 for layer 1, 3 for layer 2
    let dist = (2 * layer - 1) as f64;
    let (drho_m, u_m, theta_m, a_m) = (m[0], [m[1], m[2], m[3]], m[4], m[5]);
    let rho_m = 1.0 + drho_m;
    match *kind {
        FaceKind::Periodic | FaceKind::Symmetry => *m,
        FaceKind::Velocity { u, a, g_rho } => {
            let drho = drho_m + dist * g_rho;
            let ub = [0, 1, 2].map(|k| 2.0 * u[k] - u_m[k]);
            let ab = 2.0 * a - a_m;
            let theta = ab * rho_pow(1.0 + drho, gamma);
            [drho, ub[0], ub[1], ub[2], theta, ab]
        }
        FaceKind::Pressure { p, g_u } => {
            let p_m = rho_m * theta_m * (1.0 / 3.0);
            let ratio = (2.0 * p - p_m) / p_m;
            let (r_rho, r_theta) = isentropic_ratios(ratio, gamma);
            let drho = rho_m * r_rho - 1.0;
            let ub = [0, 1, 2].map(|k| u_m[k] + dist * g_u[k]);
            [drho, ub[0], ub[1], ub[2], theta_m * r_theta, a_m]
        }
        FaceKind::Outflow { g_rho, g_u } => {
            let drho = drho_m + dist * g_rho;
            let theta = theta_m * rho_pow((1.0 + drho) / rho_m, gamma);
            let ub = [0, 1, 2].map(|k| u_m[k] + dist * g_u[k]);
            [drho, ub[0], ub[1], ub[2], theta, a_m]
        }
        FaceKind::Farfield { rho, u, theta } => {
            [rho - 1.0, u[0], u[1], u[2], theta, entropy_of(rho, theta, gamma)]
        }
    }
}

/// The reference distribution divided by the density, `g_q(u, theta)`: what a cell of a
/// uniform flow with collision velocity `u` (the velocity of M) and temperature ratio
/// `theta` holds after the collision, over its density (`docs/spec/boundary.md` 3 with the
/// theta equilibrium; spec 14.3):
///
/// `phi(u) = [(u^2 - u + T)/2, 1 - u^2 - T, (u^2 + u + T)/2]` with `T = theta / 3`. With a
/// body force the collision leaves the first central moments about `u` zero
/// (`docs/spec/force.md` 2.2), so the post-collision state of a uniform flow is the
/// equilibrium at `u` and there is no force part (decision [C]).
#[derive(Clone, Copy, Debug)]
pub struct RefDist {
    phi: [[f64; 3]; 3],
}

impl RefDist {
    /// `g` for velocity `u` and temperature ratio `theta`.
    pub fn new(u: &[f64; 3], theta: f64) -> Self {
        let t = theta / 3.0;
        let phi = u.map(|v| [(v * v - v + t) * 0.5, 1.0 - v * v - t, (v * v + v + t) * 0.5]);
        RefDist { phi }
    }

    /// `g_q`.
    pub fn unit(&self, q: usize) -> f64 {
        let i = C[q].map(|c| (c + 1) as usize);
        self.phi[0][i[0]] * self.phi[1][i[1]] * self.phi[2][i[2]]
    }

    /// All 27 values.
    pub fn units(&self) -> [f64; Q] {
        std::array::from_fn(|q| self.unit(q))
    }
}

/// An absorbing band in front of one face (spec 14.8, `docs/spec/boundary.md` 8).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AbsorbingLayer {
    /// The face the band lies in front of (`x-, x+, y-, y+, z-, z+`).
    pub face: usize,
    /// Thickness in cells, from the face.
    pub thickness: f64,
    /// Strength per step at the face.
    pub sigma_max: f64,
}

impl AbsorbingLayer {
    /// Strength at a cell whose centre lies `d` cells from the face (the outermost cell has
    /// `d = 1/2`): `sigma_max s(1 - d / thickness)` with `s(xi) = 10 xi^3 - 15 xi^4 + 6 xi^5`.
    pub fn sigma_at(&self, d: f64) -> f64 {
        let xi = 1.0 - d / self.thickness;
        let s = if xi <= 0.0 {
            0.0
        } else if xi >= 1.0 {
            1.0
        } else {
            xi * xi * xi * (10.0 + xi * (6.0 * xi - 15.0))
        };
        self.sigma_max * s
    }
}

/// Mass, momentum and total energy that crossed one face into the box (spec 14.5). Mass and
/// momentum are deviation sums kept in double-double; the energy is exact, in units of
/// `2^-60`.
#[derive(Clone, Copy, Debug, Default)]
pub struct FaceTally {
    /// Mass in (populations in minus populations out).
    pub mass: lbm_ref::Dd,
    /// Momentum in: `c_q (f_in + f_out)` summed.
    pub momentum: [lbm_ref::Dd; 3],
    /// Total energy in: the energy face fluxes, signed into the box.
    pub energy: i128,
}
