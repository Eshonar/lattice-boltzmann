//! Coupling of refinement levels (`docs/spec/compressible.md` section 15), one cell at a time.
//!
//! * [`rebuild_cell`]: the stored distribution of a cell from its density, velocity,
//!   temperature ratio and gradients (15.1), with the defect source of [`defect_source`];
//! * [`theta_of`]: the temperature ratio the macroscopic pass takes from `E` and `A`
//!   (spec 6.4);
//! * [`level_debt`]: the kinetic energy `h` a stored distribution still owes to the body force
//!   (`docs/spec/force.md` 2.3), with which `E` moves between levels;
//! * [`prolong_cell`]: coarse to fine, a ghost cell from the 4 x 4 x 4 coarse stencil (15.3);
//! * [`restrict_cell`]: fine to coarse, a covered cell from its eight children (15.4);
//! * [`reflux_cell`]: the mass and momentum correction of a coarse cell at the interface
//!   (15.5).
//!
//! The C++ element functions of `lbm/comp_level.h` (`comp_defect_source`,
//! `comp_rebuild_cell`, `comp_theta_of`, `comp_level_debt`, `comp_prolong_cell`,
//! `comp_restrict_cell`, `comp_reflux_cell`) perform the same floating-point operations in the
//! same order, so the Rust reference, the CPU build and the GPU build give the same bits.
//! Gathering the stencil and the children from the patches is the work of the AMR pool
//! (`docs/spec/amr_pool.md`).
//!
//! With a body force (`docs/spec/force.md` 3, 5.3) the levels exchange the velocity at the
//! start of the step `V = pend(w)`, each at its own cell's centre with its own level's force,
//! and the total energy as `E + h`, which does not depend on the level.

#![allow(clippy::assign_op_pattern)] // `x = x + y` as in the C++ functions, line by line

use lbm_core::Q;
use lbm_ref::{Lattice, mass_and_momentum, wale};

use crate::collide::{closure, rates};
use crate::force::{
    ForceStep, LBM_FORCE_FIELD, forced, kick_velocity, owes, pend_velocity, stored_velocity,
};
use crate::params::{CompParams, DefectScheme, EnergyScheme};
use crate::sa::{eddy_viscosity, floor0};
use crate::sim::sensor_of;
use crate::sst;
use crate::thermo::{
    ENERGY_NONE, energy_to_f64, energy_to_fix_checked, kinematic_viscosity, kinetic_energy,
    rho_pow, theta_from_internal,
};

/// Children of a parent cell, in octant order `x + 2y + 4z` (bit set: upper half of that axis).
pub const OCTANTS: usize = 8;

/// Number of stencil values per quantity of [`prolong_cell`]: 4 x 4 x 4, index `x + 4y + 16z`.
pub const STENCIL: usize = 64;

/// Quantities of the coarse stencil of [`prolong_cell`]: `drho, u_x, u_y, u_z, A`.
pub const PROLONG_QUANTITIES: usize = 5;

/// What the operators need of one level besides the cell: its parameters, the body force of
/// its step at the time of the transfer (`docs/spec/force.md` 4) and whether its collision
/// uses gradients (`has_grad`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelParams {
    pub par: CompParams,
    pub force: ForceStep,
    pub use_grad: bool,
    /// The Spalart-Allmaras model on the level (`docs/spec/turbulence.md` 9.5): `sa_scale`,
    /// the factor from the stored `nu~` to that of the level's lattice units (`2^l`). With it
    /// the eddy viscosity of a cell's `nu~` takes the place of WALE in the rates of
    /// [`rebuild_about`], and the transfers carry `nu~`. `None`: no model.
    pub sa: Option<f64>,
    /// The model of `sa` is the k-omega SST model (`docs/spec/turbulence.md` 14.8): `sa` is the
    /// factor of its stored rates (`omega` and `S F2` of level `l` are stored `2^l` times),
    /// [`CellState::nt`] is the eddy viscosity of the cell, and the transfers carry `k`, `omega`
    /// and `S F2`. Read only with `sa`.
    pub sst: bool,
}

impl LevelParams {
    /// `sa_scale` of the Spalart-Allmaras model, if that is the model of the level.
    fn sa_scale(&self) -> Option<f64> {
        if self.sst { None } else { self.sa }
    }

    /// The factor of the stored rates of the k-omega SST model, if that is the model.
    fn sst_scale(&self) -> Option<f64> {
        if self.sst { self.sa } else { None }
    }
}

/// Macroscopic state of one cell and its gradients, in the lattice units of its level. `u`
/// is the collision velocity `kick(w)` (the velocity of M).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CellState {
    pub drho: f64,
    pub u: [f64; 3],
    pub theta: f64,
    /// `grad_u[a][b] = d u_b / d x_a`.
    pub grad_u: [[f64; 3]; 3],
    pub grad_rho: [f64; 3],
    pub grad_theta: [f64; 3],
    /// `nu~` of the Spalart-Allmaras model in the lattice units of the level, or with the
    /// k-omega SST model ([`LevelParams::sst`]) the eddy viscosity of the cell in the same
    /// units; read only with [`LevelParams::sa`].
    pub nt: f64,
}

/// Defect source `S_a = d_a Gamma_a` of a cell from its gradients (spec 15.1), with
/// `Gamma_a = rho u_a (1 - theta - u_a^2)` (the `u_a^2` part only with `cubic_fd`):
/// `S_a = (1 - theta - u_a^2)(u_a d_a rho + rho G_aa) - rho u_a (d_a theta + 2 u_a G_aa)`.
/// Zero where the collision applies none: source off, no thermal part, or no gradients.
pub fn defect_source(lv: &LevelParams, s: &CellState) -> [f64; 3] {
    let par = &lv.par;
    let thermal = par.cubic_fd || par.gamma != 1.0;
    if par.defect == DefectScheme::Off || !thermal || !lv.use_grad {
        return [0.0; 3];
    }
    let rho = 1.0 + s.drho;
    let mut out = [0.0; 3];
    for (a, o) in out.iter_mut().enumerate() {
        let ua = s.u[a];
        let gaa = s.grad_u[a][a];
        let mut w = 1.0 - s.theta;
        let mut dt = s.grad_theta[a];
        if par.cubic_fd {
            w = w - ua * ua;
            dt = dt + ua * 2.0 * gaa;
        }
        *o = w * (ua * s.grad_rho[a] + rho * gaa) - rho * ua * dt;
    }
    out
}

/// Puts back the mass `drho` and the momentum `j` that rounding moved: the residual of the
/// mass to the rest direction, that of each momentum component with opposite signs to the two
/// axis directions (`close_state` of `lbm/coupling.h`, the same sums in the same order).
pub fn close_state(drho: f64, j: &[f64; 3], out: &mut [f64; Q]) {
    let mut r0 = out[0];
    for v in out.iter().skip(1) {
        r0 = r0 + *v;
    }
    r0 = r0 - drho;
    let mut rx = -out[0];
    rx = rx + out[2];
    for q in (3..Q).step_by(3) {
        rx = rx - out[q];
        rx = rx + out[q + 2];
    }
    rx = rx - j[0];
    let mut ry = -out[0];
    ry = ((((ry - out[1]) - out[2]) + out[6]) + out[7]) + out[8];
    for q in (9..Q).step_by(9) {
        ry = (((((ry - out[q]) - out[q + 1]) - out[q + 2]) + out[q + 6]) + out[q + 7]) + out[q + 8];
    }
    ry = ry - j[1];
    let mut rz = -out[0];
    for v in out.iter().take(9).skip(1) {
        rz = rz - *v;
    }
    for v in out.iter().skip(18) {
        rz = rz + *v;
    }
    rz = rz - j[2];
    out[14] = out[14] - 0.5 * rx;
    out[12] = out[12] + 0.5 * rx;
    out[16] = out[16] - 0.5 * ry;
    out[10] = out[10] + 0.5 * ry;
    out[22] = out[22] - 0.5 * rz;
    out[4] = out[4] + 0.5 * rz;
    out[13] = out[13] - r0;
}

/// The stored distribution of a cell at `x` (level-0 cells) that holds only its collision
/// velocity `s.u`: [`rebuild_about`] the stored velocity `w = unkick(s.u)` there (force.md
/// 2.3). Without a force `w = u`.
pub fn rebuild_cell_at(
    lat: &Lattice<f64>,
    lv: &LevelParams,
    s: &CellState,
    x: [f64; 3],
    src: &[f64; 3],
) -> [f64; Q] {
    let w = stored_velocity(&lv.force, x, s.u);
    rebuild_about(lat, lv, s, &w, src)
}

/// The stored distribution (27 deviations) of a cell (spec 15.1, force.md 3): second moments
/// at the theta equilibrium plus `N^FD` of spec 5.1 with the rates of the cell's first
/// collision (molecular and WALE viscosity, the sensor's bulk viscosity) and its collision
/// velocity `s.u`, first central moments about the stored velocity `w` zero, every cumulant of
/// order three and more zero, closed on mass `drho` and momentum `rho w`.
pub fn rebuild_about(
    lat: &Lattice<f64>,
    lv: &LevelParams,
    s: &CellState,
    w: &[f64; 3],
    src: &[f64; 3],
) -> [f64; Q] {
    let par = &lv.par;
    let third = lat.third;
    let one = 1.0f64;
    let drho = s.drho;
    let rho = one + drho;
    let u = s.u;
    let theta = s.theta;
    let thermal = theta != 1.0;
    let gb = par.bulk_factor();
    let has_src = *src != [0.0; 3];
    let g = &s.grad_u;

    // rates of the first collision; with the Spalart-Allmaras model the eddy viscosity of the
    // cell's nu~ in place of WALE, as the collision of the cell takes it (turbulence.md 9.5),
    // with the k-omega SST model the eddy viscosity the cell carries (14.8)
    let nu_mol = kinematic_viscosity(par, rho, theta);
    let nu_t = if lv.sa_scale().is_some() {
        eddy_viscosity(s.nt, nu_mol)
    } else if lv.sst_scale().is_some() {
        s.nt
    } else if lv.use_grad && par.base.c_wale != 0.0 {
        wale(g, par.base.c_wale)
    } else {
        0.0
    };
    let (_, zeta_a) = if lv.use_grad {
        sensor_of(g, theta, par.gamma, &par.sensor)
    } else {
        (0.0, 0.0)
    };
    let nu_eff = nu_mol + nu_t;
    let (omega1, omega2, _) = rates(par, theta, nu_eff, zeta_a);
    let rt = rho * theta;
    let rtg = rt * gb;

    // N^FD: the finite-difference stress of the collision (spec 4.3, 5.1)
    let (ux2, uy2, uz2) = (u[0] * u[0], u[1] * u[1], u[2] * u[2]);
    let tr = g[0][0] + g[1][1] + g[2][2];
    let cs = -(rt / omega1 * third);
    let cd = cs * 2.0;
    let cb = -(rtg / omega2 * lat.two_ninths) * tr;
    let fxy = cs * (g[0][1] + g[1][0]);
    let fxz = cs * (g[0][2] + g[2][0]);
    let fyz = cs * (g[1][2] + g[2][1]);
    let mut fxx = cd * (g[0][0] - tr * third) + cb;
    let mut fyy = cd * (g[1][1] - tr * third) + cb;
    let mut fzz = cd * (g[2][2] - tr * third) + cb;
    if par.base.galilean_correction && par.base.fd_defect && !par.cubic_fd {
        let gr = &s.grad_rho;
        fxx = fxx + (rho * ux2 * g[0][0]) * 3.0 * 0.5;
        fyy = fyy + (rho * uy2 * g[1][1]) * 3.0 * 0.5;
        fzz = fzz + (rho * uz2 * g[2][2]) * 3.0 * 0.5;
        let rx = ux2 * u[0] * gr[0];
        let ry = uy2 * u[1] * gr[1];
        let rz = uz2 * u[2] * gr[2];
        let rmean = (rx + ry + rz) * third;
        fxx = fxx + (rx - rmean) / omega1 + rmean / omega2;
        fyy = fyy + (ry - rmean) / omega1 + rmean / omega2;
        fzz = fzz + (rz - rmean) / omega1 + rmean / omega2;
    }
    if has_src {
        fxx = fxx - src[0] * 0.5;
        fyy = fyy - src[1] * 0.5;
        fzz = fzz - src[2] * 0.5;
    }

    // second moments as stored deviations (spec 3.2, 4.5)
    let e_theta = if thermal {
        rho * (theta - one) * third
    } else {
        0.0
    };
    let add = |n: f64| {
        let m = n + drho * third;
        if thermal { m + e_theta } else { m }
    };
    let second = [add(fxx), add(fyy), add(fzz), fxy, fxz, fyz];
    // first central moments zero: -0.0 as the former -(rho a / 2) gave without a force
    let k0 = 0.0f64;
    let mut f = closure(lat, drho, rho, [-k0, -k0, -k0], second, w);
    let j = [0, 1, 2].map(|a| rho * w[a]);
    close_state(drho, &j, &mut f);
    f
}

/// The temperature ratio the macroscopic pass gives a cell of density `rho`, stored velocity
/// `w` (`j / rho`, the one `E` pairs with: force.md 2.3), total energy `e` and entropy
/// variable `a` (spec 6.4): from `E` where it is kept, valid and `E - rho |w|^2 / 2 > 0`, else
/// from `A`.
pub fn theta_of(par: &CompParams, rho: f64, w: &[f64; 3], e: i64, a: f64) -> f64 {
    let gamma = par.gamma;
    let dual = par.energy != EnergyScheme::Entropy && gamma != 1.0;
    if dual && e != ENERGY_NONE {
        let rho_e = energy_to_f64(e) - kinetic_energy(rho, w);
        if rho_e > 0.0 {
            return theta_from_internal(rho, rho_e, gamma);
        }
    }
    let rpow = rho_pow(rho, gamma);
    if gamma == 1.0 { a } else { a * rpow }
}

/// `h` of a cell of density `rho` and stored velocity `w` at `x` (force.md 2.3): the kinetic
/// energy the stored distribution still owes, `KE(rho, pend(w)) - KE(rho, w)`, in the units of
/// `E`; `E + h` does not depend on the level. Zero without a previous force; `None` when not
/// representable.
pub fn level_debt(lv: &LevelParams, rho: f64, w: &[f64; 3], x: [f64; 3]) -> Option<i64> {
    if !owes(&lv.force) {
        return Some(0);
    }
    let v = pend_velocity(&lv.force, x, *w);
    energy_to_fix_checked(kinetic_energy(rho, &v) - kinetic_energy(rho, w))
}

/// [`level_debt`] of a stored distribution `f` of the cell at `x`.
pub fn level_debt_of(lv: &LevelParams, f: &[f64; Q], x: [f64; 3]) -> Option<i64> {
    if !owes(&lv.force) {
        return Some(0);
    }
    let (drho, j) = mass_and_momentum(f);
    let rho = 1.0 + drho;
    let w = [0, 1, 2].map(|a| j[a] / rho);
    level_debt(lv, rho, &w, x)
}

/// Lagrange weights of four coarse centres for a fine centre a quarter of a coarse cell above
/// (`high`) or below the nearest coarse centre: the value and the derivative in coarse cell
/// units (`prolong_weights` of `lbm/coupling.h`).
pub fn prolong_weights(high: bool) -> ([f64; 4], [f64; 4]) {
    if high {
        (
            [-7.0 / 128.0, 105.0 / 128.0, 35.0 / 128.0, -5.0 / 128.0],
            [-11.0 / 96.0, -29.0 / 32.0, 37.0 / 32.0, -13.0 / 96.0],
        )
    } else {
        (
            [-5.0 / 128.0, 35.0 / 128.0, 105.0 / 128.0, -7.0 / 128.0],
            [13.0 / 96.0, -37.0 / 32.0, 29.0 / 32.0, 11.0 / 96.0],
        )
    }
}

/// Value and the three derivatives (coarse cell units) of the tricubic interpolant of one
/// quantity, contracted x, then y, then z as `prolong_cell` of `lbm/coupling.h` does.
fn interpolate(val: &[f64; STENCIL], w: &[([f64; 4], [f64; 4]); 3]) -> (f64, [f64; 3]) {
    let at = |x: usize, y: usize, z: usize| val[x + 4 * y + 16 * z];
    let (wx, sx) = &w[0];
    let (wy, sy) = &w[1];
    let (wz, sz) = &w[2];
    let mut a = [[0.0; 4]; 4];
    let mut b = [[0.0; 4]; 4];
    for z in 0..4 {
        for y in 0..4 {
            let mut sa = wx[0] * at(0, y, z);
            let mut sb = sx[0] * at(0, y, z);
            for x in 1..4 {
                sa = sa + wx[x] * at(x, y, z);
                sb = sb + sx[x] * at(x, y, z);
            }
            a[z][y] = sa;
            b[z][y] = sb;
        }
    }
    let (mut aa, mut ab, mut ba) = ([0.0; 4], [0.0; 4], [0.0; 4]);
    for z in 0..4 {
        let mut s_aa = wy[0] * a[z][0];
        let mut s_ab = sy[0] * a[z][0];
        let mut s_ba = wy[0] * b[z][0];
        for y in 1..4 {
            s_aa = s_aa + wy[y] * a[z][y];
            s_ab = s_ab + sy[y] * a[z][y];
            s_ba = s_ba + wy[y] * b[z][y];
        }
        aa[z] = s_aa;
        ab[z] = s_ab;
        ba[z] = s_ba;
    }
    let mut v = wz[0] * aa[0];
    let mut dx = wz[0] * ba[0];
    let mut dy = wz[0] * ab[0];
    let mut dz = sz[0] * aa[0];
    for z in 1..4 {
        v = v + wz[z] * aa[z];
        dx = dx + wz[z] * ba[z];
        dy = dy + wz[z] * ab[z];
        dz = dz + sz[z] * aa[z];
    }
    (v, [dx, dy, dz])
}

/// `v` held between the least and the greatest of the eight stencil values about the fine
/// centre (indices 1 and 2 of every axis; `comp_inner_bound` of `lbm/comp_level.h`): the
/// interpolant of a positive quantity stays positive.
fn inner_bound(val: &[f64; STENCIL], v: f64) -> f64 {
    let mut lo = val[1 + 4 + 16];
    let mut hi = lo;
    for z in 1..3 {
        for y in 1..3 {
            for x in 1..3 {
                let c = val[x + 4 * y + 16 * z];
                if c < lo {
                    lo = c;
                }
                if c > hi {
                    hi = c;
                }
            }
        }
    }
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

/// What the coarse level gives one ghost cell (spec 15.3).
#[derive(Clone, Debug, PartialEq)]
pub struct ProlongInput {
    /// Coarse `drho, u_x, u_y, u_z, A` (time t) of the 4 x 4 x 4 stencil, index
    /// `x + 4y + 16z`; `None` when a stencil cell is missing or not fluid.
    pub stencil: Option<[[f64; STENCIL]; PROLONG_QUANTITIES]>,
    /// The fine centre lies above the nearest coarse centre along the axis (stencil cells
    /// -1 .. +2 of it), else below (-2 .. +1).
    pub high: [bool; 3],
    /// `drho, u_x, u_y, u_z, A` of the coarse cell that holds the fine cell.
    pub holder: [f64; PROLONG_QUANTITIES],
    /// Centre of the fine cell in level-0 cells (force.md 2.4), read only with
    /// `LBM_FORCE_FIELD`.
    pub x: [f64; 3],
    /// The stored `nu~` of the Spalart-Allmaras model (lattice units of level 0) of the stencil
    /// cells, read only with the model of the fine level ([`LevelParams::sa`]) and a whole
    /// stencil: the sixth quantity of the kernels' stencil (`docs/spec/turbulence.md` 9.5).
    /// With the k-omega SST model ([`LevelParams::sst`]) the stored `k`.
    pub nt: [f64; STENCIL],
    /// The same of the coarse cell that holds the fine cell.
    pub nt_holder: f64,
    /// The stored `omega` and eddy viscosity of the k-omega SST model (lattice units of level
    /// 0) of the stencil cells at time t, read only with that model of the fine level: the
    /// seventh and eighth quantity of the kernels' stencil (`docs/spec/turbulence.md` 14.8).
    pub sst: [[f64; STENCIL]; 2],
    /// The same of the coarse cell that holds the fine cell.
    pub sst_holder: [f64; 2],
}

/// A ghost cell made by [`prolong_cell`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prolonged {
    /// Stored distribution in the fine level's units.
    pub f: [f64; Q],
    /// Entropy variable of the cell; its total energy is `ENERGY_NONE` (spec 13.8).
    pub a: f64,
    /// False when the holder cell was used (stencil not whole, or `A <= 0` or `rho <= 0` at
    /// the fine centre).
    pub from_stencil: bool,
    /// Stored `nu~` of the cell (lattice units of level 0): the interpolant or the holder's
    /// value, not below zero; 0 without the model. With the k-omega SST model the stored `k`
    /// of [`prolong_sst`].
    pub nt: f64,
    /// Stored `omega` and `S F2` of the cell with the k-omega SST model ([`prolong_sst`]); 0
    /// otherwise.
    pub sst: [f64; 2],
}

/// The stored `k`, `omega` and `S F2` of a ghost cell with the k-omega SST model
/// (`docs/spec/turbulence.md` 14.8). `k`, `omega` and the eddy viscosity are the interpolants
/// of the stencil the five quantities took (`from_stencil`), each held between the values of
/// the eight coarse cells about the fine centre, so that `omega` stays above zero; else the
/// holder's values. `S F2` is the one that gives the cell that eddy viscosity
/// ([`sst::limit_of`]), which is not above `k / omega`.
pub fn prolong_sst(inp: &ProlongInput, from_stencil: bool) -> [f64; 3] {
    let [k, omega, nu_t] = if from_stencil {
        let w = inp.high.map(prolong_weights);
        [&inp.nt, &inp.sst[0], &inp.sst[1]].map(|st| inner_bound(st, interpolate(st, &w).0))
    } else {
        [inp.nt_holder, inp.sst_holder[0], inp.sst_holder[1]]
    };
    [k, omega, sst::limit_of(k, nu_t)]
}

/// The state of a ghost cell (spec 15.3) in the fine level's units: `drho`, `u` and `A` of the
/// tricubic interpolant and their derivatives, `theta = A rho^(gamma - 1)` and
/// `d theta = rho^(gamma - 1) dA + (gamma - 1)(theta / rho) d rho`. The velocity moves as `V`
/// (force.md 3, 5.3): the coarse `u` read as `V = pend_c(unkick_c(u))` with the coarse level's
/// force at the fine centre (at the holder's centre for its values), written as
/// `w = unpend_f(V)`, `u = kick_f(w)` at the fine centre. Returns the state, `A`, whether the
/// stencil was used (see [`Prolonged::from_stencil`]) and the stored velocity `w`.
pub fn prolong_state(
    fine: &LevelParams,
    coarse: &LevelParams,
    inp: &ProlongInput,
) -> (CellState, f64, bool, [f64; 3]) {
    let w = inp.high.map(prolong_weights);
    let mut q = [0.0; PROLONG_QUANTITIES];
    let mut d = [[0.0; 3]; PROLONG_QUANTITIES];
    let mut from_stencil = false;
    if let Some(st) = &inp.stencil {
        for k in 0..PROLONG_QUANTITIES {
            let (v, dk) = interpolate(&st[k], &w);
            q[k] = v;
            d[k] = dk;
        }
        from_stencil = q[4] > 0.0 && 1.0 + q[0] > 0.0;
    }
    if !from_stencil {
        q = inp.holder;
        d = [[0.0; 3]; PROLONG_QUANTITIES];
    }
    // nu~ of the Spalart-Allmaras model (turbulence.md 9.5): the interpolant of the stencil
    // the five quantities took, or the holder's value with theirs, not below zero, in the
    // lattice units of the fine level. With the k-omega SST model the eddy viscosity of the
    // cell's stored values (14.8) in those units.
    let nt = match (fine.sa, fine.sst) {
        (Some(scale), false) => {
            let stored = if from_stencil { interpolate(&inp.nt, &w).0 } else { inp.nt_holder };
            scale * floor0(stored)
        }
        (Some(scale), true) => {
            let [k, omega, sf] = prolong_sst(inp, from_stencil);
            scale * sst::eddy_viscosity(k, omega, sf)
        }
        (None, _) => 0.0,
    };
    // fine lattice units: a fine cell is half a coarse cell
    let mut s = CellState {
        drho: q[0],
        u: [q[1], q[2], q[3]],
        nt,
        ..CellState::default()
    };
    // inp.x is read only with LBM_FORCE_FIELD
    let field = (fine.force.kind | coarse.force.kind) & LBM_FORCE_FIELD != 0;
    let x = if field { inp.x } else { [0.0; 3] };
    // ==================== level coupling keeps V: begin (force.md 3, 5.3)
    // No force: no operation, w = u.
    let mut w = s.u;
    if forced(&fine.force) || forced(&coarse.force) {
        // the coarse cell the values come from: the fine centre itself for the interpolant
        // (the maps are affine in x and u, so they commute with the interpolation), the
        // holder's centre for its values
        let mut xc = x;
        if !from_stencil && coarse.force.kind & LBM_FORCE_FIELD != 0 {
            let hc = coarse.force.cell;
            xc = x.map(|v| ((v / hc).floor() + 0.5) * hc);
        }
        let wc = stored_velocity(&coarse.force, xc, s.u);
        let v = pend_velocity(&coarse.force, xc, wc);
        let (cp, cn) = fine.force.fields(x);
        w = fine.force.unpend(cp, v);
        s.u = fine.force.kick(cp, cn, w);
    }
    // ==================== level coupling keeps V: end
    let mut grad_a = [0.0; 3];
    for a in 0..3 {
        s.grad_rho[a] = 0.5 * d[0][a];
        for b in 0..3 {
            s.grad_u[a][b] = 0.5 * d[1 + b][a];
        }
        grad_a[a] = 0.5 * d[4][a];
    }
    let gamma = fine.par.gamma;
    let a_cell = q[4];
    let rho = 1.0 + s.drho;
    let rpow = rho_pow(rho, gamma);
    s.theta = if gamma == 1.0 { a_cell } else { a_cell * rpow };
    for a in 0..3 {
        s.grad_theta[a] = rpow * grad_a[a] + (gamma - 1.0) * (s.theta / rho) * s.grad_rho[a];
    }
    (s, a_cell, from_stencil, w)
}

/// Coarse to fine (spec 15.3): [`prolong_state`], the defect source and the stored
/// distribution with the fine level's parameters `fine`, about the stored velocity `w`.
/// `coarse` carries the coarse level's force at the same time (force.md 4).
pub fn prolong_cell(
    lat: &Lattice<f64>,
    fine: &LevelParams,
    coarse: &LevelParams,
    inp: &ProlongInput,
) -> Prolonged {
    let (s, a, from_stencil, w) = prolong_state(fine, coarse, inp);
    let src = defect_source(fine, &s);
    let two = if fine.sst_scale().is_some() { prolong_sst(inp, from_stencil) } else { [0.0; 3] };
    Prolonged {
        f: rebuild_about(lat, fine, &s, &w, &src),
        a,
        from_stencil,
        nt: match (fine.sa, fine.sst) {
            (Some(scale), false) => s.nt / scale,
            (Some(_), true) => two[0],
            (None, _) => 0.0,
        },
        sst: [two[1], two[2]],
    }
}

/// `(E, r)` of the parent of eight children: their exact sum (spec 13.8, `restrict_energy`
/// of `lbm/comp_level.h`); `ENERGY_NONE` when a child has none or `all_fluid` is false.
pub fn restrict_energy(e: &[i64; OCTANTS], r: &[u32; OCTANTS], all_fluid: bool, n_child: u32) -> (i64, u32) {
    if !all_fluid || e.contains(&ENERGY_NONE) {
        return (ENERGY_NONE, 0);
    }
    let mut whole = 0i64;
    let mut low = 0i64;
    let mut sub = 0u64;
    for k in 0..OCTANTS {
        whole += e[k] >> 3;
        low += e[k] & 7;
        sub += u64::from(r[k]);
    }
    let n_parent = u64::from(n_child) * 8;
    let mut ep = whole + (low >> 3);
    let mut rp = (low & 7) as u64 * u64::from(n_child) + sub;
    if rp >= n_parent {
        rp -= n_parent;
        ep += 1;
    }
    (ep, rp as u32)
}

/// `A` of the parent: the mass-weighted mean over the fluid children, summed in octant order
/// (`restrict_entropy` of `lbm/comp_level.h`); zero when no child is fluid.
pub fn restrict_entropy(drho: &[f64; OCTANTS], a: &[f64; OCTANTS], fluid: &[bool; OCTANTS]) -> f64 {
    let mut mass = 0.0;
    let mut mass_a = 0.0;
    for k in 0..OCTANTS {
        if !fluid[k] {
            continue;
        }
        let rho = 1.0 + drho[k];
        mass += rho;
        mass_a += rho * a[k];
    }
    if mass > 0.0 { mass_a / mass } else { 0.0 }
}

/// The eight children of a covered cell at the fine level's time `t + dt_l` (spec 15.4).
#[derive(Clone, Debug, PartialEq)]
pub struct Children {
    /// Stored distributions in the fine level's units.
    pub f: [[f64; Q]; OCTANTS],
    pub e: [i64; OCTANTS],
    pub r: [u32; OCTANTS],
    pub a: [f64; OCTANTS],
    pub fluid: [bool; OCTANTS],
    /// Centre of the covered (coarse) cell in level-0 cells (force.md 2.4), read only with
    /// `LBM_FORCE_FIELD`; the children lie a quarter of a coarse cell off it.
    pub x: [f64; 3],
    /// Stored `nu~` of the children, read only with the model of the coarse level; with the
    /// k-omega SST model their stored `k`.
    pub nt: [f64; OCTANTS],
    /// Stored `omega` and `S F2` of the children, read only with the k-omega SST model of the
    /// coarse level.
    pub sst: [[f64; OCTANTS]; 2],
}

/// A covered cell made by [`restrict_cell`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Restricted {
    /// Stored distribution in the coarse level's units.
    pub f: [f64; Q],
    pub e: i64,
    pub r: u32,
    pub a: f64,
    /// The temperature ratio the distribution was built with (the macroscopic pass's choice
    /// from `e` and `a`).
    pub theta: f64,
    /// Stored `nu~` (`k` with the k-omega SST model): the mass-weighted mean of the fluid
    /// children; 0 without the model.
    pub nt: f64,
    /// Stored `omega` and `S F2` with the k-omega SST model: the same mean; 0 otherwise.
    pub sst: [f64; 2],
}

/// Fine to coarse (spec 15.4): density averaged, velocity mass-weighted, `E` and `r` summed
/// exactly, `A` mass-weighted, `theta` by the macroscopic pass's rule; gradients of density,
/// velocity and the children's `theta` from the two halves of the block when all eight
/// children are fluid (zero otherwise); then the stored distribution with the coarse level's
/// parameters. `n_child` is the sub-unit count `N` of the fine level (spec 13.8). `None` when
/// no child is fluid. With a body force (force.md 3, 5.3) each child gives `V = pend_f(w)` at
/// its centre, the mass-weighted mean `V` is written as `w = unpend_c(V)`, `u = kick_c(w)` at
/// the coarse centre, and `E` moves as `E + h`: the coarse `E` is the exact sum of the
/// children's `E + h` less the coarse cell's `h` (2.3).
pub fn restrict_cell(
    lat: &Lattice<f64>,
    fine: &LevelParams,
    coarse: &LevelParams,
    ch: &Children,
    n_child: u32,
) -> Option<Restricted> {
    let force_on = forced(&fine.force) || forced(&coarse.force);
    let field = (fine.force.kind | coarse.force.kind) & LBM_FORCE_FIELD != 0;
    let xc = if field { ch.x } else { [0.0; 3] };
    let mut drho_f = [0.0; OCTANTS];
    let mut u_f = [[0.0; 3]; OCTANTS];
    let mut v_f = [[0.0; 3]; OCTANTS];
    let mut theta_f = [0.0; OCTANTS];
    let mut e_f = ch.e;
    let mut debt_ok = true;
    let mut n_fluid = 0u32;
    for k in 0..OCTANTS {
        if !ch.fluid[k] {
            continue;
        }
        n_fluid += 1;
        let (drho, j) = mass_and_momentum(&ch.f[k]);
        let rho = 1.0 + drho;
        // the child's centre: a quarter of a coarse cell off the coarse centre
        let mut xk = [0.0; 3];
        if field {
            let qc = fine.force.cell * 0.5;
            for a in 0..3 {
                xk[a] = xc[a] + if (k >> a) & 1 == 1 { qc } else { -qc };
            }
        }
        let w = [0, 1, 2].map(|a| j[a] / rho);
        let u = kick_velocity(&fine.force, xk, w);
        drho_f[k] = drho;
        u_f[k] = u;
        v_f[k] = u;
        theta_f[k] = theta_of(&fine.par, rho, &w, ch.e[k], ch.a[k]);
        if force_on {
            v_f[k] = pend_velocity(&fine.force, xk, w);
            let h = level_debt(fine, rho, &w, xk).unwrap_or_else(|| {
                debt_ok = false;
                0
            });
            if e_f[k] != ENERGY_NONE {
                e_f[k] = e_f[k].wrapping_add(h);
            }
        }
    }
    if n_fluid == 0 {
        return None;
    }
    let mut sum_drho = 0.0;
    let mut sum_rho = 0.0;
    let mut mom = [0.0; 3];
    for k in 0..OCTANTS {
        if !ch.fluid[k] {
            continue;
        }
        let rho = 1.0 + drho_f[k];
        sum_drho = sum_drho + drho_f[k];
        sum_rho = sum_rho + rho;
        for a in 0..3 {
            mom[a] = mom[a] + rho * v_f[k][a];
        }
    }
    let inv_n = 1.0 / f64::from(n_fluid);
    let inv_sum_rho = 1.0 / sum_rho;
    let mut s = CellState {
        drho: sum_drho * inv_n,
        u: mom.map(|m| m * inv_sum_rho),
        ..CellState::default()
    };
    // ==================== level coupling keeps V: begin (force.md 3, 5.3)
    // No force: the mean of the children's u is the coarse u and w (no operation).
    let mut w_c = s.u;
    if force_on {
        let (cp, cn) = coarse.force.fields(xc);
        w_c = coarse.force.unpend(cp, s.u);
        s.u = coarse.force.kick(cp, cn, w_c);
    }
    // ==================== level coupling keeps V: end
    let (mut e, mut r) = restrict_energy(&e_f, &ch.r, n_fluid == 8, n_child);
    if force_on && e != ENERGY_NONE {
        match level_debt(coarse, 1.0 + s.drho, &w_c, xc) {
            Some(h) if debt_ok => e = e.wrapping_sub(h),
            _ => {
                e = ENERGY_NONE;
                r = 0;
            }
        }
    }
    let a = restrict_entropy(&drho_f, &ch.a, &ch.fluid);
    // nu~ (turbulence.md 9.5): the mass-weighted mean of the fluid children, as A
    let nt = if coarse.sa.is_some() { restrict_entropy(&drho_f, &ch.nt, &ch.fluid) } else { 0.0 };
    // omega and S F2 of the k-omega SST model the same way (turbulence.md 14.8); the covered
    // cell carries the eddy viscosity of the three means
    let two = match coarse.sst_scale() {
        Some(_) => [0, 1].map(|j| restrict_entropy(&drho_f, &ch.sst[j], &ch.fluid)),
        None => [0.0; 2],
    };
    s.nt = match (coarse.sa, coarse.sst) {
        (Some(scale), false) => scale * nt,
        (Some(scale), true) => scale * sst::eddy_viscosity(nt, two[0], two[1]),
        (None, _) => 0.0,
    };
    s.theta = theta_of(&coarse.par, 1.0 + s.drho, &w_c, e, a);
    // gradients in coarse cell units: (sum over the upper four - sum over the lower four) / 2
    if n_fluid == 8 {
        for ax in 0..3 {
            let (mut lo_r, mut hi_r) = (0.0, 0.0);
            let (mut lo_u, mut hi_u) = ([0.0; 3], [0.0; 3]);
            let (mut lo_t, mut hi_t) = (0.0, 0.0);
            for k in 0..OCTANTS {
                if (k >> ax) & 1 == 1 {
                    hi_r = hi_r + drho_f[k];
                    for b in 0..3 {
                        hi_u[b] = hi_u[b] + u_f[k][b];
                    }
                    hi_t = hi_t + theta_f[k];
                } else {
                    lo_r = lo_r + drho_f[k];
                    for b in 0..3 {
                        lo_u[b] = lo_u[b] + u_f[k][b];
                    }
                    lo_t = lo_t + theta_f[k];
                }
            }
            s.grad_rho[ax] = 0.5 * (hi_r - lo_r);
            for b in 0..3 {
                s.grad_u[ax][b] = 0.5 * (hi_u[b] - lo_u[b]);
            }
            s.grad_theta[ax] = 0.5 * (hi_t - lo_t);
        }
    }
    let src = defect_source(coarse, &s);
    Some(Restricted {
        f: rebuild_about(lat, coarse, &s, &w_c, &src),
        e,
        r,
        a,
        theta: s.theta,
        nt,
        sst: two,
    })
}

/// Mass and momentum correction of a coarse cell at the interface (spec 15.5): the
/// distribution `f` (stored deviations) gains `dm` of mass and `dj` of momentum as the
/// difference of two theta equilibria, `g(rho + dm, v + dv, theta) - g(rho, v, theta)` with
/// `v = j / rho` and `dv = (dj - v dm) / (rho + dm)`, written so that every term is of the
/// size of the correction: `dm g' + rho (dphi_x phi'_y phi'_z + phi_x dphi_y phi'_z +
/// phi_x phi_y dphi_z)`. `theta` is the cell's macroscopic value. The non-equilibrium part of
/// the distribution, and with it the stress the next macroscopic pass reads, is unchanged.
pub fn reflux_cell(theta: f64, dm: f64, dj: &[f64; 3], f: &mut [f64; Q]) {
    let (drho, j) = mass_and_momentum(f);
    let rho = 1.0 + drho;
    let rho1 = rho + dm;
    let t = theta / 3.0;
    let mut phi = [[0.0; 3]; 3];
    let mut phi1 = [[0.0; 3]; 3];
    let mut dphi = [[0.0; 3]; 3];
    for a in 0..3 {
        let v = j[a] / rho;
        let dv = (dj[a] - v * dm) / rho1;
        let v1 = v + dv;
        let s = v1 + v;
        phi[a] = [(v * v - v + t) * 0.5, 1.0 - v * v - t, (v * v + v + t) * 0.5];
        phi1[a] = [
            (v1 * v1 - v1 + t) * 0.5,
            1.0 - v1 * v1 - t,
            (v1 * v1 + v1 + t) * 0.5,
        ];
        dphi[a] = [(dv * s - dv) * 0.5, -(dv * s), (dv * s + dv) * 0.5];
    }
    for (q, fq) in f.iter_mut().enumerate() {
        let (ix, iy, iz) = (q % 3, (q / 3) % 3, q / 9);
        let g1 = phi1[0][ix] * phi1[1][iy] * phi1[2][iz];
        let d = dphi[0][ix] * phi1[1][iy] * phi1[2][iz]
            + phi[0][ix] * dphi[1][iy] * phi1[2][iz]
            + phi[0][ix] * phi[1][iy] * dphi[2][iz];
        *fq = *fq + (dm * g1 + rho * d);
    }
}
