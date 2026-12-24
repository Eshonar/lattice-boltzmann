//! Derived fields of the compressible model for output (`docs/spec/compressible.md` 16.9):
//! velocity gradient, vorticity, Q criterion, WALE eddy viscosity, shock sensor and numerical
//! schlieren of one cell, from the macroscopic values of the cell and its six face neighbours.
//!
//! The functions are level independent. [`cell_fields`] takes the gradient in lattice units
//! of the cell's level and [`CellFields::to_si`] scales by that level's cell size and time
//! step. [`box_fields`] gathers the neighbours of a single-level padded box; a grid with
//! several levels gathers them from its own tables and calls the same two functions.
//!
//! Neighbours follow the collision's gradient (`lbm_ref::gradient_row`): central differences
//! between fluid cells, the one-sided form at a solid neighbour (a wall at rest half a cell
//! away), zero along an axis with a missing neighbour. The density gradient of the schlieren
//! value is the collision's too (`lbm_ref::density_slope`: a solid neighbour counts with the
//! cell's own density). The values are for viewing; they are not the kernel's bits.

use lbm_comp::{CompParams as RefParams, sensor_of};
use lbm_core::PATCH_CELLS;
use lbm_kernels::comp::{COMP_M_THETA, CompLevel};
use lbm_kernels::comp_open::PaddedBox;
use lbm_ref::{Lattice, Neighbor, density_slope, gradient_row, wale};

/// Derived values of one cell.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CellFields {
    /// Vorticity `curl u`: per time step in lattice units, 1/s in SI.
    pub vorticity: [f64; 3],
    /// Q criterion `(|Omega|^2 - |S|^2) / 2` of the rotation and strain-rate tensors: per
    /// time step squared, 1/s^2 in SI.
    pub q: f64,
    /// WALE subgrid viscosity (`collision.md` 8, filter width one cell): cells^2 per time
    /// step, m^2/s in SI.
    pub eddy_viscosity: f64,
    /// Shock sensor psi, 0 to 1 (spec 7).
    pub sensor: f64,
    /// Numerical schlieren `|grad rho| / rho` ([`schlieren`]): per cell in lattice units, 1/m
    /// in SI.
    pub schlieren: f64,
}

impl CellFields {
    /// The values in SI units for a level with cell size `dx` (m) and time step `dt` (s).
    pub fn to_si(self, dx: f64, dt: f64) -> CellFields {
        CellFields {
            vorticity: self.vorticity.map(|w| w / dt),
            q: self.q / (dt * dt),
            eddy_viscosity: self.eddy_viscosity * dx * dx / dt,
            sensor: self.sensor,
            schlieren: self.schlieren / dx,
        }
    }

    pub fn vorticity_magnitude(&self) -> f64 {
        let w = self.vorticity;
        (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt()
    }
}

/// Velocity gradient `g[a][b] = d u_b / d x_a` in lattice units of the cell at velocity `u`
/// from its neighbours along each axis (`minus[a]`, `plus[a]`).
pub fn velocity_gradient(
    u: &[f64; 3],
    minus: &[Neighbor<f64>; 3],
    plus: &[Neighbor<f64>; 3],
) -> [[f64; 3]; 3] {
    let lat = Lattice::<f64>::new();
    std::array::from_fn(|a| gradient_row(&lat, u, &minus[a], &plus[a]))
}

/// The numerical schlieren value `|grad rho| / rho` per cell of a cell with density deviation
/// `drho` (its density is `1 + drho`) from its neighbours along each axis (`minus[a]`,
/// `plus[a]`).
pub fn schlieren(drho: f64, minus: &[Neighbor<f64>; 3], plus: &[Neighbor<f64>; 3]) -> f64 {
    let mut s2 = 0.0;
    for a in 0..3 {
        let slope = density_slope(drho, &minus[a], &plus[a]);
        s2 += slope * slope;
    }
    s2.sqrt() / (1.0 + drho)
}

/// The derived values of a cell with velocity gradient `g` (lattice units of its level) and
/// temperature ratio `theta`, with the subgrid constant and the sensor of `par`. The
/// schlieren value needs the densities and is left at zero ([`schlieren`]).
pub fn cell_fields(g: &[[f64; 3]; 3], theta: f64, par: &RefParams) -> CellFields {
    let vorticity = [g[1][2] - g[2][1], g[2][0] - g[0][2], g[0][1] - g[1][0]];
    let (mut s2, mut w2) = (0.0, 0.0);
    for a in 0..3 {
        for b in 0..3 {
            let s = 0.5 * (g[a][b] + g[b][a]);
            let w = 0.5 * (g[a][b] - g[b][a]);
            s2 += s * s;
            w2 += w * w;
        }
    }
    let c_w = par.base.c_wale;
    CellFields {
        vorticity,
        q: 0.5 * (w2 - s2),
        eddy_viscosity: if c_w > 0.0 { wale(g, c_w) } else { 0.0 },
        sensor: sensor_of(g, theta, par.gamma, &par.sensor).0,
        schlieren: 0.0,
    }
}

/// Which derived arrays to fill.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Wanted {
    pub vorticity: bool,
    pub q: bool,
    pub eddy_viscosity: bool,
    pub sensor: bool,
    pub schlieren: bool,
    /// `nu~ / nu_inf` of the Spalart-Allmaras model: the cell's own stored value, which needs
    /// no neighbours (not part of [`Wanted::any`]).
    pub nu_tilde: bool,
    /// `k` and `omega` of the k-omega SST model: the cell's own stored values, as `nu_tilde`.
    pub turbulent_energy: bool,
    pub specific_dissipation: bool,
}

impl Wanted {
    /// Whether a field that needs the velocity gradient or the neighbours' density is named.
    pub fn any(&self) -> bool {
        self.vorticity || self.q || self.eddy_viscosity || self.sensor || self.schlieren
    }
}

/// Derived fields of a level in SI units, laid out like the level: `PATCH_CELLS` values per
/// patch, the vorticity as three blocks of `PATCH_CELLS` per patch. Arrays not asked for are
/// empty; cells outside the box and solid cells hold zeros.
#[derive(Clone, Debug, Default)]
pub struct LevelFields {
    pub vorticity: Vec<f64>,
    pub vorticity_magnitude: Vec<f64>,
    pub q: Vec<f64>,
    pub eddy_viscosity: Vec<f64>,
    pub sensor: Vec<f64>,
    pub schlieren: Vec<f64>,
    /// `nu~ / nu_inf` of the Spalart-Allmaras model; the run fills it, not [`LevelFields::set`].
    pub nu_tilde: Vec<f64>,
    /// `k` in m^2/s^2 and `omega` in 1/s of the k-omega SST model; the run fills them.
    pub turbulent_energy: Vec<f64>,
    pub specific_dissipation: Vec<f64>,
}

impl LevelFields {
    /// Zeroed arrays of `n_patches` patches for what `wanted` names.
    pub fn new(n_patches: usize, wanted: Wanted) -> LevelFields {
        let len = n_patches * PATCH_CELLS;
        let sized = |on: bool, k: usize| if on { vec![0.0; k * len] } else { Vec::new() };
        LevelFields {
            vorticity: sized(wanted.vorticity, 3),
            vorticity_magnitude: sized(wanted.vorticity, 1),
            q: sized(wanted.q, 1),
            eddy_viscosity: sized(wanted.eddy_viscosity, 1),
            sensor: sized(wanted.sensor, 1),
            schlieren: sized(wanted.schlieren, 1),
            nu_tilde: sized(wanted.nu_tilde, 1),
            turbulent_energy: sized(wanted.turbulent_energy, 1),
            specific_dissipation: sized(wanted.specific_dissipation, 1),
        }
    }

    /// Stores the values of cell `cell` of patch `patch`.
    pub fn set(&mut self, patch: usize, cell: usize, f: &CellFields) {
        let i = patch * PATCH_CELLS + cell;
        if !self.vorticity.is_empty() {
            for a in 0..3 {
                self.vorticity[(patch * 3 + a) * PATCH_CELLS + cell] = f.vorticity[a];
            }
            self.vorticity_magnitude[i] = f.vorticity_magnitude();
        }
        if !self.q.is_empty() {
            self.q[i] = f.q;
        }
        if !self.eddy_viscosity.is_empty() {
            self.eddy_viscosity[i] = f.eddy_viscosity;
        }
        if !self.sensor.is_empty() {
            self.sensor[i] = f.sensor;
        }
        if !self.schlieren.is_empty() {
            self.schlieren[i] = f.schlieren;
        }
    }
}

/// True when bit `cell` of `mask[patch]` is set.
fn masked(mask: Option<&[u64]>, patch: usize, cell: usize) -> bool {
    mask.is_some_and(|m| (m[patch] >> cell) & 1 == 1)
}

/// The derived fields of the box patches `box_patches` of a single-level padded box whose
/// macroscopic values (M, ghosts included) are current on the host, in SI units for cell
/// size `dx` and time step `dt`. `solid` marks solid cells (a bit per cell, a word per patch):
/// they count as walls at rest for their neighbours and get zeros. `velocity(p, c, u)` turns
/// the velocity of M of cell `c` of patch `p` into the one the gradients take (the velocity at
/// the time of the step, `docs/spec/force.md` 3.1).
#[allow(clippy::too_many_arguments)]
pub fn box_fields(
    level: &CompLevel,
    bx: &PaddedBox,
    box_patches: &[usize],
    par: &RefParams,
    solid: Option<&[u64]>,
    wanted: Wanted,
    dx: f64,
    dt: f64,
    velocity: &dyn Fn(usize, usize, [f64; 3]) -> [f64; 3],
) -> LevelFields {
    let mut out = LevelFields::new(bx.n_patches(), wanted);
    if !wanted.any() {
        return out;
    }
    let (n, periodic) = (bx.n(), bx.periodic());
    let neighbour = |x: [i64; 3]| -> Neighbor<f64> {
        let mut y = x;
        for a in 0..3 {
            if periodic[a] {
                y[a] = y[a].rem_euclid(n[a] as i64);
            }
        }
        match bx.locate(y) {
            None => Neighbor::Missing,
            Some((p, c)) if masked(solid, p, c) => Neighbor::Solid { u_wall: [0.0; 3] },
            Some((p, c)) => {
                let m = level.macro_at(p, c);
                Neighbor::Fluid {
                    drho: m[0],
                    u: velocity(p, c, [m[1], m[2], m[3]]),
                }
            }
        }
    };
    for &p in box_patches {
        for c in 0..PATCH_CELLS {
            if masked(solid, p, c) {
                continue;
            }
            let x = bx.position(p, c);
            let m = level.macro_at(p, c);
            let side = |s: i64| -> [Neighbor<f64>; 3] {
                std::array::from_fn(|a| {
                    let mut y = x;
                    y[a] += s;
                    neighbour(y)
                })
            };
            let (minus, plus) = (side(-1), side(1));
            let g = velocity_gradient(&velocity(p, c, [m[1], m[2], m[3]]), &minus, &plus);
            let mut f = cell_fields(&g, m[COMP_M_THETA], par);
            if wanted.schlieren {
                f.schlieren = schlieren(m[0], &minus, &plus);
            }
            out.set(p, c, &f.to_si(dx, dt));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fluid(u: [f64; 3]) -> Neighbor<f64> {
        Neighbor::Fluid { drho: 0.0, u }
    }

    #[test]
    fn a_solid_body_rotation_has_twice_its_rate_as_vorticity() {
        // u = (-w y, w x, 0): vorticity (0, 0, 2w), Q = w^2, no strain, no sensor
        let w = 0.01;
        let u = [0.0; 3];
        let minus = [fluid([0.0, -w, 0.0]), fluid([w, 0.0, 0.0]), fluid([0.0; 3])];
        let plus = [fluid([0.0, w, 0.0]), fluid([-w, 0.0, 0.0]), fluid([0.0; 3])];
        let g = velocity_gradient(&u, &minus, &plus);
        let par = RefParams::air(1e-3, 0.6);
        let f = cell_fields(&g, 0.6, &par);
        assert_eq!(f.vorticity, [0.0, 0.0, 2.0 * w]);
        assert!((f.q - w * w).abs() < 1e-18, "{}", f.q);
        assert_eq!(f.sensor, 0.0);
        let si = f.to_si(0.01, 1e-5);
        assert!((si.vorticity[2] - 2.0 * w / 1e-5).abs() < 1e-9);
    }

    #[test]
    fn a_strong_compression_turns_the_sensor_on_and_a_shear_has_negative_q() {
        let par = RefParams::air(1e-3, 0.6);
        // u_x = -0.2 x: div = -0.2, far above the sensor's onset at theta 0.6
        let g = velocity_gradient(
            &[0.0; 3],
            &[fluid([0.2, 0.0, 0.0]), fluid([0.0; 3]), fluid([0.0; 3])],
            &[fluid([-0.2, 0.0, 0.0]), fluid([0.0; 3]), fluid([0.0; 3])],
        );
        let f = cell_fields(&g, 0.6, &par);
        assert!(f.sensor > 0.0 && f.sensor <= 1.0, "{}", f.sensor);
        assert!(f.q < 0.0);
        // a plain shear u_x = s y: Q = 0 (rotation and strain balance), WALE vanishes
        let s = 0.01;
        let g = velocity_gradient(
            &[0.0; 3],
            &[fluid([0.0; 3]), fluid([-s, 0.0, 0.0]), fluid([0.0; 3])],
            &[fluid([0.0; 3]), fluid([s, 0.0, 0.0]), fluid([0.0; 3])],
        );
        let f = cell_fields(&g, 0.6, &par);
        assert!(f.q.abs() < 1e-20, "{}", f.q);
        assert!(f.eddy_viscosity.abs() < 1e-12, "{}", f.eddy_viscosity);
        // a wall at rest below a cell moving at u: one-sided difference
        let g = velocity_gradient(
            &[0.1, 0.0, 0.0],
            &[fluid([0.0; 3]), Neighbor::Solid { u_wall: [0.0; 3] }, fluid([0.0; 3])],
            &[fluid([0.0; 3]), fluid([0.2, 0.0, 0.0]), fluid([0.0; 3])],
        );
        assert!(g[1][0] > 0.0);
    }

    #[test]
    fn the_schlieren_value_is_the_density_gradient_over_the_density() {
        let at = |drho: f64| Neighbor::Fluid { drho, u: [0.0; 3] };
        // rho = 1.2 + 0.03 x - 0.04 y: |grad rho| = 0.05 per cell
        let (minus, plus) = ([at(0.17), at(0.24), at(0.2)], [at(0.23), at(0.16), at(0.2)]);
        let s = schlieren(0.2, &minus, &plus);
        assert!((s - 0.05 / 1.2).abs() < 1e-15, "{s}");
        // a solid neighbour counts with the cell's own density: half the one-sided difference
        let wall = [at(0.2), Neighbor::Solid { u_wall: [0.0; 3] }, at(0.2)];
        let s = schlieren(0.2, &wall, &[at(0.2), at(0.16), at(0.2)]);
        assert!((s - 0.02 / 1.2).abs() < 1e-15, "{s}");
        // an axis with a missing neighbour gives nothing
        let hole = [at(0.2), Neighbor::Missing, at(0.2)];
        assert_eq!(schlieren(0.2, &hole, &[at(0.2), at(0.16), at(0.2)]), 0.0);
        // SI: per cell over the cell size
        let f = CellFields { schlieren: 0.05, ..CellFields::default() };
        assert!((f.to_si(0.001, 1e-6).schlieren - 50.0).abs() < 1e-12);
    }
}
