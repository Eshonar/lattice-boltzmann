//! A box of fluid cells with periodic axes and walls on the faces, with the wall treatment
//! and the gradient stencil switchable.
//!
//! One step is that of `lbm_ref::Sim` (`docs/DESIGN.md` section 4.3): macroscopic pass,
//! gradient + collision, streaming with half-way bounce-back at the walls. With
//! [`Engine::Reference`] and the default switches the arithmetic is that of `lbm_ref::Sim`
//! (same functions, same order), so the populations agree bit for bit.
//!
//! The walls lie on the faces of the box; there are no solid cells in memory. A link that
//! leaves the box through an edge belongs to the moving wall, or to the wall of the higher
//! axis when both or neither move (the rule of `lbm-sim` and `lbm-bc`).

use lbm_core::{C, OPP, Q};
use lbm_ref::{Gradients, Lattice, Neighbor, Params, density_slope, gradient_row};
use rayon::prelude::*;

use crate::collide::{Col, collide, unit_equilibrium};

/// Boundary of one axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AxisBc {
    /// The axis wraps around.
    Periodic,
    /// No-slip walls on both faces, with their velocities.
    Walls {
        /// Velocity of the wall on the lower face.
        lo: [f64; 3],
        /// Velocity of the wall on the upper face.
        hi: [f64; 3],
    },
}

/// The velocity term of the bounce-back rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WallTerm {
    /// `6 w_q rho (c_q . u_w)`, the rule of `docs/spec/layout.md` section 6.
    Linear,
    /// `rho (E_q(u_w) - E_opp(q)(u_w))` with the product equilibrium `E`: the exact odd part.
    ExactOdd,
    /// The linear term with the reference density 1 in place of the density of the cell.
    LinearRho1,
    /// Reflection in the frame of the wall. The values that travel towards a wall face are
    /// taken together; along each tangential axis their moments `m0, m1, m2` (sums with
    /// `1, c, c^2`) become those of the mirrored velocities `2 U - c`:
    /// `m0, 2 U m0 - m1, 4 U^2 m0 - 4 U m1 + m2`, and the returning values are the three
    /// with these moments. For `U = 0` this is bounce-back; for a uniform flow at the wall
    /// velocity it returns what the linear term returns.
    Frame {
        /// Use the mass flux of the cell in the first moment (`2 U m0`); when false the
        /// first moment is that of the linear rule (`rho U / 3` shared by the weights).
        first: bool,
        /// Transform the second moment; when false it is kept (`m2`), as bounce-back does.
        second: bool,
    },
}

/// How the velocity gradient is formed in a cell next to a wall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WallGrad {
    /// Section 7 of the collision spec: one-sided through the wall value at half a cell.
    Spec,
    /// Central difference with the wall velocity taken as the value of the solid cell, a
    /// full cell away.
    FullCell,
    /// One-sided from fluid values only; the wall velocity is not used.
    FluidOnly,
    /// One-sided through the wall value, exact for a parabola whose cell averages are the
    /// cell values: `-(3/2) u_w + (5/4) u(x) + (1/4) u(x + e)`.
    CellMean,
}

/// The blend of a cell that touches a wall, chosen at every step from the tangential speed
/// that the reflection sees (`docs/reports/stability.md` section 11):
/// `sigma_w = min(sigma, max(floor, sigma*(u_t) - margin))`. `sigma*` is the measured stability
/// threshold, given as knots `(u, sigma*)` with increasing `u` and interpolated linearly (held
/// constant outside the knots); `u_t` is the largest speed of the cell's own velocity (lattice
/// frame, the velocity of the collision of the current step) tangential to one of the walls
/// the cell touches; `sigma` is the blend the cell has otherwise.
#[derive(Clone, Debug, PartialEq)]
pub struct WallBlendRule {
    /// The threshold curve.
    pub knots: Vec<(f64, f64)>,
    /// Subtracted from the threshold.
    pub margin: f64,
    /// Lower bound: the rule at the reference speed known before the run.
    pub floor: f64,
}

impl WallBlendRule {
    /// The rule with its floor set from the reference speed `u_ref`.
    pub fn new(knots: &[(f64, f64)], margin: f64, u_ref: f64) -> Self {
        assert!(!knots.is_empty() && knots.windows(2).all(|w| w[0].0 < w[1].0));
        let mut r = WallBlendRule {
            knots: knots.to_vec(),
            margin,
            floor: f64::NEG_INFINITY,
        };
        r.floor = r.threshold(u_ref) - margin;
        r
    }

    /// The threshold curve at speed `u`.
    pub fn threshold(&self, u: f64) -> f64 {
        let k = &self.knots;
        if u <= k[0].0 {
            return k[0].1;
        }
        for w in k.windows(2) {
            if u <= w[1].0 {
                let t = (u - w[0].0) / (w[1].0 - w[0].0);
                return w[0].1 + t * (w[1].1 - w[0].1);
            }
        }
        k[k.len() - 1].1
    }

    /// Blend of a wall cell with tangential speed `u_t` whose blend is otherwise `sigma`.
    pub fn sigma(&self, sigma: f64, u_t: f64) -> f64 {
        (self.threshold(u_t) - self.margin)
            .max(self.floor)
            .min(sigma)
    }
}

/// Which collision code runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    /// `lbm_ref::collide`. Only for parameters `lbm_ref::Params` can express.
    Reference,
    /// [`crate::collide::collide`], with all switches.
    Own,
}

/// What a state vector of populations and a step function must offer to be linearised.
pub trait Stepper {
    /// Box dimensions in cells.
    fn dims(&self) -> [usize; 3];
    /// Pre-collision deviations, cell `(x, y, z)` at `x + nx (y + ny z)`.
    fn pops(&self) -> &[[f64; Q]];
    /// Mutable access to the deviations.
    fn pops_mut(&mut self) -> &mut [[f64; Q]];
    /// One time step.
    fn advance(&mut self);
}

/// The box.
pub struct StabSim {
    n: [usize; 3],
    bc: [AxisBc; 3],
    lat: Lattice<f64>,
    cols: Vec<Col>,
    col_of: Vec<u8>,
    wall_term: WallTerm,
    wall_term_scale: f64,
    frame_skips_corners: bool,
    wall_grad: WallGrad,
    engine: Engine,
    accel: [f64; 3],
    /// The acceleration of the last step: the stored distributions still carry half of it
    /// (`docs/spec/force.md` 2.1; zero before the first step).
    accel_prev: [f64; 3],
    jump: [f64; 3],
    slip_coef: Option<f64>,
    wall_blend: Option<WallBlendRule>,
    solid: Vec<bool>,
    parallel: bool,
    f: Vec<[f64; Q]>,
    post: Vec<[f64; Q]>,
    mac: Vec<[f64; 4]>,
    steps: u64,
}

const PARALLEL_MIN_CELLS: usize = 2048;

/// A neighbour along one axis.
#[derive(Clone, Copy)]
enum Nb {
    /// A cell and the density offset of its periodic image.
    Cell(usize, f64),
    Wall([f64; 3]),
}

impl StabSim {
    /// A box of `n` cells at rest with density 1.
    pub fn new(n: [usize; 3], bc: [AxisBc; 3], col: Col) -> Self {
        assert!(
            n.iter().all(|&v| v > 0),
            "box dimensions must be at least 1"
        );
        let cells = n[0] * n[1] * n[2];
        StabSim {
            n,
            bc,
            lat: Lattice::new(),
            cols: vec![col],
            col_of: vec![0; cells],
            wall_term: WallTerm::Linear,
            wall_term_scale: 1.0,
            frame_skips_corners: false,
            wall_grad: WallGrad::Spec,
            engine: Engine::Own,
            accel: [0.0; 3],
            accel_prev: [0.0; 3],
            jump: [0.0; 3],
            slip_coef: None,
            wall_blend: None,
            solid: vec![false; cells],
            parallel: true,
            f: vec![[0.0; Q]; cells],
            post: vec![[0.0; Q]; cells],
            mac: vec![[0.0; 4]; cells],
            steps: 0,
        }
    }

    /// Chooses the collision code.
    pub fn set_engine(&mut self, engine: Engine) {
        if engine == Engine::Reference {
            assert!(
                self.cols.iter().all(Col::is_plain),
                "the reference collision has no switch for these parameters"
            );
        }
        self.engine = engine;
    }

    /// Chooses the velocity term of the wall rule.
    pub fn set_wall_term(&mut self, term: WallTerm) {
        self.wall_term = term;
    }

    /// Multiplies the wall velocity inside the velocity term of the wall rule (not in the
    /// gradient stencil). Only for taking the linearised step apart: with a factor other
    /// than 1 a uniform flow is no longer a fixed point.
    pub fn set_wall_term_scale(&mut self, scale: f64) {
        self.wall_term_scale = scale;
    }

    /// With [`WallTerm::Frame`]: cells that touch a second wall keep the linear term.
    pub fn set_frame_skips_corners(&mut self, on: bool) {
        self.frame_skips_corners = on;
    }

    /// True when the cell at `pos` touches a wall on an axis other than `axis`.
    fn touches_other_wall(&self, pos: &[usize; 3], axis: usize) -> bool {
        (0..3).any(|a| {
            a != axis
                && matches!(self.bc[a], AxisBc::Walls { .. })
                && (pos[a] == 0 || pos[a] + 1 == self.n[a])
        })
    }

    /// Chooses the gradient stencil next to walls.
    pub fn set_wall_grad(&mut self, grad: WallGrad) {
        self.wall_grad = grad;
    }

    /// Sets the body-force acceleration of the next steps (a uniform force of
    /// `docs/spec/force.md` 2.1, after the acceleration of the last step).
    pub fn set_accel(&mut self, accel: [f64; 3]) {
        self.accel = accel;
    }

    /// The force of a cell in the next step: `accel` after the last step's.
    fn cell_force(&self) -> lbm_ref::CellForce<f64> {
        lbm_ref::CellForce::uniform(self.accel_prev, self.accel)
    }

    /// Density drop over one period of each periodic axis: the periodic image of a cell one
    /// period further along the axis has a density lower by this amount and the same
    /// momentum. Drives a flow by a pressure gradient without open faces.
    pub fn set_density_drop(&mut self, drop: [f64; 3]) {
        self.jump = drop;
    }

    /// Marks cells as solid at rest: links into them are bounced back half-way, the
    /// gradient stencils see a wall at rest on the shared face, and their own values stay
    /// zero.
    pub fn set_solid(&mut self, solid: impl Fn([usize; 3]) -> bool) {
        for i in 0..self.cells() {
            self.solid[i] = solid(self.coords(i));
            if self.solid[i] {
                self.f[i] = [0.0; Q];
            }
        }
    }

    /// True for a cell marked by [`StabSim::set_solid`].
    pub fn is_solid(&self, i: usize) -> bool {
        self.solid[i]
    }

    /// Adds `-coef * (u(x) - 2 u(x + e) + u(x + 2e))`, tangential part, to the wall velocity
    /// seen by the wall term of a cell that has two more fluid cells behind it along the
    /// wall normal `e` and touches no other wall: a second-order shift of the place where
    /// the velocity vanishes.
    pub fn set_wall_shift(&mut self, coef: Option<f64>) {
        self.slip_coef = coef;
    }

    /// Chooses the blend of the cells that touch a wall at every step with `rule` (`None`:
    /// the parameters given by `set_col_where` or `new`).
    pub fn set_wall_blend_rule(&mut self, rule: Option<WallBlendRule>) {
        self.wall_blend = rule;
    }

    /// Largest tangential speed of the velocity of cell `i` (current step) over the walls the
    /// cell touches; `None` for a cell that touches no wall.
    pub fn wall_tangential_speed(&self, i: usize) -> Option<f64> {
        let pos = self.coords(i);
        let u = self.vel(i);
        let mut best: Option<f64> = None;
        for a in 0..3 {
            if matches!(self.bc[a], AxisBc::Walls { .. })
                && (pos[a] == 0 || pos[a] + 1 == self.n[a])
            {
                let t: f64 = (0..3)
                    .filter(|&b| b != a)
                    .map(|b| u[b] * u[b])
                    .sum::<f64>()
                    .sqrt();
                best = Some(best.map_or(t, |v: f64| v.max(t)));
            }
        }
        best
    }

    /// The shift of the wall velocity for the cell at `pos` and the wall on `side` of `axis`.
    fn wall_shift(&self, pos: &[usize; 3], i: usize, axis: usize, side: i32) -> [f64; 3] {
        let Some(coef) = self.slip_coef else {
            return [0.0; 3];
        };
        // A cell in an edge does not own all its links to this wall: a tangential wall
        // velocity there would add mass.
        if self.touches_other_wall(pos, axis) {
            return [0.0; 3];
        }
        let Nb::Cell(j1, _) = self.nb(pos, axis, -side) else {
            return [0.0; 3];
        };
        let Nb::Cell(j2, _) = self.nb(&self.coords(j1), axis, -side) else {
            return [0.0; 3];
        };
        let (u0, u1, u2) = (self.vel(i), self.vel(j1), self.vel(j2));
        let mut d = [0, 1, 2].map(|b| -coef * (u0[b] - 2.0 * u1[b] + u2[b]));
        d[axis] = 0.0;
        d
    }

    /// Steps the cells on the calling thread only.
    pub fn set_parallel(&mut self, on: bool) {
        self.parallel = on;
    }

    /// Gives cells their own collision parameters: `pick(position, distance)` returns the
    /// parameters of a cell, where `distance` is the number of cells between the cell and the
    /// nearest wall (0 for a cell that touches a wall, `usize::MAX` without walls).
    pub fn set_col_where(&mut self, pick: impl Fn([usize; 3], usize) -> Col) {
        let base = self.cols[0];
        self.cols = vec![base];
        for i in 0..self.cells() {
            let pos = self.coords(i);
            let col = pick(pos, self.wall_distance(&pos));
            let k = match self.cols.iter().position(|c| *c == col) {
                Some(k) => k,
                None => {
                    self.cols.push(col);
                    self.cols.len() - 1
                }
            };
            assert!(k < 256, "too many distinct parameter sets");
            self.col_of[i] = k as u8;
        }
        if self.engine == Engine::Reference {
            assert!(self.cols.iter().all(Col::is_plain));
        }
    }

    /// Number of cells between `pos` and the nearest wall.
    pub fn wall_distance(&self, pos: &[usize; 3]) -> usize {
        let mut d = usize::MAX;
        for a in 0..3 {
            if matches!(self.bc[a], AxisBc::Walls { .. }) {
                d = d.min(pos[a]).min(self.n[a] - 1 - pos[a]);
            }
        }
        d
    }

    /// Box dimensions.
    pub fn n(&self) -> [usize; 3] {
        self.n
    }

    /// Number of cells.
    pub fn cells(&self) -> usize {
        self.f.len()
    }

    /// Steps taken.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Parameters of the bulk cells.
    pub fn col(&self) -> &Col {
        &self.cols[0]
    }

    /// Lattice constants.
    pub fn lattice(&self) -> &Lattice<f64> {
        &self.lat
    }

    /// Cell index of `(x, y, z)`.
    pub fn index(&self, x: usize, y: usize, z: usize) -> usize {
        x + self.n[0] * (y + self.n[1] * z)
    }

    /// Coordinates of a cell index.
    pub fn coords(&self, i: usize) -> [usize; 3] {
        [
            i % self.n[0],
            (i / self.n[0]) % self.n[1],
            i / (self.n[0] * self.n[1]),
        ]
    }

    /// Sets every cell to the equilibrium of `state(x, y, z) = (rho, u)`.
    pub fn set_equilibrium(&mut self, state: impl Fn(usize, usize, usize) -> (f64, [f64; 3])) {
        for i in 0..self.cells() {
            let [x, y, z] = self.coords(i);
            let (rho, u) = state(x, y, z);
            self.f[i] = lbm_ref::equilibrium(&self.lat, rho, &u);
        }
    }

    /// Pre-collision deviations.
    pub fn populations(&self) -> &[[f64; Q]] {
        &self.f
    }

    /// Mutable access to the deviations.
    pub fn populations_mut(&mut self) -> &mut [[f64; Q]] {
        &mut self.f
    }

    /// `[drho, u_x, u_y, u_z]` of every cell at the current time.
    pub fn macroscopic(&self) -> Vec<[f64; 4]> {
        self.f
            .iter()
            .map(|f| {
                let (drho, u) = lbm_ref::macroscopic(f, &self.cell_force());
                [drho, u[0], u[1], u[2]]
            })
            .collect()
    }

    /// Sum of the density deviations.
    pub fn mass(&self) -> f64 {
        // Neumaier summation.
        let (mut s, mut c) = (0.0f64, 0.0f64);
        for cell in &self.f {
            for v in cell {
                let t = s + v;
                c += if s.abs() >= v.abs() {
                    (s - t) + v
                } else {
                    (v - t) + s
                };
                s = t;
            }
        }
        s + c
    }

    /// The neighbour of the cell at `pos` along `axis` in direction `dir`.
    fn nb(&self, pos: &[usize; 3], axis: usize, dir: i32) -> Nb {
        let n = self.n[axis] as i64;
        let v = pos[axis] as i64 + i64::from(dir);
        let mut p = *pos;
        let mut offset = 0.0;
        if v < 0 || v >= n {
            match self.bc[axis] {
                AxisBc::Periodic => {
                    p[axis] = v.rem_euclid(n) as usize;
                    offset = if v < 0 {
                        self.jump[axis]
                    } else {
                        -self.jump[axis]
                    };
                }
                AxisBc::Walls { lo, hi } => return Nb::Wall(if v < 0 { lo } else { hi }),
            }
        } else {
            p[axis] = v as usize;
        }
        let j = self.index(p[0], p[1], p[2]);
        if self.solid[j] {
            return Nb::Wall([0.0; 3]);
        }
        Nb::Cell(j, offset)
    }

    fn vel(&self, i: usize) -> [f64; 3] {
        [self.mac[i][1], self.mac[i][2], self.mac[i][3]]
    }

    /// Velocity and density gradients of cell `i` from the last macroscopic pass.
    pub fn gradient(&self, i: usize) -> Gradients<f64> {
        let pos = self.coords(i);
        let center = self.vel(i);
        let own = self.mac[i][0];
        let mut g = Gradients::zero();
        for axis in 0..3 {
            let (m, p) = (self.nb(&pos, axis, -1), self.nb(&pos, axis, 1));
            let as_neighbor = |nb: Nb| match nb {
                Nb::Cell(j, offset) => {
                    // The image carries the same momentum at the shifted density.
                    let rho = 1.0 + self.mac[j][0];
                    let scale = if offset == 0.0 {
                        1.0
                    } else {
                        rho / (rho + offset)
                    };
                    Neighbor::Fluid {
                        drho: self.mac[j][0] + offset,
                        u: self.vel(j).map(|v| v * scale),
                    }
                }
                Nb::Wall(u_wall) => Neighbor::Solid { u_wall },
            };
            let (nm, np) = (as_neighbor(m), as_neighbor(p));
            g.rho[axis] = density_slope(own, &nm, &np);
            let walls = matches!(m, Nb::Wall(_)) || matches!(p, Nb::Wall(_));
            g.u[axis] = if !walls || self.wall_grad == WallGrad::Spec {
                gradient_row(&self.lat, &center, &nm, &np)
            } else {
                self.wall_row(axis, &center, m, p)
            };
        }
        g
    }

    /// The alternative stencils of a row with at least one wall.
    fn wall_row(&self, axis: usize, c: &[f64; 3], m: Nb, p: Nb) -> [f64; 3] {
        match (self.wall_grad, m, p) {
            (WallGrad::FullCell, m, p) => {
                let val = |nb: Nb| match nb {
                    Nb::Cell(j, _) => self.vel(j),
                    Nb::Wall(w) => w,
                };
                let (um, up) = (val(m), val(p));
                [0, 1, 2].map(|b| (up[b] - um[b]) * 0.5)
            }
            (WallGrad::FluidOnly, Nb::Wall(_), Nb::Cell(j, _)) => {
                // (-3 u0 + 4 u1 - u2) / 2 when a second fluid cell exists, else u1 - u0.
                let u1 = self.vel(j);
                match self.nb(&self.coords(j), axis, 1) {
                    Nb::Cell(jj, _) => {
                        let u2 = self.vel(jj);
                        [0, 1, 2].map(|b| (-3.0 * c[b] + 4.0 * u1[b] - u2[b]) * 0.5)
                    }
                    Nb::Wall(_) => [0, 1, 2].map(|b| u1[b] - c[b]),
                }
            }
            (WallGrad::FluidOnly, Nb::Cell(j, _), Nb::Wall(_)) => {
                let u1 = self.vel(j);
                match self.nb(&self.coords(j), axis, -1) {
                    Nb::Cell(jj, _) => {
                        let u2 = self.vel(jj);
                        [0, 1, 2].map(|b| (3.0 * c[b] - 4.0 * u1[b] + u2[b]) * 0.5)
                    }
                    Nb::Wall(_) => [0, 1, 2].map(|b| c[b] - u1[b]),
                }
            }
            (WallGrad::FluidOnly, _, _) => [0.0; 3],
            (WallGrad::CellMean, Nb::Wall(w), Nb::Cell(j, _)) => {
                let u1 = self.vel(j);
                [0, 1, 2].map(|b| -1.5 * w[b] + 1.25 * c[b] + 0.25 * u1[b])
            }
            (WallGrad::CellMean, Nb::Cell(j, _), Nb::Wall(w)) => {
                let u1 = self.vel(j);
                [0, 1, 2].map(|b| 1.5 * w[b] - 1.25 * c[b] - 0.25 * u1[b])
            }
            (WallGrad::CellMean, Nb::Wall(lo), Nb::Wall(hi)) => {
                [0, 1, 2].map(|b| (hi[b] - lo[b]) * 0.5)
            }
            (WallGrad::CellMean, _, _) => unreachable!("rows without a wall use the spec"),
            (WallGrad::Spec, _, _) => unreachable!("handled by the caller"),
        }
    }

    fn collide_cell(&self, i: usize) -> [f64; Q] {
        let mut owned = self.cols[self.col_of[i] as usize];
        if let Some(rule) = &self.wall_blend {
            if let Some(ut) = self.wall_tangential_speed(i) {
                owned = owned.with_sigma(rule.sigma(owned.sigma, ut));
            }
        }
        let col = &owned;
        let grad = if col.has_grad {
            self.gradient(i)
        } else {
            Gradients::zero()
        };
        match self.engine {
            Engine::Own => collide(&self.lat, &self.f[i], &grad, &self.cell_force(), col).f,
            Engine::Reference => {
                let par = Params {
                    nu: col.nu,
                    bulk_ratio: col.bulk_ratio,
                    omega2: col.omega2,
                    sigma: col.sigma,
                    c_wale: 0.0,
                    galilean_correction: col.galilean,
                    fd_defect: col.fd_defect,
                    ..Params::new(col.nu, col.bulk_ratio)
                };
                let g = col.has_grad.then_some(&grad);
                lbm_ref::collide(&self.lat, &self.f[i], g, &self.cell_force(), &par).f
            }
        }
    }

    /// The wall that owns a link leaving the box along the axes `out`: its axis, its side
    /// (-1 or +1) and its velocity.
    fn owner(&self, out: &[i32; 3]) -> (usize, i32, [f64; 3]) {
        let mut best: Option<(usize, i32, [f64; 3])> = None;
        for a in 0..3 {
            if out[a] == 0 {
                continue;
            }
            let AxisBc::Walls { lo, hi } = self.bc[a] else {
                continue;
            };
            let w = if out[a] < 0 { lo } else { hi };
            best = Some(match best {
                None => (a, out[a], w),
                // The lower axis keeps the link only when it moves and the higher does not.
                Some(low) if low.2 != [0.0; 3] && w == [0.0; 3] => low,
                Some(_) => (a, out[a], w),
            });
        }
        best.expect("a link that leaves the box crosses a wall")
    }

    /// The value that returns in direction `opp(q)` when the direction-`q` value `value` of a
    /// cell with density `rho` hits a wall moving with `u_w`.
    fn bounce(&self, value: f64, q: usize, rho: f64, u_w: &[f64; 3]) -> f64 {
        let u_w = u_w.map(|v| v * self.wall_term_scale);
        match self.wall_term {
            WallTerm::Linear | WallTerm::LinearRho1 | WallTerm::Frame { .. } => {
                let rho = if self.wall_term == WallTerm::LinearRho1 {
                    1.0
                } else {
                    rho
                };
                let mut cu = 0.0;
                for a in 0..3 {
                    match C[q][a] {
                        1 => cu += u_w[a],
                        -1 => cu -= u_w[a],
                        _ => {}
                    }
                }
                value - (self.lat.w[q] * rho * cu) * 6.0
            }
            WallTerm::ExactOdd => {
                value - rho * (unit_equilibrium(&u_w, q) - unit_equilibrium(&u_w, OPP[q]))
            }
        }
    }

    /// [`WallTerm::Frame`]: the nine values of cell `i` that return from the wall on `axis`
    /// at `side`, indexed by direction number; the other entries are zero.
    #[allow(clippy::too_many_arguments)]
    fn frame_reflect(
        &self,
        post: &[f64; Q],
        rho: f64,
        axis: usize,
        side: i32,
        u_w: &[f64; 3],
        first: bool,
        second: bool,
    ) -> [f64; Q] {
        let (t1, t2) = ((axis + 1) % 3, (axis + 2) % 3);
        let dir = |n: i32, a: i32, b: i32| {
            let mut c = [0i32; 3];
            c[axis] = n;
            c[t1] = a;
            c[t2] = b;
            lbm_core::dir_index(c[0], c[1], c[2])
        };
        // g[a][b]: values travelling towards the wall with tangential velocities a - 1, b - 1.
        let mut g = [[0.0; 3]; 3];
        for (a, row) in g.iter_mut().enumerate() {
            for (b, v) in row.iter_mut().enumerate() {
                // Full populations: the transform is not homogeneous in the deviations.
                let q = dir(side, a as i32 - 1, b as i32 - 1);
                *v = post[q] + self.lat.w[q];
            }
        }
        // One tangential axis: (g-, g0, g+) to the three values with the mirrored moments.
        // `w0` is the equilibrium share of the line in the wall-bound mass at rest, used by
        // the variant that keeps the first moment of the linear rule.
        let line = |v: [f64; 3], u: f64, m0_rest: f64| -> [f64; 3] {
            let u = u * self.wall_term_scale;
            let m0 = v[0] + v[1] + v[2];
            let m1 = v[2] - v[0];
            let m2 = v[2] + v[0];
            let n1 = if first {
                2.0 * u * m0 - m1
            } else {
                2.0 * u * m0_rest - m1
            };
            let n2 = if second {
                4.0 * u * u * m0 - 4.0 * u * m1 + m2
            } else {
                m2
            };
            [(n2 - n1) * 0.5, m0 - n2, (n2 + n1) * 0.5]
        };
        // Wall-bound mass at rest of a line with the other tangential velocity fixed:
        // rho * W(normal) * W(other) = rho / 6 * W(other).
        let w1 = [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0];
        // Along t1 for each b, then along t2 for each a.
        let mut h = [[0.0; 3]; 3];
        for b in 0..3 {
            let out = line([g[0][b], g[1][b], g[2][b]], u_w[t1], rho / 6.0 * w1[b]);
            for a in 0..3 {
                h[a][b] = out[a];
            }
        }
        let mut res = [0.0; Q];
        for a in 0..3 {
            let out = line(h[a], u_w[t2], rho / 6.0 * w1[a]);
            for (b, v) in out.iter().enumerate() {
                let q = dir(-side, a as i32 - 1, b as i32 - 1);
                res[q] = v - self.lat.w[q];
            }
        }
        res
    }

    fn pull(&self, i: usize, post: &[[f64; Q]], dst: &mut [f64; Q]) {
        if self.solid[i] {
            *dst = [0.0; Q];
            return;
        }
        let pos = self.coords(i);
        let rho = 1.0 + self.mac[i][0];
        let mut frame: [Option<[f64; Q]>; 6] = [None; 6];
        let mut shift: [Option<[f64; 3]>; 6] = [None; 6];
        for q in 0..Q {
            let c = C[OPP[q]];
            let mut p = pos;
            let mut out = [0i32; 3];
            let mut offset = 0.0;
            for a in 0..3 {
                let n = self.n[a] as i64;
                let v = pos[a] as i64 + i64::from(c[a]);
                if v < 0 || v >= n {
                    match self.bc[a] {
                        AxisBc::Periodic => {
                            p[a] = v.rem_euclid(n) as usize;
                            offset += if v < 0 { self.jump[a] } else { -self.jump[a] };
                        }
                        AxisBc::Walls { .. } => out[a] = if v < 0 { -1 } else { 1 },
                    }
                } else {
                    p[a] = v as usize;
                }
            }
            dst[q] = if out == [0; 3] {
                let src = self.index(p[0], p[1], p[2]);
                if self.solid[src] {
                    dst[q] = post[i][OPP[q]];
                    continue;
                }
                let value = post[src][q];
                if offset == 0.0 {
                    value
                } else {
                    value + self.lat.w[q] * offset
                }
            } else {
                let (axis, side, u_w) = self.owner(&out);
                match self.wall_term {
                    WallTerm::Frame { first, second }
                        if u_w != [0.0; 3]
                            && !(self.frame_skips_corners
                                && self.touches_other_wall(&pos, axis)) =>
                    {
                        let k = 2 * axis + usize::from(side > 0);
                        let r = frame[k].get_or_insert_with(|| {
                            self.frame_reflect(&post[i], rho, axis, side, &u_w, first, second)
                        });
                        r[q]
                    }
                    _ => {
                        let k = 2 * axis + usize::from(side > 0);
                        let d =
                            *shift[k].get_or_insert_with(|| self.wall_shift(&pos, i, axis, side));
                        let u_eff = [u_w[0] + d[0], u_w[1] + d[1], u_w[2] + d[2]];
                        self.bounce(post[i][OPP[q]], OPP[q], rho, &u_eff)
                    }
                }
            };
        }
    }

    /// One time step.
    pub fn step(&mut self) {
        let par = self.parallel && self.cells() >= PARALLEL_MIN_CELLS;

        let mut mac = std::mem::take(&mut self.mac);
        {
            let f = &self.f;
            let force = self.cell_force();
            let job = |(i, m): (usize, &mut [f64; 4])| {
                let (drho, u) = lbm_ref::macroscopic(&f[i], &force);
                *m = [drho, u[0], u[1], u[2]];
            };
            if par {
                mac.par_iter_mut().enumerate().for_each(job);
            } else {
                mac.iter_mut().enumerate().for_each(job);
            }
        }
        self.mac = mac;

        let mut post = std::mem::take(&mut self.post);
        {
            let job = |(i, out): (usize, &mut [f64; Q])| *out = self.collide_cell(i);
            if par {
                post.par_iter_mut().enumerate().for_each(job);
            } else {
                post.iter_mut().enumerate().for_each(job);
            }
        }

        let mut f = std::mem::take(&mut self.f);
        {
            let job = |(i, dst): (usize, &mut [f64; Q])| self.pull(i, &post, dst);
            if par {
                f.par_iter_mut().enumerate().for_each(job);
            } else {
                f.iter_mut().enumerate().for_each(job);
            }
        }
        self.f = f;
        self.post = post;
        self.accel_prev = self.accel;
        self.steps += 1;
    }

    /// Runs `steps` time steps.
    pub fn run(&mut self, steps: usize) {
        for _ in 0..steps {
            self.step();
        }
    }
}

impl Stepper for StabSim {
    fn dims(&self) -> [usize; 3] {
        self.n
    }

    fn pops(&self) -> &[[f64; Q]] {
        &self.f
    }

    fn pops_mut(&mut self) -> &mut [[f64; Q]] {
        &mut self.f
    }

    fn advance(&mut self) {
        self.step();
    }
}

impl Stepper for lbm_bc::BoxSim {
    fn dims(&self) -> [usize; 3] {
        lbm_bc::BoxSim::dims(self)
    }

    fn pops(&self) -> &[[f64; Q]] {
        self.populations()
    }

    fn pops_mut(&mut self) -> &mut [[f64; Q]] {
        self.populations_mut()
    }

    fn advance(&mut self) {
        self.step();
    }
}
