//! A dense periodic box of cells: the reference time stepper.
//!
//! One step follows `docs/DESIGN.md` section 4.3. The macroscopic pass stores the density
//! deviation and the velocity of every cell. Then each fluid cell takes the velocity and
//! density gradients from its neighbours' macroscopic values, collides, and its 27
//! post-collision values move to the neighbouring cells by the push rule of
//! `docs/spec/layout.md` section 6, with half-way bounce-back at solid cells.
//!
//! There are no patches here: the box is a plain `nx * ny * nz` array, periodic in every
//! direction, and a cell holds its 27 deviations together.

use std::fmt;

use lbm_core::force::{Force, ForceError, ForceStep};
use lbm_core::{C, FLAG_FLUID, OPP, Q, is_solid, wall_index};
use rayon::prelude::*;

use crate::collide::{Params, collide, macroscopic};
use crate::force::CellForce;
use crate::dd::Dd;
use crate::gradient::{Gradients, Neighbor, density_slope, gradient_row};
use crate::lattice::Lattice;
use crate::real::Real;

/// Errors from building a [`Sim`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimError {
    /// A box dimension is zero.
    EmptyBox,
    /// The wall-velocity table already has 254 rows.
    WallTableFull,
    /// The flag does not name a row of the wall-velocity table. Flag 255 (inactive cells) is
    /// not supported by this simulator.
    BadFlag(u8),
    /// The cell coordinates lie outside the box.
    OutOfRange,
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SimError::EmptyBox => write!(f, "box dimensions must be at least 1"),
            SimError::WallTableFull => write!(f, "the wall-velocity table holds at most 254 rows"),
            SimError::BadFlag(v) => write!(f, "cell flag {v} is not fluid or a defined wall"),
            SimError::OutOfRange => write!(f, "cell coordinates outside the box"),
        }
    }
}

impl std::error::Error for SimError {}

/// Dense periodic box.
pub struct Sim<R: Real> {
    n: [usize; 3],
    lat: Lattice<R>,
    params: Params<R>,
    /// The body force of the next steps and of the last one (`docs/spec/force.md` 2.1), the
    /// level of the box (the cell width `2^-level` of [`ForceStep`]) and the frame offset of
    /// cell (0, 0, 0) in cells (F-D2): cell `c` has the centre `((c + offset) + 1/2) 2^-level`.
    force_now: Force,
    force_prev: Force,
    force_level: usize,
    force_offset: [i32; 3],
    use_gradient: bool,
    flags: Vec<u8>,
    walls: Vec<[R; 3]>,
    /// Pre-collision deviations at the current time.
    f: Vec<[R; Q]>,
    /// Scratch buffer of the same size.
    scratch: Vec<[R; Q]>,
    /// `[drho, u_x, u_y, u_z]` from the last macroscopic pass.
    mac: Vec<[R; 4]>,
    steps: u64,
}

/// Boxes with fewer cells are stepped on the calling thread: handing a few dozen cells to the
/// thread pool costs more than computing them.
const PARALLEL_MIN_CELLS: usize = 2048;

/// Calls `f(i, &mut buf[i])` for every element, in parallel when the buffer is large.
fn for_each_cell<T: Send>(buf: &mut [T], f: impl Fn(usize, &mut T) + Sync) {
    if buf.len() < PARALLEL_MIN_CELLS {
        buf.iter_mut().enumerate().for_each(|(i, v)| f(i, v));
    } else {
        buf.par_iter_mut().enumerate().for_each(|(i, v)| f(i, v));
    }
}

/// Half-way bounce-back at a wall moving with `u_w`: the value that returns to the sending
/// cell in the opposite direction when its direction-`q` value hits a solid cell.
fn bounce<R: Real>(lat: &Lattice<R>, value: R, q: usize, rho: R, u_w: &[R; 3]) -> R {
    let mut cu = R::zero();
    for a in 0..3 {
        match C[q][a] {
            1 => cu = cu + u_w[a],
            -1 => cu = cu - u_w[a],
            _ => {}
        }
    }
    value - (lat.w[q] * rho * cu).mul_int(6)
}

impl<R: Real> Sim<R> {
    /// A box of fluid at rest with density 1.
    pub fn new(nx: usize, ny: usize, nz: usize, params: Params<R>) -> Result<Self, SimError> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(SimError::EmptyBox);
        }
        let cells = nx * ny * nz;
        Ok(Sim {
            n: [nx, ny, nz],
            lat: Lattice::new(),
            params,
            force_now: Force::NONE,
            force_prev: Force::NONE,
            force_level: 0,
            force_offset: [0; 3],
            use_gradient: true,
            flags: vec![FLAG_FLUID; cells],
            walls: vec![[R::zero(); 3]],
            f: vec![[R::zero(); Q]; cells],
            scratch: vec![[R::zero(); Q]; cells],
            mac: vec![[R::zero(); 4]; cells],
            steps: 0,
        })
    }

    /// Box dimensions.
    pub fn dims(&self) -> [usize; 3] {
        self.n
    }

    /// Number of cells.
    pub fn cells(&self) -> usize {
        self.f.len()
    }

    /// Steps taken so far.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Lattice constants in this simulator's number type.
    pub fn lattice(&self) -> &Lattice<R> {
        &self.lat
    }

    /// Collision parameters.
    pub fn params(&self) -> &Params<R> {
        &self.params
    }

    /// Collision parameters, for changing them between steps.
    pub fn params_mut(&mut self) -> &mut Params<R> {
        &mut self.params
    }

    /// The body force of the next steps (`docs/spec/force.md` 2.1), in the units of the box's
    /// level ([`Force::at_level`]). Each step makes its [`ForceStep`] from it and the force of
    /// the step before, which every step then takes over. Refused when a half-step matrix of
    /// it is singular.
    pub fn set_force(&mut self, now: Force) -> Result<(), ForceError> {
        ForceStep::new(&now, &now, self.force_level)?;
        self.force_now = now;
        Ok(())
    }

    /// The force of the last step, half of which the populations still carry (zero at the
    /// start of a run, force.md 2.1): to continue a run from its state.
    pub fn set_force_prev(&mut self, prev: Force) -> Result<(), ForceError> {
        ForceStep::new(&prev, &prev, self.force_level)?;
        self.force_prev = prev;
        Ok(())
    }

    /// The force of the last step ([`Sim::set_force_prev`]).
    pub fn force_prev(&self) -> Force {
        self.force_prev
    }

    /// The level of the box (the cell width `2^-level` of the force positions, default 0) and
    /// the frame offset of cell (0, 0, 0) in cells of the level (default 0, `force.md` 2.4).
    pub fn set_force_frame(&mut self, level: usize, offset: [i32; 3]) {
        self.force_level = level;
        self.force_offset = offset;
    }

    /// The force step of the next step: [`Sim::set_force`] after the force of the last step.
    pub fn force_step(&self) -> ForceStep {
        ForceStep::new(&self.force_now, &self.force_prev, self.force_level)
            .expect("the forces were checked when they were set")
    }

    /// The force of cell `i` in the step `step`.
    fn cell_force(&self, step: &ForceStep, i: usize) -> CellForce<R> {
        let c = self.coords(i);
        let x = [0, 1, 2].map(|a| ((c[a] as i32 + self.force_offset[a]) as f64 + 0.5) * step.cell);
        CellForce::of(step, x)
    }

    /// Switches the gradient inputs of the collision on or off (`has_grad`).
    pub fn set_gradient_enabled(&mut self, on: bool) {
        self.use_gradient = on;
    }

    /// Cell index of the coordinates `(x, y, z)`.
    pub fn index(&self, x: usize, y: usize, z: usize) -> usize {
        debug_assert!(x < self.n[0] && y < self.n[1] && z < self.n[2]);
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

    /// Index of the cell at offset `d` from cell `i`, with periodic wrap.
    fn shifted(&self, i: usize, d: [i32; 3]) -> usize {
        let c = self.coords(i);
        let w = |a: usize| (c[a] as i64 + i64::from(d[a])).rem_euclid(self.n[a] as i64) as usize;
        self.index(w(0), w(1), w(2))
    }

    /// Adds a row to the wall-velocity table and returns the cell flag that selects it.
    /// Flag 1 always exists and is the wall at rest.
    pub fn add_wall(&mut self, velocity: [R; 3]) -> Result<u8, SimError> {
        if self.walls.len() >= 254 {
            return Err(SimError::WallTableFull);
        }
        self.walls.push(velocity);
        Ok(self.walls.len() as u8)
    }

    /// Makes the cell solid (`flag` in `1..=254`, a wall-table row plus one) or fluid
    /// (`flag == 0`). Its populations are reset to rest.
    pub fn set_flag(&mut self, x: usize, y: usize, z: usize, flag: u8) -> Result<(), SimError> {
        if x >= self.n[0] || y >= self.n[1] || z >= self.n[2] {
            return Err(SimError::OutOfRange);
        }
        if flag != FLAG_FLUID && !(is_solid(flag) && wall_index(flag) < self.walls.len()) {
            return Err(SimError::BadFlag(flag));
        }
        let i = self.index(x, y, z);
        self.flags[i] = flag;
        self.f[i] = [R::zero(); Q];
        Ok(())
    }

    /// Flag of a cell.
    pub fn flag(&self, i: usize) -> u8 {
        self.flags[i]
    }

    /// Sets every fluid cell to the equilibrium of the density and velocity returned by
    /// `state(x, y, z)`.
    pub fn set_equilibrium(&mut self, state: impl Fn(usize, usize, usize) -> (R, [R; 3]) + Sync) {
        let (n, lat, flags) = (self.n, &self.lat, &self.flags);
        for_each_cell(&mut self.f, |i, cell| {
            if flags[i] == FLAG_FLUID {
                let (x, y, z) = (i % n[0], (i / n[0]) % n[1], i / (n[0] * n[1]));
                let (rho, u) = state(x, y, z);
                *cell = crate::collide::equilibrium(lat, rho, &u);
            }
        });
    }

    /// Pre-collision deviations of every cell at the current time.
    pub fn populations(&self) -> &[[R; Q]] {
        &self.f
    }

    /// Mutable access to the deviations, for custom initial conditions.
    pub fn populations_mut(&mut self) -> &mut [[R; Q]] {
        &mut self.f
    }

    /// `[drho, u_x, u_y, u_z]` of one cell: computed from its populations for a fluid cell,
    /// zero density deviation and the wall velocity for a solid cell.
    fn macro_of(&self, step: &ForceStep, i: usize) -> [R; 4] {
        let flag = self.flags[i];
        if flag == FLAG_FLUID {
            let (drho, u) = macroscopic(&self.f[i], &self.cell_force(step, i));
            [drho, u[0], u[1], u[2]]
        } else {
            let w = self.walls[wall_index(flag)];
            [R::zero(), w[0], w[1], w[2]]
        }
    }

    /// Density deviation and velocity of every cell at the current time.
    pub fn macroscopic(&self) -> Vec<[R; 4]> {
        let mut mac = vec![[R::zero(); 4]; self.cells()];
        let step = self.force_step();
        for_each_cell(&mut mac, |i, m| *m = self.macro_of(&step, i));
        mac
    }

    /// Sum of the density deviation and of the momentum `j` over the fluid cells, accumulated
    /// in double-double so the sum itself adds no rounding error.
    pub fn totals(&self) -> (Dd, [Dd; 3]) {
        let mut mass = Dd::ZERO;
        let mut mom = [Dd::ZERO; 3];
        for (i, cell) in self.f.iter().enumerate() {
            if self.flags[i] != FLAG_FLUID {
                continue;
            }
            for (q, v) in cell.iter().enumerate() {
                let v = v.to_dd();
                mass = mass + v;
                for a in 0..3 {
                    match C[q][a] {
                        1 => mom[a] = mom[a] + v,
                        -1 => mom[a] = mom[a] - v,
                        _ => {}
                    }
                }
            }
        }
        (mass, mom)
    }

    /// Phase 1: the macroscopic pass.
    fn macro_pass(&mut self, step: &ForceStep) {
        let mut mac = std::mem::take(&mut self.mac);
        for_each_cell(&mut mac, |i, m| *m = self.macro_of(step, i));
        self.mac = mac;
    }

    /// The neighbour of cell `i` one step along `axis` in direction `dir`, as seen by the
    /// velocity gradient.
    fn neighbor(&self, i: usize, axis: usize, dir: i32) -> Neighbor<R> {
        let mut d = [0; 3];
        d[axis] = dir;
        let n = self.shifted(i, d);
        let u = [self.mac[n][1], self.mac[n][2], self.mac[n][3]];
        if is_solid(self.flags[n]) {
            Neighbor::Solid { u_wall: u }
        } else {
            Neighbor::Fluid {
                drho: self.mac[n][0],
                u,
            }
        }
    }

    /// Velocity and density gradients at cell `i` from the macroscopic values stored by the
    /// last macroscopic pass (spec section 7).
    pub fn gradient(&self, i: usize) -> Gradients<R> {
        let center = [self.mac[i][1], self.mac[i][2], self.mac[i][3]];
        let mut g = Gradients::zero();
        for axis in 0..3 {
            let (minus, plus) = (self.neighbor(i, axis, -1), self.neighbor(i, axis, 1));
            g.u[axis] = gradient_row(&self.lat, &center, &minus, &plus);
            g.rho[axis] = density_slope(self.mac[i][0], &minus, &plus);
        }
        g
    }

    /// Gradient and collision of fluid cell `i`.
    fn collide_cell(&self, step: &ForceStep, i: usize) -> [R; Q] {
        let grad = if self.use_gradient {
            Some(self.gradient(i))
        } else {
            None
        };
        collide(
            &self.lat,
            &self.f[i],
            grad.as_ref(),
            &self.cell_force(step, i),
            &self.params,
        )
        .f
    }

    /// One time step. Cells are processed in parallel; the result does not depend on the
    /// number of threads.
    pub fn step(&mut self) {
        let step = self.force_step();
        self.macro_pass(&step);

        // Collide every fluid cell into the scratch buffer.
        let mut post = std::mem::take(&mut self.scratch);
        for_each_cell(&mut post, |i, out| {
            if self.flags[i] == FLAG_FLUID {
                *out = self.collide_cell(&step, i);
            }
        });

        // The push rule read from the receiving side: slot (i, q) is filled by the cell at
        // i - c_q, or, when that cell is solid, by cell i's own direction-opp(q) value
        // bouncing back from it.
        let mut f = std::mem::take(&mut self.f);
        for_each_cell(&mut f, |i, dst| {
            if self.flags[i] != FLAG_FLUID {
                return;
            }
            let rho = R::one() + self.mac[i][0];
            for q in 0..Q {
                let src = self.shifted(i, C[OPP[q]]);
                let flag = self.flags[src];
                dst[q] = if is_solid(flag) {
                    bounce(
                        &self.lat,
                        post[i][OPP[q]],
                        OPP[q],
                        rho,
                        &self.walls[wall_index(flag)],
                    )
                } else {
                    post[src][q]
                };
            }
        });
        self.f = f;
        self.scratch = post;
        self.force_prev = self.force_now;
        self.steps += 1;
    }

    /// One time step written exactly as the push rule of `docs/spec/layout.md` section 6,
    /// one cell after the other. Gives the same bits as [`Sim::step`].
    pub fn step_push_serial(&mut self) {
        let step = self.force_step();
        self.macro_pass(&step);
        let mut next = std::mem::take(&mut self.scratch);
        for i in 0..self.cells() {
            if self.flags[i] != FLAG_FLUID {
                continue;
            }
            let out = self.collide_cell(&step, i);
            let rho = R::one() + self.mac[i][0];
            for q in 0..Q {
                let target = self.shifted(i, C[q]);
                let flag = self.flags[target];
                if is_solid(flag) {
                    next[i][OPP[q]] =
                        bounce(&self.lat, out[q], q, rho, &self.walls[wall_index(flag)]);
                } else {
                    next[target][q] = out[q];
                }
            }
        }
        self.scratch = std::mem::replace(&mut self.f, next);
        self.force_prev = self.force_now;
        self.steps += 1;
    }

    /// Runs `steps` time steps.
    pub fn run(&mut self, steps: usize) {
        for _ in 0..steps {
            self.step();
        }
    }
}
