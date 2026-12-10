//! The stepper: a box of fluid cells with a boundary condition on each face.
//!
//! One step is that of `lbm_ref::Sim` (`docs/DESIGN.md` section 4.3) with three additions
//! from `docs/spec/boundary.md`:
//!
//! 1. the neighbour of a cell across a face of the box is a boundary cell whose macroscopic
//!    values follow from the condition of the face (section 5 of the spec), so the gradient
//!    stencil of the collision is the one of `lbm-ref`;
//! 2. after the collision the absorbing layer pulls the populations of its cells towards
//!    the target state (section 8);
//! 3. a value that left the box through a face is answered by the link rule of the face
//!    (section 4), and what crossed each face is counted (section 9).
//!
//! The box has no boundary cells in memory: their values are functions of the adjacent
//! fluid cell and of the prescribed values, and are evaluated where they are needed.

use std::fmt;

use lbm_core::{C, FLAG_FLUID, OPP, Q, dir_index, is_solid, wall_index};
use lbm_ref::{CellForce, Dd, Gradients, Lattice, Neighbor, Params, collide, equilibrium, gradient_row};
use rayon::prelude::*;

use crate::face::{Condition, Face, Prescribed, Source};
use crate::flow::{DuctState, FlowControl, FlowGoal, FlowState, Law};
use crate::pml::{Pml, PmlOptions};
use crate::refdist::RefDist;
use crate::sponge::{Layer, Sponge, SpongeMode};

/// Errors from building or configuring a [`BoxSim`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BcError {
    /// A box dimension is zero.
    EmptyBox,
    /// Only one of the two faces of this axis is periodic.
    PeriodicPair(usize),
    /// The wall-velocity table already has 254 rows.
    WallTableFull,
    /// The flag does not name a row of the wall-velocity table.
    BadFlag(u8),
    /// The cell coordinates lie outside the box.
    OutOfRange,
    /// The face is not a wall.
    NotAWall(Face),
    /// A strength of the absorbing layer outside `0..=1`, or a negative added viscosity.
    BadSponge(f64),
    /// The face cannot hold a mass flow: it is not a velocity, pressure or outflow face, or
    /// the time constant is not positive.
    BadFlowControl,
}

impl fmt::Display for BcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BcError::EmptyBox => write!(f, "box dimensions must be at least 1"),
            BcError::PeriodicPair(a) => {
                write!(f, "axis {a}: both faces must be periodic or neither")
            }
            BcError::WallTableFull => write!(f, "the wall-velocity table holds at most 254 rows"),
            BcError::BadFlag(v) => write!(f, "cell flag {v} is not fluid or a defined wall"),
            BcError::OutOfRange => write!(f, "cell coordinates outside the box"),
            BcError::NotAWall(face) => write!(f, "face {face:?} is not a wall"),
            BcError::BadFlowControl => write!(
                f,
                "a mass flow can be held on a velocity, pressure or outflow face (or along a \
                 periodic axis) with a positive time constant"
            ),
            BcError::BadSponge(v) => write!(
                f,
                "absorbing layer: strength must lie in 0..=1 and added viscosity must not be \
                 negative (got {v})"
            ),
        }
    }
}

impl std::error::Error for BcError {}

/// The rule of a velocity face.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VelocityRule {
    /// The boundary cell sends what the fluid cell next to it holds after the collision,
    /// with the equilibrium part moved to the velocity `2 u_w - u` and the density
    /// `rho + drho_n`. The rule of the spec.
    Shift,
    /// Bounce-back with the odd part of the reference distribution,
    /// `f*_opp(q) + rho_w (G_q - G_opp(q))`. For comparison: the rule of the table in
    /// DESIGN 4.11 with a velocity term that keeps a uniform flow exactly.
    Reflect,
    /// Bounce-back with the term of the wall rule, `6 w_q rho_w (c_q . u_w)`. For
    /// comparison: the linear part of [`VelocityRule::Reflect`] without the body force.
    Linear,
}

/// The rule of a pressure face.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PressureRule {
    /// The boundary cell sends what the fluid cell next to it holds after the collision,
    /// with the equilibrium part moved to the density `2 rho_w - rho` and the velocity
    /// `u + u_n`. The rule of the spec.
    Shift,
    /// Anti-bounce-back, `-f*_opp(q) + rho_w (G_q + G_opp(q))`. For comparison: the rule of
    /// the table in DESIGN 4.11. It reverses the viscous stress on the face, and a
    /// prescribed velocity gradient is ignored.
    AntiBounceBack,
}

/// The rule of a far-field face.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FarFieldRule {
    /// The boundary cell sends what the fluid cell next to it holds after the collision,
    /// with the equilibrium part moved to the prescribed density and velocity. The rule of
    /// the spec.
    Shift,
    /// The boundary cell sends the reference distribution of the prescribed state and
    /// nothing else. For comparison: the rule of the table in DESIGN 4.11.
    Equilibrium,
}

/// Mass and momentum that entered the box, as sums of population deviations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tally {
    /// Mass gained by the box.
    pub mass: Dd,
    /// Momentum gained by the box. It is the momentum of the deviations `f - w`: the
    /// reference pressure 1/3 on the face is not in it.
    pub momentum: [Dd; 3],
}

impl Tally {
    /// Nothing counted.
    pub const ZERO: Tally = Tally {
        mass: Dd::ZERO,
        momentum: [Dd::ZERO; 3],
    };

    fn add(&mut self, value: Dd, c: [i32; 3]) {
        self.mass = self.mass + value;
        for a in 0..3 {
            match c[a] {
                1 => self.momentum[a] = self.momentum[a] + value,
                -1 => self.momentum[a] = self.momentum[a] - value,
                _ => {}
            }
        }
    }

    /// Sum of two tallies.
    pub fn plus(&self, other: &Tally) -> Tally {
        Tally {
            mass: self.mass + other.mass,
            momentum: [0, 1, 2].map(|a| self.momentum[a] + other.momentum[a]),
        }
    }
}

impl Default for Tally {
    fn default() -> Self {
        Tally::ZERO
    }
}

/// What entered the box since the counters were last reset (section 9 of the spec).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Counters {
    /// Through each face, in the order of [`Face::ALL`]. Links through edges and corners
    /// are counted on the face that owns them.
    pub faces: [Tally; 6],
    /// From solid cells inside the box.
    pub solids: Tally,
    /// From the absorbing layer.
    pub sponge: Tally,
    /// From the collision: the momentum given by the body force, and the rounding error of
    /// the collision in mass and momentum. Counted only in audit mode.
    pub collision: Tally,
    /// Steps counted.
    pub steps: u64,
}

impl Counters {
    /// Sum over all sources.
    pub fn total(&self) -> Tally {
        let mut t = self.solids.plus(&self.sponge).plus(&self.collision);
        for f in &self.faces {
            t = t.plus(f);
        }
        t
    }
}

/// The density of a neighbour as the density-gradient stencil sees it.
#[derive(Clone, Copy)]
enum RhoNb {
    /// A value at the centre of the neighbouring cell.
    Cell(f64),
    /// A value on the face between the two cells.
    Face(f64),
    /// The cell's own value (wall: zero normal gradient).
    Own,
}

impl RhoNb {
    fn cell(self, own: f64) -> f64 {
        match self {
            RhoNb::Cell(v) | RhoNb::Face(v) => v,
            RhoNb::Own => own,
        }
    }
}

/// One component of the density gradient (`docs/spec/collision.md` section 7, extended by
/// a face value as in `docs/spec/boundary.md` section 5).
fn rho_slope(lat: &Lattice<f64>, own: f64, minus: RhoNb, plus: RhoNb) -> f64 {
    match (minus, plus) {
        (RhoNb::Face(wm), RhoNb::Face(wp)) => wp - wm,
        (RhoNb::Face(w), p) => -(lat.four_thirds * w) + own + lat.third * p.cell(own),
        (m, RhoNb::Face(w)) => lat.four_thirds * w - own - lat.third * m.cell(own),
        (m, p) => (p.cell(own) - m.cell(own)) * 0.5,
    }
}

/// Boxes with fewer cells are stepped on the calling thread.
const PARALLEL_MIN_CELLS: usize = 2048;

fn for_each_cell<T: Send>(parallel: bool, buf: &mut [T], f: impl Fn(usize, &mut T) + Sync) {
    if !parallel || buf.len() < PARALLEL_MIN_CELLS {
        buf.iter_mut().enumerate().for_each(|(i, v)| f(i, v));
    } else {
        buf.par_iter_mut().enumerate().for_each(|(i, v)| f(i, v));
    }
}

/// Half-way bounce-back at a wall moving with `u_w` (`docs/spec/layout.md` section 6), with
/// the arithmetic of `lbm_ref::Sim`.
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

/// What lies next to a layer cell along an axis.
enum Along {
    Cell(usize),
    /// The mirror image of the cell itself, behind a symmetry face.
    Mirror,
    /// A wall, an open face or a solid cell.
    Nothing,
}

/// A box of fluid cells with a boundary condition on each face.
pub struct BoxSim {
    n: [usize; 3],
    periodic: [bool; 3],
    cond: [Condition; 6],
    /// Owner face of the links that leave through each combination of faces, indexed by
    /// `(ox+1) + 3 (oy+1) + 9 (oz+1)` of the directions `o` in which the link is outside.
    owner: [Face; 27],
    lat: Lattice<f64>,
    params: Params<f64>,
    accel: [f64; 3],
    /// The acceleration of the last step, half of which the populations still carry
    /// (`docs/spec/force.md` 2.1; zero before the first step).
    accel_prev: [f64; 3],
    use_gradient: bool,
    flags: Vec<u8>,
    walls: Vec<[f64; 3]>,
    /// Pre-collision deviations at the current time.
    f: Vec<[f64; Q]>,
    /// Post-collision deviations of the last step.
    post: Vec<[f64; Q]>,
    /// `[drho, u_x, u_y, u_z]` from the last macroscopic pass.
    mac: Vec<[f64; 4]>,
    steps: u64,
    sponge: Option<Sponge>,
    pml: Option<Pml>,
    flow: [Option<FlowState>; 6],
    duct: Option<DuctState>,
    velocity_rule: VelocityRule,
    pressure_rule: PressureRule,
    far_field_rule: FarFieldRule,
    parallel: bool,
    audit: bool,
    /// Mid-step values of the faces with a uniform source, for the step being taken.
    now: [Prescribed; 6],
    /// Reference distributions of the faces whose prescribed velocity is uniform.
    now_ref: [Option<RefDist>; 6],
    /// The step `now` and `now_ref` belong to: the one being taken or the last one taken.
    value_step: u64,
    /// Fluid cells with a link that leaves the box or ends in a solid cell.
    edge_cells: Vec<usize>,
    edge_dirty: bool,
    counters: Counters,
}

impl BoxSim {
    /// A box of `n` fluid cells at rest with density 1 and the conditions `cond`, in the
    /// order of [`Face::ALL`].
    pub fn new(n: [usize; 3], cond: [Condition; 6], params: Params<f64>) -> Result<Self, BcError> {
        if n.contains(&0) {
            return Err(BcError::EmptyBox);
        }
        let mut periodic = [false; 3];
        for a in 0..3 {
            let lo = matches!(cond[2 * a], Condition::Periodic);
            let hi = matches!(cond[2 * a + 1], Condition::Periodic);
            if lo != hi {
                return Err(BcError::PeriodicPair(a));
            }
            periodic[a] = lo;
        }
        let cells = n[0] * n[1] * n[2];
        let mut sim = BoxSim {
            n,
            periodic,
            cond,
            owner: [Face::Xmin; 27],
            lat: Lattice::new(),
            params,
            accel: [0.0; 3],
            accel_prev: [0.0; 3],
            use_gradient: true,
            flags: vec![FLAG_FLUID; cells],
            walls: vec![[0.0; 3]],
            f: vec![[0.0; Q]; cells],
            post: vec![[0.0; Q]; cells],
            mac: vec![[0.0; 4]; cells],
            steps: 0,
            sponge: None,
            pml: None,
            flow: std::array::from_fn(|_| None),
            duct: None,
            velocity_rule: VelocityRule::Shift,
            pressure_rule: PressureRule::Shift,
            far_field_rule: FarFieldRule::Shift,
            parallel: true,
            audit: false,
            now: [Prescribed::default(); 6],
            now_ref: [None; 6],
            value_step: 0,
            edge_cells: Vec::new(),
            edge_dirty: true,
            counters: Counters::default(),
        };
        sim.rebuild_owner();
        Ok(sim)
    }

    /// A box that is periodic in every direction.
    pub fn periodic(n: [usize; 3], params: Params<f64>) -> Result<Self, BcError> {
        Self::new(n, std::array::from_fn(|_| Condition::Periodic), params)
    }

    /// Box dimensions in cells.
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

    /// Lattice constants.
    pub fn lattice(&self) -> &Lattice<f64> {
        &self.lat
    }

    /// Collision parameters.
    pub fn params(&self) -> &Params<f64> {
        &self.params
    }

    /// Collision parameters, for changing them between steps.
    pub fn params_mut(&mut self) -> &mut Params<f64> {
        &mut self.params
    }

    /// The condition on `face`.
    pub fn condition(&self, face: Face) -> &Condition {
        &self.cond[face.index()]
    }

    /// Sets the body-force acceleration of the next steps.
    pub fn set_accel(&mut self, accel: [f64; 3]) {
        self.accel = accel;
    }

    /// Body-force acceleration.
    pub fn accel(&self) -> [f64; 3] {
        self.accel
    }

    /// The force of a cell in the next step: the uniform force of this step and the last one
    /// (`docs/spec/force.md` 2.4).
    fn cell_force(&self) -> CellForce<f64> {
        CellForce::uniform(self.accel_prev, self.accel)
    }

    /// Switches the gradient inputs of the collision on or off (`has_grad`).
    pub fn set_gradient_enabled(&mut self, on: bool) {
        self.use_gradient = on;
    }

    /// Chooses the rule of far-field faces. The default is the rule of the spec.
    pub fn set_far_field_rule(&mut self, rule: FarFieldRule) {
        self.far_field_rule = rule;
    }

    /// Chooses the rule of pressure faces. The default is the rule of the spec.
    pub fn set_pressure_rule(&mut self, rule: PressureRule) {
        self.pressure_rule = rule;
    }

    /// Chooses the rule of velocity faces. The default is the rule of the spec.
    pub fn set_velocity_rule(&mut self, rule: VelocityRule) {
        self.velocity_rule = rule;
    }

    /// Steps the cells on the calling thread only. The result does not depend on it.
    pub fn set_parallel(&mut self, on: bool) {
        self.parallel = on;
    }

    /// In audit mode the collision is counted too ([`Counters::collision`]), so the counters
    /// account for every change of the totals, rounding included.
    pub fn set_audit(&mut self, on: bool) {
        self.audit = on;
    }

    /// Changes the velocity of the wall on `face`.
    pub fn set_wall_velocity(&mut self, face: Face, velocity: [f64; 3]) -> Result<(), BcError> {
        match &mut self.cond[face.index()] {
            Condition::Wall { velocity: v } => *v = velocity,
            _ => return Err(BcError::NotAWall(face)),
        }
        self.rebuild_owner();
        Ok(())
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

    /// Adds a row to the wall-velocity table of solid cells inside the box and returns the
    /// flag that selects it. Flag 1 always exists and is the wall at rest.
    pub fn add_wall(&mut self, velocity: [f64; 3]) -> Result<u8, BcError> {
        if self.walls.len() >= 254 {
            return Err(BcError::WallTableFull);
        }
        self.walls.push(velocity);
        Ok(self.walls.len() as u8)
    }

    /// Makes a cell solid (`flag` in `1..=254`) or fluid (`flag == 0`). Its populations are
    /// reset to rest.
    pub fn set_flag(&mut self, x: usize, y: usize, z: usize, flag: u8) -> Result<(), BcError> {
        if x >= self.n[0] || y >= self.n[1] || z >= self.n[2] {
            return Err(BcError::OutOfRange);
        }
        if flag != FLAG_FLUID && !(is_solid(flag) && wall_index(flag) < self.walls.len()) {
            return Err(BcError::BadFlag(flag));
        }
        let i = self.index(x, y, z);
        self.flags[i] = flag;
        self.f[i] = [0.0; Q];
        self.edge_dirty = true;
        Ok(())
    }

    /// Flag of a cell.
    pub fn flag(&self, i: usize) -> u8 {
        self.flags[i]
    }

    /// Sets every fluid cell to the equilibrium of the density and velocity returned by
    /// `state(x, y, z)`.
    pub fn set_equilibrium(
        &mut self,
        state: impl Fn(usize, usize, usize) -> (f64, [f64; 3]) + Sync,
    ) {
        let (n, lat, flags) = (self.n, &self.lat, &self.flags);
        for_each_cell(self.parallel, &mut self.f, |i, cell| {
            if flags[i] == FLAG_FLUID {
                let (x, y, z) = (i % n[0], (i / n[0]) % n[1], i / (n[0] * n[1]));
                let (rho, u) = state(x, y, z);
                *cell = equilibrium(lat, rho, &u);
            }
        });
    }

    /// Pre-collision deviations of every cell at the current time.
    pub fn populations(&self) -> &[[f64; Q]] {
        &self.f
    }

    /// Mutable access to the deviations, for custom initial conditions.
    pub fn populations_mut(&mut self) -> &mut [[f64; Q]] {
        &mut self.f
    }

    /// Post-collision deviations of the last step, after the absorbing layer acted on them.
    pub fn post_collision(&self) -> &[[f64; Q]] {
        &self.post
    }

    fn macro_of(&self, i: usize) -> [f64; 4] {
        let flag = self.flags[i];
        if flag == FLAG_FLUID {
            let (drho, u) = lbm_ref::macroscopic(&self.f[i], &self.cell_force());
            [drho, u[0], u[1], u[2]]
        } else {
            let w = self.walls[wall_index(flag)];
            [0.0, w[0], w[1], w[2]]
        }
    }

    /// Density deviation and velocity of every cell at the current time.
    pub fn macroscopic(&self) -> Vec<[f64; 4]> {
        let mut mac = vec![[0.0; 4]; self.cells()];
        for_each_cell(self.parallel, &mut mac, |i, m| *m = self.macro_of(i));
        mac
    }

    /// Sum of the density deviation and of the momentum over the fluid cells, in
    /// double-double.
    pub fn totals(&self) -> (Dd, [Dd; 3]) {
        let mut t = Tally::ZERO;
        for (i, cell) in self.f.iter().enumerate() {
            if self.flags[i] == FLAG_FLUID {
                for (q, v) in cell.iter().enumerate() {
                    t.add(Dd::from_f64(*v), C[q]);
                }
            }
        }
        (t.mass, t.momentum)
    }

    /// What entered the box since the last reset.
    pub fn counters(&self) -> &Counters {
        &self.counters
    }

    /// Sets the counters to zero.
    pub fn reset_counters(&mut self) {
        self.counters = Counters::default();
    }

    /// Puts absorbing bands in front of faces. Where bands overlap their strengths and their
    /// added viscosities add. `target` gives the target density deviation and velocity.
    pub fn set_sponge(
        &mut self,
        layers: &[Layer],
        target: Source,
        mode: SpongeMode,
    ) -> Result<(), BcError> {
        let n = self.n;
        let weight = |pos: [usize; 3], pick: fn(&Layer) -> f64| -> f64 {
            layers
                .iter()
                .map(|l| pick(l) * l.weight(pos[l.face.axis()], n[l.face.axis()]))
                .sum()
        };
        self.set_sponge_field(
            |pos| weight(pos, |l| l.sigma_max),
            |pos| weight(pos, |l| l.nu_add),
            target,
            mode,
        )
    }

    /// Sets the absorbing layer from its strength `sigma(cell)` and added viscosity
    /// `nu_add(cell)`, for layers of any shape.
    pub fn set_sponge_field(
        &mut self,
        sigma: impl Fn([usize; 3]) -> f64,
        nu_add: impl Fn([usize; 3]) -> f64,
        target: Source,
        mode: SpongeMode,
    ) -> Result<(), BcError> {
        let cells = self.cells();
        let mut sp = Sponge {
            sigma: vec![0.0; cells],
            nu_add: vec![0.0; cells],
            cells: Vec::new(),
            target,
            mode,
        };
        for i in 0..cells {
            if self.flags[i] != FLAG_FLUID {
                continue;
            }
            let pos = self.coords(i);
            let (s, v) = (sigma(pos), nu_add(pos));
            if !(0.0..=1.0).contains(&s) {
                return Err(BcError::BadSponge(s));
            }
            if v.is_nan() || v < 0.0 {
                return Err(BcError::BadSponge(v));
            }
            sp.sigma[i] = s;
            sp.nu_add[i] = v;
            if s != 0.0 {
                sp.cells.push(i);
            }
        }
        self.sponge = Some(sp);
        Ok(())
    }

    /// Removes the absorbing layer.
    pub fn clear_sponge(&mut self) {
        self.sponge = None;
    }

    /// Strength of the absorbing layer per cell, when there is one.
    pub fn sponge_sigma(&self) -> Option<&[f64]> {
        self.sponge.as_ref().map(|s| s.sigma.as_slice())
    }

    /// Puts matched layers in front of faces (section 8 of the spec). The strength of a
    /// layer depends on the distance from its face only; the layers of the two faces of an
    /// axis add. The strength per step of an axis may not exceed 0.5: stronger layers were
    /// seen to blow up. The added viscosity of a `Layer` is not used here: give it to
    /// [`BoxSim::set_sponge`] with a strength of zero.
    pub fn set_pml(
        &mut self,
        layers: &[Layer],
        target: Source,
        options: PmlOptions,
    ) -> Result<(), BcError> {
        let n = self.n;
        let mut sigma: [Vec<f64>; 3] = std::array::from_fn(|a| vec![0.0; n[a]]);
        for l in layers {
            let a = l.face.axis();
            for (x, s) in sigma[a].iter_mut().enumerate() {
                *s += l.sigma_max * l.weight(x, n[a]);
            }
        }
        if let Some(&s) = sigma
            .iter()
            .flatten()
            .find(|s| !(0.0..=Pml::SIGMA_LIMIT).contains(*s))
        {
            return Err(BcError::BadSponge(s));
        }
        if !(0.0..1.0).contains(&options.leak) {
            return Err(BcError::BadSponge(options.leak));
        }
        if !(0.0..=0.25).contains(&options.smooth) {
            return Err(BcError::BadSponge(options.smooth));
        }
        if !(0.0..=0.25).contains(&options.smooth_tangential) {
            return Err(BcError::BadSponge(options.smooth_tangential));
        }
        if !(0.0..=0.0625).contains(&options.hyper_tangential) {
            return Err(BcError::BadSponge(options.hyper_tangential));
        }
        let cells: Vec<usize> = (0..self.cells())
            .filter(|&i| {
                let pos = self.coords(i);
                self.flags[i] == FLAG_FLUID && (0..3).any(|a| sigma[a][pos[a]] != 0.0)
            })
            .collect();
        self.pml = Some(Pml {
            sigma,
            cells,
            target,
            options,
            integral: vec![[[0.0; 4]; 3]; self.cells()],
            scratch: Vec::new(),
            double: if options.double {
                vec![[0.0; 4]; self.cells()]
            } else {
                Vec::new()
            },
        });
        Ok(())
    }

    /// Removes the matched layers.
    pub fn clear_pml(&mut self) {
        self.pml = None;
    }

    /// Holds the mass flow through `face` at a target by slowly correcting the value
    /// prescribed on the face (section 10 of the spec). The face must be a velocity, a
    /// pressure or an outflow face.
    pub fn set_flow_control(&mut self, face: Face, control: FlowControl) -> Result<(), BcError> {
        let ok = matches!(
            self.cond[face.index()],
            Condition::Velocity(_) | Condition::Pressure(_) | Condition::Outflow(_)
        );
        if !ok || control.time_constant.is_nan() || control.time_constant <= 0.0 {
            return Err(BcError::BadFlowControl);
        }
        let a = face.axis();
        let layer = if face.is_upper() { self.n[a] - 1 } else { 0 };
        let area = (0..self.cells())
            .filter(|&i| self.flags[i] == FLAG_FLUID && self.coords(i)[a] == layer)
            .count() as f64;
        self.flow[face.index()] = Some(FlowState {
            control,
            correction: 0.0,
            excess: 0.0,
            last_error: 0.0,
            area,
        });
        Ok(())
    }

    /// Changes the largest change per step of the correction of `face`. Zero holds the
    /// correction where it is, which is the way to keep the controller from answering to
    /// sound once the flow is steady.
    pub fn set_flow_rate_limit(&mut self, face: Face, max_rate: f64) -> Result<(), BcError> {
        match &mut self.flow[face.index()] {
            Some(state) if max_rate >= 0.0 => {
                state.control.max_rate = max_rate;
                Ok(())
            }
            _ => Err(BcError::BadFlowControl),
        }
    }

    /// The correction the controller of `face` applies now: the factor minus one on a
    /// velocity face, the velocity added along the inward normal on an outflow face, the
    /// density added on a pressure face. `None` without a controller.
    pub fn flow_correction(&self, face: Face) -> Option<f64> {
        self.flow[face.index()].as_ref().map(|s| s.correction)
    }

    /// Holds the mass that passes a cross-section of a periodic duct per step at `target`
    /// (a function of time in steps) by correcting the body force along `axis`. The force
    /// set before this call is the first guess; the closer it is, the smaller the error
    /// while the controller settles.
    pub fn set_duct_mass_flow(
        &mut self,
        axis: usize,
        target: impl Fn(f64) -> f64 + Send + Sync + 'static,
        time_constant: f64,
    ) -> Result<(), BcError> {
        if axis > 2 || !self.periodic[axis] || time_constant.is_nan() || time_constant <= 0.0 {
            return Err(BcError::BadFlowControl);
        }
        self.duct = Some(DuctState {
            axis,
            target: std::sync::Arc::new(target),
            time_constant,
            excess: 0.0,
            base: self.accel[axis],
        });
        Ok(())
    }

    /// Mass that passed a cross-section normal to `axis` in the last step, averaged over
    /// the cross-sections of the box: the sum over the links that went from one fluid cell
    /// to the next along `axis`. A link that met a wall came back and is not counted.
    pub fn duct_mass_flow(&self, axis: usize) -> f64 {
        let mut sum = Dd::ZERO;
        let signed = |sum: Dd, q: usize, v: f64| match C[q][axis] {
            1 => sum + Dd::from_f64(v),
            -1 => sum - Dd::from_f64(v),
            _ => sum,
        };
        for (i, cell) in self.post.iter().enumerate() {
            if self.flags[i] == FLAG_FLUID {
                for (q, v) in cell.iter().enumerate() {
                    sum = signed(sum, q, *v);
                }
            }
        }
        for &i in &self.edge_cells {
            let pos = self.coords(i);
            for q in 0..Q {
                if C[q][axis] == 0 {
                    continue;
                }
                let (x, out) = self.locate(&pos, C[q]);
                let stopped = if out != [0; 3] {
                    matches!(self.cond[self.owner(out).index()], Condition::Wall { .. })
                } else {
                    is_solid(self.flags[self.index_of(x)])
                };
                if stopped {
                    sum = signed(sum, q, -self.post[i][q]);
                }
            }
        }
        sum.to_f64() / self.n[axis] as f64
    }

    /// The prescribed value of face `k` with the correction of its flow controller.
    fn corrected(&self, k: usize, mut p: Prescribed) -> Prescribed {
        if let Some(state) = &self.flow[k] {
            let c = state.correction;
            match self.cond[k] {
                Condition::Velocity(_) => p.u = p.u.map(|v| v * (1.0 + c)),
                Condition::Pressure(_) => p.drho += c,
                Condition::Outflow(_) => {
                    let face = Face::ALL[k];
                    p.u_n[face.axis()] += if face.is_upper() { -c } else { c };
                }
                _ => {}
            }
        }
        p
    }

    /// Advances the flow controllers with what the step just taken let through.
    fn advance_flow_control(&mut self, before: &Counters) {
        const CS: f64 = 0.577_350_269_189_625_8;
        let now = self.counters;
        let entered = |a: &Tally, b: &Tally| (a.mass - b.mass).to_f64();
        let total = entered(&now.total(), &before.total());
        let (t0, t1) = ((self.steps - 1) as f64, self.steps as f64);
        for k in 0..6 {
            let Some(mut state) = self.flow[k].take() else {
                continue;
            };
            let through = entered(&now.faces[k], &before.faces[k]);
            let (got, target) = match &state.control.goal {
                FlowGoal::MassFlow(f) => (through, 0.5 * (f(t0) + f(t1))),
                FlowGoal::Balance => (total, 0.0),
            };
            let law = match self.cond[k] {
                Condition::Velocity(_) => match &state.control.goal {
                    FlowGoal::MassFlow(_) => Law::Rate(target.abs()),
                    FlowGoal::Balance => Law::Rate(through.abs()),
                },
                Condition::Pressure(_) => Law::RateWithDamping(state.area * CS),
                _ => Law::Level(state.area * CS),
            };
            state.advance(got, target, law);
            self.flow[k] = Some(state);
        }
        if let Some(mut duct) = self.duct.take() {
            let a = duct.axis;
            let fluid = self.flags.iter().filter(|&&f| f == FLAG_FLUID).count() as f64;
            // Mass flow that one unit of body force adds in a step.
            let worth = fluid / self.n[a] as f64;
            let goal = |t: f64| (duct.target)(t);
            let error = self.duct_mass_flow(a) - 0.5 * (goal(t0) + goal(t1));
            duct.excess += error;
            let t = duct.time_constant;
            // The change of the target over the next step is given at once; the controller
            // corrects what is left.
            let feed = goal(t1 + 1.0) - goal(t1);
            self.accel[a] = duct.base + (feed - 2.0 / t * error - duct.excess / (t * t)) / worth;
            self.duct = Some(duct);
        }
    }

    // ----- geometry of the box -----

    /// The cell at offset `d` from `pos`: its coordinates, wrapped along periodic axes, and
    /// along which axes it lies outside the box (-1 below, +1 above).
    fn locate(&self, pos: &[usize; 3], d: [i32; 3]) -> ([i64; 3], [i32; 3]) {
        let mut x = [0i64; 3];
        let mut out = [0i32; 3];
        for a in 0..3 {
            let n = self.n[a] as i64;
            let v = pos[a] as i64 + i64::from(d[a]);
            x[a] = v;
            if v < 0 {
                if self.periodic[a] {
                    x[a] = v + n;
                } else {
                    out[a] = -1;
                }
            } else if v >= n {
                if self.periodic[a] {
                    x[a] = v - n;
                } else {
                    out[a] = 1;
                }
            }
        }
        (x, out)
    }

    fn index_of(&self, x: [i64; 3]) -> usize {
        self.index(x[0] as usize, x[1] as usize, x[2] as usize)
    }

    /// Of two faces that meet in an edge, the one that owns the links through the edge.
    /// `high` is the face of the higher axis.
    fn prefer(&self, low: Face, high: Face) -> Face {
        let (cl, ch) = (&self.cond[low.index()], &self.cond[high.index()]);
        if cl.rank() != ch.rank() {
            return if cl.rank() > ch.rank() { low } else { high };
        }
        let moving =
            |c: &Condition| matches!(c, Condition::Wall { velocity } if *velocity != [0.0; 3]);
        if moving(cl) && !moving(ch) { low } else { high }
    }

    fn rebuild_owner(&mut self) {
        for slot in 0..27 {
            let out = [
                (slot % 3) as i32 - 1,
                ((slot / 3) % 3) as i32 - 1,
                (slot / 9) as i32 - 1,
            ];
            let mut best: Option<Face> = None;
            for a in 0..3 {
                if out[a] != 0 && !self.periodic[a] {
                    let face = Face::new(a, out[a] > 0);
                    best = Some(match best {
                        None => face,
                        Some(b) => self.prefer(b, face),
                    });
                }
            }
            self.owner[slot] = best.unwrap_or(Face::Xmin);
        }
    }

    /// The face that owns a link whose far end lies outside the box along the axes `out`
    /// (section 6 of the spec).
    pub fn owner(&self, out: [i32; 3]) -> Face {
        self.owner[dir_index(out[0], out[1], out[2])]
    }

    /// The point of `face` next to the boundary cell at `x`.
    fn face_pos(&self, x: [i64; 3], face: Face) -> [f64; 3] {
        let mut pos = x.map(|v| v as f64);
        let a = face.axis();
        pos[a] = if face.is_upper() {
            self.n[a] as f64 - 0.5
        } else {
            -0.5
        };
        pos
    }

    /// The mid-step prescribed value of `face` at `pos`.
    fn face_value(&self, face: Face, pos: [f64; 3]) -> Prescribed {
        match self.cond[face.index()].source() {
            Some(Source::Uniform(_)) => self.now[face.index()],
            Some(src) => self.corrected(face.index(), src.mid_step(self.value_step, pos)),
            None => self.corrected(face.index(), Prescribed::default()),
        }
    }

    /// The prescribed value step `step` uses on `face` at `pos` (cell units, cell centres at
    /// integer coordinates): the mean of the values at the two ends of the step.
    pub fn prescribed(&self, face: Face, pos: [f64; 3], step: u64) -> Prescribed {
        match self.cond[face.index()].source() {
            Some(src) => src.mid_step(step, pos),
            None => Prescribed::default(),
        }
    }

    // ----- macroscopic values of boundary cells and the gradient -----

    /// The neighbour of cell `i` one step along `axis` in direction `dir` as the gradient
    /// stencils see it, from the values of the last macroscopic pass.
    fn neighbor(
        &self,
        i: usize,
        pos: &[usize; 3],
        axis: usize,
        dir: i32,
    ) -> (Neighbor<f64>, RhoNb) {
        let mut d = [0; 3];
        d[axis] = dir;
        let (x, out) = self.locate(pos, d);
        if out[axis] == 0 {
            let j = self.index_of(x);
            let m = self.mac[j];
            let u = [m[1], m[2], m[3]];
            return if is_solid(self.flags[j]) {
                (Neighbor::Solid { u_wall: u }, RhoNb::Own)
            } else {
                (Neighbor::Fluid { drho: m[0], u }, RhoNb::Cell(m[0]))
            };
        }
        let face = Face::new(axis, dir > 0);
        let m = self.mac[i];
        let own = [m[1], m[2], m[3]];
        let fluid = |u: [f64; 3]| Neighbor::Fluid { drho: m[0], u };
        let value = || self.face_value(face, self.face_pos(x, face));
        match &self.cond[face.index()] {
            Condition::Wall { velocity } => (Neighbor::Solid { u_wall: *velocity }, RhoNb::Own),
            Condition::Symmetry => {
                let mut u = own;
                u[axis] = -u[axis];
                (fluid(u), RhoNb::Cell(m[0]))
            }
            Condition::Velocity(_) => {
                let p = value();
                (
                    Neighbor::Solid { u_wall: p.u },
                    RhoNb::Cell(m[0] + p.drho_n),
                )
            }
            Condition::Pressure(_) => {
                let p = value();
                (
                    fluid([0, 1, 2].map(|k| own[k] + p.u_n[k])),
                    RhoNb::Face(p.drho),
                )
            }
            Condition::Outflow(_) => {
                let p = value();
                (
                    fluid([0, 1, 2].map(|k| own[k] + p.u_n[k])),
                    RhoNb::Cell(m[0] + p.drho_n),
                )
            }
            Condition::FarField(_) => {
                let p = value();
                (fluid(p.u), RhoNb::Cell(p.drho))
            }
            Condition::Periodic => unreachable!("a periodic axis has no outside"),
        }
    }

    /// Velocity and density gradients at cell `i` from the macroscopic values stored by the
    /// last macroscopic pass.
    pub fn gradient(&self, i: usize) -> Gradients<f64> {
        let center = [self.mac[i][1], self.mac[i][2], self.mac[i][3]];
        let pos = self.coords(i);
        let mut g = Gradients::zero();
        for axis in 0..3 {
            let (um, rm) = self.neighbor(i, &pos, axis, -1);
            let (up, rp) = self.neighbor(i, &pos, axis, 1);
            g.u[axis] = gradient_row(&self.lat, &center, &um, &up);
            g.rho[axis] = rho_slope(&self.lat, self.mac[i][0], rm, rp);
        }
        g
    }

    fn collide_cell(&self, i: usize) -> [f64; Q] {
        let grad = self.use_gradient.then(|| self.gradient(i));
        let par = match &self.sponge {
            Some(sp) if sp.nu_add[i] != 0.0 => Params {
                nu: self.params.nu + sp.nu_add[i],
                ..self.params
            },
            _ => self.params,
        };
        collide(&self.lat, &self.f[i], grad.as_ref(), &self.cell_force(), &par).f
    }

    // ----- link rules -----

    /// Folds the boundary cell `x` back into the box: the fluid cell nearest to it, and the
    /// direction `q` mirrored along the axes on which the cell lies outside a symmetry face.
    fn fold(&self, x: [i64; 3], q: usize, out: [i32; 3]) -> (usize, usize, [bool; 3]) {
        let mut x = x;
        let mut c = C[q];
        let mut mirrored = [false; 3];
        for a in 0..3 {
            if out[a] != 0 {
                x[a] = if out[a] < 0 { 0 } else { self.n[a] as i64 - 1 };
                if matches!(
                    self.cond[Face::new(a, out[a] > 0).index()],
                    Condition::Symmetry
                ) {
                    c[a] = -c[a];
                    mirrored[a] = true;
                }
            }
        }
        (self.index_of(x), dir_index(c[0], c[1], c[2]), mirrored)
    }

    /// The value that enters cell `i` in direction `q` from the boundary cell at `x`, which
    /// lies outside the box along `out`. `post` holds the post-collision values and `rho`
    /// is the density of cell `i`.
    #[allow(clippy::too_many_arguments)]
    fn inflow(
        &self,
        i: usize,
        q: usize,
        x: [i64; 3],
        out: [i32; 3],
        post: &[[f64; Q]],
        rho: f64,
        cache: &mut [Option<RefDist>; 6],
    ) -> f64 {
        let qo = OPP[q];
        let face = self.owner(out);
        let k = face.index();
        let cond = &self.cond[k];
        let uniform = matches!(cond.source(), Some(Source::Uniform(_)));
        let value = || self.face_value(face, self.face_pos(x, face));
        match cond {
            Condition::Wall { velocity } => bounce(&self.lat, post[i][qo], qo, rho, velocity),
            Condition::Pressure(_) if self.pressure_rule == PressureRule::AntiBounceBack => {
                let p = value();
                let m = self.mac[i];
                let own = [m[1], m[2], m[3]];
                let u_w = [0, 1, 2].map(|a| own[a] + 0.5 * p.u_n[a]);
                let g = match cache[k] {
                    Some(g) if uniform => g,
                    _ => {
                        let g = RefDist::new(&self.lat, &u_w);
                        cache[k] = Some(g);
                        g
                    }
                };
                -post[i][qo] + ((1.0 + p.drho) * g.even(q) - 2.0 * self.lat.w[q])
            }
            Condition::Velocity(_) if self.velocity_rule != VelocityRule::Shift => {
                let p = value();
                let rho_w = rho + 0.5 * p.drho_n;
                if self.velocity_rule == VelocityRule::Linear {
                    return bounce(&self.lat, post[i][qo], qo, rho_w, &p.u);
                }
                let g = match self.now_ref[k] {
                    Some(g) => g,
                    None => RefDist::new(&self.lat, &p.u),
                };
                post[i][qo] - rho_w * g.odd(qo)
            }
            Condition::FarField(_) if self.far_field_rule == FarFieldRule::Equilibrium => {
                let p = value();
                let g = match self.now_ref[k] {
                    Some(g) => g,
                    None => RefDist::new(&self.lat, &p.u),
                };
                g.deviation(&self.lat, 1.0 + p.drho, q)
            }
            Condition::Symmetry
            | Condition::Outflow(_)
            | Condition::Pressure(_)
            | Condition::Velocity(_)
            | Condition::FarField(_) => {
                let (j, qs, mirrored) = self.fold(x, q, out);
                let flag = self.flags[j];
                if is_solid(flag) {
                    return bounce(
                        &self.lat,
                        post[i][qo],
                        qo,
                        rho,
                        &self.walls[wall_index(flag)],
                    );
                }
                let v = post[j][qs];
                if matches!(cond, Condition::Symmetry) {
                    return v;
                }
                let p = value();
                // Density and velocity of what cell `j` sends: with a layer they differ from
                // the values of the macroscopic pass.
                let (drho_s, mut u) = self.post_state(&post[j]);
                for a in 0..3 {
                    if mirrored[a] {
                        u[a] = -u[a];
                    }
                }
                // State of the boundary cell: density minus that of cell `j`, and velocity.
                let (step, moved) = match cond {
                    Condition::Velocity(_) => (p.drho_n, [0, 1, 2].map(|a| 2.0 * p.u[a] - u[a])),
                    Condition::Pressure(_) => {
                        (2.0 * (p.drho - drho_s), [0, 1, 2].map(|a| u[a] + p.u_n[a]))
                    }
                    Condition::FarField(_) => (p.drho - drho_s, p.u),
                    _ => (p.drho_n, [0, 1, 2].map(|a| u[a] + p.u_n[a])),
                };
                if moved == u {
                    if step == 0.0 {
                        return v;
                    }
                    return v + step * RefDist::new(&self.lat, &u).unit(q);
                }
                let rho_s = 1.0 + drho_s;
                v + (rho_s + step) * RefDist::new(&self.lat, &moved).unit(q)
                    - rho_s * RefDist::new(&self.lat, &u).unit(q)
            }
            Condition::Periodic => unreachable!("a periodic axis has no outside"),
        }
    }

    /// Density deviation and velocity of a post-collision distribution: the arguments of
    /// its reference distribution. The velocity is the momentum per mass: the collision
    /// leaves no first central moment (`docs/spec/force.md` 2.2).
    fn post_state(&self, f: &[f64; Q]) -> (f64, [f64; 3]) {
        let mut drho = 0.0;
        let mut j = [0.0; 3];
        for q in 0..Q {
            drho += f[q];
            for a in 0..3 {
                j[a] += f64::from(C[q][a]) * f[q];
            }
        }
        let rho = 1.0 + drho;
        (drho, [0, 1, 2].map(|a| j[a] / rho))
    }

    /// True when every neighbour of the cell at `pos` lies inside the box without wrapping.
    fn is_inner(&self, pos: &[usize; 3]) -> bool {
        (0..3).all(|a| pos[a] > 0 && pos[a] + 1 < self.n[a])
    }

    /// The pull form of the push rule: slot `q` of cell `i` is filled by the cell at
    /// `i - c_q`, by cell `i`'s own value bouncing back from a solid cell there, or by the
    /// link rule of the face behind which that cell lies.
    fn pull(&self, i: usize, post: &[[f64; Q]], dst: &mut [f64; Q]) {
        let pos = self.coords(i);
        let rho = 1.0 + self.mac[i][0];
        let inner = self.is_inner(&pos);
        let stride = [1i64, self.n[0] as i64, (self.n[0] * self.n[1]) as i64];
        let mut cache = [None; 6];
        for q in 0..Q {
            let c = C[OPP[q]];
            let j = if inner {
                (i as i64
                    + i64::from(c[0])
                    + i64::from(c[1]) * stride[1]
                    + i64::from(c[2]) * stride[2]) as usize
            } else {
                let (x, out) = self.locate(&pos, c);
                if out != [0; 3] {
                    dst[q] = self.inflow(i, q, x, out, post, rho, &mut cache);
                    continue;
                }
                self.index_of(x)
            };
            let flag = self.flags[j];
            dst[q] = if is_solid(flag) {
                bounce(
                    &self.lat,
                    post[i][OPP[q]],
                    OPP[q],
                    rho,
                    &self.walls[wall_index(flag)],
                )
            } else {
                post[j][q]
            };
        }
    }

    // ----- one step -----

    /// Mid-step values of the faces with a uniform source.
    fn refresh_prescribed(&mut self) {
        self.value_step = self.steps;
        for k in 0..6 {
            self.now[k] = Prescribed::default();
            self.now_ref[k] = None;
            if let Some(src @ Source::Uniform(_)) = self.cond[k].source() {
                let p = self.corrected(k, src.mid_step(self.steps, [0.0; 3]));
                self.now[k] = p;
                if matches!(
                    self.cond[k],
                    Condition::Velocity(_) | Condition::FarField(_)
                ) {
                    self.now_ref[k] = Some(RefDist::new(&self.lat, &p.u));
                }
            }
        }
    }

    fn rebuild_edge_cells(&mut self) {
        let mut cells = Vec::new();
        for i in 0..self.cells() {
            if self.flags[i] != FLAG_FLUID {
                continue;
            }
            let pos = self.coords(i);
            let touches = (0..Q).any(|q| {
                let (x, out) = self.locate(&pos, C[q]);
                out != [0; 3] || is_solid(self.flags[self.index_of(x)])
            });
            if touches {
                cells.push(i);
            }
        }
        self.edge_cells = cells;
        self.edge_dirty = false;
    }

    /// The absorbing layer acts on the post-collision values.
    fn apply_sponge(&self, post: &mut [[f64; Q]], tally: &mut Tally) {
        let Some(sp) = &self.sponge else {
            return;
        };
        let uniform = match &sp.target {
            Source::Uniform(_) => Some(sp.target.mid_step(self.value_step, [0.0; 3])),
            Source::Field(_) => None,
        };
        for &i in &sp.cells {
            let m = self.mac[i];
            let (rho, u) = (1.0 + m[0], [m[1], m[2], m[3]]);
            let t = uniform.unwrap_or_else(|| {
                sp.target
                    .mid_step(self.value_step, self.coords(i).map(|v| v as f64))
            });
            let (rho_t, u_t) = match sp.mode {
                SpongeMode::Both => (1.0 + t.drho, t.u),
                SpongeMode::Density => (1.0 + t.drho, u),
                SpongeMode::Velocity => (rho, t.u),
                SpongeMode::Normal(axis) => {
                    let mut along = u;
                    along[axis] = t.u[axis];
                    (1.0 + t.drho, along)
                }
            };
            let here = equilibrium(&self.lat, rho, &u);
            let there = equilibrium(&self.lat, rho_t, &u_t);
            let sigma = sp.sigma[i];
            for q in 0..Q {
                let old = post[i][q];
                let new = old - sigma * (here[q] - there[q]);
                post[i][q] = new;
                tally.add(Dd::from_f64(new) - Dd::from_f64(old), C[q]);
            }
        }
    }

    /// The cell next to `pos` along `axis`, as the matched layer sees it.
    fn along(&self, pos: &[usize; 3], axis: usize, dir: i32) -> Along {
        let n = self.n[axis] as i64;
        let mut x = pos[axis] as i64 + i64::from(dir);
        if !(0..n).contains(&x) {
            if self.periodic[axis] {
                x = x.rem_euclid(n);
            } else if matches!(
                self.cond[2 * axis + usize::from(dir > 0)],
                Condition::Symmetry
            ) {
                return Along::Mirror;
            } else {
                return Along::Nothing;
            }
        }
        let mut p = *pos;
        p[axis] = x as usize;
        let j = self.index(p[0], p[1], p[2]);
        if self.flags[j] == FLAG_FLUID {
            Along::Cell(j)
        } else {
            Along::Nothing
        }
    }

    /// Whether the neighbour of `pos` along `axis` in direction `dir` is beyond an open face.
    fn open_beyond(&self, pos: &[usize; 3], axis: usize, dir: i32) -> bool {
        let x = pos[axis] as i64 + i64::from(dir);
        !(0..self.n[axis] as i64).contains(&x)
            && !self.periodic[axis]
            && matches!(
                self.cond[2 * axis + usize::from(dir > 0)],
                Condition::Velocity(_)
                    | Condition::Pressure(_)
                    | Condition::Outflow(_)
                    | Condition::FarField(_)
            )
    }

    /// Derivative along `axis` of a cell quantity: central where both neighbours exist,
    /// one-sided next to a wall or an open face. `parity` is the sign the quantity takes in
    /// the mirror image behind a symmetry face. (A fourth-order difference was tried: it
    /// does not lower the reflection and makes thin layers unstable.)
    fn slope(
        &self,
        pos: &[usize; 3],
        i: usize,
        axis: usize,
        parity: f64,
        value: impl Fn(usize) -> f64,
    ) -> f64 {
        let own = value(i);
        let get = |nb: Along| match nb {
            Along::Cell(j) => Some(value(j)),
            Along::Mirror => Some(parity * own),
            Along::Nothing => None,
        };
        match (
            get(self.along(pos, axis, 1)),
            get(self.along(pos, axis, -1)),
        ) {
            (Some(p), Some(m)) => 0.5 * (p - m),
            (Some(p), None) => p - own,
            (None, Some(m)) => own - m,
            (None, None) => 0.0,
        }
    }

    /// Second difference along axis `b` of component `k` of the time integral of axis `a` in
    /// `field`, at cell `i`. Neighbours outside the layer of axis `a` repeat the value of the
    /// cell; across a mirror plane the component along `b` changes sign.
    fn second_difference(
        &self,
        sigma: &[Vec<f64>; 3],
        field: &[[[f64; 4]; 3]],
        i: usize,
        a: usize,
        b: usize,
        k: usize,
    ) -> f64 {
        let pos = self.coords(i);
        let own = field[i][a][k];
        let parity = if k == 1 + b { -1.0 } else { 1.0 };
        let get = |nb: Along| match nb {
            Along::Cell(j) if sigma[a][self.coords(j)[a]] != 0.0 => field[j][a][k],
            Along::Mirror => parity * own,
            _ => own,
        };
        get(self.along(&pos, b, 1)) - 2.0 * own + get(self.along(&pos, b, -1))
    }

    /// The matched layer acts on the post-collision values and advances its time integrals.
    fn apply_pml(&self, pml: &mut Pml, post: &mut [[f64; Q]], tally: &mut Tally) {
        const CS2: f64 = 1.0 / 3.0;
        let opt = pml.options;
        let source = pml.target.clone();
        let uniform = match &source {
            Source::Uniform(_) => Some(source.mid_step(self.value_step, [0.0; 3])),
            Source::Field(_) => None,
        };
        let target = |i: usize| {
            uniform.unwrap_or_else(|| {
                source.mid_step(self.value_step, self.coords(i).map(|v| v as f64))
            })
        };
        let deviation = |i: usize| {
            let (t, m) = (target(i), self.mac[i]);
            [m[0] - t.drho, m[1] - t.u[0], m[2] - t.u[1], m[3] - t.u[2]]
        };
        // The mean over the axes of a layer of the integrals at mid-step (zero outside).
        let mean_mid = |pml: &Pml, j: usize, k: usize| {
            let pos = self.coords(j);
            let (mut sum, mut n) = (0.0, 0u32);
            for a in 0..3 {
                if pml.sigma[a][pos[a]] != 0.0 {
                    sum += pml.integral[j][a][k] + 0.5 * deviation(j)[k];
                    n += 1;
                }
            }
            if n == 0 { 0.0 } else { sum / f64::from(n) }
        };
        {
            let integral = &pml.integral;
            // The integral at mid-step: what has been summed plus half of this step.
            let mid = |j: usize, a: usize, k: usize| integral[j][a][k] + 0.5 * deviation(j)[k];
            let pml_ref = &*pml;
            let mid2 = |j: usize, k: usize| pml_ref.double[j][k] + 0.5 * mean_mid(pml_ref, j, k);
            for &i in &pml.cells {
                let pos = self.coords(i);
                let t = target(i);
                let rho0 = 1.0 + t.drho;
                let m = self.mac[i];
                let (rho, u) = (1.0 + m[0], [m[1], m[2], m[3]]);
                let q = deviation(i);
                let mut d = [0.0f64; 4];
                let mut total = 0.0;
                for a in 0..3 {
                    let s = pml.sigma[a][pos[a]];
                    if s == 0.0 {
                        continue;
                    }
                    total += s;
                    let un = t.u[a];
                    let beta = if opt.normal_flow {
                        un / (CS2 - un * un)
                    } else {
                        0.0
                    };
                    d[0] -= s * beta * (un * q[0] + rho0 * q[1 + a]);
                    d[1 + a] -= s * beta * (un * q[1 + a] + CS2 * q[0] / rho0);
                    for b in (0..3).filter(|&b| b != a) {
                        d[1 + b] -= s * beta * un * q[1 + b];
                        if opt.tangential {
                            let dr = self.slope(&pos, i, b, 1.0, |j| mid(j, a, 0));
                            let du = self.slope(&pos, i, b, -1.0, |j| mid(j, a, 1 + b));
                            d[0] -= s * rho0 * du;
                            d[1 + b] -= s * CS2 / rho0 * dr;
                        }
                    }
                }
                if opt.corner && opt.tangential {
                    for a in 0..3 {
                        for b in a + 1..3 {
                            let ss = pml.sigma[a][pos[a]] * pml.sigma[b][pos[b]];
                            if ss != 0.0 {
                                for (k, dk) in d.iter_mut().enumerate() {
                                    *dk -= ss * 0.5 * (mid(i, a, k) + mid(i, b, k));
                                }
                            }
                        }
                    }
                }
                if opt.double && opt.tangential {
                    let sg = [0, 1, 2].map(|a| pml.sigma[a][pos[a]]);
                    let triple = sg[0] * sg[1] * sg[2];
                    if triple != 0.0 {
                        for (k, dk) in d.iter_mut().enumerate() {
                            *dk -= triple * mid2(i, k);
                        }
                    }
                    for c in 0..3 {
                        let p: f64 = (0..3).filter(|&a| a != c).map(|a| sg[a]).product();
                        if p == 0.0 {
                            continue;
                        }
                        let dr = self.slope(&pos, i, c, 1.0, |j| mid2(j, 0));
                        let du = self.slope(&pos, i, c, -1.0, |j| mid2(j, 1 + c));
                        d[0] -= p * rho0 * du;
                        d[1 + c] -= p * CS2 / rho0 * dr;
                    }
                }
                let here = equilibrium(&self.lat, rho, &u);
                let there = equilibrium(&self.lat, rho0, &t.u);
                let moved = equilibrium(
                    &self.lat,
                    rho + d[0],
                    &[u[0] + d[1], u[1] + d[2], u[2] + d[3]],
                );
                for qd in 0..Q {
                    let old = post[i][qd];
                    let new = old - total * (here[qd] - there[qd]) + (moved[qd] - here[qd]);
                    post[i][qd] = new;
                    tally.add(Dd::from_f64(new) - Dd::from_f64(old), C[qd]);
                }
            }
        }
        if !opt.tangential {
            return;
        }
        // The double integrals take in the mean integral at mid-step, before the integrals move.
        if opt.double {
            let add: Vec<(usize, [f64; 4])> = pml
                .cells
                .iter()
                .map(|&i| (i, [0, 1, 2, 3].map(|k| mean_mid(pml, i, k))))
                .collect();
            for (i, v) in add {
                for k in 0..4 {
                    pml.double[i][k] += v[k];
                }
            }
        }

        // The integrals move with the mean flow along the face (Lax-Wendroff, one
        // tangential axis after the other), then take in the deviation of this step.
        if opt.tangential_flow {
            for a in 0..3 {
                for b in (0..3).filter(|&b| b != a) {
                    if !pml.cells.iter().any(|&i| target(i).u[b] != 0.0) {
                        continue;
                    }
                    pml.scratch.clone_from(&pml.integral);
                    for &i in &pml.cells {
                        let pos = self.coords(i);
                        if pml.sigma[a][pos[a]] == 0.0 {
                            continue;
                        }
                        let v = target(i).u[b];
                        // beyond an open face upstream nothing comes in (spec 8.1, step 1)
                        let zero_p = opt.inflow_zero && v < 0.0 && self.open_beyond(&pos, b, 1);
                        let zero_m = opt.inflow_zero && v > 0.0 && self.open_beyond(&pos, b, -1);
                        for k in 0..4 {
                            let parity = if k == 1 + b { -1.0 } else { 1.0 };
                            let own = pml.scratch[i][a][k];
                            let get = |nb: Along| match nb {
                                Along::Cell(j) => pml.scratch[j][a][k],
                                Along::Mirror => parity * own,
                                Along::Nothing => own,
                            };
                            let p = if zero_p {
                                0.0
                            } else {
                                get(self.along(&pos, b, 1))
                            };
                            let m = if zero_m {
                                0.0
                            } else {
                                get(self.along(&pos, b, -1))
                            };
                            pml.integral[i][a][k] =
                                own - 0.5 * v * (p - m) + 0.5 * v * v * (p - 2.0 * own + m);
                        }
                    }
                }
            }
        }
        // They spread along the normal of their face.
        if opt.smooth != 0.0 {
            pml.scratch.clone_from(&pml.integral);
            for &i in &pml.cells {
                let pos = self.coords(i);
                for a in 0..3 {
                    if pml.sigma[a][pos[a]] == 0.0 {
                        continue;
                    }
                    let inside = |nb: Along| match nb {
                        Along::Cell(j) if pml.sigma[a][self.coords(j)[a]] != 0.0 => Along::Cell(j),
                        Along::Mirror => Along::Mirror,
                        _ => Along::Nothing,
                    };
                    let (up, down) = (
                        inside(self.along(&pos, a, 1)),
                        inside(self.along(&pos, a, -1)),
                    );
                    for k in 0..4 {
                        let parity = if k == 1 + a { -1.0 } else { 1.0 };
                        let own = pml.scratch[i][a][k];
                        let get = |nb: &Along| match *nb {
                            Along::Cell(j) => pml.scratch[j][a][k],
                            Along::Mirror => parity * own,
                            Along::Nothing => own,
                        };
                        pml.integral[i][a][k] =
                            own + opt.smooth * (get(&up) - 2.0 * own + get(&down));
                    }
                }
            }
        }
        // They spread along the face: a second difference (`smooth_tangential`) or a fourth
        // difference (`hyper_tangential`) along each tangential axis.
        if opt.smooth_tangential != 0.0 {
            pml.scratch.clone_from(&pml.integral);
            for &i in &pml.cells {
                let pos = self.coords(i);
                for a in 0..3 {
                    if pml.sigma[a][pos[a]] == 0.0 {
                        continue;
                    }
                    for b in (0..3).filter(|&b| b != a) {
                        for k in 0..4 {
                            pml.integral[i][a][k] += opt.smooth_tangential
                                * self.second_difference(&pml.sigma, &pml.scratch, i, a, b, k);
                        }
                    }
                }
            }
        }
        if opt.hyper_tangential != 0.0 {
            for b in 0..3 {
                pml.scratch.clone_from(&pml.integral);
                let mut d2 = vec![[[0.0f64; 4]; 3]; pml.integral.len()];
                for &i in &pml.cells {
                    let pos = self.coords(i);
                    for a in (0..3).filter(|&a| a != b && pml.sigma[a][pos[a]] != 0.0) {
                        d2[i][a] = std::array::from_fn(|k| {
                            self.second_difference(&pml.sigma, &pml.scratch, i, a, b, k)
                        });
                    }
                }
                for &i in &pml.cells {
                    let pos = self.coords(i);
                    for a in (0..3).filter(|&a| a != b && pml.sigma[a][pos[a]] != 0.0) {
                        for k in 0..4 {
                            pml.integral[i][a][k] -= opt.hyper_tangential
                                * self.second_difference(&pml.sigma, &d2, i, a, b, k);
                        }
                    }
                }
            }
        }
        let keep = 1.0 - opt.leak;
        for &i in &pml.cells {
            let pos = self.coords(i);
            let q = deviation(i);
            for a in 0..3 {
                if pml.sigma[a][pos[a]] != 0.0 {
                    for k in 0..4 {
                        pml.integral[i][a][k] = keep * pml.integral[i][a][k] + q[k];
                    }
                }
            }
        }
    }

    /// One time step.
    pub fn step(&mut self) {
        if self.edge_dirty {
            self.rebuild_edge_cells();
        }
        self.refresh_prescribed();

        // Phase 1: the macroscopic pass.
        let mut mac = std::mem::take(&mut self.mac);
        for_each_cell(self.parallel, &mut mac, |i, m| *m = self.macro_of(i));
        self.mac = mac;

        // Phase 2: collide every fluid cell.
        let mut post = std::mem::take(&mut self.post);
        for_each_cell(self.parallel, &mut post, |i, out| {
            if self.flags[i] == FLAG_FLUID {
                *out = self.collide_cell(i);
            }
        });
        let mut counters = self.counters;
        if self.audit {
            for (i, (after, before)) in post.iter().zip(&self.f).enumerate() {
                if self.flags[i] == FLAG_FLUID {
                    for q in 0..Q {
                        counters
                            .collision
                            .add(Dd::from_f64(after[q]) - Dd::from_f64(before[q]), C[q]);
                    }
                }
            }
        }
        self.apply_sponge(&mut post, &mut counters.sponge);
        if let Some(mut pml) = self.pml.take() {
            self.apply_pml(&mut pml, &mut post, &mut counters.sponge);
            self.pml = Some(pml);
        }

        // Streaming with the link rules.
        let mut f = std::mem::take(&mut self.f);
        for_each_cell(self.parallel, &mut f, |i, dst| {
            if self.flags[i] == FLAG_FLUID {
                self.pull(i, &post, dst);
            }
        });

        // What crossed the faces: for every link that left the box, the value that came
        // back minus the value that left.
        for &i in &self.edge_cells {
            let pos = self.coords(i);
            for q in 0..Q {
                let (x, out) = self.locate(&pos, C[OPP[q]]);
                let tally = if out != [0; 3] {
                    &mut counters.faces[self.owner(out).index()]
                } else if is_solid(self.flags[self.index_of(x)]) {
                    &mut counters.solids
                } else {
                    continue;
                };
                let (came, left) = (Dd::from_f64(f[i][q]), Dd::from_f64(post[i][OPP[q]]));
                tally.mass = tally.mass + (came - left);
                let both = came + left;
                for a in 0..3 {
                    match C[q][a] {
                        1 => tally.momentum[a] = tally.momentum[a] + both,
                        -1 => tally.momentum[a] = tally.momentum[a] - both,
                        _ => {}
                    }
                }
            }
        }
        counters.steps += 1;
        let before = std::mem::replace(&mut self.counters, counters);
        self.f = f;
        self.post = post;
        self.steps += 1;
        self.accel_prev = self.accel;
        if self.duct.is_some() || self.flow.iter().any(Option::is_some) {
            self.advance_flow_control(&before);
        }
    }

    /// Runs `steps` time steps.
    pub fn run(&mut self, steps: usize) {
        for _ in 0..steps {
            self.step();
        }
    }

    /// The macroscopic values the gradient stencil reads in the boundary cell next to cell
    /// `i` along `axis` in direction `dir`, after the macroscopic pass of the last step:
    /// `(drho, u)`, and whether each is a value on the face (`true`) or at the centre of the
    /// boundary cell (`false`). `None` when that neighbour is not a boundary cell.
    pub fn boundary_macro(&self, i: usize, axis: usize, dir: i32) -> Option<BoundaryMacro> {
        let pos = self.coords(i);
        let mut d = [0; 3];
        d[axis] = dir;
        let (_, out) = self.locate(&pos, d);
        if out[axis] == 0 {
            return None;
        }
        let (nb, rho) = self.neighbor(i, &pos, axis, dir);
        let (u, u_on_face) = match nb {
            Neighbor::Solid { u_wall } => (u_wall, true),
            Neighbor::Fluid { u, .. } => (u, false),
            Neighbor::Missing => unreachable!("boundary cells always exist"),
        };
        let (drho, drho_on_face) = match rho {
            RhoNb::Cell(v) => (v, false),
            RhoNb::Face(v) => (v, true),
            RhoNb::Own => (self.mac[i][0], false),
        };
        Some(BoundaryMacro {
            drho,
            drho_on_face,
            u,
            u_on_face,
        })
    }
}

/// Macroscopic values of a boundary cell (section 5 of the spec).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundaryMacro {
    /// Density deviation.
    pub drho: f64,
    /// True when `drho` is the value on the face, false when it is the value at the centre
    /// of the boundary cell.
    pub drho_on_face: bool,
    /// Velocity.
    pub u: [f64; 3],
    /// True when `u` is the value on the face.
    pub u_on_face: bool,
}
