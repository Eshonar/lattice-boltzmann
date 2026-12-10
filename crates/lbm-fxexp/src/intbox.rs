//! A box of cells stepped with the integer kernel: the time step of
//! `docs/spec/fixedpoint.md` written one cell after the other, with walls, moving walls,
//! inactive cells, missing neighbours, body force and the range record. It is the reference
//! that a production kernel is compared with bit for bit.
//!
//! Cells are numbered `x + nx (y + ny z)`. An axis is periodic or open; beyond an open face
//! there is nothing, as beyond a patch without a neighbour patch. Two buffers are used as in
//! `docs/spec/layout.md` section 6: a slot that no cell writes keeps what it held two steps
//! before.

use lbm_core::{C, FLAG_FLUID, FLAG_INACTIVE, Q};

use crate::intk::{IntGrad, IntKernel, IntNb, kick_of};

/// Marks a checkpoint of integer deviations with the acceleration of the step before them
/// (`docs/spec/force.md` 3: the stored values still miss half of it).
const MAGIC: &[u8; 8] = b"LBMFXIK1";

/// Bytes before the stored values of a checkpoint: the mark, the two binary points, the size
/// of the box and the previous step's acceleration.
const HEADER: usize = 64;

/// Why a box operation was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoxError {
    /// A box needs at least one cell along every axis.
    EmptyBox,
    /// The wall table holds at most 254 velocities.
    WallTableFull,
    /// A flag selects a wall that is not in the table.
    BadFlag(u8),
    /// The parameters of the kernel are outside the range of section 9.
    ParametersOutOfRange,
    /// A wall velocity exceeds 1/4.
    WallVelocityOutOfRange(usize),
    /// A component of the acceleration exceeds 1/64.
    AccelOutOfRange,
    /// A stored value of this cell exceeds the limit of its direction.
    StoredValueOutOfRange(usize),
    /// The bytes are not a checkpoint of a box of this size and format.
    BadCheckpoint(&'static str),
}

impl std::fmt::Display for BoxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BoxError::EmptyBox => write!(f, "the box has no cells"),
            BoxError::WallTableFull => write!(f, "the wall table is full"),
            BoxError::BadFlag(flag) => write!(f, "flag {flag} selects no wall of the table"),
            BoxError::ParametersOutOfRange => write!(f, "the parameters are out of range"),
            BoxError::WallVelocityOutOfRange(w) => {
                write!(f, "wall velocity {w} exceeds 1/4")
            }
            BoxError::AccelOutOfRange => write!(f, "the acceleration exceeds 1/64"),
            BoxError::StoredValueOutOfRange(i) => {
                write!(f, "a stored value of cell {i} exceeds its limit")
            }
            BoxError::BadCheckpoint(why) => write!(f, "bad checkpoint: {why}"),
        }
    }
}

impl std::error::Error for BoxError {}

/// A box of cells with integer deviations.
#[derive(Clone, Debug)]
pub struct IntBox {
    n: [usize; 3],
    periodic: [bool; 3],
    flags: Vec<u8>,
    /// Wall velocities in the small format; flag `k` selects row `k - 1`.
    walls: Vec<[i64; 3]>,
    /// Body-force acceleration in the small format.
    accel: [i64; 3],
    /// The acceleration of the step before, half of which the stored values still miss
    /// (`docs/spec/force.md` 2.1): zero before the first step.
    accel_prev: [i64; 3],
    /// `F_src` and `F_dst`.
    f: [Vec<[i64; Q]>; 2],
    src: usize,
    /// `[drho, u_x, u_y, u_z]` from the last macroscopic pass.
    mac: Vec<[i64; 4]>,
    /// The range record of section 9.
    range: u8,
}

impl IntBox {
    /// A box of fluid cells with zero deviations, one wall at rest in the table (flag 1) and
    /// no body force.
    pub fn new(n: [usize; 3], periodic: [bool; 3]) -> Result<Self, BoxError> {
        if n.contains(&0) {
            return Err(BoxError::EmptyBox);
        }
        let cells = n[0] * n[1] * n[2];
        Ok(IntBox {
            n,
            periodic,
            flags: vec![FLAG_FLUID; cells],
            walls: vec![[0; 3]],
            accel: [0; 3],
            accel_prev: [0; 3],
            f: [vec![[0; Q]; cells], vec![[0; Q]; cells]],
            src: 0,
            mac: vec![[0; 4]; cells],
            range: 0,
        })
    }

    /// Cells along each axis.
    pub fn dims(&self) -> [usize; 3] {
        self.n
    }

    /// Number of cells.
    pub fn cells(&self) -> usize {
        self.flags.len()
    }

    /// Number of the cell at `x`.
    pub fn index(&self, x: [usize; 3]) -> usize {
        x[0] + self.n[0] * (x[1] + self.n[1] * x[2])
    }

    /// Position of cell `i`.
    pub fn position(&self, i: usize) -> [usize; 3] {
        [
            i % self.n[0],
            (i / self.n[0]) % self.n[1],
            i / (self.n[0] * self.n[1]),
        ]
    }

    /// The cell at `offset` from cell `i`, or `None` beyond an open face.
    pub fn shifted(&self, i: usize, offset: [i32; 3]) -> Option<usize> {
        let x = self.position(i);
        let mut y = [0usize; 3];
        for a in 0..3 {
            let n = self.n[a] as i64;
            let v = x[a] as i64 + i64::from(offset[a]);
            y[a] = if self.periodic[a] {
                v.rem_euclid(n) as usize
            } else if (0..n).contains(&v) {
                v as usize
            } else {
                return None;
            };
        }
        Some(self.index(y))
    }

    /// Adds a wall velocity (small format) to the table and returns the flag that selects it.
    pub fn add_wall(&mut self, velocity: [i64; 3]) -> Result<u8, BoxError> {
        if self.walls.len() >= 254 {
            return Err(BoxError::WallTableFull);
        }
        self.walls.push(velocity);
        Ok(self.walls.len() as u8)
    }

    /// The wall-velocity table.
    pub fn walls(&self) -> &[[i64; 3]] {
        &self.walls
    }

    /// Replaces the velocity of the wall that `flag` selects.
    pub fn set_wall_velocity(&mut self, flag: u8, velocity: [i64; 3]) -> Result<(), BoxError> {
        match self.wall_of(flag) {
            Some(w) => {
                self.walls[w] = velocity;
                Ok(())
            }
            None => Err(BoxError::BadFlag(flag)),
        }
    }

    /// Row of the wall table that a solid flag selects.
    fn wall_of(&self, flag: u8) -> Option<usize> {
        let w = usize::from(flag).checked_sub(1)?;
        (flag != FLAG_INACTIVE && w < self.walls.len()).then_some(w)
    }

    /// Sets the flag of cell `i`: fluid (0), solid (a wall-table row plus one) or inactive
    /// (255). The deviations of a cell that is not fluid are set to zero in both buffers.
    pub fn set_flag(&mut self, i: usize, flag: u8) -> Result<(), BoxError> {
        if flag != FLAG_FLUID && flag != FLAG_INACTIVE && self.wall_of(flag).is_none() {
            return Err(BoxError::BadFlag(flag));
        }
        self.flags[i] = flag;
        if flag != FLAG_FLUID {
            self.f[0][i] = [0; Q];
            self.f[1][i] = [0; Q];
        }
        Ok(())
    }

    /// Flag of cell `i`.
    pub fn flag(&self, i: usize) -> u8 {
        self.flags[i]
    }

    /// Sets the body-force acceleration (small format) for the following steps.
    pub fn set_accel(&mut self, accel: [i64; 3]) {
        self.accel = accel;
    }

    /// The body-force acceleration.
    pub fn accel(&self) -> [i64; 3] {
        self.accel
    }

    /// The acceleration of the step before (zero before the first step).
    pub fn accel_prev(&self) -> [i64; 3] {
        self.accel_prev
    }

    /// The kick `K = half2(A_prev, A)` of the next collision (`docs/spec/force.md` 2.4).
    pub fn kick(&self) -> [i64; 3] {
        kick_of(&self.accel_prev, &self.accel)
    }

    /// Pre-collision deviations of cell `i` at the current time.
    pub fn cell(&self, i: usize) -> &[i64; Q] {
        &self.f[self.src][i]
    }

    /// Sets the pre-collision deviations of cell `i`.
    pub fn set_cell(&mut self, i: usize, df: &[i64; Q]) {
        self.f[self.src][i] = *df;
    }

    /// `[drho, u_x, u_y, u_z]` of cell `i` from the last macroscopic pass.
    pub fn macro_at(&self, i: usize) -> [i64; 4] {
        self.mac[i]
    }

    /// The range record: the bits of [`range`] of every check that failed since the record
    /// was cleared.
    pub fn range(&self) -> u8 {
        self.range
    }

    /// Clears the range record.
    pub fn clear_range(&mut self) {
        self.range = 0;
    }

    /// The checks the host makes outside the step (section 9): parameters, wall velocities,
    /// acceleration, and the stored values of the fluid cells.
    pub fn check_inputs(&self, kernel: &IntKernel) -> Result<(), BoxError> {
        if !kernel.parameters_in_range() {
            return Err(BoxError::ParametersOutOfRange);
        }
        if let Some(w) = self
            .walls
            .iter()
            .position(|u| !kernel.wall_velocity_in_range(u))
        {
            return Err(BoxError::WallVelocityOutOfRange(w));
        }
        if !kernel.accel_in_range(&self.accel) {
            return Err(BoxError::AccelOutOfRange);
        }
        for (i, cell) in self.f[self.src].iter().enumerate() {
            let fluid = self.flags[i] == FLAG_FLUID;
            if fluid && (0..Q).any(|q| kernel.stored_range(q, cell[q]) != 0) {
                return Err(BoxError::StoredValueOutOfRange(i));
            }
        }
        Ok(())
    }

    /// Sum of the deviations and of the momentum `j` over the fluid cells: exact.
    pub fn totals(&self) -> (i128, [i128; 3]) {
        let mut mass = 0i128;
        let mut mom = [0i128; 3];
        for (i, cell) in self.f[self.src].iter().enumerate() {
            if self.flags[i] != FLAG_FLUID {
                continue;
            }
            for (q, &v) in cell.iter().enumerate() {
                mass += i128::from(v);
                for a in 0..3 {
                    mom[a] += i128::from(C[q][a]) * i128::from(v);
                }
            }
        }
        (mass, mom)
    }

    /// Sum over the fluid cells of the integer `rho K` that the next collision adds to the
    /// momentum.
    pub fn force_momentum(&self, kernel: &IntKernel) -> [i128; 3] {
        let mut sum = [0i128; 3];
        let kick = self.kick();
        for (i, cell) in self.f[self.src].iter().enumerate() {
            if self.flags[i] != FLAG_FLUID {
                continue;
            }
            let drho = kernel.macros_with(cell, &kick)[0];
            let ra = kernel.force_momentum(drho, &kick);
            for a in 0..3 {
                sum[a] += i128::from(ra[a]);
            }
        }
        sum
    }

    /// Phase (a) of a step (section 4): density deviation and velocity of the fluid cells,
    /// zero and the wall velocity of the solid cells; inactive cells keep what they have.
    /// Records the checks R1 and R2 (R2 on `u` and on the stored velocity `w = u - K`).
    pub fn macro_pass(&mut self, kernel: &IntKernel) {
        let kick = self.kick();
        for i in 0..self.cells() {
            let flag = self.flags[i];
            if flag == FLAG_FLUID {
                let m = kernel.macros_with(&self.f[self.src][i], &kick);
                let w = [0, 1, 2].map(|a| m[a + 1] - kick[a]);
                self.range |= kernel.macro_range(&m) | kernel.stored_velocity_range(&w);
                self.mac[i] = m;
            } else if let Some(w) = self.wall_of(flag) {
                let u = self.walls[w];
                self.mac[i] = [0, u[0], u[1], u[2]];
            }
        }
    }

    /// What the gradient sees one cell from `i` along `axis`.
    fn neighbor(&self, i: usize, axis: usize, dir: i32) -> IntNb {
        let mut offset = [0; 3];
        offset[axis] = dir;
        let Some(n) = self.shifted(i, offset) else {
            return IntNb::Missing;
        };
        let m = self.mac[n];
        match self.flags[n] {
            FLAG_FLUID => IntNb::Fluid(m),
            FLAG_INACTIVE => IntNb::Missing,
            _ => IntNb::Solid([m[1], m[2], m[3]]),
        }
    }

    /// The gradients of fluid cell `i` from the last macroscopic pass (section 5.2).
    pub fn gradient(&self, kernel: &IntKernel, i: usize) -> IntGrad {
        let mut g = IntGrad::default();
        for axis in 0..3 {
            let (minus, plus) = (self.neighbor(i, axis, -1), self.neighbor(i, axis, 1));
            let (row, slope) = kernel.gradient_axis(&self.mac[i], &minus, &plus);
            g.u[axis] = row;
            g.rho[axis] = slope;
        }
        g
    }

    /// Phase (b) of a step (sections 5 and 6): gradients, collision and push into `F_dst`.
    /// Records the checks R3 to R5.
    pub fn collide_push(&mut self, kernel: &IntKernel) {
        let (src, dst) = (self.src, 1 - self.src);
        let kick = self.kick();
        for i in 0..self.cells() {
            if self.flags[i] != FLAG_FLUID {
                continue;
            }
            let grad = kernel.needs_gradients().then(|| self.gradient(kernel, i));
            let out = kernel.collide_cell(&self.f[src][i], grad.as_ref(), &kick);
            self.range |= out.range;
            for (q, &value) in out.f.iter().enumerate() {
                let Some(target) = self.shifted(i, C[q]) else {
                    continue;
                };
                let flag = self.flags[target];
                if flag == FLAG_FLUID {
                    self.f[dst][target][q] = value;
                } else if let Some(w) = self.wall_of(flag) {
                    let back = kernel.reflect(value, q, out.rho, &self.walls[w]);
                    self.range |= kernel.stored_range(Q - 1 - q, back);
                    self.f[dst][i][Q - 1 - q] = back;
                }
            }
        }
    }

    /// One time step: phase (a), phase (b), swap.
    pub fn step(&mut self, kernel: &IntKernel) {
        self.macro_pass(kernel);
        self.collide_push(kernel);
        self.src = 1 - self.src;
        self.accel_prev = self.accel;
    }

    /// The stored integers of `F_src` as bytes (section 10): a mark, the two binary points,
    /// the size of the box, the previous step's acceleration (`docs/spec/force.md` 3), then
    /// 27 little-endian `i64` per cell.
    pub fn checkpoint(&self, kernel: &IntKernel) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER + self.cells() * Q * 8);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&kernel.small_bits().to_le_bytes());
        out.extend_from_slice(&kernel.unit_bits().to_le_bytes());
        for n in self.n {
            out.extend_from_slice(&(n as u64).to_le_bytes());
        }
        for a in self.accel_prev {
            out.extend_from_slice(&a.to_le_bytes());
        }
        for cell in &self.f[self.src] {
            for v in cell {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// Loads `F_src` and the previous step's acceleration from a checkpoint of a box of the
    /// same size written with the same binary points. `F_dst`, M and the range record are
    /// reset; flags, walls and the acceleration are kept.
    pub fn restore(&mut self, kernel: &IntKernel, bytes: &[u8]) -> Result<(), BoxError> {
        let header = HEADER;
        if bytes.len() < header || &bytes[..8] != MAGIC {
            return Err(BoxError::BadCheckpoint("no mark of integer deviations"));
        }
        let word = |at: usize| {
            u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
        };
        if word(8) != kernel.small_bits() || word(12) != kernel.unit_bits() {
            return Err(BoxError::BadCheckpoint("other binary points"));
        }
        let long = |at: usize| {
            let mut b = [0u8; 8];
            b.copy_from_slice(&bytes[at..at + 8]);
            b
        };
        for (a, &size) in self.n.iter().enumerate() {
            if u64::from_le_bytes(long(16 + 8 * a)) != size as u64 {
                return Err(BoxError::BadCheckpoint("other box size"));
            }
        }
        if bytes.len() != header + self.cells() * Q * 8 {
            return Err(BoxError::BadCheckpoint("wrong length"));
        }
        self.accel_prev = [0, 1, 2].map(|a| i64::from_le_bytes(long(40 + 8 * a)));
        let src = self.src;
        for (i, cell) in self.f[src].iter_mut().enumerate() {
            for (q, v) in cell.iter_mut().enumerate() {
                *v = i64::from_le_bytes(long(header + (i * Q + q) * 8));
            }
        }
        self.f[1 - src].iter_mut().for_each(|cell| *cell = [0; Q]);
        self.mac.iter_mut().for_each(|m| *m = [0; 4]);
        self.range = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intk::{Recip, SMALL_BITS, UNIT_BITS, range, to_f64, to_fix};
    use lbm_ref::fx::take_overflow;
    use lbm_ref::{Dd, Lattice, Params, Real, Sim, equilibrium};

    fn params(nu: f64, sigma: (i64, i64), c_wale: f64) -> Params<Dd> {
        Params {
            nu: Dd::from_f64(nu),
            bulk_ratio: Dd::from_ratio(5, 8),
            omega2: None,
            sigma: Dd::from_ratio(sigma.0, sigma.1),
            c_wale: Dd::from_f64(c_wale),
            galilean_correction: true,
            fd_defect: true,
            momentum_closure: false,
            rest_from_sum: false,
            post_correction: true,
        }
    }

    fn kernel(par: &Params<Dd>) -> IntKernel {
        IntKernel::new(par, SMALL_BITS, UNIT_BITS, Recip::Series).unwrap()
    }

    fn fix(v: f64) -> i64 {
        to_fix(v, SMALL_BITS).unwrap()
    }

    /// Equilibrium deviations of a density and a velocity, rounded to the normative small format.
    fn equilibrium_cell(rho: f64, u: [f64; 3]) -> [i64; Q] {
        let lat = Lattice::<Dd>::new();
        equilibrium(&lat, Dd::from_f64(rho), &u.map(Dd::from_f64))
            .map(|v| v.scale2(SMALL_BITS as i32).round_to_i64().unwrap())
    }

    /// A smooth disturbance of density and velocity around `u0`.
    fn wavy(x: [usize; 3], n: [usize; 3], u0: [f64; 3]) -> (f64, [f64; 3]) {
        let phase = |a: usize| 2.0 * std::f64::consts::PI * x[a] as f64 / n[a] as f64;
        let (px, py, pz) = (phase(0), phase(1), phase(2));
        (
            1.0 + 0.01 * px.sin() * py.cos() + 0.004 * pz.sin(),
            [
                u0[0] + 0.010 * py.sin() * pz.cos(),
                u0[1] + 0.008 * pz.sin() * px.cos(),
                u0[2] + 0.006 * px.sin() * py.sin(),
            ],
        )
    }

    fn fill(sim: &mut IntBox, u0: [f64; 3]) {
        for i in 0..sim.cells() {
            if sim.flag(i) == FLAG_FLUID {
                let (rho, u) = wavy(sim.position(i), sim.dims(), u0);
                sim.set_cell(i, &equilibrium_cell(rho, u));
            }
        }
    }

    /// A channel along x and y between a wall at rest at z = 0 and a wall moving with
    /// `top` at z = nz - 1.
    fn channel(n: [usize; 3], top: [i64; 3]) -> IntBox {
        let mut sim = IntBox::new(n, [true; 3]).unwrap();
        let moving = sim.add_wall(top).unwrap();
        for i in 0..sim.cells() {
            let z = sim.position(i)[2];
            if z == 0 {
                sim.set_flag(i, 1).unwrap();
            } else if z == n[2] - 1 {
                sim.set_flag(i, moving).unwrap();
            }
        }
        sim
    }

    #[test]
    fn moving_plane_walls_change_no_mass_and_the_flow_follows_the_fp64_reference() {
        let par = params(1.0 / 32.0, (63, 64), 0.325);
        let k = kernel(&par);
        let n = [4, 3, 10];
        // a wall velocity on a coarse binary grid, where the products of the wall term tie
        let top = [fix(1.0 / 16.0), fix(-1.0 / 32.0), 0];
        let mut sim = channel(n, top);
        fill(&mut sim, [0.02, 0.0, 0.0]);
        sim.check_inputs(&k).unwrap();

        let mut reference = Sim::<f64>::new(n[0], n[1], n[2], par.convert()).unwrap();
        let moving = reference.add_wall(top.map(|v| to_f64(v, SMALL_BITS))).unwrap();
        for i in 0..sim.cells() {
            let x = sim.position(i);
            match sim.flag(i) {
                FLAG_FLUID => {}
                1 => reference.set_flag(x[0], x[1], x[2], 1).unwrap(),
                _ => reference.set_flag(x[0], x[1], x[2], moving).unwrap(),
            }
        }
        for i in 0..sim.cells() {
            reference.populations_mut()[i] = sim.cell(i).map(|v| to_f64(v, SMALL_BITS));
        }

        let steps = 400;
        let (mass0, _) = sim.totals();
        let mut mass_changes = 0;
        for _ in 0..steps {
            sim.step(&k);
            mass_changes += u32::from(sim.totals().0 != mass0);
        }
        reference.run(steps);
        sim.macro_pass(&k);
        let mac = reference.macroscopic();
        let mut worst = 0.0f64;
        let mut wall_speed = 0.0f64;
        for (i, want) in mac.iter().enumerate() {
            if sim.flag(i) != FLAG_FLUID {
                continue;
            }
            let m = sim.macro_at(i);
            for c in 0..4 {
                worst = worst.max((to_f64(m[c], SMALL_BITS) - want[c]).abs());
            }
            if sim.position(i)[2] == n[2] - 2 {
                wall_speed = wall_speed.max(to_f64(m[1], SMALL_BITS));
            }
        }
        println!(
            "channel {n:?} with a wall moving at (1/16, -1/32, 0), WALE and blending, {steps} \
             steps: steps on which the total mass differed from the start {mass_changes} (must \
             be 0); range record {} (must be 0); largest |drho, u - fp64 reference| \
             {worst:.3e} (tolerance 1e-11); u_x next to the moving wall {wall_speed:.4}",
            sim.range()
        );
        assert_eq!(mass_changes, 0);
        assert_eq!(sim.range(), 0);
        assert!(!take_overflow());
        assert!(worst < 1e-11);
        assert!(wall_speed > 0.04);
    }

    #[test]
    fn walls_at_rest_of_any_shape_change_no_mass() {
        let par = params(1.0 / 64.0, (63, 64), 0.325);
        let k = kernel(&par);
        let n = [6, 5, 6];
        let mut sim = IntBox::new(n, [true; 3]).unwrap();
        for i in 0..sim.cells() {
            let x = sim.position(i);
            // a block with a step
            let inside = (2..4).contains(&x[0]) && (1..3).contains(&x[1]) && (2..5).contains(&x[2])
                || x == [4, 2, 3];
            if inside {
                sim.set_flag(i, 1).unwrap();
            }
        }
        fill(&mut sim, [0.03, -0.01, 0.02]);
        sim.set_accel([fix(1e-5), fix(-2e-5), fix(3e-6)]);
        sim.check_inputs(&k).unwrap();
        let (mass0, mom0) = sim.totals();
        let steps = 200;
        let mut mass_changes = 0;
        for _ in 0..steps {
            sim.step(&k);
            mass_changes += u32::from(sim.totals().0 != mass0);
        }
        let (_, mom1) = sim.totals();
        println!(
            "box {n:?} with a stepped block at rest and a body force, {steps} steps: steps on \
             which the total mass differed from the start {mass_changes} (must be 0); range \
             record {} (must be 0); x momentum went from {:.4e} to {:.4e}",
            sim.range(),
            mom0[0] as f64 * 2f64.powi(-(SMALL_BITS as i32)),
            mom1[0] as f64 * 2f64.powi(-(SMALL_BITS as i32))
        );
        assert_eq!(mass_changes, 0);
        assert_eq!(sim.range(), 0);
        assert!(!take_overflow());
    }

    #[test]
    fn a_step_adds_exactly_the_integer_force_to_the_momentum() {
        for (sigma, c_wale) in [((63, 64), 0.325), ((1, 1), 0.0), ((0, 1), 0.0)] {
            let par = params(1.0 / 512.0, sigma, c_wale);
            let k = kernel(&par);
            let mut sim = IntBox::new([5, 4, 3], [true; 3]).unwrap();
            fill(&mut sim, [0.04, -0.025, 0.015]);
            let steps = 100;
            let mut wrong = 0;
            let mut total = [0i128; 3];
            for step in 0..steps {
                // a force that changes from step to step
                let scale = 1.0 + 0.5 * (step as f64 * 0.3).sin();
                sim.set_accel([fix(1e-4 * scale), fix(-3e-5 * scale), fix(7e-6)]);
                let (mass0, mom0) = sim.totals();
                let force = sim.force_momentum(&k);
                sim.step(&k);
                let (mass1, mom1) = sim.totals();
                let exact = mass1 == mass0 && (0..3).all(|a| mom1[a] - mom0[a] == force[a]);
                wrong += u32::from(!exact);
                for a in 0..3 {
                    total[a] += force[a];
                }
            }
            println!(
                "periodic box, sigma {}/{}, C_w {c_wale}, {steps} steps with a changing body \
                 force: steps on which mass changed or momentum changed by something else than \
                 the sum of the integers rho a: {wrong} (must be 0); momentum added in x \
                 {:.6e}; range record {}",
                sigma.0,
                sigma.1,
                total[0] as f64 * 2f64.powi(-(SMALL_BITS as i32)),
                sim.range()
            );
            assert_eq!(wrong, 0);
            assert_eq!(sim.range(), 0);
        }
        assert!(!take_overflow());
    }

    #[test]
    fn a_run_resumed_from_the_stored_integers_gives_the_same_bits() {
        let par = params(1.0 / 64.0, (63, 64), 0.325);
        let k = kernel(&par);
        let n = [4, 4, 8];
        let top = [fix(0.05), fix(0.02), 0];
        let mut sim = channel(n, top);
        fill(&mut sim, [0.02, 0.01, 0.0]);
        sim.set_accel([fix(2e-5), 0, 0]);
        for _ in 0..30 {
            sim.step(&k);
        }
        let saved = sim.checkpoint(&k);
        for _ in 0..30 {
            sim.step(&k);
        }
        sim.macro_pass(&k);

        let mut resumed = channel(n, top);
        resumed.set_accel([fix(2e-5), 0, 0]);
        resumed.restore(&k, &saved).unwrap();
        for _ in 0..30 {
            resumed.step(&k);
        }
        resumed.macro_pass(&k);
        let different = (0..sim.cells())
            .filter(|&i| sim.cell(i) != resumed.cell(i) || sim.macro_at(i) != resumed.macro_at(i))
            .count();
        println!(
            "channel {n:?}, 30 steps, checkpoint of {} bytes, 30 steps more: cells that differ \
             between the resumed and the uninterrupted run {different} (must be 0)",
            saved.len()
        );
        assert_eq!(different, 0);

        // the same state through fp64 is not the same state
        let mut through_fp64 = channel(n, top);
        through_fp64.restore(&k, &saved).unwrap();
        let mut changed = 0;
        for i in 0..through_fp64.cells() {
            let back = through_fp64.cell(i).map(|v| fix(to_f64(v, SMALL_BITS)));
            changed += (0..Q)
                .filter(|&q| back[q] != through_fp64.cell(i)[q])
                .count();
        }
        println!(
            "the same checkpoint converted to fp64 and back: {changed} of {} stored values \
             change",
            through_fp64.cells() * Q
        );
        assert!(changed > 0);

        let other = IntKernel::new(&par, 60, 62, Recip::Series).unwrap();
        assert!(matches!(
            resumed.restore(&other, &saved),
            Err(BoxError::BadCheckpoint(_))
        ));
        assert!(matches!(
            resumed.restore(&k, &saved[..saved.len() - 8]),
            Err(BoxError::BadCheckpoint(_))
        ));
    }

    #[test]
    fn the_range_record_keeps_what_left_the_range_until_it_is_cleared() {
        let par = params(1.0 / 64.0, (63, 64), 0.0);
        let k = kernel(&par);
        let build = || {
            let mut sim = IntBox::new([4, 4, 4], [true; 3]).unwrap();
            fill(&mut sim, [0.03, 0.0, 0.0]);
            sim
        };
        let quiet = {
            let mut sim = build();
            for _ in 0..20 {
                sim.step(&k);
            }
            sim.range()
        };

        // R1 alone: every stored value inside its limit, their sum above 5/8
        let mut dense = build();
        let mut cell = [0i64; Q];
        cell[13] = fix(0.40);
        for q in [4, 10, 12, 14, 16, 22] {
            cell[q] = fix(0.05);
        }
        dense.set_cell(21, &cell);
        dense.check_inputs(&k).unwrap();
        dense.macro_pass(&k);
        let after_macro = dense.range();
        dense.step(&k);
        dense.step(&k);
        let kept = dense.range();
        dense.clear_range();
        let cleared = dense.range();

        // R5 at the input: the host check refuses it, the step records it
        let mut large = build();
        let mut cell = *large.cell(5);
        cell[0] = fix(1.0 / 32.0) + 1;
        large.set_cell(5, &cell);
        let refused = large.check_inputs(&k);

        // a wall faster than the limit and a force above the limit are refused
        let mut fast_wall = build();
        fast_wall.add_wall([fix(0.26), 0, 0]).unwrap();
        let mut strong = build();
        strong.set_accel([0, fix(1.0 / 64.0) + 1, 0]);

        println!(
            "range record: quiet run {quiet}; one cell with drho = 0.70 from stored values \
             inside their limits: {after_macro} after the macroscopic pass, {kept} two steps \
             later, {cleared} after clearing (expected 0, 1, a value with bit 1, 0)"
        );
        assert_eq!(quiet, 0);
        assert_eq!(after_macro, range::DENSITY);
        assert_eq!(kept & range::DENSITY, range::DENSITY);
        assert_eq!(cleared, 0);
        assert_eq!(refused, Err(BoxError::StoredValueOutOfRange(5)));
        assert_eq!(
            fast_wall.check_inputs(&k),
            Err(BoxError::WallVelocityOutOfRange(1))
        );
        assert_eq!(strong.check_inputs(&k), Err(BoxError::AccelOutOfRange));
        take_overflow();
    }

    #[test]
    fn open_faces_and_inactive_cells_drop_values_and_give_no_gradient() {
        let par = params(1.0 / 64.0, (63, 64), 0.0);
        let k = kernel(&par);
        let mut sim = IntBox::new([4, 3, 3], [false, true, true]).unwrap();
        let hole = sim.index([2, 1, 1]);
        sim.set_flag(hole, FLAG_INACTIVE).unwrap();
        fill(&mut sim, [0.02, 0.01, 0.0]);
        sim.macro_pass(&k);
        // x gradient: none at an open face and next to the inactive cell
        for x in [[0, 1, 1], [3, 0, 2], [1, 1, 1], [3, 1, 1]] {
            let g = sim.gradient(&k, sim.index(x));
            assert_eq!((g.u[0], g.rho[0]), Default::default(), "cell {x:?}");
        }
        let inner = sim.gradient(&k, sim.index([1, 1, 2]));
        assert_ne!(inner.u[0][1].0, 0);
        // nothing is written into the inactive cell, and the mass that leaves is gone
        let (mass0, _) = sim.totals();
        sim.step(&k);
        assert_eq!(sim.cell(hole), &[0; Q]);
        assert_eq!(sim.macro_at(hole), [0; 4]);
        assert_ne!(sim.totals().0, mass0);
        take_overflow();
    }
}
