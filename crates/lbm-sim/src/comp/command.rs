//! The commanded values of a compressible run (`docs/spec/compressible.md` section 19): the
//! start-up ramp of `[startup]` and the transitions of `[[schedule]]`.
//!
//! Every commanded quantity is a [`Transition`] of [`crate::ramp`], a function of the step
//! number alone: the free stream of the frame (`frame.free_stream`) and, per face, the
//! velocity, the pressure, the normal pressure derivative and the normal velocity
//! derivative. A run continued from a checkpoint builds the same transitions from the
//! configuration and brings them to its step, so it computes the bits of a run in one piece.
//!
//! What a step `n` uses (19.2):
//!
//! * the body force `a_n = U(t_{n+1}) - U(t_n)` per step, in lattice units of level 0: the
//!   frame accelerates the fluid from the velocity it had at the start of the ramp to the
//!   free stream, and does the work `rho u . a` on it (spec 6.4);
//! * the face values and the targets of the layers in the middle of the step: the mean of
//!   the values right after its start and right before its end (spec 14.6), with the free
//!   stream `U(t_n) + a_n / 2` added to the velocities of the faces.
//!
//! The ramp time is `startup.ramp_time`; absent, there is no ramp (19.1): an impulsive start
//! is a problem the compressible model solves as it is, its waves leave through the open
//! faces and layers, and the isothermal default of five convective times is not taken over.
//! Without a ramp the quantities start at their targets and the fluid at the free stream:
//! the limit of a ramp that is short against every time of the flow, without the impulse of
//! a whole free stream in one step. A schedule entry without `duration` takes the ramp time.

use lbm_io::config::{BoundaryCondition, CompUnits, Config, Face as ConfigFace};
use lbm_kernels::comp_open::{FACES, Face, OpenParams, target};

use crate::error::SimError;
use crate::ramp::Transition;

/// The four commanded quantities of a face, in this order.
const VELOCITY: usize = 0;
const PRESSURE: usize = 1;
const PRESSURE_GRADIENT: usize = 2;
const VELOCITY_GRADIENT: usize = 3;
const KINDS: usize = 4;

/// What a schedule entry commands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Quantity {
    Frame,
    Face(usize, usize),
}

/// One `[[schedule]]` entry in steps.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Entry {
    step: u64,
    quantity: Quantity,
    to: [f64; 3],
    ramp_steps: f64,
}

/// The commanded values of a compressible case, in SI units (velocities in m/s of the
/// inertial frame for the faces, pressures in Pa relative to the reference state).
#[derive(Clone, Debug)]
pub struct CompCommands {
    units: CompUnits,
    faces: [BoundaryCondition; FACES],
    frame: Transition,
    face: [[Transition; KINDS]; FACES],
    /// The schedule in the order it is applied: by step, then by start time, then in the
    /// order of the file.
    entries: Vec<Entry>,
    /// Entries applied so far.
    applied: usize,
    /// The step the transitions are good for: entries up to it are applied.
    step: u64,
    ramp_steps: f64,
    /// The transitions of step 0 before the schedule, for [`CompCommands::rewind`].
    start: (Transition, [[Transition; KINDS]; FACES]),
    /// The case starts from `[initial]`.
    from_file: bool,
}

/// The values a face prescribes, in SI units.
fn targets_of(bc: &BoundaryCondition) -> [[f64; 3]; KINDS] {
    let scalar = |v: f64| [v, 0.0, 0.0];
    let mut t = [[0.0; 3]; KINDS];
    match *bc {
        BoundaryCondition::VelocityInlet {
            velocity,
            pressure_gradient,
            ..
        } => {
            t[VELOCITY] = velocity;
            t[PRESSURE_GRADIENT] = scalar(pressure_gradient);
        }
        BoundaryCondition::PressureOutlet {
            pressure,
            velocity_gradient,
            ..
        } => {
            t[PRESSURE] = scalar(pressure);
            t[VELOCITY_GRADIENT] = velocity_gradient;
        }
        BoundaryCondition::Outflow {
            pressure_gradient,
            velocity_gradient,
            ..
        } => {
            t[PRESSURE_GRADIENT] = scalar(pressure_gradient);
            t[VELOCITY_GRADIENT] = velocity_gradient;
        }
        BoundaryCondition::FarField {
            velocity, pressure, ..
        } => {
            t[VELOCITY] = velocity;
            t[PRESSURE] = scalar(pressure);
        }
        BoundaryCondition::Wall { .. } | BoundaryCondition::Periodic {} | BoundaryCondition::Symmetry {} => {}
    }
    t
}

/// The face in kernel form for the values `v` (SI, in the order of the four kinds) and the
/// free stream `free` (m/s) of the frame (spec 16.4).
pub fn face_of(
    face: ConfigFace,
    bc: &BoundaryCondition,
    units: &CompUnits,
    v: &[[f64; 3]; KINDS],
    free: [f64; 3],
) -> Result<Face, SimError> {
    let with_free = |v: [f64; 3]| units.velocity_to_lattice([v[0] + free[0], v[1] + free[1], v[2] + free[2]]);
    let (gamma, theta) = (units.gamma, units.theta);
    Ok(match bc {
        BoundaryCondition::Periodic {} => Face::periodic(),
        BoundaryCondition::Symmetry {} => Face::symmetry(),
        // the entropy variable of the reference state, rho = 1: A = theta_inf
        BoundaryCondition::VelocityInlet { .. } => Face::velocity(
            with_free(v[VELOCITY]),
            theta,
            units.density_gradient(v[PRESSURE_GRADIENT][0]),
        ),
        BoundaryCondition::PressureOutlet { .. } => Face::pressure(
            units.pressure_to_lattice(v[PRESSURE][0]),
            units.velocity_gradient(v[VELOCITY_GRADIENT]),
        ),
        BoundaryCondition::Outflow { .. } => Face::outflow(
            units.density_gradient(v[PRESSURE_GRADIENT][0]),
            units.velocity_gradient(v[VELOCITY_GRADIENT]),
        ),
        // the state on the reference isentrope at the given pressure
        BoundaryCondition::FarField { .. } => {
            let ratio = units.pressure_to_lattice(v[PRESSURE][0]) / units.reference_pressure();
            Face::farfield(
                ratio.powf(1.0 / gamma),
                with_free(v[VELOCITY]),
                theta * ratio.powf((gamma - 1.0) / gamma),
            )
        }
        BoundaryCondition::Wall { .. } => {
            return Err(SimError::Unsupported(format!(
                "boundary.{}: walls in the compressible model (wall work W4)",
                face.key()
            )));
        }
    })
}

/// The faces of `config` at the values of the configuration, in kernel form.
pub fn faces_at_targets(config: &Config, units: &CompUnits) -> Result<[Face; FACES], SimError> {
    let mut faces = [Face::periodic(); FACES];
    for (i, face) in ConfigFace::ALL.into_iter().enumerate() {
        let bc = config.face(face);
        faces[i] = face_of(face, &bc, units, &targets_of(&bc), config.frame.free_stream)?;
    }
    Ok(faces)
}

/// The ramp time of a compressible case in s: `startup.ramp_time`, 0 when it is not given
/// (19.1; the isothermal run takes `Config::ramp_time`, five convective times by default).
pub fn ramp_time(config: &Config) -> f64 {
    config.startup.ramp_time.unwrap_or(0.0)
}

/// The first step that starts at or after `time`: `ceil(time / dt0)`, with a quotient within
/// `1e-9` of a whole number taken as that number (a start of `0.3` s with steps of `0.1` s is
/// step 3).
pub fn step_at(time: f64, dt0: f64) -> u64 {
    let x = time / dt0;
    let whole = x.round();
    let s = if (x - whole).abs() <= 1e-9 * x.abs().max(1.0) {
        whole
    } else {
        x.ceil()
    };
    s.max(0.0) as u64
}

/// The quantity a schedule key names.
fn quantity_of(key: &str) -> Result<Quantity, SimError> {
    if key == "frame.free_stream" {
        return Ok(Quantity::Frame);
    }
    let unknown = || {
        SimError::Unsupported(format!(
            "[[schedule]] key `{key}`: the compressible run commands frame.free_stream and boundary.<face>.velocity, pressure, pressure_gradient and velocity_gradient (spec 19.1)"
        ))
    };
    let rest = key.strip_prefix("boundary.").ok_or_else(unknown)?;
    let (face, what) = rest.split_once('.').ok_or_else(unknown)?;
    let i = ConfigFace::ALL
        .iter()
        .position(|f| f.key() == face)
        .ok_or_else(unknown)?;
    let kind = match what {
        "velocity" => VELOCITY,
        "pressure" => PRESSURE,
        "pressure_gradient" => PRESSURE_GRADIENT,
        "velocity_gradient" => VELOCITY_GRADIENT,
        _ => return Err(unknown()),
    };
    Ok(Quantity::Face(i, kind))
}

fn mid_step(t: &Transition, step: u64) -> [f64; 3] {
    let (now, next) = (t.value_at(step), t.value_before(step + 1));
    std::array::from_fn(|k| 0.5 * (now[k] + next[k]))
}

impl CompCommands {
    /// The commanded values of `config`: every quantity goes from zero at step 0 to the value
    /// of its key over [`ramp_time`], or is at that value from the start when it is 0; then
    /// the schedule.
    pub fn new(config: &Config, units: &CompUnits) -> Result<CompCommands, SimError> {
        let ramp = ramp_time(config);
        if !(ramp.is_finite() && ramp >= 0.0) {
            return Err(SimError::Invalid(format!(
                "startup.ramp_time: {ramp} s is not a usable ramp time"
            )));
        }
        // a start from `[initial]` has the flow of the file: no start-up ramp (spec 20.1)
        let ramp_steps = if config.initial.is_some() { 0.0 } else { ramp / units.dt0 };
        let start = |to: [f64; 3]| {
            if ramp_steps > 0.0 {
                Transition::new([0.0; 3], to, 0, ramp_steps)
            } else {
                Transition::settled(to)
            }
        };
        let faces: [BoundaryCondition; FACES] = std::array::from_fn(|i| config.face(ConfigFace::ALL[i]));
        let face = std::array::from_fn(|i| targets_of(&faces[i]).map(start));
        let mut entries = Vec::with_capacity(config.schedule.len());
        for e in &config.schedule {
            let quantity = quantity_of(&e.key)?;
            let c = e.value.components();
            let to = match (quantity, c.len()) {
                (Quantity::Frame, 3) | (Quantity::Face(_, VELOCITY | VELOCITY_GRADIENT), 3) => [c[0], c[1], c[2]],
                (Quantity::Face(_, PRESSURE | PRESSURE_GRADIENT), 1) => [c[0], 0.0, 0.0],
                _ => {
                    return Err(SimError::Invalid(format!(
                        "[[schedule]] key `{}`: {} numbers do not fit the key",
                        e.key,
                        c.len()
                    )));
                }
            };
            let ramp = e.duration.unwrap_or(ramp) / units.dt0;
            entries.push((e.start, Entry {
                step: step_at(e.start, units.dt0),
                quantity,
                to,
                ramp_steps: ramp,
            }));
        }
        // stable: entries of the same step keep the order of their start times, then of the file
        entries.sort_by(|a, b| a.1.step.cmp(&b.1.step).then(a.0.total_cmp(&b.0)));
        let frame = start(config.frame.free_stream);
        let mut commands = CompCommands {
            units: *units,
            faces,
            frame,
            face,
            start: (frame, face),
            from_file: config.initial.is_some(),
            entries: entries.into_iter().map(|(_, e)| e).collect(),
            applied: 0,
            step: 0,
            ramp_steps,
        };
        commands.advance(0)?;
        Ok(commands)
    }

    /// Applies the schedule entries up to `step`. Steps only go forward.
    pub fn advance(&mut self, step: u64) -> Result<(), SimError> {
        if step < self.step {
            return Err(SimError::Invalid(format!(
                "CompCommands::advance: step {step} is before step {}",
                self.step
            )));
        }
        while let Some(e) = self.entries.get(self.applied) {
            if e.step > step {
                break;
            }
            let t = match e.quantity {
                Quantity::Frame => &mut self.frame,
                Quantity::Face(i, k) => &mut self.face[i][k],
            };
            t.retarget(e.step, e.to, e.ramp_steps);
            self.applied += 1;
        }
        self.step = step;
        Ok(())
    }

    /// Back to step 0, before any schedule entry (a run continued from a checkpoint brings
    /// the transitions to its step again).
    pub fn rewind(&mut self) {
        (self.frame, self.face) = self.start;
        self.applied = 0;
        self.step = 0;
    }

    fn check_step(&self, step: u64) -> Result<(), SimError> {
        if step != self.step {
            return Err(SimError::Invalid(format!(
                "CompCommands: the values of step {step} asked for at step {}",
                self.step
            )));
        }
        Ok(())
    }

    /// The length of the start-up ramp in steps of level 0 (0: none).
    pub fn ramp_steps(&self) -> f64 {
        self.ramp_steps
    }

    /// Number of `[[schedule]]` entries.
    pub fn entries(&self) -> usize {
        self.entries.len()
    }

    /// The velocity of the fluid at step 0, lattice units: the free stream the frame starts
    /// from (zero with a ramp, the free stream without one).
    pub fn initial_velocity(&self) -> [f64; 3] {
        self.units.velocity_to_lattice(self.frame.value_before(0))
    }

    /// The free stream the frame ends at once the start-up ramp is over, lattice units.
    pub fn target_velocity(&self) -> [f64; 3] {
        self.units.velocity_to_lattice(self.frame.to)
    }

    /// The body-force acceleration of step `step` on level 0, lattice units: the change of
    /// the free stream over the step.
    pub fn accel(&self, step: u64) -> Result<[f64; 3], SimError> {
        self.check_step(step)?;
        let (now, next) = (self.frame.value_before(step), self.frame.value_before(step + 1));
        Ok(self.units.velocity_to_lattice(std::array::from_fn(|k| next[k] - now[k])))
    }

    /// [`CompCommands::accel`] of any step, from the start of the commands (a resumed run's
    /// checks, `docs/spec/force.md` 3).
    pub fn accel_of(&self, step: u64) -> Result<[f64; 3], SimError> {
        let mut c = self.clone();
        c.rewind();
        c.advance(step)?;
        c.accel(step)
    }

    /// The acceleration of the step before `step`, zero at step 0: the force the stored
    /// distributions carry at the start of `step` (`docs/spec/force.md` 2.1, 4).
    pub fn accel_before(&self, step: u64) -> Result<[f64; 3], SimError> {
        if step == 0 {
            return Ok([0.0; 3]);
        }
        self.accel_of(step - 1)
    }

    /// The largest component of the body-force acceleration over every step of the run,
    /// lattice units of level 0, and the first step that has it (spec 19.2): the start-up
    /// ramp and the changes of the free stream in the schedule. Stretches where the free stream
    /// is settled are skipped to the next schedule entry.
    pub fn largest_accel(&self) -> Result<(f64, u64), SimError> {
        let mut c = self.clone();
        c.rewind();
        let mut largest = (0.0f64, 0u64);
        let mut step = 0u64;
        loop {
            c.advance(step)?;
            if c.frame.is_settled_at(step) {
                match c.entries.get(c.applied) {
                    Some(e) => {
                        step = e.step;
                        continue;
                    }
                    None => break,
                }
            }
            let a = c.accel(step)?.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            if a > largest.0 {
                largest = (a, step);
            }
            step += 1;
        }
        Ok(largest)
    }

    /// The face values and the layers' targets of step `step` (spec 14.6, 16.4): the values in
    /// the middle of the step.
    pub fn open_params(&self, step: u64) -> Result<OpenParams, SimError> {
        self.check_step(step)?;
        let (now, next) = (self.frame.value_before(step), self.frame.value_before(step + 1));
        let free: [f64; 3] = std::array::from_fn(|k| 0.5 * (now[k] + next[k]));
        let mut faces = [Face::periodic(); FACES];
        for (i, face) in ConfigFace::ALL.into_iter().enumerate() {
            let v = self.face[i].map(|t| mid_step(&t, step));
            faces[i] = face_of(face, &self.faces[i], &self.units, &v, free)?;
        }
        let mut op = OpenParams::new(faces);
        let u = self.units.velocity_to_lattice(free);
        // every layer pulls towards the undisturbed free stream (spec 14.6, 16.4)
        op.absorb_target = target(1.0, u, self.units.theta);
        op.match_target = target(1.0, u, self.units.theta);
        Ok(op)
    }

    /// True when step `step` and every later one use the final values and no body force.
    pub fn settled_at(&self, step: u64) -> bool {
        self.applied == self.entries.len()
            && self.frame.is_settled_at(step)
            && self.face.iter().flatten().all(|t| t.has_arrived_at(step))
    }

    /// One line for the log: the ramp and the schedule.
    pub fn describe(&self) -> String {
        let ramp = if self.ramp_steps > 0.0 {
            format!(
                "start-up ramp over {:.1} steps ({:.4e} s): the fluid starts at rest and the frame accelerates it to the free stream",
                self.ramp_steps,
                self.ramp_steps * self.units.dt0
            )
        } else if self.from_file {
            "no start-up ramp: the run starts from the state of [initial]".to_string()
        } else {
            "no start-up ramp: the fluid starts at the free stream".to_string()
        };
        match self.entries.len() {
            0 => ramp,
            n => format!("{ramp}; {n} [[schedule]] entries"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_start_time_on_a_step_boundary_is_that_step() {
        assert_eq!(step_at(0.0, 0.1), 0);
        assert_eq!(step_at(0.3, 0.1), 3);
        assert_eq!(step_at(0.31, 0.1), 4);
        assert_eq!(step_at(1e-3, 1e-4), 10);
    }

    #[test]
    fn keys_name_their_quantities() {
        assert_eq!(quantity_of("frame.free_stream").unwrap(), Quantity::Frame);
        assert_eq!(quantity_of("boundary.xmax.pressure").unwrap(), Quantity::Face(1, PRESSURE));
        assert_eq!(
            quantity_of("boundary.zmin.velocity_gradient").unwrap(),
            Quantity::Face(4, VELOCITY_GRADIENT)
        );
        assert!(quantity_of("frame.omega").is_err());
        assert!(quantity_of("boundary.xmid.velocity").is_err());
    }
}
