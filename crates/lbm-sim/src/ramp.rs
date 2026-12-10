//! The smooth start (`docs/DESIGN.md` section 4.9): commanded velocities move to their
//! targets along a curve whose first and second derivatives vanish at both ends.
//!
//! A [`Transition`] is one commanded vector on its way from one value to another. Its
//! value is a function of the step number alone, so a run continued from a checkpoint
//! that carries the transition computes the same values as a run in one piece.
//!
//! What is commanded ([`Commands`]): the velocity of each face of the domain box (the
//! wall velocity of a wall, the prescribed velocity of an inlet or a far field), the
//! pressures and normal derivatives of the open faces, and the velocity of the frame,
//! which is the free-stream velocity the fluid is brought to by a uniform body force.
//!
//! # Which value a step uses
//!
//! Step `n` takes the state from `t_n` to `t_{n+1}`. With `U(t)` the commanded value:
//!
//! * the walls of step `n` move with the value in the middle of the step,
//!   `(U(t_n) + U(t_{n+1})) / 2`. The velocity the collision works with, `u = j / rho + a / 2`,
//!   is a mid-step value, and a wall that is half a step ahead of it shears a flow that
//!   moves with the wall;
//! * the body force of step `n` is the acceleration `a_n = (U(t_{n+1}) - U(t_n)) / dt`, so the
//!   momentum per mass of a free stream is `U(t_n)` at the start of step `n` exactly as far
//!   as the additions are exact.
//!
//! With a ramp time of zero the commanded value jumps to the target at the start of the
//! step of the command: the walls of that step already move with it, not with half of it.
//! The fluid has not followed yet, so the body force of that step is the whole difference
//! to the value before, an impulsive start. A jump has two values at its step, the one
//! right after ([`Transition::value_at`]) and the one right before
//! ([`Transition::value_before`]).

/// `s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5` on `[0, 1]`, 0 before and 1 after.
pub fn smooth_step(tau: f64) -> f64 {
    if tau <= 0.0 {
        0.0
    } else if tau >= 1.0 {
        1.0
    } else {
        tau * tau * tau * (10.0 + tau * (6.0 * tau - 15.0))
    }
}

/// A commanded vector on its way to `to`: a quintic in `tau = (step - start_step) /
/// ramp_steps` on `[0, 1]` that arrives with rate and acceleration zero, and `to` after
/// that. `ramp_steps` is in steps of level 0 and need not be a whole number.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transition {
    /// Coefficients of `tau^0 .. tau^5` for each component. `coefficients[k][0]` is the
    /// value the transition left.
    pub coefficients: [[f64; 6]; 3],
    pub to: [f64; 3],
    pub start_step: u64,
    pub ramp_steps: f64,
}

impl Transition {
    /// A value that is not moving.
    pub fn settled(value: [f64; 3]) -> Transition {
        Transition::starting_from(value, [0.0; 3], [0.0; 3], value, 0, 0.0)
    }

    /// A value that leaves `from` at rest at `start_step` and reaches `to` after
    /// `ramp_steps` steps: `from + (to - from) * s(tau)`.
    pub fn new(from: [f64; 3], to: [f64; 3], start_step: u64, ramp_steps: f64) -> Transition {
        Transition::starting_from(from, [0.0; 3], [0.0; 3], to, start_step, ramp_steps)
    }

    /// A value that at `start_step` is `from`, changes by `rate` per step and accelerates
    /// by `acceleration` per step squared, and reaches `to` at rest after `ramp_steps`
    /// steps. Value, rate and acceleration are continuous at `start_step`.
    pub fn starting_from(
        from: [f64; 3],
        rate: [f64; 3],
        acceleration: [f64; 3],
        to: [f64; 3],
        start_step: u64,
        ramp_steps: f64,
    ) -> Transition {
        let coefficients = std::array::from_fn(|k| {
            if ramp_steps <= 0.0 {
                return [from[k], 0.0, 0.0, 0.0, 0.0, 0.0];
            }
            let c0 = from[k];
            let c1 = rate[k] * ramp_steps;
            let c2 = 0.5 * acceleration[k] * ramp_steps * ramp_steps;
            // value `to`, first and second derivative zero at tau = 1
            let a = to[k] - c0 - c1 - c2;
            let b = -c1 - 2.0 * c2;
            let c = -2.0 * c2;
            [
                c0,
                c1,
                c2,
                10.0 * a - 4.0 * b + 0.5 * c,
                -15.0 * a + 7.0 * b - c,
                6.0 * a - 3.0 * b + 0.5 * c,
            ]
        });
        Transition {
            coefficients,
            to,
            start_step,
            ramp_steps,
        }
    }

    /// Position on the curve at the start of `step`: `None` before the transition,
    /// `Some(tau)` with `tau < 1` while it is under way, `Some(1.0)` from its end on.
    fn tau_at(&self, step: u64) -> Option<f64> {
        if step < self.start_step {
            None
        } else if self.ramp_steps > 0.0 {
            Some(((step - self.start_step) as f64 / self.ramp_steps).min(1.0))
        } else {
            Some(1.0)
        }
    }

    /// The value the transition left.
    pub fn from(&self) -> [f64; 3] {
        self.coefficients.map(|c| c[0])
    }

    /// The commanded value at the start of `step`: exactly the value left at the starting
    /// step of a ramp, exactly `to` from the end of the ramp on. Without a ramp it is `to`
    /// from the starting step on.
    pub fn value_at(&self, step: u64) -> [f64; 3] {
        match self.tau_at(step) {
            None => self.from(),
            Some(tau) if tau >= 1.0 => self.to,
            Some(tau) => self.coefficients.map(|c| {
                c[0] + tau * (c[1] + tau * (c[2] + tau * (c[3] + tau * (c[4] + tau * c[5]))))
            }),
        }
    }

    /// The value just before the start of `step`. It differs from
    /// [`Transition::value_at`] only at the starting step of a transition without a ramp,
    /// where the command jumps: this is the value the fluid still has.
    pub fn value_before(&self, step: u64) -> [f64; 3] {
        if step <= self.start_step {
            self.from()
        } else {
            self.value_at(step)
        }
    }

    /// Rate of change per step and acceleration per step squared just before the start of
    /// `step`.
    fn motion_before(&self, step: u64) -> ([f64; 3], [f64; 3]) {
        if self.ramp_steps <= 0.0 {
            return ([0.0; 3], [0.0; 3]);
        }
        // before the starting step the curve is continued backwards with the motion it
        // started with
        let tau = self.tau_at(step).unwrap_or(0.0);
        if tau >= 1.0 {
            return ([0.0; 3], [0.0; 3]);
        }
        let t = self.ramp_steps;
        let rate = self.coefficients.map(|c| {
            (c[1] + tau * (2.0 * c[2] + tau * (3.0 * c[3] + tau * (4.0 * c[4] + tau * 5.0 * c[5]))))
                / t
        });
        let acceleration = self.coefficients.map(|c| {
            (2.0 * c[2] + tau * (6.0 * c[3] + tau * (12.0 * c[4] + tau * 20.0 * c[5]))) / (t * t)
        });
        (rate, acceleration)
    }

    /// True for a value that never moves.
    fn is_still(&self) -> bool {
        self.coefficients
            .iter()
            .zip(self.to)
            .all(|(c, to)| c[0] == to && c[1..].iter().all(|v| *v == 0.0))
    }

    /// True when [`Transition::value_at`] is `to` from `step` on.
    pub fn has_arrived_at(&self, step: u64) -> bool {
        self.is_still() || self.tau_at(step).is_some_and(|tau| tau >= 1.0)
    }

    /// True when [`Transition::value_before`] is `to` from `step` on: nothing is left to
    /// do, not even the impulse of a command without a ramp.
    pub fn is_settled_at(&self, step: u64) -> bool {
        self.has_arrived_at(step) && (self.is_still() || step > self.start_step)
    }

    /// Sends the value on to `to`, starting at `step`. A transition that is under way is
    /// continued: value, rate of change and acceleration are those it has at `step`.
    /// Without a ramp the value is `to` from `step` on.
    pub fn retarget(&mut self, step: u64, to: [f64; 3], ramp_steps: f64) {
        let (rate, acceleration) = self.motion_before(step);
        *self = Transition::starting_from(
            self.value_before(step),
            rate,
            acceleration,
            to,
            step,
            ramp_steps,
        );
    }
}

/// Everything that is commanded, in SI units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Commands {
    /// Velocity of each face of the domain box in m/s, in the order of
    /// `lbm_io::config::Face::ALL`: the wall velocity of a wall (relative to the domain),
    /// the prescribed velocity of a velocity inlet or a far field (inertial frame). Other
    /// faces stay at zero.
    pub walls: [Transition; 6],
    /// Velocity of the free stream in the frame of the grid, in m/s.
    pub frame: Transition,
    /// `[pressure (Pa), normal pressure derivative (Pa/m), 0]` of each face; zero for the
    /// faces that prescribe neither.
    pub pressures: [Transition; 6],
    /// Normal derivative of the velocity of each face in 1/s; zero for the faces that do
    /// not prescribe it.
    pub gradients: [Transition; 6],
}

/// The commanded values of the faces for one step, in SI units: the values in the middle
/// of the step (`docs/spec/boundary.md` section 7).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceCommands {
    /// [`Commands::walls`].
    pub velocities: [[f64; 3]; 6],
    /// [`Commands::pressures`].
    pub pressures: [[f64; 3]; 6],
    /// [`Commands::gradients`].
    pub gradients: [[f64; 3]; 6],
    /// The free stream in the frame of the grid: the mean of the velocities the fluid has
    /// at the two ends of the step, `U(t_n) + a_n / 2`.
    pub frame: [f64; 3],
}

/// The value of a transition in the middle of `step`, as [`Commands::wall_velocities`]
/// takes it.
fn mid_step(t: &Transition, step: u64) -> [f64; 3] {
    let (now, next) = (t.value_at(step), t.value_before(step + 1));
    std::array::from_fn(|k| 0.5 * (now[k] + next[k]))
}

impl Commands {
    /// Walls that start at rest at step 0 and rise to `targets`, and a frame at rest.
    pub fn starting(targets: [[f64; 3]; 6], ramp_steps: f64) -> Commands {
        Commands {
            walls: targets.map(|to| Transition::new([0.0; 3], to, 0, ramp_steps)),
            frame: Transition::settled([0.0; 3]),
            pressures: [Transition::settled([0.0; 3]); 6],
            gradients: [Transition::settled([0.0; 3]); 6],
        }
    }

    /// Face velocities, pressures, gradients and the free stream that all start from zero
    /// at step 0 and reach their targets after `ramp_steps`.
    pub fn starting_with(
        velocities: [[f64; 3]; 6],
        pressures: [[f64; 3]; 6],
        gradients: [[f64; 3]; 6],
        free_stream: [f64; 3],
        ramp_steps: f64,
    ) -> Commands {
        let rise = |to: [f64; 3]| Transition::new([0.0; 3], to, 0, ramp_steps);
        Commands {
            walls: velocities.map(rise),
            frame: rise(free_stream),
            pressures: pressures.map(rise),
            gradients: gradients.map(rise),
        }
    }

    /// The commanded values of the faces and the free stream that step `step` uses.
    pub fn face_commands(&self, step: u64) -> FaceCommands {
        let (before, after) = (
            self.frame.value_before(step),
            self.frame.value_before(step + 1),
        );
        FaceCommands {
            velocities: self.walls.map(|t| mid_step(&t, step)),
            pressures: self.pressures.map(|t| mid_step(&t, step)),
            gradients: self.gradients.map(|t| mid_step(&t, step)),
            frame: std::array::from_fn(|k| 0.5 * (before[k] + after[k])),
        }
    }

    /// The wall velocities step `step` uses: the commanded values in the middle of the
    /// step, the mean of the values right after its start and right before its end. A
    /// command without a ramp jumps between two steps, so no step sees half of it.
    pub fn wall_velocities(&self, step: u64) -> [[f64; 3]; 6] {
        self.walls.map(|wall| {
            let (now, next) = (wall.value_at(step), wall.value_before(step + 1));
            std::array::from_fn(|k| 0.5 * (now[k] + next[k]))
        })
    }

    /// The commanded wall velocities at the end of step `step`: half a step ahead of the
    /// fluid, for measuring what the mid-step rule is worth.
    pub fn wall_velocities_at_step_end(&self, step: u64) -> [[f64; 3]; 6] {
        self.walls.map(|wall| wall.value_before(step + 1))
    }

    /// The walls that count as moving in step `step` when edges and corners of the box
    /// are given to a wall: those commanded to a velocity other than zero, and those
    /// still on their way down from one.
    pub fn moving_walls(&self, step: u64) -> [bool; 6] {
        self.walls
            .map(|wall| wall.to != [0.0; 3] || !wall.has_arrived_at(step))
    }

    /// True when step `step` and every later one use the targets and no body force: no
    /// commanded value changes any more.
    pub fn settled_at(&self, step: u64) -> bool {
        self.walls.iter().all(|wall| wall.has_arrived_at(step))
            && self.pressures.iter().all(|t| t.has_arrived_at(step))
            && self.gradients.iter().all(|t| t.has_arrived_at(step))
            && self.frame.is_settled_at(step)
    }

    /// The change of the frame velocity over step `step` in m/s: the acceleration of the
    /// step times its length. The fluid has the value from before the start of the step,
    /// so a command without a ramp is the whole jump in the step of the command.
    pub fn frame_increment(&self, step: u64) -> [f64; 3] {
        let (now, next) = (
            self.frame.value_before(step),
            self.frame.value_before(step + 1),
        );
        std::array::from_fn(|k| next[k] - now[k])
    }

    /// The transitions as JSON for a checkpoint. Numbers are stored as the bits of the
    /// `f64`, so they come back exactly.
    pub fn to_json(&self) -> serde_json::Value {
        let one = |t: &Transition| {
            serde_json::json!({
                "coefficients": t.coefficients.map(|c| c.map(bits)),
                "to": t.to.map(bits),
                "start_step": t.start_step,
                "ramp_steps": bits(t.ramp_steps),
                // for the reader of the file only
                "readable": { "from": t.from(), "to": t.to, "ramp_steps": t.ramp_steps },
            })
        };
        serde_json::json!({
            "walls": self.walls.iter().map(one).collect::<Vec<_>>(),
            "frame": one(&self.frame),
            "pressures": self.pressures.iter().map(one).collect::<Vec<_>>(),
            "gradients": self.gradients.iter().map(one).collect::<Vec<_>>(),
        })
    }

    /// Reads what [`Commands::to_json`] wrote.
    pub fn from_json(value: &serde_json::Value) -> Option<Commands> {
        let vector = |v: &serde_json::Value| -> Option<[f64; 3]> {
            let list = v.as_array()?;
            if list.len() != 3 {
                return None;
            }
            Some([
                from_bits(&list[0])?,
                from_bits(&list[1])?,
                from_bits(&list[2])?,
            ])
        };
        let polynomial = |v: &serde_json::Value| -> Option<[f64; 6]> {
            let list = v.as_array()?;
            if list.len() != 6 {
                return None;
            }
            let mut out = [0.0; 6];
            for (slot, value) in out.iter_mut().zip(list) {
                *slot = from_bits(value)?;
            }
            Some(out)
        };
        let one = |v: &serde_json::Value| -> Option<Transition> {
            let rows = v["coefficients"].as_array()?;
            if rows.len() != 3 {
                return None;
            }
            Some(Transition {
                coefficients: [
                    polynomial(&rows[0])?,
                    polynomial(&rows[1])?,
                    polynomial(&rows[2])?,
                ],
                to: vector(&v["to"])?,
                start_step: v["start_step"].as_u64()?,
                ramp_steps: from_bits(&v["ramp_steps"])?,
            })
        };
        // six transitions; `pressures` and `gradients` are missing in the files of runs
        // with walls only, whose faces command neither
        let six = |key: &str, required: bool| -> Option<[Transition; 6]> {
            let mut read = [Transition::settled([0.0; 3]); 6];
            match value[key].as_array() {
                Some(list) if list.len() == 6 => {
                    for (slot, item) in read.iter_mut().zip(list) {
                        *slot = one(item)?;
                    }
                    Some(read)
                }
                None if !required && value[key].is_null() => Some(read),
                _ => None,
            }
        };
        Some(Commands {
            walls: six("walls", true)?,
            frame: one(&value["frame"])?,
            pressures: six("pressures", false)?,
            gradients: six("gradients", false)?,
        })
    }
}

fn bits(value: f64) -> String {
    format!("{:016x}", value.to_bits())
}

fn from_bits(value: &serde_json::Value) -> Option<f64> {
    u64::from_str_radix(value.as_str()?, 16)
        .ok()
        .map(f64::from_bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curve_is_flat_at_both_ends_and_rises_monotonically() {
        assert_eq!(smooth_step(-1.0), 0.0);
        assert_eq!(smooth_step(0.0), 0.0);
        assert_eq!(smooth_step(0.5), 0.5);
        assert_eq!(smooth_step(1.0), 1.0);
        assert_eq!(smooth_step(2.0), 1.0);
        let h = 1e-3;
        // first and second differences at the ends are of third order in h
        let slope = [smooth_step(h) / h, (1.0 - smooth_step(1.0 - h)) / h];
        let curvature = [
            (smooth_step(2.0 * h) - 2.0 * smooth_step(h)) / (h * h),
            (smooth_step(1.0 - 2.0 * h) - 2.0 * smooth_step(1.0 - h) + 1.0) / (h * h),
        ];
        println!(
            "s'(0), s'(1) by differences of {h}: {:.3e}, {:.3e}; s''(0), s''(1): {:.3e}, {:.3e}",
            slope[0], slope[1], curvature[0], curvature[1]
        );
        assert!(slope.iter().all(|v| v.abs() < 20.0 * h * h));
        assert!(curvature.iter().all(|v| v.abs() < 100.0 * h));
        let mut last = 0.0;
        let mut steepest = 0.0f64;
        for i in 1..=1000 {
            let s = smooth_step(i as f64 / 1000.0);
            assert!(s >= last);
            steepest = steepest.max((s - last) * 1000.0);
            last = s;
        }
        // the largest slope is s'(1/2) = 15/8
        println!("largest slope {steepest:.6} (15/8 = 1.875)");
        assert!((steepest - 1.875).abs() < 1e-4);
    }

    #[test]
    fn transition_is_exact_at_its_ends_and_jumps_without_a_ramp() {
        let ramp = Transition::new([0.0, 1.0, 0.0], [2.0, 1.0, -4.0], 10, 100.0);
        assert_eq!(ramp.value_at(0), [0.0, 1.0, 0.0]);
        assert_eq!(ramp.value_at(10), [0.0, 1.0, 0.0]);
        assert_eq!(ramp.value_at(60), [1.0, 1.0, -2.0]);
        assert_eq!(ramp.value_at(110), [2.0, 1.0, -4.0]);
        assert_eq!(ramp.value_at(5000), [2.0, 1.0, -4.0]);
        assert!(!ramp.is_settled_at(109) && ramp.is_settled_at(110));
        // a ramp that does not end on a step
        let uneven = Transition::new([0.0; 3], [1.0, 0.0, 0.0], 0, 2.5);
        assert!(uneven.value_at(2)[0] < 1.0);
        assert_eq!(uneven.value_at(3), [1.0, 0.0, 0.0]);
        // no ramp: the new value from the starting step on, the old one just before it
        let jump = Transition::new([0.0; 3], [1.0, 0.0, 0.0], 7, 0.0);
        assert_eq!(jump.value_at(6), [0.0; 3]);
        assert_eq!(jump.value_before(7), [0.0; 3]);
        assert_eq!(jump.value_at(7), [1.0, 0.0, 0.0]);
        assert_eq!(jump.value_before(8), [1.0, 0.0, 0.0]);
        assert!(jump.has_arrived_at(7) && !jump.is_settled_at(7) && jump.is_settled_at(8));
        // a new target in the middle goes on from the value reached
        let mut cut = ramp;
        cut.retarget(60, [0.0; 3], 50.0);
        assert_eq!(cut.value_at(60), [1.0, 1.0, -2.0]);
        assert_eq!(cut.value_at(110), [0.0; 3]);
        // two commands without a ramp in one step: the fluid still has the first value
        let mut twice = Transition::settled([0.25, 0.0, 0.0]);
        twice.retarget(3, [1.0, 0.0, 0.0], 0.0);
        twice.retarget(3, [2.0, 0.0, 0.0], 0.0);
        assert_eq!(twice.value_before(3), [0.25, 0.0, 0.0]);
        assert_eq!(twice.value_at(3), [2.0, 0.0, 0.0]);
    }

    /// A command that arrives while the value is on its way must not break its motion:
    /// the first and second differences of the new curve at the step of the command are
    /// those of the old one up to the change of the third derivative.
    #[test]
    fn a_new_command_during_a_transition_keeps_value_rate_and_acceleration() {
        let old = Transition::new([0.0; 3], [1.0, -0.4, 0.0], 0, 100.0);
        let at = 37;
        let mut new = old;
        new.retarget(at, [-0.5, 0.3, 0.0], 80.0);
        assert_eq!(new.value_at(at), old.value_at(at));
        assert_eq!(new.value_at(at + 80), [-0.5, 0.3, 0.0]);
        assert_eq!(new.value_at(at + 500), [-0.5, 0.3, 0.0]);
        assert!(!new.has_arrived_at(at + 79) && new.has_arrived_at(at + 80));
        let first =
            |t: &Transition, step: u64, k: usize| t.value_at(step + 1)[k] - t.value_at(step)[k];
        let second = |t: &Transition, step: u64, k: usize| {
            t.value_at(step + 2)[k] - 2.0 * t.value_at(step + 1)[k] + t.value_at(step)[k]
        };
        // a curve that started again from rest at the same value, the rule before
        let from_rest = Transition::new(old.value_at(at), [-0.5, 0.3, 0.0], at, 80.0);
        for k in 0..2 {
            let rate = first(&old, at, k);
            let (kept, lost) = (
                (first(&new, at, k) - rate).abs(),
                (first(&from_rest, at, k) - rate).abs(),
            );
            let curvature = (second(&new, at, k) - second(&old, at, k)).abs();
            println!(
                "component {k}: rate of the old curve {rate:+.4e} per step; first difference of the new curve off by {kept:.2e} (restarting from rest: {lost:.2e}), second difference off by {curvature:.2e}"
            );
            assert!(kept < 0.01 * rate.abs(), "rate is not continuous");
            assert!(lost > 0.9 * rate.abs());
            assert!(curvature < 0.02 * rate.abs());
        }
        // the rate one step before and after the command, by central differences
        let before = (old.value_at(at)[0] - old.value_at(at - 1)[0]) / 1.0;
        let after = first(&new, at, 0);
        println!("rate before and after the command: {before:+.6e}, {after:+.6e}");
    }

    /// The body force of step `n` is the increment of the commanded velocity over the
    /// step. Adding the increments up as the kernel adds them to the momentum must give
    /// the commanded velocity back.
    #[test]
    fn increments_add_up_to_the_commanded_velocity() {
        let target = [0.05, -0.03, 0.01];
        for ramp_steps in [0.0, 1.0, 37.5, 800.0, 12_800.0] {
            let mut commands = Commands::starting([[0.0; 3]; 6], ramp_steps);
            commands.frame = Transition::new([0.0; 3], target, 0, ramp_steps);
            let mut sum = [0.0f64; 3];
            let mut worst = 0.0f64;
            let steps = ramp_steps as u64 + 10;
            for step in 0..steps {
                let commanded = commands.frame.value_before(step);
                for k in 0..3 {
                    worst = worst.max((sum[k] - commanded[k]).abs());
                    sum[k] += commands.frame_increment(step)[k];
                }
            }
            let end: f64 = (0..3)
                .map(|k| (sum[k] - target[k]).abs())
                .fold(0.0, f64::max);
            let tolerance = 1e-15;
            println!(
                "ramp of {ramp_steps} steps: largest |sum of increments - U(t_n)| = {worst:.3e}, at the end {end:.3e} (tolerance {tolerance:e})"
            );
            assert!(worst < tolerance);
        }
    }

    #[test]
    fn a_wall_passing_through_zero_still_counts_as_moving() {
        let mut commands = Commands::starting([[0.0; 3]; 6], 0.0);
        assert_eq!(commands.moving_walls(0), [false; 6]);
        // the lid on zmax reverses over 10 steps; half way its velocity is exactly zero
        commands.walls[5] = Transition::new([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], 100, 10.0);
        assert_eq!(commands.walls[5].value_at(105), [0.0; 3]);
        assert!(commands.moving_walls(104)[5]);
        // a wall brought to rest counts as moving until it has arrived
        commands.walls[1] = Transition::new([0.0, 2.0, 0.0], [0.0; 3], 100, 10.0);
        assert!(commands.moving_walls(109)[1]);
        assert_ne!(commands.wall_velocities(109)[1], [0.0; 3]);
        assert!(!commands.moving_walls(110)[1]);
        assert_eq!(commands.wall_velocities(110)[1], [0.0; 3]);
    }

    #[test]
    fn walls_take_the_value_in_the_middle_of_the_step() {
        let mut commands = Commands::starting([[0.0; 3]; 6], 0.0);
        commands.walls[5] = Transition::new([0.0; 3], [1.0, 0.0, 0.0], 0, 10.0);
        for step in 0..12 {
            let (now, next) = (
                commands.walls[5].value_at(step)[0],
                commands.walls[5].value_at(step + 1)[0],
            );
            assert_eq!(commands.wall_velocities(step)[5][0], 0.5 * (now + next));
            assert_eq!(commands.wall_velocities_at_step_end(step)[5][0], next);
        }
        assert_eq!(commands.wall_velocities(10)[5], [1.0, 0.0, 0.0]);
        // without a ramp the wall has its target in the very step of the command
        commands.walls[5].retarget(20, [-2.0, 0.0, 0.0], 0.0);
        assert_eq!(commands.wall_velocities(19)[5], [1.0, 0.0, 0.0]);
        assert_eq!(commands.wall_velocities(20)[5], [-2.0, 0.0, 0.0]);
        assert!(commands.settled_at(20));
    }

    #[test]
    fn commands_survive_the_checkpoint_metadata() {
        let mut commands = Commands::starting([[0.1, 0.0, -0.3]; 6], 1.0 / 3.0);
        commands.walls[5] = Transition::new([0.1, 0.2, 0.3], [1e-300, -0.0, 7.0], 123, 456.789);
        commands.frame = Transition::new([0.0; 3], [0.05, 0.0, 0.0], 9, 800.0);
        commands.frame.retarget(300, [-0.02, 0.01, 0.0], 123.5);
        let text = serde_json::to_string(&commands.to_json()).unwrap();
        let back = Commands::from_json(&serde_json::from_str(&text).unwrap()).unwrap();
        assert_eq!(back, commands);
        assert_eq!(back.walls[5].to[1].to_bits(), (-0.0f64).to_bits());
        assert!(Commands::from_json(&serde_json::json!({})).is_none());
    }
}
