//! Holding a prescribed mass flow (`docs/spec/boundary.md` section 10).
//!
//! The counters give the mass that crossed a face in a step exactly. A controller compares
//! it with the target and slowly corrects the value prescribed on the face until the two
//! agree. With `m` the mass that entered in the step, `M` the target, `e = m - M`, `E` the
//! sum of `e` over the steps so far, `T` the time constant in steps and `A` the number of
//! fluid cells next to the face:
//!
//! | face     | correction `c`                  | law                                              |
//! |----------|---------------------------------|--------------------------------------------------|
//! | velocity | factor `1 + c` on the velocity  | `dc = -((2 / T) e + E / T^2) / abs(M)`           |
//! | pressure | density `c` added               | `dc = -(de + (2 / T) e + E / T^2) / (A c_s)`     |
//! | outflow  | velocity `c` added to the boundary cells, along the inward normal | `c = -((2 / T) e + E / T^2) / (A c_s)` |
//!
//! `dc` is the change of `c` in one step and `de` that of `e`. The three laws differ because
//! the faces answer differently. The flow through a velocity face follows the correction
//! at once. A pressure face answers at once like a sound wave (`A c_s` per unit of density)
//! and then keeps accelerating the fluid behind it. On an outflow face the correction is a
//! velocity gradient, and the flow keeps changing for as long as it is held. In each case
//! the loop is a critically damped second-order system with the time constant `T`.

use std::fmt;
use std::sync::Arc;

/// What the mass flow through a face is held at.
#[derive(Clone)]
pub enum FlowGoal {
    /// Mass that enters the box through the face per step, as a function of time in steps.
    /// Negative where the fluid leaves.
    MassFlow(Arc<dyn Fn(f64) -> f64 + Send + Sync>),
    /// Whatever keeps the mass in the box at its value when the controller was set: the
    /// face lets out what entered through the other faces, from solids and from the layers.
    Balance,
}

impl FlowGoal {
    /// A target that does not change in time.
    pub fn constant(mass_flow: f64) -> Self {
        FlowGoal::MassFlow(Arc::new(move |_| mass_flow))
    }

    /// A target that changes in time.
    pub fn function(f: impl Fn(f64) -> f64 + Send + Sync + 'static) -> Self {
        FlowGoal::MassFlow(Arc::new(f))
    }
}

impl fmt::Debug for FlowGoal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FlowGoal::MassFlow(_) => write!(f, "FlowGoal::MassFlow(..)"),
            FlowGoal::Balance => write!(f, "FlowGoal::Balance"),
        }
    }
}

/// The controller of one face.
#[derive(Clone, Debug)]
pub struct FlowControl {
    pub goal: FlowGoal,
    /// Time constant in steps. It must be long against the periods of the sound of
    /// interest, or the controller answers to the sound that passes the face.
    pub time_constant: f64,
    /// Largest change of the correction per step; infinite for no limit.
    pub max_rate: f64,
}

impl FlowControl {
    /// A controller without a limit on the rate of change.
    pub fn new(goal: FlowGoal, time_constant: f64) -> Self {
        FlowControl {
            goal,
            time_constant,
            max_rate: f64::INFINITY,
        }
    }

    /// The same with the change per step limited to `max_rate`.
    pub fn with_max_rate(self, max_rate: f64) -> Self {
        FlowControl { max_rate, ..self }
    }
}

/// State of the controller of one face.
#[derive(Clone, Debug)]
pub(crate) struct FlowState {
    pub control: FlowControl,
    pub correction: f64,
    /// Sum over the steps of the mass that entered minus the target.
    pub excess: f64,
    pub last_error: f64,
    /// Fluid cells next to the face.
    pub area: f64,
}

impl FlowState {
    /// Advances the controller by one step. `entered` is the mass that entered in the step
    /// (through the face, or into the box as a whole for [`FlowGoal::Balance`]), `target`
    /// the target of the step and `law` the law of the face with the mass flow one unit of
    /// its correction is worth.
    pub fn advance(&mut self, entered: f64, target: f64, law: Law) {
        let error = entered - target;
        self.excess += error;
        let t = self.control.time_constant;
        let slow = 2.0 / t * error + self.excess / (t * t);
        let change = match law {
            Law::Rate(worth) if worth > 0.0 => -slow / worth,
            Law::RateWithDamping(worth) if worth > 0.0 => -(error - self.last_error + slow) / worth,
            Law::Level(worth) if worth > 0.0 => -slow / worth - self.correction,
            _ => 0.0,
        };
        let limit = self.control.max_rate;
        self.correction += change.clamp(-limit, limit);
        self.last_error = error;
    }
}

/// The law of a face and the mass flow one unit of its correction is worth.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Law {
    /// The error sets the rate of change of the correction (velocity face).
    Rate(f64),
    /// The same with a term that follows the change of the error (pressure face).
    RateWithDamping(f64),
    /// The error sets the correction itself (outflow face).
    Level(f64),
}

/// The controller of a periodic duct: the body force along `axis` holds the mass flow
/// through the cross-section.
#[derive(Clone)]
pub(crate) struct DuctState {
    pub axis: usize,
    /// Mass through a cross-section per step, as a function of time in steps.
    pub target: Arc<dyn Fn(f64) -> f64 + Send + Sync>,
    pub time_constant: f64,
    /// Sum over the steps of the mass flow minus the target.
    pub excess: f64,
    /// The body force along the axis when the controller was set: the correction is added
    /// to it.
    pub base: f64,
}
