//! Faces of the box, the kinds of boundary condition and the values they prescribe.

use std::fmt;
use std::sync::Arc;

/// A face of the box. The index is `2 * axis + upper`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Face {
    Xmin,
    Xmax,
    Ymin,
    Ymax,
    Zmin,
    Zmax,
}

impl Face {
    /// The six faces in index order.
    pub const ALL: [Face; 6] = [
        Face::Xmin,
        Face::Xmax,
        Face::Ymin,
        Face::Ymax,
        Face::Zmin,
        Face::Zmax,
    ];

    /// The face on `axis` at the lower (`false`) or upper end.
    pub const fn new(axis: usize, upper: bool) -> Face {
        Face::ALL[2 * axis + upper as usize]
    }

    /// Position in [`Face::ALL`].
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Axis the face is normal to.
    pub const fn axis(self) -> usize {
        self as usize / 2
    }

    /// True for the face at the upper end of its axis.
    pub const fn is_upper(self) -> bool {
        self as usize % 2 == 1
    }

    /// Component of the outward normal along the axis of the face: -1 or +1.
    pub const fn sign(self) -> i32 {
        if self.is_upper() { 1 } else { -1 }
    }
}

/// What a face prescribes at one point and time. A condition reads only the members that
/// belong to it; the others are ignored.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Prescribed {
    /// Density deviation `rho - 1` (pressure and far-field faces, target of the layer).
    pub drho: f64,
    /// Velocity (velocity and far-field faces, target of the layer).
    pub u: [f64; 3],
    /// Derivative of the density along the outward normal (velocity and outflow faces).
    pub drho_n: f64,
    /// Derivative of the velocity along the outward normal (pressure and outflow faces).
    pub u_n: [f64; 3],
}

impl Prescribed {
    /// A velocity, with zero normal density gradient.
    pub fn velocity(u: [f64; 3]) -> Self {
        Prescribed {
            u,
            ..Self::default()
        }
    }

    /// A density deviation, with zero normal velocity gradient.
    pub fn density(drho: f64) -> Self {
        Prescribed {
            drho,
            ..Self::default()
        }
    }

    /// A density deviation and a velocity.
    pub fn state(drho: f64, u: [f64; 3]) -> Self {
        Prescribed {
            drho,
            u,
            ..Self::default()
        }
    }

    /// Mean of two values, member by member.
    pub fn mean(a: &Prescribed, b: &Prescribed) -> Prescribed {
        let m = |x: f64, y: f64| (x + y) * 0.5;
        Prescribed {
            drho: m(a.drho, b.drho),
            u: [0, 1, 2].map(|k| m(a.u[k], b.u[k])),
            drho_n: m(a.drho_n, b.drho_n),
            u_n: [0, 1, 2].map(|k| m(a.u_n[k], b.u_n[k])),
        }
    }
}

/// Where the prescribed values of a face come from. The time is the step count: the state
/// stored by the stepper after `n` steps is at time `n`.
#[derive(Clone)]
pub enum Source {
    /// The same value over the whole face, a function of time.
    Uniform(Arc<dyn Fn(f64) -> Prescribed + Send + Sync>),
    /// A function of time and of the position on the face, in cell units with the centre of
    /// cell `(x, y, z)` at `(x, y, z)`.
    Field(Arc<dyn Fn(f64, [f64; 3]) -> Prescribed + Send + Sync>),
}

impl Source {
    /// A value that changes neither over the face nor in time.
    pub fn constant(value: Prescribed) -> Self {
        Source::Uniform(Arc::new(move |_| value))
    }

    /// A value that is uniform over the face and changes in time.
    pub fn uniform(f: impl Fn(f64) -> Prescribed + Send + Sync + 'static) -> Self {
        Source::Uniform(Arc::new(f))
    }

    /// A value that changes over the face and in time.
    pub fn field(f: impl Fn(f64, [f64; 3]) -> Prescribed + Send + Sync + 'static) -> Self {
        Source::Field(Arc::new(f))
    }

    /// The value at time `t` and position `pos`.
    pub fn at(&self, t: f64, pos: [f64; 3]) -> Prescribed {
        match self {
            Source::Uniform(f) => f(t),
            Source::Field(f) => f(t, pos),
        }
    }

    /// The value step `n` uses: the mean of the values at its two ends.
    pub fn mid_step(&self, step: u64, pos: [f64; 3]) -> Prescribed {
        let t = step as f64;
        Prescribed::mean(&self.at(t, pos), &self.at(t + 1.0, pos))
    }
}

impl fmt::Debug for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Source::Uniform(_) => write!(f, "Source::Uniform(..)"),
            Source::Field(_) => write!(f, "Source::Field(..)"),
        }
    }
}

/// The condition on one face of the box (`docs/spec/boundary.md` section 2).
#[derive(Clone, Debug)]
pub enum Condition {
    /// The axis wraps around. Both faces of an axis are periodic or neither is.
    Periodic,
    /// No-slip wall on the face, moving in its own plane with `velocity`.
    Wall { velocity: [f64; 3] },
    /// Mirror plane.
    Symmetry,
    /// Velocity prescribed (`u`), density with a prescribed normal gradient (`drho_n`).
    Velocity(Source),
    /// Density prescribed (`drho`), velocity with a prescribed normal gradient (`u_n`).
    Pressure(Source),
    /// Density and velocity both with a prescribed normal gradient (`drho_n`, `u_n`).
    Outflow(Source),
    /// Density and velocity both prescribed (`drho`, `u`).
    FarField(Source),
}

impl Condition {
    /// A wall at rest.
    pub fn wall() -> Self {
        Condition::Wall { velocity: [0.0; 3] }
    }

    /// Free outflow with zero normal gradients.
    pub fn outflow() -> Self {
        Condition::Outflow(Source::constant(Prescribed::default()))
    }

    /// Which face owns a link that leaves the box through an edge or a corner: the face
    /// with the highest rank (section 6 of the spec).
    pub const fn rank(&self) -> u8 {
        match self {
            Condition::Wall { .. } => 6,
            Condition::Velocity(_) => 5,
            Condition::FarField(_) => 4,
            Condition::Pressure(_) => 3,
            Condition::Outflow(_) => 2,
            Condition::Symmetry => 1,
            Condition::Periodic => 0,
        }
    }

    /// The source of the prescribed values, for the kinds that have one.
    pub fn source(&self) -> Option<&Source> {
        match self {
            Condition::Velocity(s)
            | Condition::Pressure(s)
            | Condition::Outflow(s)
            | Condition::FarField(s) => Some(s),
            _ => None,
        }
    }

    /// Short name for logs.
    pub const fn name(&self) -> &'static str {
        match self {
            Condition::Periodic => "periodic",
            Condition::Wall { .. } => "wall",
            Condition::Symmetry => "symmetry",
            Condition::Velocity(_) => "velocity",
            Condition::Pressure(_) => "pressure",
            Condition::Outflow(_) => "outflow",
            Condition::FarField(_) => "far_field",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn face_indexing() {
        for (i, f) in Face::ALL.into_iter().enumerate() {
            assert_eq!(f.index(), i);
            assert_eq!(Face::new(f.axis(), f.is_upper()), f);
            assert_eq!(f.sign(), if i % 2 == 1 { 1 } else { -1 });
        }
    }

    #[test]
    fn mid_step_is_the_mean_of_the_two_ends() {
        let s = Source::uniform(|t| Prescribed::state(0.5 * t, [t, 2.0 * t, 0.0]));
        let p = s.mid_step(3, [0.0; 3]);
        assert_eq!(p.drho, 1.75);
        assert_eq!(p.u, [3.5, 7.0, 0.0]);
    }
}
