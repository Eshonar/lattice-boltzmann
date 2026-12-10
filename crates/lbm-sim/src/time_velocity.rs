//! The velocity the outputs show (`docs/spec/force.md` 3.1, user decision 2026-12-08): the
//! physical velocity `V` at the time of the step, not the velocity `u` of M.
//!
//! The macroscopic pass writes `u = kick(w)` into M, the velocity the coming collision runs
//! about: half a step of the coming force ahead of the time of the step. The outputs, samples
//! and sums take `V = u - a_now(x, u) / 2` instead, the solution of `u = V + a_now(x, u) / 2`
//! (force.md 2.1): `V = P^-1 u - c_now(x) / 2`, which is `pend(unkick(u))` without the
//! roundings of the two maps. Without a coming force `V` is `u` to the bit.

use lbm_core::force::{ForceStep, LBM_FORCE_FIELD, LBM_FORCE_SPIN};

/// Turns the velocity of M of the cells of one level into the velocity at the time of the
/// step, with the force step the macroscopic pass that wrote M used.
#[derive(Clone, Copy, Debug)]
pub struct TimeVelocity {
    step: ForceStep,
    /// The coming force is zero everywhere: `V = u`.
    none: bool,
}

impl TimeVelocity {
    /// For M written with the force step `step`.
    pub fn new(step: &ForceStep) -> Self {
        let none = step.kind & (LBM_FORCE_FIELD | LBM_FORCE_SPIN) == 0 && step.now.a0 == [0.0; 3];
        Self { step: *step, none }
    }

    /// The identity: M of a step without a force.
    pub fn identity() -> Self {
        Self::new(&ForceStep::NONE)
    }

    /// Whether [`TimeVelocity::at`] reads the cell position.
    pub fn needs_position(&self) -> bool {
        !self.none && self.step.has(LBM_FORCE_FIELD)
    }

    /// Whether `V` differs from `u` anywhere.
    pub fn is_identity(&self) -> bool {
        self.none
    }

    /// The centre of cell `c` of the patch with origin `o` (patch coordinates at the level, the
    /// frame of the kernels' origins), in level-0 cells (`ForceStep::centre`).
    pub fn centre(&self, o: [i32; 3], c: u32) -> [f64; 3] {
        self.step.centre(o, c)
    }

    /// `V` of a cell at `x` (level-0 cells, read only with a position part) whose M holds `u`.
    pub fn at(&self, x: [f64; 3], u: [f64; 3]) -> [f64; 3] {
        if self.none {
            return u;
        }
        let s = &self.step;
        let y = if s.has(LBM_FORCE_SPIN) {
            let m = &s.p_inv;
            [0, 1, 2].map(|a| (m[a][0] * u[0] + m[a][1] * u[1]) + m[a][2] * u[2])
        } else {
            u
        };
        let cn = s.now.field(s.has(LBM_FORCE_FIELD), x);
        [0, 1, 2].map(|a| y[a] - cn[a] * 0.5)
    }

    /// [`TimeVelocity::at`] of cell `c` of the patch with origin `o`.
    pub fn at_cell(&self, o: [i32; 3], c: u32, u: [f64; 3]) -> [f64; 3] {
        if self.none {
            return u;
        }
        let x = if self.needs_position() { self.centre(o, c) } else { [0.0; 3] };
        self.at(x, u)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lbm_core::force::Force;

    #[test]
    fn no_coming_force_keeps_the_bits() {
        let u = [0.1234567, -3.3e-3, 7.0e-9];
        assert_eq!(TimeVelocity::identity().at([0.0; 3], u), u);
        // the force the distributions still carry does not enter: V = u - a_now / 2
        let s = ForceStep::uniform([0.0; 3], [1e-3, 2e-3, 0.0]);
        let t = TimeVelocity::new(&s);
        assert!(t.is_identity());
        assert_eq!(t.at([0.0; 3], u), u);
    }

    #[test]
    fn uniform_force_takes_half_the_coming_step_off() {
        let (a_prev, a) = ([1e-3, 0.0, -2e-4], [3e-3, 1e-4, 0.0]);
        let s = ForceStep::uniform(a, a_prev);
        let t = TimeVelocity::new(&s);
        let w = [0.2, -0.01, 0.003];
        let u = s.kick(a_prev, a, w);
        let v = t.at([0.0; 3], u);
        // V = pend(w) = w + a_prev / 2, to the rounding of the maps
        let pend = s.pend(a_prev, w);
        for k in 0..3 {
            assert!((v[k] - pend[k]).abs() < 1e-17, "{v:?} {pend:?}");
            assert_eq!(v[k], u[k] - a[k] * 0.5);
        }
    }

    #[test]
    fn a_force_with_position_and_spin_is_pend_of_unkick() {
        let mut now = Force::uniform([1e-3, -2e-3, 5e-4]);
        now.g = [[1e-5, 0.0, 2e-6], [0.0, -3e-6, 0.0], [1e-6, 0.0, 0.0]];
        now.x0 = [10.0, 20.0, 0.5];
        now.m = [[0.0, 2e-3, 0.0], [-2e-3, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let mut prev = now;
        prev.a0 = [8e-4, -1e-3, 0.0];
        let s = ForceStep::new(&now, &prev, 0).unwrap();
        let t = TimeVelocity::new(&s);
        assert!(t.needs_position());
        let x = s.centre([3, 5, 0], 37);
        let (cp, cn) = s.fields(x);
        let w = [0.3, 0.05, -0.02];
        let u = s.kick(cp, cn, w);
        let v = t.at(x, u);
        let expected = s.pend(cp, s.unkick(cp, cn, u));
        for k in 0..3 {
            assert!((v[k] - expected[k]).abs() < 1e-15, "{v:?} {expected:?}");
        }
        assert_eq!(t.at_cell([3, 5, 0], 37, u), v);
    }
}
