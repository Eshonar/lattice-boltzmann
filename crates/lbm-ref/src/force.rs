//! The body force of one cell as the collision takes it (`docs/spec/force.md` 2.1, 2.2, 2.4).
//!
//! The stored distributions carry the velocity `w = j / rho`, which still lacks the second half
//! step of the previous step's force; the collision runs about `u = kick(w)`. [`CellForce`]
//! holds the force values `c_prev`, `c_now` at the cell centre and the matrices of the two half
//! steps in the number type of the reference. Its maps follow `lbm/force.h` operation for
//! operation, so with `f64` they give the bits of the kernels and of
//! [`lbm_core::force::ForceStep`].

use lbm_core::force::{ForceStep, LBM_FORCE_SPIN, LBM_FORCE_SPIN_PREV};

use crate::real::Real;

type M3<R> = [[R; 3]; 3];

/// The force of one cell in a step (see the module documentation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellForce<R> {
    /// `c_prev`: the force of the previous step at the cell, half of which the stored
    /// distributions still carry.
    pub cp: [R; 3],
    /// `c_now`: the force of this step at the cell.
    pub cn: [R; 3],
    /// `(P, P^-1)` with `P = (I - m_now / 2)^-1`, when this step's force depends on the
    /// velocity.
    pub p: Option<(M3<R>, M3<R>)>,
    /// `(Q, Q^-1)` with `Q = I + m_prev / 2`, when the previous step's force did.
    pub q: Option<(M3<R>, M3<R>)>,
}

fn mat<R: Real>(m: &M3<R>, v: &[R; 3]) -> [R; 3] {
    [0, 1, 2].map(|a| (m[a][0] * v[0] + m[a][1] * v[1]) + m[a][2] * v[2])
}

fn mat_of<R: Real>(m: &[[f64; 3]; 3]) -> M3<R> {
    m.map(|row| row.map(R::from_f64))
}

impl<R: Real> CellForce<R> {
    /// No force: `u = w`.
    pub fn none() -> Self {
        Self::uniform([R::zero(); 3], [R::zero(); 3])
    }

    /// A force without position or velocity parts: `prev` the acceleration of the previous
    /// step (zero for the first step of a run), `now` that of this step.
    pub fn uniform(prev: [R; 3], now: [R; 3]) -> Self {
        CellForce {
            cp: prev,
            cn: now,
            p: None,
            q: None,
        }
    }

    /// The force of the cell at `x` (its centre in level-0 cells, [`ForceStep::centre`]; read
    /// only with `LBM_FORCE_FIELD`) in a step described by `step`: the values of
    /// [`ForceStep::fields`] and the matrices the kind uses, converted to `R`.
    pub fn of(step: &ForceStep, x: [f64; 3]) -> Self {
        let (cp, cn) = step.fields(x);
        CellForce {
            cp: cp.map(R::from_f64),
            cn: cn.map(R::from_f64),
            p: step
                .has(LBM_FORCE_SPIN)
                .then(|| (mat_of(&step.p), mat_of(&step.p_inv))),
            q: step
                .has(LBM_FORCE_SPIN_PREV)
                .then(|| (mat_of(&step.q), mat_of(&step.q_inv))),
        }
    }

    /// `u = P (Q w + (c_prev + c_now) / 2)`: the collision velocity of the stored velocity `w`.
    pub fn kick(&self, w: &[R; 3]) -> [R; 3] {
        let mut y = match &self.q {
            Some((q, _)) => mat(q, w),
            None => *w,
        };
        for a in 0..3 {
            y[a] = y[a] + (self.cp[a] + self.cn[a]).half();
        }
        match &self.p {
            Some((p, _)) => mat(p, &y),
            None => y,
        }
    }

    /// `V = Q w + c_prev / 2`: the velocity at the start of the step (level coupling).
    pub fn pend(&self, w: &[R; 3]) -> [R; 3] {
        let y = match &self.q {
            Some((q, _)) => mat(q, w),
            None => *w,
        };
        [0, 1, 2].map(|a| y[a] + self.cp[a].half())
    }

    /// `w = Q^-1 (V - c_prev / 2)`: the inverse of [`Self::pend`].
    pub fn unpend(&self, v: &[R; 3]) -> [R; 3] {
        let y = [0, 1, 2].map(|a| v[a] - self.cp[a].half());
        match &self.q {
            Some((_, q_inv)) => mat(q_inv, &y),
            None => y,
        }
    }

    /// `w = Q^-1 (P^-1 u - (c_prev + c_now) / 2)`: the inverse of [`Self::kick`].
    pub fn unkick(&self, u: &[R; 3]) -> [R; 3] {
        let mut y = match &self.p {
            Some((_, p_inv)) => mat(p_inv, u),
            None => *u,
        };
        for a in 0..3 {
            y[a] = y[a] - (self.cp[a] + self.cn[a]).half();
        }
        match &self.q {
            Some((_, q_inv)) => mat(q_inv, &y),
            None => y,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lbm_core::force::Force;

    #[test]
    fn the_maps_are_those_of_the_force_step() {
        let now = Force::frame([1e-4, -2e-4, 3e-5], [0.0, 0.0, 2e-3], [0.0; 3], [8.0, 9.0, 10.0]);
        let prev = Force::frame([2e-4, 0.0, -1e-5], [0.0, 1e-3, 2e-3], [0.0; 3], [8.0, 9.0, 10.0]);
        let step = ForceStep::new(&now, &prev, 1).unwrap();
        let x = step.centre([3, -1, 7], 37);
        let f = CellForce::<f64>::of(&step, x);
        let (cp, cn) = step.fields(x);
        let w = [0.1, -0.05, 0.02];
        assert_eq!(f.kick(&w), step.kick(cp, cn, w));
        assert_eq!(f.pend(&w), step.pend(cp, w));
        assert_eq!(f.unpend(&w), step.unpend(cp, w));
        assert_eq!(f.unkick(&w), step.unkick(cp, cn, w));
        let none = CellForce::<f64>::none();
        assert_eq!(none.kick(&w), w.map(|v| v + 0.0));
    }
}
