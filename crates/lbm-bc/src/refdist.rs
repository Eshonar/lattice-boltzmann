//! The reference distribution `G(rho, u)` of `docs/spec/boundary.md` section 3.
//!
//! `G` is what a cell holds after the collision when the flow around it is uniform with
//! density `rho` and velocity `u` (the velocity of the macroscopic pass):
//!
//! ```text
//! G_q = rho phi_x phi_y phi_z,
//! phi(u) = [ (u^2 - u + 1/3) / 2,  2/3 - u^2,  (u^2 + u + 1/3) / 2 ]   (velocities -1, 0, +1)
//! ```
//!
//! the equilibrium of the collision operator. With the half-step body force of
//! `docs/spec/force.md` 2.2 the collision leaves no first central moment, so a uniformly
//! accelerating flow also holds `G` after every collision: the force term `rho a / 2` of the
//! former `G(rho, u, a)` is gone (force.md table of section 2.4: the isothermal boundaries do
//! not use the force).
//!
//! A link rule of an open face takes `G` of the state of the fluid cell out of what that
//! cell sends and puts `G` of the state of the boundary cell in its place. Where the two
//! states agree nothing changes: a uniform flow, accelerating or not, is a fixed point of
//! every rule.

use lbm_core::{C, OPP, Q};
use lbm_ref::Lattice;

/// `G / rho` for one velocity.
#[derive(Clone, Copy, Debug)]
pub struct RefDist {
    phi: [[f64; 3]; 3],
}

impl RefDist {
    /// The reference distribution for velocity `u`.
    pub fn new(lat: &Lattice<f64>, u: &[f64; 3]) -> Self {
        let phi = u.map(|v| {
            [
                (v * v - v + lat.third) * 0.5,
                lat.two_thirds - v * v,
                (v * v + v + lat.third) * 0.5,
            ]
        });
        RefDist { phi }
    }

    /// `G_q / rho`.
    pub fn unit(&self, q: usize) -> f64 {
        let i = [
            (C[q][0] + 1) as usize,
            (C[q][1] + 1) as usize,
            (C[q][2] + 1) as usize,
        ];
        self.phi[0][i[0]] * self.phi[1][i[1]] * self.phi[2][i[2]]
    }

    /// `(G_q - G_opp(q)) / rho`: the velocity term of the reflecting velocity rule.
    pub fn odd(&self, q: usize) -> f64 {
        self.unit(q) - self.unit(OPP[q])
    }

    /// `(G_q + G_opp(q)) / rho`: the density term of the anti-bounce-back pressure rule.
    pub fn even(&self, q: usize) -> f64 {
        self.unit(q) + self.unit(OPP[q])
    }

    /// `G_q - w_q` for density `rho`: `G` as a deviation.
    pub fn deviation(&self, lat: &Lattice<f64>, rho: f64, q: usize) -> f64 {
        rho * self.unit(q) - lat.w[q]
    }

    /// All 27 deviations for density `rho`.
    pub fn deviations(&self, lat: &Lattice<f64>, rho: f64) -> [f64; Q] {
        std::array::from_fn(|q| self.deviation(lat, rho, q))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lbm_ref::{CellForce, Params, collide, equilibrium};

    #[test]
    fn it_is_the_equilibrium() {
        let lat = Lattice::<f64>::new();
        let (rho, u) = (1.013, [0.07, -0.03, 0.05]);
        let want = equilibrium(&lat, rho, &u);
        let got = RefDist::new(&lat, &u).deviations(&lat, rho);
        let err = (0..Q).map(|q| (got[q] - want[q]).abs()).fold(0.0, f64::max);
        println!("max |G - f_eq|: {err:.3e} (limit 1e-16)");
        assert!(err < 1e-16);
    }

    #[test]
    fn it_is_the_fixed_point_of_a_uniformly_accelerated_cell() {
        // A cell of a uniform flow under a constant body force. Its populations before the
        // collision are those after the previous one (streaming moves nothing in a uniform
        // flow), so after a few collisions the second moments reach their steady value and
        // the post-collision populations must be G(rho, u) with u = j / rho + a.
        let lat = Lattice::<f64>::new();
        let par = Params::<f64>::new(0.05, 0.6);
        let accel = [3e-4, -2e-4, 1e-4];
        let rho = 1.02;
        let mut f = equilibrium(&lat, rho, &[0.05, 0.02, -0.03]);
        let mut worst: f64 = 0.0;
        for step in 0..200 {
            let prev = if step == 0 { [0.0; 3] } else { accel };
            let out = collide(&lat, &f, None, &CellForce::uniform(prev, accel), &par);
            if step >= 150 {
                let g = RefDist::new(&lat, &out.u).deviations(&lat, 1.0 + out.drho);
                for q in 0..Q {
                    worst = worst.max((g[q] - out.f[q]).abs());
                }
            }
            f = out.f;
        }
        println!(
            "uniformly accelerated cell, collisions 150 to 200: max |f* - G| = {worst:.3e}              (limit 1e-15)"
        );
        assert!(worst < 1e-15);
    }
}
