//! Wall function: Spalding's law of the wall, one formula from the wall to the log layer.
//!
//! ```text
//! y+ = u+ + e^(-kappa B) [ e^(kappa u+) - 1 - kappa u+ - (kappa u+)^2 / 2 - (kappa u+)^3 / 6 ]
//! ```
//!
//! with `u+ = u / u_tau` and `y+ = y u_tau / nu`. Given the speed `u` at the distance `y`,
//! `u_tau` is found by Newton's method.

/// Constants of the law of the wall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spalding {
    /// von Karman constant.
    pub kappa: f64,
    /// Log-law intercept.
    pub b: f64,
}

impl Default for Spalding {
    fn default() -> Self {
        Spalding {
            kappa: 0.41,
            b: 5.2,
        }
    }
}

impl Spalding {
    /// `y+` as a function of `u+`, and its derivative.
    ///
    /// The four functions of the law use the deterministic `exp` and `ln` of
    /// [`crate::detmath`] (`docs/spec/wall_kernel.md` 5, decision D2 of 2026-12-07), so the
    /// C++ kernels give the same bits.
    pub fn y_plus(&self, up: f64) -> (f64, f64) {
        crate::detmath::y_plus(self, up)
    }

    /// `u+` at `y+` (the inverse of [`Spalding::y_plus`], by Newton; `y+(u+)` is convex and
    /// increasing).
    pub fn u_plus(&self, yp: f64) -> f64 {
        crate::detmath::u_plus(self, yp)
    }

    /// Eddy viscosity over `nu` that the law implies in its constant-stress layer at `y+`:
    /// `dy+/du+ - 1` (Spalding: `kappa e^(-kappa B) (e^(kappa u+) - 1 - kappa u+ -
    /// (kappa u+)^2 / 2)`, computed in that form); `kappa y+` in the log layer, `~ y+^3` near
    /// the wall.
    pub fn eddy_ratio(&self, yp: f64) -> f64 {
        crate::detmath::eddy_ratio(self, yp)
    }

    /// Friction velocity for speed `u >= 0` at wall distance `y > 0` and viscosity `nu`.
    pub fn u_tau(&self, u: f64, y: f64, nu: f64) -> f64 {
        crate::detmath::u_tau(self, u, y, nu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_of_the_law() {
        let s = Spalding::default();
        // viscous sublayer: u+ = y+ at y+ = 0.5
        let (nu, ut) = (1e-3, 0.01);
        let y = 0.05;
        let u = ut * 0.5;
        let got = s.u_tau(u, y, nu);
        assert!((got - ut).abs() < 1e-3 * ut, "sublayer: {got} vs {ut}");
        // log layer: u+ = ln(y+)/kappa + B at y+ = 1000
        let y = 1000.0 * nu / ut;
        let up = (1000f64).ln() / s.kappa + s.b;
        let got = s.u_tau(up * ut, y, nu);
        // Spalding differs from the pure log law by a few 1e-3 at y+ = 1000
        assert!((got - ut).abs() < 5e-3 * ut, "log layer: {got} vs {ut}");
        // consistency: the root satisfies the law
        let (yp, _) = s.y_plus(up * ut / got);
        assert!((yp - y * got / nu).abs() < 1e-9 * yp);
    }
}
