//! The absorbing layer (`docs/spec/boundary.md` section 8).
//!
//! In a band in front of a face the post-collision populations are pulled towards a target
//! state:
//!
//! ```text
//! f*_q <- f*_q - sigma(x) * ( f_eq_q(rho, u) - f_eq_q(rho_t, u_t) )
//! ```
//!
//! `rho`, `u` are the values of the macroscopic pass of the same step, `rho_t`, `u_t` the
//! target at mid-step. The strength `sigma` rises from zero at the inner end of the band to
//! `sigma_max` at the face.

use crate::face::{Face, Source};

/// How the strength rises across the band. `xi` runs from 0 at the inner end to 1 at the
/// face; every profile is 0 at `xi <= 0` and 1 at `xi >= 1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Profile {
    /// `10 xi^3 - 15 xi^4 + 6 xi^5`: first and second derivative vanish at both ends.
    Quintic,
    /// `xi^p`.
    Power(f64),
}

impl Profile {
    /// Value at `xi`.
    pub fn eval(self, xi: f64) -> f64 {
        if xi <= 0.0 {
            0.0
        } else if xi >= 1.0 {
            1.0
        } else {
            match self {
                Profile::Quintic => xi * xi * xi * (10.0 + xi * (6.0 * xi - 15.0)),
                Profile::Power(p) => xi.powf(p),
            }
        }
    }

    /// Integral of the profile over `xi` in `0..1`: the mean strength relative to the peak.
    pub fn mean(self) -> f64 {
        match self {
            Profile::Quintic => 0.5,
            Profile::Power(p) => 1.0 / (p + 1.0),
        }
    }
}

/// Which part of the state the layer pulls towards the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpongeMode {
    /// Density and velocity: `f_eq(rho, u) - f_eq(rho_t, u_t)`. The form of the spec.
    Both,
    /// Density only: `f_eq(rho, u) - f_eq(rho_t, u)`. For comparison.
    Density,
    /// Velocity only: `f_eq(rho, u) - f_eq(rho, u_t)`. For comparison.
    Velocity,
    /// Density and the velocity component along the given axis; the other components are
    /// left alone. For comparison: a layer that does not damp the motion along its face.
    Normal(usize),
}

/// The band in front of one face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    /// The face the band lies in front of.
    pub face: Face,
    /// Thickness in cells, measured from the face.
    pub thickness: f64,
    /// Strength at the face, per step.
    pub sigma_max: f64,
    /// Rise of the strength across the band.
    pub profile: Profile,
    /// Viscosity added at the face, in lattice units; it rises across the band with the same
    /// profile. Zero leaves the viscosity alone.
    pub nu_add: f64,
}

impl Layer {
    /// A band with the quintic profile and no added viscosity.
    pub fn new(face: Face, thickness: f64, sigma_max: f64) -> Self {
        Layer {
            face,
            thickness,
            sigma_max,
            profile: Profile::Quintic,
            nu_add: 0.0,
        }
    }

    /// The same band with viscosity `nu_add` added at the face.
    pub fn with_viscosity(self, nu_add: f64) -> Self {
        Layer { nu_add, ..self }
    }

    /// The same band with another profile.
    pub fn with_profile(self, profile: Profile) -> Self {
        Layer { profile, ..self }
    }

    /// Profile value at a cell whose index along the axis of the face is `x`, in a box of
    /// `n` cells along that axis. The cell centre lies `x + 1/2` cells from the lower face.
    pub fn weight(&self, x: usize, n: usize) -> f64 {
        if self.thickness <= 0.0 {
            return 0.0;
        }
        let d = if self.face.is_upper() {
            (n - 1 - x) as f64 + 0.5
        } else {
            x as f64 + 0.5
        };
        self.profile.eval(1.0 - d / self.thickness)
    }
}

/// The absorbing layer of a box: strength and added viscosity per cell, and the target.
#[derive(Clone, Debug)]
pub(crate) struct Sponge {
    pub sigma: Vec<f64>,
    pub nu_add: Vec<f64>,
    /// Cells with a non-zero strength.
    pub cells: Vec<usize>,
    pub target: Source,
    pub mode: SpongeMode,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles_run_from_zero_to_one() {
        for p in [Profile::Quintic, Profile::Power(2.0), Profile::Power(3.0)] {
            assert_eq!(p.eval(-0.1), 0.0);
            assert_eq!(p.eval(0.0), 0.0);
            assert_eq!(p.eval(1.0), 1.0);
            assert_eq!(p.eval(1.5), 1.0);
            let n = 10_000;
            let mean: f64 = (0..n)
                .map(|i| p.eval((i as f64 + 0.5) / n as f64))
                .sum::<f64>()
                / n as f64;
            assert!((mean - p.mean()).abs() < 1e-7, "{p:?}: {mean}");
        }
        assert_eq!(Profile::Quintic.eval(0.5), 0.5);
    }

    #[test]
    fn weight_is_measured_from_the_face() {
        let lo = Layer::new(Face::Xmin, 4.0, 0.1).with_profile(Profile::Power(1.0));
        let hi = Layer::new(Face::Xmax, 4.0, 0.1).with_profile(Profile::Power(1.0));
        // cell centres at 0.5, 1.5, 2.5, 3.5 cells from the face
        assert_eq!(lo.weight(0, 10), 0.875);
        assert_eq!(lo.weight(3, 10), 0.125);
        assert_eq!(lo.weight(4, 10), 0.0);
        assert_eq!(hi.weight(9, 10), 0.875);
        assert_eq!(hi.weight(6, 10), 0.125);
        assert_eq!(hi.weight(5, 10), 0.0);
    }
}
