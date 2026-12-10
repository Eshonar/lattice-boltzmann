//! The matched layer. Not in the spec yet (`docs/spec/boundary.md` section 8 has the plain
//! layer); measured in `docs/reports/boundary.md` section 11.
//!
//! The plain absorbing layer damps density and velocity at the same rate `sigma`. A wave
//! that meets it at an angle sees a change of impedance and is partly reflected. The
//! matched layer adds to the damping the terms that turn it into a stretching of the
//! coordinate normal to the face, which no wave reflects from, whatever its angle.
//!
//! For a layer in front of an x face, with the target state `(rho_0, U)` and the deviation
//! `(rho', u')` from it, the layer adds to density and velocity per step
//!
//! ```text
//! d rho = -sigma [ rho' + beta (U_x rho' + rho_0 u'_x) + rho_0 (d_y Y + d_z Z) ]
//! d u_x = -sigma [ u'_x + beta (U_x u'_x + c_s^2 rho' / rho_0) ]
//! d u_y = -sigma [ u'_y + beta U_x u'_y + (c_s^2 / rho_0) d_y R ]      (u_z alike)
//! ```
//!
//! with `beta = U_x / (c_s^2 - U_x^2)` and the time integrals `R`, `Y`, `Z` of `rho'`,
//! `u'_y`, `u'_z`, taken along the mean flow tangential to the face:
//! `(d_t + U_y d_y + U_z d_z) R = rho'`. The first term of each line is the plain layer.

use crate::face::Source;

/// Which of the terms of the matched layer are on. The default is the layer of
/// `docs/spec/boundary.md` section 8.1: the fourth-difference filter, the upstream rule and
/// the leak of the integrals on (`docs/reports/boundary.md` 11.6 and 11.8).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PmlOptions {
    /// The tangential terms: the gradients of the time integrals along the face. Without
    /// them (and without the others) the layer is the plain absorbing layer.
    pub tangential: bool,
    /// The term for a mean flow through the face (`beta`).
    pub normal_flow: bool,
    /// The time integrals move with the mean flow along the face.
    pub tangential_flow: bool,
    /// When the integrals move with the mean flow along the face, the value that comes in
    /// from upstream beyond an open face is zero: outside the domain the fluid is in the
    /// target state, so nothing has been integrated there. **On by default** (spec 8.1).
    /// Off, the cell's own value is used, and the integrals at the upstream end of a face
    /// never flow out: a box with a mean flow and layers on the faces it crosses grows by
    /// about a decade per 500 steps at Mach 0.3 (`docs/reports/boundary.md` 11.8).
    pub inflow_zero: bool,
    /// Rate per step at which the time integrals forget (`I <- (1 - leak) I + q`, the
    /// frequency shift of a complex-frequency-shifted layer). Zero keeps them for ever.
    /// **0.001 by default** (spec 8.1, measured): it stops a slow growth at the corners of
    /// the inflow face at Mach 0.1 and below (6e-4 per step at most), and costs 2 dB at 30
    /// degrees and 5 to 6 dB at 60 degrees (`docs/reports/boundary.md` 11.8).
    pub leak: f64,
    /// Diffusivity, in cells squared per step, with which the time integrals spread along
    /// the normal of the face. The layer is unstable without it: the source of the layer
    /// and the propagation of sound are applied one after the other, and a slow mode of the
    /// layer that is short along the normal grows from that splitting. At most 0.25.
    pub smooth: f64,
    /// Diffusivity, in cells squared per step, with which the time integrals spread along
    /// the face (the tangential axes). It weakens the tangential terms at short wavelengths
    /// along the face. At most 0.25 per axis. **A three-dimensional box needs it**: with 0 a
    /// layer on a single face grows, or stops being finite, from the oblique modes with two
    /// different tangential wavenumbers, for which the central-difference gradient
    /// `(sin k_y, sin k_z)` is not parallel to the wave vector. 0.05 is the
    /// smallest value measured that keeps a layer of constant strength 0.05 and 0.2 stable on
    /// one, two and three axes; 0.01 and 0.02 are not enough. It costs 3 to 15 dB at 60
    /// degrees (`docs/reports/boundary.md` 11.4 and 11.5). Default 0: the two-dimensional
    /// tables were measured without it.
    pub smooth_tangential: f64,
    /// Coefficient of a fourth difference along each tangential axis applied to the time
    /// integrals per step (`R -= c d^4 R / dx^4` per axis): it damps the shortest waves along
    /// the face like `smooth_tangential`, and long ones much less. At most 0.0625. **On by
    /// default (0.0125)**: without it a layer in three dimensions grows or stops being finite;
    /// with it every mode of a layer of constant strength decays and the reflection in two
    /// dimensions changes by at most 0.1 dB (`docs/reports/boundary.md` 11.6). 0 turns it off.
    pub hyper_tangential: f64,
    /// The cross term where the layers of two faces overlap.
    pub corner: bool,
    /// The terms with the double time integral where the layers of two or three axes overlap
    /// in three dimensions (edges and corners of the box): `sigma_x sigma_y sigma_z S` and,
    /// for each axis c, the product of the strengths of the two other axes times the
    /// propagation term along c of `S`, with `S` the time integral of the integrals. The
    /// stretched-coordinate layer has them; without them an edge or a corner is not matched.
    /// They vanish in two dimensions. Derived for the fluid at rest (no mean-flow terms).
    /// Measured to make things worse (unstable corners, `docs/reports/boundary.md` 11.4):
    /// kept only to reproduce that table.
    pub double: bool,
}

impl Default for PmlOptions {
    fn default() -> Self {
        PmlOptions {
            tangential: true,
            normal_flow: true,
            tangential_flow: true,
            inflow_zero: true,
            leak: 0.001,
            smooth: 0.1,
            smooth_tangential: 0.0,
            hyper_tangential: 0.0125,
            corner: true,
            double: false,
        }
    }
}

impl Pml {
    /// Largest strength per step of the layers of one axis that this reference accepts. The
    /// spec allows 0.2 (8.1): from 0.25 a band of constant strength on two or three axes
    /// diverges in three dimensions (`docs/reports/boundary.md` 11.8). The reference keeps
    /// 0.5 to reproduce the measurements of section 11.
    pub const SIGMA_LIMIT: f64 = 0.5;
}

/// The matched layer of a box.
#[derive(Clone, Debug)]
pub(crate) struct Pml {
    /// Strength of the layers of each axis as a function of the cell index along it.
    pub sigma: [Vec<f64>; 3],
    /// Fluid cells with a non-zero strength.
    pub cells: Vec<usize>,
    pub target: Source,
    pub options: PmlOptions,
    /// Per cell and axis of a layer: the time integrals of `[rho', u'_x, u'_y, u'_z]` up to
    /// the start of the step.
    pub integral: Vec<[[f64; 4]; 3]>,
    /// Copy of `integral` read while it is advected.
    pub scratch: Vec<[[f64; 4]; 3]>,
    /// Per cell: the time integral of the mean of its integrals (`PmlOptions::double`).
    pub double: Vec<[f64; 4]>,
}
