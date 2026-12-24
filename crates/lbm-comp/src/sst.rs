//! The eddy viscosity of the k-omega SST model (`docs/spec/turbulence.md` 14.3): the part of the
//! model the level coupling needs ([`crate::level`], turbulence.md 14.8). The model itself is
//! `lbm_wall::sst`, which takes these definitions from here.

/// Bradshaw's constant: the shear stress of a layer does not pass `a1 rho k`.
pub const A1: f64 = 0.31;

/// Eddy viscosity `a1 k / max(a1 omega, S F2)`; `sf` is `S F2`.
pub fn eddy_viscosity(k: f64, omega: f64, sf: f64) -> f64 {
    let a = A1 * omega;
    A1 * k / (if a > sf { a } else { sf })
}

/// `S F2` of a cell that is given the eddy viscosity `nu_t` with its `k` (the ghosts of a
/// level, turbulence.md 14.8): `a1 k / nu_t`, with which [`eddy_viscosity`] gives `nu_t` back
/// where that is not above `k / omega`, and `k / omega` elsewhere. Zero for no eddy viscosity.
pub fn limit_of(k: f64, nu_t: f64) -> f64 {
    if nu_t > 0.0 { A1 * k / nu_t } else { 0.0 }
}
