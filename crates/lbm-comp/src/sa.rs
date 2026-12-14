//! The eddy viscosity of the Spalart-Allmaras model (`docs/spec/turbulence.md` 2): the part of
//! the model the level coupling needs ([`crate::level`], turbulence.md 9.5). The model itself
//! is `lbm_wall::sa`, which takes these definitions from here.

/// Constant of the viscous damping `f_v1`.
pub const C_V1: f64 = 7.1;

/// `max(v, 0)` written as a comparison: `+0` for `-0` and for NaN on every machine (the
/// kernels use the same form, turbulence.md 9.3).
pub fn floor0(v: f64) -> f64 {
    if v > 0.0 { v } else { 0.0 }
}

/// Viscous damping `f_v1 = chi^3 / (chi^3 + c_v1^3)`.
pub fn f_v1(chi: f64) -> f64 {
    let c3 = chi * chi * chi;
    c3 / (c3 + C_V1 * C_V1 * C_V1)
}

/// Eddy viscosity `nu_t = nu~ f_v1(nu~ / nu)`.
pub fn eddy_viscosity(nu_tilde: f64, nu: f64) -> f64 {
    nu_tilde * f_v1(nu_tilde / nu)
}
