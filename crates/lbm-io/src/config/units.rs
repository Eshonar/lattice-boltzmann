//! Conversion between physical (SI) and lattice units.

use lbm_core::CS2;

use super::schema::{FluidConfig, ReferenceConfig};

/// The unit system of a run, fixed by `[reference]`, `[fluid]` and `domain.dx0`.
///
/// On level `l` the cell size is `dx0 / 2^l` and the time step `dt0 / 2^l`, so one
/// lattice velocity unit is `dx0 / dt0` on every level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Units {
    /// Cell size of level 0 in m.
    pub dx0: f64,
    /// Time step of level 0 in s.
    pub dt0: f64,
    /// Reference density in kg/m^3 (lattice density 1).
    pub density: f64,
    /// Reference velocity in lattice units.
    pub lattice_velocity: f64,
    /// Kinematic viscosity of level 0 in lattice units.
    pub lattice_viscosity0: f64,
    /// Reference velocity over the speed of sound.
    pub mach: f64,
    /// Reference velocity times reference length over viscosity.
    pub reynolds: f64,
}

impl Units {
    /// Derives the unit system. The time step follows from `lattice_velocity` when it is
    /// given and from `sound_speed` otherwise; a validated configuration has exactly one
    /// of the two.
    pub fn new(reference: &ReferenceConfig, fluid: &FluidConfig, dx0: f64) -> Self {
        let cs = CS2.sqrt();
        let dt0 = match (reference.lattice_velocity, reference.sound_speed) {
            (Some(u_lattice), _) => u_lattice * dx0 / reference.velocity,
            (None, Some(sound_speed)) => cs * dx0 / sound_speed,
            (None, None) => f64::NAN,
        };
        let lattice_velocity = reference.velocity * dt0 / dx0;
        Self {
            dx0,
            dt0,
            density: fluid.density,
            lattice_velocity,
            lattice_viscosity0: fluid.viscosity * dt0 / (dx0 * dx0),
            mach: lattice_velocity / cs,
            reynolds: reference.velocity * reference.length / fluid.viscosity,
        }
    }

    /// Cell size of `level` in m.
    pub fn dx(&self, level: u32) -> f64 {
        self.dx0 / f64::from(1u32 << level.min(31))
    }

    /// Time step of `level` in s.
    pub fn dt(&self, level: u32) -> f64 {
        self.dt0 / f64::from(1u32 << level.min(31))
    }

    /// Lattice viscosity of `level`: it doubles with every level.
    pub fn lattice_viscosity(&self, level: u32) -> f64 {
        self.lattice_viscosity0 * f64::from(1u32 << level.min(31))
    }

    /// Physical velocity of one lattice velocity unit, in m/s.
    pub fn velocity_scale(&self) -> f64 {
        self.dx0 / self.dt0
    }

    /// Physical speed of sound the lattice represents, in m/s.
    pub fn sound_speed(&self) -> f64 {
        CS2.sqrt() * self.velocity_scale()
    }

    /// A physical velocity in lattice units.
    pub fn velocity_to_lattice(&self, v: [f64; 3]) -> [f64; 3] {
        let s = self.dt0 / self.dx0;
        [v[0] * s, v[1] * s, v[2] * s]
    }

    /// Pressure in Pa of one unit of lattice density deviation: with it, the pressure
    /// relative to the reference state is `pressure_scale() * delta_rho`.
    pub fn pressure_scale(&self) -> f64 {
        self.density * CS2 * self.velocity_scale() * self.velocity_scale()
    }

    /// A pressure in Pa relative to the reference state as a lattice density deviation.
    pub fn pressure_to_delta_rho(&self, pressure: f64) -> f64 {
        pressure / self.pressure_scale()
    }

    /// Simulated time in s after `steps` steps of level 0.
    pub fn time(&self, steps: u64) -> f64 {
        steps as f64 * self.dt0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference() -> ReferenceConfig {
        ReferenceConfig {
            length: 1.0,
            velocity: 2.0,
            lattice_velocity: Some(0.05),
            sound_speed: None,
        }
    }

    fn fluid() -> FluidConfig {
        FluidConfig {
            density: 1.2,
            viscosity: 1.0e-3,
            bulk_viscosity_ratio: 0.6,
        }
    }

    #[test]
    fn time_step_from_the_lattice_velocity() {
        let u = Units::new(&reference(), &fluid(), 0.01);
        // dt0 = 0.05 * 0.01 / 2
        let tolerance = 1e-15;
        println!(
            "dt0 = {:e} (expected 2.5e-4, tolerance {tolerance:e})",
            u.dt0
        );
        assert!((u.dt0 - 2.5e-4).abs() < tolerance);
        assert!((u.lattice_velocity - 0.05).abs() < tolerance);
        // nu_lattice = 1e-3 * 2.5e-4 / 1e-4 = 2.5e-3
        assert!((u.lattice_viscosity0 - 2.5e-3).abs() < tolerance);
        assert!((u.lattice_viscosity(2) - 1.0e-2).abs() < tolerance);
        assert!((u.reynolds - 2000.0).abs() < 1e-9);
        assert!((u.mach - 0.05 * 3f64.sqrt()).abs() < tolerance);
        assert!((u.dx(3) - 0.00125).abs() < tolerance);
        assert!((u.dt(1) - 1.25e-4).abs() < tolerance);
        assert!((u.time(400) - 0.1).abs() < 1e-12);
    }

    #[test]
    fn time_step_from_the_sound_speed() {
        let mut r = reference();
        r.lattice_velocity = None;
        r.sound_speed = Some(340.0);
        let u = Units::new(&r, &fluid(), 0.01);
        let tolerance = 1e-9;
        println!(
            "lattice sound speed maps to {} m/s (expected 340, tolerance {tolerance:e})",
            u.sound_speed()
        );
        assert!((u.sound_speed() - 340.0).abs() < tolerance);
        assert!((u.mach - 2.0 / 340.0).abs() < 1e-12);
        // p = rho c^2 delta_rho for small deviations
        assert!((u.pressure_scale() - 1.2 * 340.0 * 340.0).abs() < 1e-6);
        let v = u.velocity_to_lattice([2.0, 0.0, -2.0]);
        assert!((v[0] - u.lattice_velocity).abs() < 1e-15);
        assert!((v[2] + u.lattice_velocity).abs() < 1e-15);
        assert!((u.pressure_to_delta_rho(u.pressure_scale() * 0.01) - 0.01).abs() < 1e-15);
    }
}
