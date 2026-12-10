//! From the conditions of the source to the conditions of the target, and into lattice
//! units (`docs/DESIGN.md` sections 4.1 and 4.10).
//!
//! [`Conditions`] is plain data. [`Conditions::apply`] is the only function that uses it: it
//! takes the point data of a file and returns the same points in the coordinates of the
//! target with density deviation and velocity in lattice units.

use crate::error::InitError;
use crate::points::{FieldMap, PointCloud};

/// How source values become target values.
///
/// The default maps nothing: coordinates are taken as metres in the target frame, velocity
/// as lattice velocity and density as lattice density (reference 1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Conditions {
    /// Metres per length unit of the source coordinates (0.001 for millimetres).
    pub length_unit: f64,
    /// Geometric scale: target size over source size.
    pub scale: f64,
    /// Rotation of the source axes into the target axes, `x_target = R x_source`. It is
    /// applied to positions and to velocities and must be orthonormal.
    pub rotation: [[f64; 3]; 3],
    /// Translation in metres, applied after unit, scale and rotation.
    pub translation: [f64; 3],

    /// Metres per second per unit of the source velocity columns.
    pub velocity_unit: f64,
    /// Reference velocity of the source in m/s.
    pub source_velocity: f64,
    /// Reference velocity the mapped state shall have, in m/s. Velocities are multiplied by
    /// `target_velocity / source_velocity`.
    pub target_velocity: f64,
    /// Velocity `V` of the origin of the target frame in m/s, in target axes.
    pub frame_velocity: [f64; 3],
    /// Angular velocity `Omega` of the target frame in rad/s, in target axes.
    pub frame_omega: [f64; 3],
    /// A point on the rotation axis of the target frame, in target coordinates (m).
    pub frame_origin: [f64; 3],

    /// Pascal per unit of the source pressure column.
    pub pressure_unit: f64,
    /// Reference pressure of the source, in the unit of its pressure column.
    pub source_pressure: f64,
    /// Reference density of the source: in the unit of its density column when that is
    /// used, and in kg/m^3 when the pressure column is used.
    pub source_density: f64,

    /// Lattice speed `dx / dt` in m/s. It is the same on every level.
    pub lattice_speed: f64,
}

impl Default for Conditions {
    fn default() -> Self {
        Conditions {
            length_unit: 1.0,
            scale: 1.0,
            rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            translation: [0.0; 3],
            velocity_unit: 1.0,
            source_velocity: 1.0,
            target_velocity: 1.0,
            frame_velocity: [0.0; 3],
            frame_omega: [0.0; 3],
            frame_origin: [0.0; 3],
            pressure_unit: 1.0,
            source_pressure: 0.0,
            source_density: 1.0,
            lattice_speed: 1.0,
        }
    }
}

/// Rotation matrix for a turn by `angle` radians about `axis` (right-hand rule).
pub fn rotation_about(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if n == 0.0 {
        return Conditions::default().rotation;
    }
    let [x, y, z] = [axis[0] / n, axis[1] / n, axis[2] / n];
    let (s, c) = angle.sin_cos();
    let t = 1.0 - c;
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}

/// Rotation matrix for turns by the given angles in degrees about the x, then the y, then
/// the z axis: the convention of `[[geometry]] rotate` in the configuration.
pub fn rotation_xyz(degrees: [f64; 3]) -> [[f64; 3]; 3] {
    let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut r = Conditions::default().rotation;
    for (axis, angle) in axes.into_iter().zip(degrees) {
        let turn = rotation_about(axis, angle.to_radians());
        let mut next = [[0.0; 3]; 3];
        for (i, row) in next.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = (0..3).map(|k| turn[i][k] * r[k][j]).sum();
            }
        }
        r = next;
    }
    r
}

/// A source after [`Conditions::apply`]: points in target coordinates, values in lattice
/// units of the target.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Source {
    /// Positions in metres in the target frame.
    pub points: Vec<[f64; 3]>,
    /// Density deviation `rho - 1` in lattice units.
    pub drho: Vec<f64>,
    /// Velocity in lattice units, in the target frame.
    pub u: Vec<[f64; 3]>,
    /// Temperature as in the source, when it has one.
    pub temperature: Option<Vec<f64>>,
    /// Kinematic eddy viscosity in m^2/s at the target conditions, when the source has one.
    pub nu_t: Option<Vec<f64>>,
    /// Volume each point stands for in m^3, when the source says so.
    pub volume: Option<Vec<f64>>,
    /// Points of the file left out because a coordinate or a value was not finite.
    pub dropped: usize,
    /// Points of the file left out by the mask column of the field map.
    pub masked: usize,
}

impl Source {
    /// Number of points.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// True when there are no points.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// A source from values that are already in target coordinates and lattice units.
    pub fn from_lattice(points: Vec<[f64; 3]>, mac: &[[f64; 4]]) -> Self {
        assert_eq!(points.len(), mac.len());
        Source {
            points,
            drho: mac.iter().map(|m| m[0]).collect(),
            u: mac.iter().map(|m| [m[1], m[2], m[3]]).collect(),
            ..Source::default()
        }
    }
}

fn mat_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

impl Conditions {
    /// `target_velocity / source_velocity`.
    pub fn velocity_ratio(&self) -> Result<f64, InitError> {
        if self.source_velocity == self.target_velocity {
            return Ok(1.0);
        }
        let ratio = self.target_velocity / self.source_velocity;
        if !ratio.is_finite() {
            return Err(InitError::Conditions(format!(
                "the reference velocity of the source is {}, so a ratio to {} is not defined",
                self.source_velocity, self.target_velocity
            )));
        }
        Ok(ratio)
    }

    fn validate(&self) -> Result<(), InitError> {
        let positive = [
            ("length_unit", self.length_unit),
            ("scale", self.scale),
            ("velocity_unit", self.velocity_unit),
            ("pressure_unit", self.pressure_unit),
            ("source_density", self.source_density),
            ("lattice_speed", self.lattice_speed),
        ];
        for (name, value) in positive {
            if !(value.is_finite() && value > 0.0) {
                return Err(InitError::Conditions(format!(
                    "{name} must be a positive number (got {value})"
                )));
            }
        }
        let r = &self.rotation;
        for i in 0..3 {
            for j in 0..3 {
                let dot: f64 = (0..3).map(|k| r[i][k] * r[j][k]).sum();
                let want = if i == j { 1.0 } else { 0.0 };
                if (dot - want).abs() > 1e-9 || !dot.is_finite() {
                    return Err(InitError::Conditions(
                        "rotation is not an orthonormal matrix".to_string(),
                    ));
                }
            }
        }
        let vectors = [
            self.translation,
            self.frame_velocity,
            self.frame_omega,
            self.frame_origin,
        ];
        if vectors.iter().flatten().any(|v| !v.is_finite()) || !self.source_pressure.is_finite() {
            return Err(InitError::Conditions(
                "a vector or the reference pressure is not finite".to_string(),
            ));
        }
        Ok(())
    }

    /// Position of a source point in the target frame, in metres.
    pub fn position(&self, x: [f64; 3]) -> [f64; 3] {
        let s = self.length_unit * self.scale;
        let r = mat_vec(&self.rotation, [x[0] * s, x[1] * s, x[2] * s]);
        [
            r[0] + self.translation[0],
            r[1] + self.translation[1],
            r[2] + self.translation[2],
        ]
    }

    /// Velocity of the target frame at the target position `x`, in m/s: `V + Omega x r`.
    pub fn frame_velocity_at(&self, x: [f64; 3]) -> [f64; 3] {
        let r = [
            x[0] - self.frame_origin[0],
            x[1] - self.frame_origin[1],
            x[2] - self.frame_origin[2],
        ];
        let w = cross(self.frame_omega, r);
        [0, 1, 2].map(|a| self.frame_velocity[a] + w[a])
    }

    /// Applies the conditions to the point data of a file.
    ///
    /// * Coordinates: unit, scale, rotation, translation.
    /// * Velocity: unit, ratio of the reference velocities, rotation, then the velocity of
    ///   the target frame `V + Omega x r` is subtracted; the result is divided by the
    ///   lattice speed.
    /// * Density, when `map.density` names a column: `rho / source_density - 1`.
    /// * Otherwise pressure: the difference to the reference pressure keeps its ratio to
    ///   the dynamic pressure, which in lattice units is the density deviation
    ///   `3 (p - p_ref) ratio^2 / (source_density lattice_speed^2)`.
    /// * Temperature is copied; eddy viscosity is multiplied by `ratio * scale`.
    ///
    /// Points the mask column of `map` rules out, and points with a coordinate or a value
    /// that is not finite, are left out and counted.
    pub fn apply(&self, cloud: &PointCloud, map: &FieldMap) -> Result<Source, InitError> {
        self.validate()?;
        let ratio = self.velocity_ratio()?;
        let n = cloud.len();

        enum Velocity<'a> {
            Vector(&'a [f64]),
            Scalars([&'a [f64]; 3]),
        }
        let velocity = match map.velocity.as_slice() {
            [one] => Velocity::Vector(&cloud.require(one, 3)?.data),
            [a, b, c] => Velocity::Scalars([
                &cloud.require(a, 1)?.data,
                &cloud.require(b, 1)?.data,
                &cloud.require(c, 1)?.data,
            ]),
            other => {
                return Err(InitError::Column {
                    name: "velocity".to_string(),
                    reason: format!(
                        "give one vector column or three scalar columns (got {} names)",
                        other.len()
                    ),
                });
            }
        };
        let scalar = |name: &Option<String>| -> Result<Option<&[f64]>, InitError> {
            match name {
                Some(name) => Ok(Some(cloud.require(name, 1)?.data.as_slice())),
                None => Ok(None),
            }
        };
        let density = scalar(&map.density)?;
        let pressure = if density.is_none() {
            scalar(&map.pressure)?
        } else {
            None
        };
        if density.is_none() && pressure.is_none() {
            return Err(InitError::Column {
                name: "density".to_string(),
                reason: "the field map names neither a density nor a pressure column".to_string(),
            });
        }
        let temperature = scalar(&map.temperature)?;
        let eddy = scalar(&map.eddy_viscosity)?;
        let volume = scalar(&map.volume)?;
        let mask = scalar(&map.mask)?;

        let pressure_factor = 3.0 * self.pressure_unit * ratio * ratio
            / (self.source_density * self.lattice_speed * self.lattice_speed);
        let length = self.length_unit * self.scale;

        let mut out = Source {
            points: Vec::with_capacity(n),
            drho: Vec::with_capacity(n),
            u: Vec::with_capacity(n),
            temperature: temperature.map(|_| Vec::with_capacity(n)),
            nu_t: eddy.map(|_| Vec::with_capacity(n)),
            volume: volume.map(|_| Vec::with_capacity(n)),
            dropped: 0,
            masked: 0,
        };
        for i in 0..n {
            if mask.is_some_and(|m| m[i] != map.mask_value) {
                out.masked += 1;
                continue;
            }
            let x = self.position(cloud.points[i]);
            let us = match &velocity {
                Velocity::Vector(d) => [d[3 * i], d[3 * i + 1], d[3 * i + 2]],
                Velocity::Scalars(d) => [d[0][i], d[1][i], d[2][i]],
            };
            let s = self.velocity_unit * ratio;
            let ur = mat_vec(&self.rotation, [us[0] * s, us[1] * s, us[2] * s]);
            let frame = self.frame_velocity_at(x);
            let u = [0, 1, 2].map(|a| (ur[a] - frame[a]) / self.lattice_speed);
            let drho = match (density, pressure) {
                (Some(d), _) => d[i] / self.source_density - 1.0,
                (None, Some(p)) => (p[i] - self.source_pressure) * pressure_factor,
                (None, None) => unreachable!("checked above"),
            };
            let t = temperature.map(|d| d[i]);
            let e = eddy.map(|d| d[i] * ratio * self.scale);
            let v = volume.map(|d| d[i] * length * length * length);
            let finite = x.iter().chain(&u).all(|v| v.is_finite())
                && drho.is_finite()
                && t.is_none_or(f64::is_finite)
                && e.is_none_or(f64::is_finite)
                && v.is_none_or(f64::is_finite);
            if !finite {
                out.dropped += 1;
                continue;
            }
            out.points.push(x);
            out.drho.push(drho);
            out.u.push(u);
            if let (Some(dst), Some(t)) = (&mut out.temperature, t) {
                dst.push(t);
            }
            if let (Some(dst), Some(e)) = (&mut out.nu_t, e) {
                dst.push(e);
            }
            if let (Some(dst), Some(v)) = (&mut out.volume, v) {
                dst.push(v);
            }
        }
        if out.points.is_empty() {
            return Err(InitError::BadSource(format!(
                "no usable points ({} left out because a value was not finite, {} by the mask \
                 column)",
                out.dropped, out.masked
            )));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cloud() -> PointCloud {
        let mut c = PointCloud {
            points: vec![[1000.0, 0.0, 0.0], [0.0, 2000.0, 0.0], [f64::NAN, 0.0, 0.0]],
            columns: Vec::new(),
        };
        c.push_column("U", 3, vec![10.0, 0.0, 0.0, 0.0, 5.0, 0.0, 1.0, 1.0, 1.0])
            .unwrap();
        c.push_column("p", 1, vec![101_325.0, 101_385.0, 0.0])
            .unwrap();
        c.push_column("rho", 1, vec![1.2, 1.212, 1.2]).unwrap();
        c.push_column("nut", 1, vec![1e-4, 2e-4, 0.0]).unwrap();
        c
    }

    fn map(density: bool) -> FieldMap {
        FieldMap {
            density: density.then(|| "rho".to_string()),
            pressure: Some("p".to_string()),
            velocity: vec!["U".to_string()],
            eddy_viscosity: Some("nut".to_string()),
            ..FieldMap::default()
        }
    }

    #[test]
    fn rotation_by_three_angles_turns_about_x_then_y_then_z() {
        let r = rotation_xyz([90.0, 90.0, 90.0]);
        let turn = |v: [f64; 3]| -> [f64; 3] {
            std::array::from_fn(|i| (0..3).map(|j| r[i][j] * v[j]).sum())
        };
        // y -> z (about x) -> x (about y) -> y (about z); x is untouched by the first turn,
        // goes to -z about y and stays there.
        let mut worst = 0.0f64;
        for (v, expected) in [
            ([0.0, 1.0, 0.0], [0.0, 1.0, 0.0]),
            ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
            ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ] {
            let got = turn(v);
            for a in 0..3 {
                worst = worst.max((got[a] - expected[a]).abs());
            }
        }
        println!(
            "rotation by (90, 90, 90) degrees: largest deviation {worst:.1e} (tolerance 1e-15)"
        );
        assert!(worst < 1e-15);
        assert_eq!(rotation_xyz([0.0; 3]), Conditions::default().rotation);
    }

    #[test]
    fn mask_column_leaves_points_out() {
        let mut c = cloud();
        c.points[2] = [5.0, 5.0, 5.0];
        // Flags as the solver writes them: 0 fluid, 1 solid.
        c.push_column("flags", 1, vec![0.0, 1.0, 0.0]).unwrap();
        let masked = FieldMap {
            mask: Some("flags".to_string()),
            ..map(true)
        };
        let s = Conditions::default().apply(&c, &masked).unwrap();
        assert_eq!((s.len(), s.masked, s.dropped), (2, 1, 0));
        assert_eq!(s.points, vec![[1000.0, 0.0, 0.0], [5.0, 5.0, 5.0]]);

        let inverted = FieldMap {
            mask_value: 1.0,
            ..masked.clone()
        };
        let s = Conditions::default().apply(&c, &inverted).unwrap();
        assert_eq!((s.len(), s.masked), (1, 2));
        assert_eq!(s.points, vec![[0.0, 2000.0, 0.0]]);

        let nothing = FieldMap {
            mask_value: 7.0,
            ..masked
        };
        let e = Conditions::default().apply(&c, &nothing).unwrap_err();
        println!("{e}");
        assert!(e.to_string().contains("3 by the mask"));
    }

    #[test]
    fn units_scale_rotation_and_translation_are_applied_in_that_order() {
        let cond = Conditions {
            length_unit: 1e-3,
            scale: 2.0,
            rotation: rotation_about([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2),
            translation: [0.5, 0.0, 0.0],
            lattice_speed: 100.0,
            source_density: 1.2,
            ..Conditions::default()
        };
        let s = cond.apply(&cloud(), &map(true)).unwrap();
        assert_eq!(s.dropped, 1);
        assert_eq!(s.len(), 2);
        // (1000 mm, 0, 0) -> 2 m along x -> rotated to +y -> shifted by 0.5 in x
        let tol = 1e-12;
        println!("mapped points {:?} {:?}", s.points[0], s.points[1]);
        assert!((s.points[0][0] - 0.5).abs() < tol && (s.points[0][1] - 2.0).abs() < tol);
        assert!((s.points[1][0] + 3.5).abs() < tol && s.points[1][1].abs() < tol);
        // 10 m/s along x turns to +y; 100 m/s per lattice unit
        assert!(s.u[0][0].abs() < tol && (s.u[0][1] - 0.1).abs() < tol);
        assert!((s.u[1][0] + 0.05).abs() < tol && s.u[1][1].abs() < tol);
        assert!(s.drho[0].abs() < tol && (s.drho[1] - 0.01).abs() < tol);
        // eddy viscosity scales with velocity ratio times length scale
        assert!((s.nu_t.as_ref().unwrap()[1] - 4e-4).abs() < tol);
    }

    #[test]
    fn pressure_keeps_its_ratio_to_the_dynamic_pressure() {
        // Source at 10 m/s, target at 30 m/s, air; lattice speed such that the lattice
        // speed of sound is 340 m/s.
        let lattice_speed = 340.0 * 3f64.sqrt();
        let cond = Conditions {
            source_velocity: 10.0,
            target_velocity: 30.0,
            source_pressure: 101_325.0,
            source_density: 1.2,
            lattice_speed,
            ..Conditions::default()
        };
        let s = cond.apply(&cloud(), &map(false)).unwrap();
        // Cp = 60 Pa / (0.5 * 1.2 * 100) = 1; at 30 m/s that is 540 Pa, and
        // drho = dp / (rho c^2) = 540 / (1.2 * 340^2)
        let want = 540.0 / (1.2 * 340.0 * 340.0);
        println!(
            "drho {:.6e} (expected {want:.6e}, tolerance 1e-15); u {:.6e}",
            s.drho[1], s.u[0][0]
        );
        assert!((s.drho[1] - want).abs() < 1e-15);
        assert!(s.drho[0].abs() < 1e-15);
        assert!((s.u[0][0] - 30.0 / lattice_speed).abs() < 1e-15);
    }

    #[test]
    fn frame_velocity_is_subtracted_after_scaling() {
        let cond = Conditions {
            frame_velocity: [10.0, 0.0, 0.0],
            frame_omega: [0.0, 0.0, 2.0],
            frame_origin: [0.0, 0.0, 0.0],
            length_unit: 1e-3,
            lattice_speed: 10.0,
            source_density: 1.2,
            ..Conditions::default()
        };
        let s = cond.apply(&cloud(), &map(true)).unwrap();
        // Point (1, 0, 0) m: Omega x r = (0, 2, 0); u = (10, 0, 0) - (10, 2, 0)
        assert!(s.u[0][0].abs() < 1e-15 && (s.u[0][1] + 0.2).abs() < 1e-15);
        // Point (0, 2, 0) m: Omega x r = (-4, 0, 0); u = (0, 5, 0) - (6, 0, 0)
        assert!((s.u[1][0] + 0.6).abs() < 1e-15 && (s.u[1][1] - 0.5).abs() < 1e-15);
    }

    #[test]
    fn bad_conditions_and_maps_are_reported() {
        let c = cloud();
        let zero = Conditions {
            source_velocity: 0.0,
            target_velocity: 3.0,
            ..Conditions::default()
        };
        assert!(matches!(
            zero.apply(&c, &map(true)),
            Err(InitError::Conditions(_))
        ));
        let skew = Conditions {
            rotation: [[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            ..Conditions::default()
        };
        assert!(matches!(
            skew.apply(&c, &map(true)),
            Err(InitError::Conditions(_))
        ));
        let mut m = map(true);
        m.velocity = vec!["nope".to_string()];
        let err = Conditions::default().apply(&c, &m).unwrap_err();
        println!("{err}");
        assert!(matches!(err, InitError::Column { .. }));
        m.velocity = vec!["U".to_string()];
        m.density = None;
        m.pressure = None;
        assert!(Conditions::default().apply(&c, &m).is_err());
    }
}
