//! Length units and the similarity transform applied to a mesh on load.

use crate::vec3::{Vec3, vec3};

/// Unit of the coordinates stored in a geometry file. Loading converts to metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LengthUnit {
    Meter,
    Centimeter,
    Millimeter,
    Micrometer,
    Inch,
    Foot,
    /// Metres per file unit.
    Custom(f64),
}

impl LengthUnit {
    /// Metres per unit.
    pub fn to_meters(self) -> f64 {
        match self {
            LengthUnit::Meter => 1.0,
            LengthUnit::Centimeter => 1e-2,
            LengthUnit::Millimeter => 1e-3,
            LengthUnit::Micrometer => 1e-6,
            LengthUnit::Inch => 0.0254,
            LengthUnit::Foot => 0.3048,
            LengthUnit::Custom(s) => s,
        }
    }

    /// Parses the usual abbreviations (`m`, `cm`, `mm`, `um`, `in`, `ft`), case-insensitive.
    pub fn parse(s: &str) -> Option<LengthUnit> {
        match s.trim().to_ascii_lowercase().as_str() {
            "m" | "meter" | "metre" => Some(LengthUnit::Meter),
            "cm" => Some(LengthUnit::Centimeter),
            "mm" => Some(LengthUnit::Millimeter),
            "um" | "micron" => Some(LengthUnit::Micrometer),
            "in" | "inch" => Some(LengthUnit::Inch),
            "ft" | "foot" => Some(LengthUnit::Foot),
            _ => None,
        }
    }
}

/// Similarity transform `x' = R (s x) + t` with a uniform scale `s`, a rotation `R` and a
/// translation `t`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub scale: f64,
    /// Row-major rotation matrix.
    pub rotation: [[f64; 3]; 3],
    pub translation: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Transform::IDENTITY
    }
}

impl Transform {
    pub const IDENTITY: Transform = Transform {
        scale: 1.0,
        rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        translation: Vec3::ZERO,
    };

    pub fn from_scale(s: f64) -> Transform {
        Transform {
            scale: s,
            ..Transform::IDENTITY
        }
    }

    pub fn from_translation(t: Vec3) -> Transform {
        Transform {
            translation: t,
            ..Transform::IDENTITY
        }
    }

    /// Rotation by `angle` radians about `axis` through the origin (right-hand rule).
    pub fn from_axis_angle(axis: Vec3, angle: f64) -> Transform {
        let a = axis.normalized();
        let (s, c) = angle.sin_cos();
        let t = 1.0 - c;
        let rotation = [
            [
                t * a.x * a.x + c,
                t * a.x * a.y - s * a.z,
                t * a.x * a.z + s * a.y,
            ],
            [
                t * a.x * a.y + s * a.z,
                t * a.y * a.y + c,
                t * a.y * a.z - s * a.x,
            ],
            [
                t * a.x * a.z - s * a.y,
                t * a.y * a.z + s * a.x,
                t * a.z * a.z + c,
            ],
        ];
        Transform {
            rotation,
            ..Transform::IDENTITY
        }
    }

    /// Rotation about x, then y, then z, angles in degrees.
    pub fn from_euler_xyz_deg(rx: f64, ry: f64, rz: f64) -> Transform {
        Transform::from_axis_angle(Vec3::X, rx.to_radians())
            .then(&Transform::from_axis_angle(Vec3::Y, ry.to_radians()))
            .then(&Transform::from_axis_angle(Vec3::Z, rz.to_radians()))
    }

    /// The transform that applies `self` first and `next` second.
    pub fn then(&self, next: &Transform) -> Transform {
        let mut rotation = [[0.0; 3]; 3];
        for (i, row) in rotation.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = (0..3)
                    .map(|k| next.rotation[i][k] * self.rotation[k][j])
                    .sum();
            }
        }
        Transform {
            scale: self.scale * next.scale,
            rotation,
            translation: next.rotate(self.translation) * next.scale + next.translation,
        }
    }

    /// Rotation part applied to a direction.
    #[inline]
    pub fn rotate(&self, v: Vec3) -> Vec3 {
        let r = &self.rotation;
        vec3(
            r[0][0] * v.x + r[0][1] * v.y + r[0][2] * v.z,
            r[1][0] * v.x + r[1][1] * v.y + r[1][2] * v.z,
            r[2][0] * v.x + r[2][1] * v.y + r[2][2] * v.z,
        )
    }

    /// The transform applied to a point.
    #[inline]
    pub fn apply(&self, p: Vec3) -> Vec3 {
        self.rotate(p * self.scale) + self.translation
    }

    /// Inverse transform. The scale must be non-zero.
    pub fn inverse(&self) -> Transform {
        let r = &self.rotation;
        let rt = [
            [r[0][0], r[1][0], r[2][0]],
            [r[0][1], r[1][1], r[2][1]],
            [r[0][2], r[1][2], r[2][2]],
        ];
        let inv = Transform {
            scale: 1.0 / self.scale,
            rotation: rt,
            translation: Vec3::ZERO,
        };
        let t = inv.rotate(self.translation) * (-inv.scale);
        Transform {
            translation: t,
            ..inv
        }
    }

    pub fn is_identity(&self) -> bool {
        *self == Transform::IDENTITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compose_and_invert() {
        let a = Transform::from_axis_angle(vec3(1.0, 2.0, 3.0), 0.7)
            .then(&Transform::from_scale(2.5))
            .then(&Transform::from_translation(vec3(0.3, -1.0, 4.0)));
        let b = Transform::from_euler_xyz_deg(10.0, -20.0, 35.0)
            .then(&Transform::from_translation(vec3(1.0, 1.0, 1.0)));
        let p = vec3(0.2, -0.4, 1.3);
        let ab = a.then(&b);
        assert!((ab.apply(p) - b.apply(a.apply(p))).norm() < 1e-13);
        assert!((ab.inverse().apply(ab.apply(p)) - p).norm() < 1e-13);
        // z-rotation by 90 degrees maps x to y
        let rz = Transform::from_axis_angle(Vec3::Z, std::f64::consts::FRAC_PI_2);
        assert!((rz.apply(Vec3::X) - Vec3::Y).norm() < 1e-15);
    }

    #[test]
    fn units() {
        assert_eq!(LengthUnit::parse("MM"), Some(LengthUnit::Millimeter));
        assert_eq!(LengthUnit::Inch.to_meters(), 0.0254);
        assert_eq!(LengthUnit::parse("parsec"), None);
    }
}
